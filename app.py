import os
import tempfile
import shutil
import cv2
import numpy as np
import yt_dlp
from fpdf import FPDF
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class VideoRequest(BaseModel):
    url: str

def get_header_signature(frame):
    # Top 22% strip (Title/Heading area) - teacher never blocks the very top!
    h, w = frame.shape[:2]
    top = frame[int(h * 0.03):int(h * 0.22), int(w * 0.04):int(w * 0.88)]
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (160, 40))
    return cv2.GaussianBlur(small, (5, 5), 0)

def teacher_presence_score(frame):
    # Lower score = LESS teacher in front of board (teacher standing aside)
    h, w = frame.shape[:2]
    # Center & lower-middle region where teacher stands when blocking board
    roi = frame[int(h * 0.22):int(h * 0.95), int(w * 0.12):int(w * 0.85)]

    # 1. Detect human skin tones in YCrCb space
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    skin_ratio = np.mean(skin_mask > 0)

    # 2. Detect heavy clothing texture/stripes vs flat board background
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0

    return (skin_ratio * 25.0) + lap_var

def pick_best_single_slide(group_frames):
    n = len(group_frames)
    if n == 1:
        return group_frames[0]

    # Look at second half of slide (when teacher has finished writing notes)
    start_idx = max(0, n // 2)
    candidates = group_frames[start_idx:]

    best_frame = candidates[-1]
    best_score = 1e9

    for i, f in enumerate(candidates):
        t_score = teacher_presence_score(f)
        # Slight bonus for later frames so complete handwritten notes are captured
        recency_bonus = (i / max(1, len(candidates))) * 0.35
        total_penalty = t_score - recency_bonus

        if total_penalty < best_score:
            best_score = total_penalty
            best_frame = f

    return best_frame

def extract_one_clean_page_per_slide(frames, out_dir):
    if not frames:
        return []

    # Step 1: Group all frames belonging to the SAME slide using top-header stability
    groups = []
    curr_group = [frames[0]]
    curr_hdr = get_header_signature(frames[0])

    for f in frames[1:]:
        hdr = get_header_signature(f)
        diff = np.mean(cv2.absdiff(curr_hdr, hdr))

        if diff > 14.0:
            if len(curr_group) >= 2:
                groups.append(curr_group)
            curr_group = [f]
            curr_hdr = hdr
        else:
            curr_group.append(f)

    if len(curr_group) >= 2:
        groups.append(curr_group)

    # Step 2: Pick ONLY ONE cleanest teacher-aside COLOURED frame per group
    saved_paths = []
    saved_hdrs = []

    for grp in groups:
        best = pick_best_single_slide(grp)
        hdr = get_header_signature(best)

        # Final safety check: skip if same slide header already saved
        if any(np.mean(cv2.absdiff(prev_h, hdr)) < 11.0 for prev_h in saved_hdrs):
            continue

        img_path = os.path.join(out_dir, f"slide_{len(saved_paths):03d}.jpg")
        cv2.imwrite(img_path, best, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved_paths.append(img_path)
        saved_hdrs.append(hdr)

    return saved_paths

def make_pdf(slide_paths: List[str], out_pdf: str):
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    for idx, img in enumerate(slide_paths):
        pdf.add_page()
        pdf.image(img, x=5, y=5, w=287, h=192)
        pdf.set_font("Helvetica", size=9)
        pdf.set_text_color(110, 110, 110)
        pdf.text(265, 203, f"Page {idx + 1}")
    pdf.output(out_pdf)

def download_youtube_video(url: str, temp_dir: str):
    out_tmpl = os.path.join(temp_dir, "lecture.%(ext)s")
    cookies_txt = os.getenv("YT_COOKIES", "").strip()
    cookie_file = None
    if cookies_txt:
        cookie_file = os.path.join(temp_dir, "cookies.txt")
        with open(cookie_file, "w", encoding="utf-8") as f:
            f.write(cookies_txt)

    # Strategy 1: Cookieless mobile clients (often bypasses US datacenter format lock)
    attempts = [
        {
            "outtmpl": out_tmpl,
            "quiet": True,
            "noplaylist": True,
            "extractor_args": {"youtube": {"player_client": ["android_vr", "ios"]}},
        },
        {
            "outtmpl": out_tmpl,
            "quiet": True,
            "noplaylist": True,
            "cookiefile": cookie_file,
            "js_runtimes": {"node": {}},
            "remote_components": ["ejs:github"],
        }
    ]

    last_err = None
    for opts in attempts:
        if "cookiefile" in opts and not opts["cookiefile"]:
            continue
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            files = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.startswith("lecture.")]
            if files:
                return files[0]
        except Exception as e:
            last_err = e

    raise HTTPException(
        status_code=500,
        detail=f"YouTube server ne is video ko block kiya hai ({str(last_err)[:90]}). Kripya Option 2 (Gallery Video) use karein!"
    )

@app.get("/")
def home():
    return {"status": "MeetPDF Coloured HD Backend Running"}

@app.post("/generate-pdf")
def generate_pdf(req: VideoRequest, background_tasks: BackgroundTasks):
    temp_dir = tempfile.mkdtemp()
    try:
        video_file = download_youtube_video(req.url, temp_dir)

        cap = cv2.VideoCapture(video_file)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = int(fps * 3)
        frames = []
        for f_idx in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        slides = extract_one_clean_page_per_slide(frames, temp_dir)
        if not slides:
            raise HTTPException(status_code=400, detail="Koi clear board slide detect nahi hui.")

        pdf_path = os.path.join(temp_dir, "MeetPDF_Coloured_Notes.pdf")
        make_pdf(slides, pdf_path)
        background_tasks.add_task(shutil.rmtree, temp_dir, True)
        return FileResponse(pdf_path, media_type="application/pdf", filename="MeetPDF_Coloured_Notes.pdf")

    except HTTPException:
        shutil.rmtree(temp_dir, True)
        raise
    except Exception as e:
        shutil.rmtree(temp_dir, True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/frames-pdf")
async def frames_pdf(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    temp_dir = tempfile.mkdtemp()
    try:
        frames = []
        for up in files:
            data = await up.read()
            arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)

        slide_images = extract_one_clean_page_per_slide(frames, temp_dir)
        if not slide_images:
            raise HTTPException(status_code=400, detail="Video mein koi clear board slide nahi mili.")

        pdf_path = os.path.join(temp_dir, "MeetPDF_Coloured_Notes.pdf")
        make_pdf(slide_images, pdf_path)
        background_tasks.add_task(shutil.rmtree, temp_dir, True)
        return FileResponse(pdf_path, media_type="application/pdf", filename="MeetPDF_Coloured_Notes.pdf")
    except Exception as e:
        shutil.rmtree(temp_dir, True)
        raise HTTPException(status_code=500, detail=str(e))
