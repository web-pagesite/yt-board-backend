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

def get_board_signature(frame):
    # Top-left & center board signature ignoring edges where teacher stands
    h, w = frame.shape[:2]
    crop = frame[int(h*0.08):int(h*0.92), int(w*0.05):int(w*0.85)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (128, 72))
    _, binary = cv2.threshold(small, 190, 255, cv2.THRESH_BINARY)
    return binary

def pick_cleanest_coloured_frame(group_frames):
    # Pick the frame near the end of the slide (when all notes are written)
    # that has the LEAST teacher overlap (highest clean white board area + least motion)
    if len(group_frames) == 1:
        return group_frames[0]

    # Focus on the second half of the slide's duration so all handwritten notes are complete
    candidates = group_frames[len(group_frames)//2:] if len(group_frames) >= 4 else group_frames

    best_frame = candidates[-1]
    best_score = -1e9

    for idx, f in enumerate(candidates):
        h, w = f.shape[:2]
        # Check center-to-left writing zone (where teacher blocks text when standing in front)
        zone = f[int(h*0.12):int(h*0.90), int(w*0.05):int(w*0.82)]
        gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
        # Clean white slide has high bright pixel ratio; teacher's clothes/hair add dark blobs
        white_ratio = np.mean(gray > 205)

        # Check stability compared to neighbor frame (teacher standing still vs moving)
        motion_penalty = 0.0
        if idx > 0:
            prev_z = candidates[idx - 1][int(h*0.12):int(h*0.90), int(w*0.05):int(w*0.82)]
            motion_penalty = np.mean(cv2.absdiff(zone, prev_z)) / 255.0

        # Slight preference for later frames so final annotations are included
        recency_bonus = (idx / max(1, len(candidates))) * 0.08
        score = white_ratio - (motion_penalty * 1.5) + recency_bonus

        if score > best_score:
            best_score = score
            best_frame = f

    return best_frame

def extract_unique_coloured_slides(frames, out_dir):
    if not frames:
        return []

    slide_groups = []
    current_group = [frames[0]]
    base_sig = get_board_signature(frames[0])

    for f in frames[1:]:
        sig = get_board_signature(f)
        # Measure major slide change (new PowerPoint slide / page clear)
        diff_ratio = np.mean(cv2.absdiff(base_sig, sig)) / 255.0

        if diff_ratio > 0.16:
            # Slide changed! Save previous slide group if it lasted at least 2 frames
            if len(current_group) >= 2:
                slide_groups.append(current_group)
            current_group = [f]
            base_sig = sig
        else:
            current_group.append(f)

    if len(current_group) >= 2:
        slide_groups.append(current_group)

    # Deduplicate similar slides & save 1 crisp COLOURED image per slide
    saved_paths = []
    saved_sigs = []

    for grp in slide_groups:
        best = pick_cleanest_coloured_frame(grp)
        sig = get_board_signature(best)

        # Skip if already captured a nearly identical slide
        is_dup = False
        for prev_s in saved_sigs:
            if (np.mean(cv2.absdiff(prev_s, sig)) / 255.0) < 0.09:
                is_dup = True
                break
        if is_dup:
            continue

        # Light sharpness & brightness polish while keeping 100% original colours
        img_path = os.path.join(out_dir, f"slide_{len(saved_paths):03d}.jpg")
        cv2.imwrite(img_path, best, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved_paths.append(img_path)
        saved_sigs.append(sig)

    return saved_paths

def make_pdf(slide_paths: List[str], out_pdf: str):
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    for idx, img in enumerate(slide_paths):
        pdf.add_page()
        pdf.image(img, x=5, y=5, w=287, h=192)
        pdf.set_font("Helvetica", size=9)
        pdf.set_text_color(100, 100, 100)
        pdf.text(265, 203, f"Page {idx + 1}")
    pdf.output(out_pdf)

@app.get("/")
def home():
    return {"status": "MeetPDF Coloured HD Backend Running"}

@app.post("/generate-pdf")
def generate_pdf(req: VideoRequest, background_tasks: BackgroundTasks):
    temp_dir = tempfile.mkdtemp()
    try:
        out_tmpl = os.path.join(temp_dir, "lecture.%(ext)s")
        cookies_txt = os.getenv("YT_COOKIES", "").strip()
        cookie_file = None

        if cookies_txt:
            cookie_file = os.path.join(temp_dir, "cookies.txt")
            with open(cookie_file, "w", encoding="utf-8") as f:
                f.write(cookies_txt)

        ydl_opts = {
            "outtmpl": out_tmpl,
            "quiet": True,
            "noplaylist": True,
            "js_runtimes": {"node": {}},
            "remote_components": ["ejs:github"],
        }
        if cookie_file:
            ydl_opts["cookiefile"] = cookie_file

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([req.url])

        video_files = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.startswith("lecture.")]
        if not video_files:
            raise HTTPException(status_code=500, detail="Video download nahi ho paya.")

        cap = cv2.VideoCapture(video_files[0])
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

        slides = extract_unique_coloured_slides(frames, temp_dir)
        if not slides:
            raise HTTPException(status_code=400, detail="Koi clear board slide detect nahi hui.")

        pdf_path = os.path.join(temp_dir, "MeetPDF_Coloured_Notes.pdf")
        make_pdf(slides, pdf_path)
        background_tasks.add_task(shutil.rmtree, temp_dir, True)
        return FileResponse(pdf_path, media_type="application/pdf", filename="MeetPDF_Coloured_Notes.pdf")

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

        slide_images = extract_unique_coloured_slides(frames, temp_dir)
        if not slide_images:
            raise HTTPException(status_code=400, detail="Video mein koi clear board slide nahi mili.")

        pdf_path = os.path.join(temp_dir, "MeetPDF_Coloured_Notes.pdf")
        make_pdf(slide_images, pdf_path)
        background_tasks.add_task(shutil.rmtree, temp_dir, True)
        return FileResponse(pdf_path, media_type="application/pdf", filename="MeetPDF_Coloured_Notes.pdf")
    except Exception as e:
        shutil.rmtree(temp_dir, True)
        raise HTTPException(status_code=500, detail=str(e))
