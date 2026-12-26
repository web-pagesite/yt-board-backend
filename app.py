import os
import re
import tempfile
import shutil
import urllib.request
import json
import cv2
import numpy as np
import yt_dlp
from fpdf import FPDF
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class VideoRequest(BaseModel):
    url: str

def extract_video_id(url: str):
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"shorts\/([0-9A-Za-z_-]{11})"
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None

def clean_to_white_page(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < 125:
        gray = cv2.bitwise_not(gray)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, clean = cv2.threshold(enhanced, 200, 255, cv2.THRESH_TRUNC)
    clean = cv2.normalize(clean, None, 0, 255, cv2.NORM_MINMAX)
    return clean

def extract_clean_slides(video_path, out_dir):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = int(fps * 3)

    buffer_frames = []
    slide_images = []
    prev_small = None

    for f_idx in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            break

        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        small = cv2.GaussianBlur(small, (5, 5), 0)

        if prev_small is not None:
            diff = np.mean(cv2.absdiff(prev_small, small))
            if diff > 16.0 and len(buffer_frames) >= 2:
                stack = np.stack(buffer_frames[-5:], axis=0)
                clean_board = np.median(stack, axis=0).astype(np.uint8)
                white_page = clean_to_white_page(clean_board)
                img_path = os.path.join(out_dir, f"slide_{len(slide_images):03d}.jpg")
                cv2.imwrite(img_path, white_page, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                slide_images.append(img_path)
                buffer_frames = []

        buffer_frames.append(frame)
        if len(buffer_frames) > 6:
            buffer_frames.pop(0)
        prev_small = small

    if len(buffer_frames) >= 1:
        stack = np.stack(buffer_frames[-5:], axis=0)
        clean_board = np.median(stack, axis=0).astype(np.uint8)
        white_page = clean_to_white_page(clean_board)
        img_path = os.path.join(out_dir, f"slide_{len(slide_images):03d}.jpg")
        cv2.imwrite(img_path, white_page, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        slide_images.append(img_path)

    cap.release()
    return slide_images

def download_via_mirrors(video_id: str, url: str, video_path: str):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"}

    # Step 1: Piped API Instances se direct MP4 stream nikalna (No YouTube Bot Block)
    piped_apis = [
        "https://pipedapi.kavin.rocks",
        "https://pipedapi.tokhmi.xyz",
        "https://pipedapi.moomoo.me",
        "https://api.piped.yt",
        "https://pipedapi.adminforge.de"
    ]

    for api in piped_apis:
        try:
            req = urllib.request.Request(f"{api}/streams/{video_id}", headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode())
                streams = data.get("videoStreams", [])
                # 360p ya 480p MP4 stream dhundo (fast download + clear text)
                mp4_streams = [s for s in streams if s.get("format") == "MPEG_4" and s.get("url")]
                if not mp4_streams:
                    mp4_streams = [s for s in streams if s.get("url")]
                if mp4_streams:
                    # Medium quality pick karo
                    chosen = sorted(mp4_streams, key=lambda x: int(str(x.get("quality", "360")).replace("p", "") or 360))[0]
                    v_req = urllib.request.Request(chosen["url"], headers=headers)
                    with urllib.request.urlopen(v_req, timeout=60) as v_resp, open(video_path, "wb") as f:
                        shutil.copyfileobj(v_resp, f)
                    if os.path.exists(video_path) and os.path.getsize(video_path) > 50000:
                        return
        except Exception:
            if os.path.exists(video_path):
                os.remove(video_path)

    # Step 2: Invidious API Instances fallback
    invidious_apis = [
        "https://inv.nadeko.net",
        "https://invidious.nerdvpn.de",
        "https://yewtu.be"
    ]
    for inv in invidious_apis:
        try:
            req = urllib.request.Request(f"{inv}/api/v1/videos/{video_id}", headers=headers)
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode())
                formats = data.get("formatStreams", [])
                if formats:
                    stream_url = formats[0].get("url")
                    if stream_url:
                        v_req = urllib.request.Request(stream_url, headers=headers)
                        with urllib.request.urlopen(v_req, timeout=60) as v_resp, open(video_path, "wb") as f:
                            shutil.copyfileobj(v_resp, f)
                        if os.path.exists(video_path) and os.path.getsize(video_path) > 50000:
                            return
        except Exception:
            if os.path.exists(video_path):
                os.remove(video_path)

    # Step 3: Last fallback yt-dlp
    ydl_opts = {
        "format": "best[height<=480][ext=mp4]/best[height<=480]/best",
        "outtmpl": video_path,
        "quiet": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

@app.get("/")
def home():
    return {"status": "MeetPDF Backend Running"}

@app.post("/generate-pdf")
def generate_pdf(req: VideoRequest, background_tasks: BackgroundTasks):
    video_id = extract_video_id(req.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL.")

    temp_dir = tempfile.mkdtemp()
    try:
        video_path = os.path.join(temp_dir, "lecture.mp4")
        download_via_mirrors(video_id, req.url, video_path)

        slides = extract_clean_slides(video_path, temp_dir)
        if not slides:
            raise HTTPException(status_code=400, detail="Koi board slide detect nahi hui.")

        pdf = FPDF(orientation="L", unit="mm", format="A4")
        for idx, img in enumerate(slides):
            pdf.add_page()
            pdf.image(img, x=5, y=5, w=287, h=192)
            pdf.set_font("Helvetica", size=9)
            pdf.set_text_color(120, 120, 120)
            pdf.text(265, 203, f"Page {idx + 1}")

        pdf_path = os.path.join(temp_dir, "MeetPDF_White_Notes.pdf")
        pdf.output(pdf_path)

        background_tasks.add_task(shutil.rmtree, temp_dir, True)
        return FileResponse(pdf_path, media_type="application/pdf", filename="MeetPDF_White_Notes.pdf")

    except Exception as e:
        shutil.rmtree(temp_dir, True)
        raise HTTPException(status_code=500, detail=str(e))
