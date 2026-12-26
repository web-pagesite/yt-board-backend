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
    step = int(fps * 4)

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
                stack = np.stack(buffer_frames[-4:], axis=0)
                clean_board = np.median(stack, axis=0).astype(np.uint8)
                white_page = clean_to_white_page(clean_board)
                img_path = os.path.join(out_dir, f"slide_{len(slide_images):03d}.jpg")
                cv2.imwrite(img_path, white_page, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                slide_images.append(img_path)
                buffer_frames = []

        buffer_frames.append(frame)
        if len(buffer_frames) > 5:
            buffer_frames.pop(0)
        prev_small = small

    if len(buffer_frames) >= 1:
        stack = np.stack(buffer_frames[-4:], axis=0)
        clean_board = np.median(stack, axis=0).astype(np.uint8)
        white_page = clean_to_white_page(clean_board)
        img_path = os.path.join(out_dir, f"slide_{len(slide_images):03d}.jpg")
        cv2.imwrite(img_path, white_page, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        slide_images.append(img_path)

    cap.release()
    return slide_images

def make_pdf(slide_paths: List[str], out_pdf: str):
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    for idx, img in enumerate(slide_paths):
        pdf.add_page()
        pdf.image(img, x=5, y=5, w=287, h=192)
        pdf.set_font("Helvetica", size=9)
        pdf.set_text_color(120, 120, 120)
        pdf.text(265, 203, f"Page {idx + 1}")
    pdf.output(out_pdf)

@app.get("/")
def home():
    return {"status": "MeetPDF Backend Running"}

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
            "format": "bestvideo[height<=480]+bestaudio/best[height<=480]/best",
            "merge_output_format": "mp4",
            "outtmpl": out_tmpl,
            "quiet": True,
            "noplaylist": True,
        }
        if cookie_file:
            ydl_opts["cookiefile"] = cookie_file

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([req.url])

        video_files = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.startswith("lecture.")]
        if not video_files:
            raise HTTPException(status_code=500, detail="Video download nahi ho paya.")

        slides = extract_clean_slides(video_files[0], temp_dir)
        if not slides:
            raise HTTPException(status_code=400, detail="Koi board slide detect nahi hui.")

        pdf_path = os.path.join(temp_dir, "MeetPDF_White_Notes.pdf")
        make_pdf(slides, pdf_path)
        background_tasks.add_task(shutil.rmtree, temp_dir, True)
        return FileResponse(pdf_path, media_type="application/pdf", filename="MeetPDF_White_Notes.pdf")

    except Exception as e:
        shutil.rmtree(temp_dir, True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/frames-pdf")
async def frames_pdf(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    temp_dir = tempfile.mkdtemp()
    try:
        buffer_frames = []
        slide_images = []
        prev_small = None

        for up in files:
            data = await up.read()
            arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            small = cv2.GaussianBlur(small, (5, 5), 0)

            if prev_small is not None:
                diff = np.mean(cv2.absdiff(prev_small, small))
                if diff > 16.0 and len(buffer_frames) >= 2:
                    stack = np.stack(buffer_frames[-4:], axis=0)
                    clean_board = np.median(stack, axis=0).astype(np.uint8)
                    white_page = clean_to_white_page(clean_board)
                    img_path = os.path.join(temp_dir, f"slide_{len(slide_images):03d}.jpg")
                    cv2.imwrite(img_path, white_page, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    slide_images.append(img_path)
                    buffer_frames = []

            buffer_frames.append(frame)
            if len(buffer_frames) > 5:
                buffer_frames.pop(0)
            prev_small = small

        if len(buffer_frames) >= 1:
            stack = np.stack(buffer_frames[-4:], axis=0)
            clean_board = np.median(stack, axis=0).astype(np.uint8)
            white_page = clean_to_white_page(clean_board)
            img_path = os.path.join(temp_dir, f"slide_{len(slide_images):03d}.jpg")
            cv2.imwrite(img_path, white_page, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            slide_images.append(img_path)

        if not slide_images:
            raise HTTPException(status_code=400, detail="Video mein koi board slide nahi mili.")

        pdf_path = os.path.join(temp_dir, "MeetPDF_White_Notes.pdf")
        make_pdf(slide_images, pdf_path)
        background_tasks.add_task(shutil.rmtree, temp_dir, True)
        return FileResponse(pdf_path, media_type="application/pdf", filename="MeetPDF_White_Notes.pdf")
    except Exception as e:
        shutil.rmtree(temp_dir, True)
        raise HTTPException(status_code=500, detail=str(e))
