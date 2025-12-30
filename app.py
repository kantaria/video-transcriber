"""
Video Transcriber - FastAPI Web Application
"""

import os
import uuid
import asyncio
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from transcriber import Transcriber

# Configuration
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# Ensure directories exist
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Supported file extensions
ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm",  # Video
    ".mp3", ".wav", ".m4a", ".flac", ".ogg"   # Audio
}

# Task storage (in-memory, for simplicity)
tasks = {}

# Thread pool for CPU-bound transcription (4 workers to handle queue better)
executor = ThreadPoolExecutor(max_workers=4)

# FastAPI app
app = FastAPI(title="Video Transcriber", version="1.0.0")

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Templates
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Global transcriber instance (loaded on first use)
transcriber_instances = {}


def get_transcriber(model_size: str) -> Transcriber:
    """Get or create transcriber instance for given model size"""
    if model_size not in transcriber_instances:
        transcriber_instances[model_size] = Transcriber(model_size=model_size)
    return transcriber_instances[model_size]


def run_transcription(task_id: str, file_path: str, language: Optional[str], model_size: str):
    """Run transcription in thread pool"""
    try:
        tasks[task_id]["status"] = "processing"
        tasks[task_id]["progress"] = "Loading model..."
        tasks[task_id]["progress_data"] = {}
        tasks[task_id]["progress_detail"] = {
            "percent": 0,
            "elapsed": "0:00",
            "remaining": "---",
            "audio_duration": "---",
        }

        def progress_callback(msg: str):
            tasks[task_id]["progress"] = msg

        def progress_data_callback(data: dict):
            tasks[task_id]["progress_data"] = data
            stage = data.get("stage", "")

            # Handle download progress
            if stage == "downloading":
                percent = data.get("percent", 0)
                downloaded = data.get("downloaded_mb", 0)
                total = data.get("size_mb", 0)
                speed = data.get("speed_mbps", 0)
                eta = data.get("eta_seconds", 0)

                eta_str = f"{int(eta // 60)}:{int(eta % 60):02d}" if eta > 0 else "---"

                tasks[task_id]["progress"] = f"Downloading model... {percent}%"
                tasks[task_id]["progress_detail"] = {
                    "percent": percent,
                    "elapsed": f"{downloaded:.0f}/{total} MB",
                    "remaining": eta_str,
                    "audio_duration": f"{speed:.1f} MB/s",
                    "stage": "downloading",
                }

            # Handle transcription progress
            elif stage == "transcribing":
                percent = data.get("percent", 0)
                elapsed = data.get("elapsed", 0)
                remaining = data.get("remaining", 0)
                audio_dur = data.get("audio_duration", 0)

                elapsed_str = f"{int(elapsed // 60)}:{int(elapsed % 60):02d}"
                audio_str = f"{int(audio_dur // 60)}:{int(audio_dur % 60):02d}"

                # Show remaining only if we have progress
                if percent > 0 and remaining > 0:
                    remaining_str = f"{int(remaining // 60)}:{int(remaining % 60):02d}"
                else:
                    remaining_str = "---"

                tasks[task_id]["progress"] = f"Transcribing... {percent}%"
                tasks[task_id]["progress_detail"] = {
                    "percent": percent,
                    "elapsed": elapsed_str,
                    "remaining": remaining_str,
                    "audio_duration": audio_str,
                    "stage": "transcribing",
                }

            elif stage == "model_loaded":
                tasks[task_id]["progress"] = "Model loaded, starting transcription..."
                tasks[task_id]["progress_detail"]["stage"] = "model_loaded"

        transcriber = get_transcriber(model_size)
        result = transcriber.transcribe(
            file_path,
            language=language,
            progress_callback=progress_callback,
            progress_data_callback=progress_data_callback
        )

        # Generate all output formats
        txt_content = transcriber.to_txt(result)
        srt_content = transcriber.to_srt(result)
        vtt_content = transcriber.to_vtt(result)
        json_content = transcriber.to_json(result)

        # Save outputs
        output_base = OUTPUT_DIR / task_id
        output_base.mkdir(exist_ok=True)

        (output_base / "transcript.txt").write_text(txt_content, encoding="utf-8")
        (output_base / "transcript.srt").write_text(srt_content, encoding="utf-8")
        (output_base / "transcript.vtt").write_text(vtt_content, encoding="utf-8")
        (output_base / "transcript.json").write_text(json_content, encoding="utf-8")

        # Prepare segments for frontend
        segments_data = []
        for seg in result.get("segments", []):
            segments_data.append({
                "id": seg.get("id", 0),
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            })

        # Update task status
        tasks[task_id]["status"] = "completed"
        tasks[task_id]["progress"] = "Done!"
        tasks[task_id]["result"] = {
            "text": txt_content,
            "language": result.get("language", "unknown"),
            "segments_count": len(segments_data),
            "segments": segments_data,
            "duration": segments_data[-1]["end"] if segments_data else 0,
        }

    except Exception as e:
        tasks[task_id]["status"] = "error"
        tasks[task_id]["error"] = str(e)

    finally:
        # Cleanup uploaded file
        if os.path.exists(file_path):
            os.remove(file_path)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render main page"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model_size: str = Form("large")
):
    """
    Upload file and start transcription.

    Args:
        file: Audio or video file
        language: Language code (ru, en, etc.) or None for auto-detect
        model_size: Whisper model size (small, medium, large)

    Returns:
        Task ID for tracking progress
    """
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Validate model size
    if model_size not in Transcriber.SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model size. Allowed: {', '.join(Transcriber.SUPPORTED_MODELS)}"
        )

    # Generate task ID
    task_id = str(uuid.uuid4())[:8]

    # Save uploaded file
    upload_path = UPLOAD_DIR / f"{task_id}{file_ext}"
    with open(upload_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Count pending/processing tasks to show queue position
    queue_position = sum(1 for t in tasks.values() if t.get("status") in ("pending", "processing", "queued"))

    # Initialize task
    tasks[task_id] = {
        "id": task_id,
        "filename": file.filename,
        "status": "queued" if queue_position > 0 else "pending",
        "progress": f"В очереди (позиция {queue_position + 1})..." if queue_position > 0 else "Ожидание запуска...",
        "created_at": datetime.now().isoformat(),
        "language": language or "auto",
        "model_size": model_size,
        "progress_detail": {
            "percent": 0,
            "elapsed": "0:00",
            "remaining": "---",
            "audio_duration": "---",
        },
    }

    # Handle language
    lang = None if language in (None, "", "auto") else language

    # Start transcription in background
    loop = asyncio.get_event_loop()
    loop.run_in_executor(
        executor,
        run_transcription,
        task_id,
        str(upload_path),
        lang,
        model_size
    )

    return {"task_id": task_id, "status": "started"}


@app.get("/status/{task_id}")
async def get_status(task_id: str):
    """Get transcription task status"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")

    return tasks[task_id]


@app.get("/download/{task_id}/{format}")
async def download_result(task_id: str, format: str):
    """
    Download transcription result in specified format.

    Args:
        task_id: Task ID
        format: Output format (txt, srt, vtt, json)
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")

    if tasks[task_id]["status"] != "completed":
        raise HTTPException(status_code=400, detail="Transcription not complete")

    # Validate format
    allowed_formats = {"txt", "srt", "vtt", "json"}
    if format not in allowed_formats:
        raise HTTPException(status_code=400, detail=f"Invalid format. Allowed: {', '.join(allowed_formats)}")

    # Get file path
    file_path = OUTPUT_DIR / task_id / f"transcript.{format}"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Generate download filename
    original_name = Path(tasks[task_id]["filename"]).stem
    download_name = f"{original_name}_transcript.{format}"

    return FileResponse(
        path=str(file_path),
        filename=download_name,
        media_type="application/octet-stream"
    )


@app.get("/api/models")
async def get_models():
    """Get available model sizes"""
    return {
        "models": [
            {"id": "tiny", "name": "Tiny", "size": "~75 MB", "speed": "Fastest"},
            {"id": "base", "name": "Base", "size": "~150 MB", "speed": "Fast"},
            {"id": "small", "name": "Small", "size": "~500 MB", "speed": "Medium"},
            {"id": "medium", "name": "Medium", "size": "~1.5 GB", "speed": "Slow"},
            {"id": "large", "name": "Large", "size": "~3 GB", "speed": "Slowest, Best Quality"},
        ],
        "default": "large"
    }


@app.get("/api/languages")
async def get_languages():
    """Get available languages"""
    return {
        "languages": [
            {"code": "auto", "name": "Auto-detect"},
            {"code": "ru", "name": "Russian"},
            {"code": "en", "name": "English"},
            {"code": "uk", "name": "Ukrainian"},
            {"code": "de", "name": "German"},
            {"code": "fr", "name": "French"},
            {"code": "es", "name": "Spanish"},
            {"code": "it", "name": "Italian"},
            {"code": "pt", "name": "Portuguese"},
            {"code": "zh", "name": "Chinese"},
            {"code": "ja", "name": "Japanese"},
            {"code": "ko", "name": "Korean"},
        ],
        "default": "auto"
    }


@app.delete("/task/{task_id}")
async def delete_task(task_id: str):
    """Delete task and its files"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")

    # Remove output directory
    output_dir = OUTPUT_DIR / task_id
    if output_dir.exists():
        shutil.rmtree(output_dir)

    # Remove from tasks
    del tasks[task_id]

    return {"status": "deleted"}


# Cleanup old files on startup
@app.on_event("startup")
async def startup_cleanup():
    """Clean up old uploads and outputs on startup"""
    # Clean uploads older than 1 hour
    for f in UPLOAD_DIR.iterdir():
        if f.is_file():
            try:
                f.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    import uvicorn
    print("Starting Video Transcriber...")
    print("Open http://localhost:8000 in your browser")
    uvicorn.run(app, host="0.0.0.0", port=8000)
