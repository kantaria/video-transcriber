"""
Whisper Transcriber Module
Handles audio/video transcription using OpenAI Whisper with Metal GPU acceleration
"""

import os
import json
import subprocess
import tempfile
import threading
import time
import sys
from pathlib import Path
from typing import Optional, Dict, Any, Callable
from io import StringIO

import torch
import whisper
from tqdm import tqdm


class Transcriber:
    """OpenAI Whisper transcription service with Metal GPU acceleration"""

    SUPPORTED_MODELS = ["tiny", "base", "small", "medium", "large"]

    def __init__(self, model_size: str = "medium"):
        """
        Initialize transcriber with specified model size.

        Args:
            model_size: One of tiny, base, small, medium, large
        """
        if model_size not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model must be one of: {self.SUPPORTED_MODELS}")

        self.model_size = model_size
        self.model = None
        self.device = self._get_device()

    def _get_device(self) -> str:
        """Determine best device for inference"""
        # MPS (Metal) has sparse tensor issues with Whisper models
        # Using CPU for all models for stability
        # TODO: Try MPS again when PyTorch fixes sparse tensor support
        return "cpu"

    def _get_model_path(self) -> Path:
        """Get expected model file path"""
        cache_dir = Path(os.path.expanduser("~/.cache/whisper"))
        model_files = {
            "tiny": "tiny.pt",
            "base": "base.pt",
            "small": "small.pt",
            "medium": "medium.pt",
            "large": "large-v3.pt",
        }
        return cache_dir / model_files.get(self.model_size, f"{self.model_size}.pt")

    def _model_exists(self) -> bool:
        """Check if model is already downloaded"""
        return self._get_model_path().exists()

    def _get_model_size_mb(self) -> int:
        """Get approximate model size in MB"""
        sizes = {
            "tiny": 75,
            "base": 150,
            "small": 500,
            "medium": 1500,
            "large": 3000,
        }
        return sizes.get(self.model_size, 1000)

    def _load_model(
        self,
        progress_callback: Optional[Callable[[str], None]] = None,
        progress_data_callback: Optional[Callable[[dict], None]] = None
    ):
        """Load model lazily on first use"""
        if self.model is None:
            device_name = "Metal GPU" if self.device == "mps" else "CPU"

            # Check if model needs to be downloaded
            if not self._model_exists():
                size_mb = self._get_model_size_mb()
                if progress_callback:
                    progress_callback(f"Downloading {self.model_size} model (~{size_mb} MB)...")
                if progress_data_callback:
                    progress_data_callback({
                        "stage": "downloading",
                        "model": self.model_size,
                        "size_mb": size_mb,
                        "percent": 0,
                    })

                # Start download progress tracker
                download_done = threading.Event()

                def track_download():
                    start_time = time.time()
                    model_path = self._get_model_path()
                    size_bytes = size_mb * 1024 * 1024

                    while not download_done.is_set():
                        if model_path.exists():
                            current_size = model_path.stat().st_size
                            percent = min(99, int((current_size / size_bytes) * 100))
                            downloaded_mb = current_size / (1024 * 1024)
                            elapsed = time.time() - start_time

                            if elapsed > 0 and downloaded_mb > 0:
                                speed_mbps = downloaded_mb / elapsed
                                remaining_mb = size_mb - downloaded_mb
                                eta = remaining_mb / speed_mbps if speed_mbps > 0 else 0
                            else:
                                speed_mbps = 0
                                eta = 0

                            if progress_callback:
                                progress_callback(f"Downloading... {percent}% ({downloaded_mb:.0f}/{size_mb} MB, {speed_mbps:.1f} MB/s)")
                            if progress_data_callback:
                                progress_data_callback({
                                    "stage": "downloading",
                                    "model": self.model_size,
                                    "size_mb": size_mb,
                                    "downloaded_mb": downloaded_mb,
                                    "percent": percent,
                                    "speed_mbps": speed_mbps,
                                    "eta_seconds": eta,
                                })

                        download_done.wait(timeout=0.5)

                download_thread = threading.Thread(target=track_download, daemon=True)
                download_thread.start()

                try:
                    self.model = whisper.load_model(self.model_size, device=self.device)
                finally:
                    download_done.set()
                    download_thread.join(timeout=1)
            else:
                if progress_callback:
                    progress_callback(f"Loading {self.model_size} model on {device_name}...")
                self.model = whisper.load_model(self.model_size, device=self.device)

            if progress_callback:
                progress_callback("Model loaded!")
            if progress_data_callback:
                progress_data_callback({
                    "stage": "model_loaded",
                    "model": self.model_size,
                    "device": device_name,
                })

    def get_audio_duration(self, file_path: str) -> float:
        """Get audio/video duration in seconds using ffprobe"""
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            file_path
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(result.stdout.strip())
        except (subprocess.CalledProcessError, ValueError):
            return 0.0

    def extract_audio(self, video_path: str, progress_callback: Optional[Callable[[str], None]] = None) -> str:
        """Extract audio from video file using ffmpeg."""
        if progress_callback:
            progress_callback("Extracting audio...")

        audio_path = tempfile.mktemp(suffix=".wav")

        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "-y",
            audio_path
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to extract audio: {e.stderr.decode()}")

        return audio_path

    def transcribe(
        self,
        file_path: str,
        language: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        progress_data_callback: Optional[Callable[[dict], None]] = None
    ) -> Dict[str, Any]:
        """
        Transcribe audio/video file.

        Args:
            file_path: Path to audio or video file
            language: Language code (e.g., 'ru', 'en') or None for auto-detect
            progress_callback: Optional callback for progress updates (string)
            progress_data_callback: Optional callback for detailed progress (dict)

        Returns:
            Dict with transcription result including segments with timestamps
        """
        # Load model (with download progress if needed)
        self._load_model(progress_callback, progress_data_callback)

        # Extract audio if video
        video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
        file_ext = Path(file_path).suffix.lower()

        audio_path = file_path
        temp_audio = None

        if file_ext in video_extensions:
            temp_audio = self.extract_audio(file_path, progress_callback)
            audio_path = temp_audio

        try:
            # Get audio duration
            duration = self.get_audio_duration(audio_path)

            # Estimate processing time based on model and device
            estimated_time = self._estimate_time(duration)

            if progress_callback:
                progress_callback("Transcribing...")

            # Progress tracking state
            progress_state = {
                "start_time": time.time(),
                "duration": duration,
                "estimated_time": estimated_time,
                "last_end": 0,
                "stop": False,
            }

            # Continuous progress update thread
            def update_progress_loop():
                while not progress_state["stop"]:
                    elapsed = time.time() - progress_state["start_time"]
                    last_end = progress_state["last_end"]
                    dur = progress_state["duration"]

                    # Calculate percent based on last processed timestamp
                    if dur > 0 and last_end > 0:
                        percent = min(99, int((last_end / dur) * 100))
                    else:
                        # Estimate based on time if no segments yet
                        est = progress_state["estimated_time"]
                        if est > 0:
                            percent = min(30, int((elapsed / est) * 30))  # Cap at 30% until segments
                        else:
                            percent = 0

                    # Estimate remaining time
                    if percent > 5:
                        total_est = elapsed / (percent / 100)
                        remaining = max(0, total_est - elapsed)
                    else:
                        remaining = max(0, estimated_time - elapsed)

                    if progress_data_callback:
                        progress_data_callback({
                            "stage": "transcribing",
                            "audio_duration": dur,
                            "percent": percent,
                            "elapsed": elapsed,
                            "remaining": remaining,
                        })

                    if progress_callback and percent > 0:
                        progress_callback(f"Transcribing... {percent}%")

                    time.sleep(0.5)

            # Start progress thread
            progress_thread = threading.Thread(target=update_progress_loop, daemon=True)
            progress_thread.start()

            # Whisper options
            options = {
                "language": language,
                "task": "transcribe",
                "verbose": False,
            }

            # For faster processing on MPS
            if self.device == "mps":
                options["fp16"] = False  # MPS doesn't support fp16 well

            # Run transcription with segment callback
            result = self.model.transcribe(audio_path, **options)

            # Update last_end for progress
            if result.get("segments"):
                progress_state["last_end"] = result["segments"][-1]["end"]

            # Stop progress thread
            progress_state["stop"] = True
            progress_thread.join(timeout=1)

            elapsed = time.time() - progress_state["start_time"]

            if progress_data_callback:
                progress_data_callback({
                    "stage": "completed",
                    "percent": 100,
                    "elapsed": elapsed,
                    "audio_duration": duration,
                })

            if progress_callback:
                progress_callback(f"Done in {elapsed:.1f}s!")

            return result

        finally:
            if temp_audio and os.path.exists(temp_audio):
                os.remove(temp_audio)

    def _estimate_time(self, duration: float) -> float:
        """Estimate processing time based on model and device"""
        # Speed ratios (audio duration / processing time)
        if self.device == "mps":
            ratios = {
                "tiny": 15.0,
                "base": 10.0,
                "small": 5.0,
                "medium": 2.5,
                "large": 1.0,
            }
        else:  # CPU
            ratios = {
                "tiny": 10.0,
                "base": 6.0,
                "small": 3.0,
                "medium": 1.5,
                "large": 0.5,
            }

        ratio = ratios.get(self.model_size, 1.0)
        return duration / ratio

    @staticmethod
    def to_txt(result: Dict[str, Any]) -> str:
        """Convert transcription result to plain text"""
        return result.get("text", "").strip()

    @staticmethod
    def to_srt(result: Dict[str, Any]) -> str:
        """Convert transcription result to SRT subtitle format"""
        segments = result.get("segments", [])
        srt_lines = []

        for i, segment in enumerate(segments, 1):
            start = Transcriber._format_timestamp_srt(segment["start"])
            end = Transcriber._format_timestamp_srt(segment["end"])
            text = segment["text"].strip()

            srt_lines.append(f"{i}")
            srt_lines.append(f"{start} --> {end}")
            srt_lines.append(text)
            srt_lines.append("")

        return "\n".join(srt_lines)

    @staticmethod
    def to_vtt(result: Dict[str, Any]) -> str:
        """Convert transcription result to WebVTT subtitle format"""
        segments = result.get("segments", [])
        vtt_lines = ["WEBVTT", ""]

        for segment in segments:
            start = Transcriber._format_timestamp_vtt(segment["start"])
            end = Transcriber._format_timestamp_vtt(segment["end"])
            text = segment["text"].strip()

            vtt_lines.append(f"{start} --> {end}")
            vtt_lines.append(text)
            vtt_lines.append("")

        return "\n".join(vtt_lines)

    @staticmethod
    def to_json(result: Dict[str, Any]) -> str:
        """Convert transcription result to JSON format"""
        export_data = {
            "text": result.get("text", "").strip(),
            "language": result.get("language", "unknown"),
            "segments": []
        }

        for segment in result.get("segments", []):
            seg_data = {
                "id": segment.get("id"),
                "start": round(segment["start"], 3),
                "end": round(segment["end"], 3),
                "text": segment["text"].strip(),
            }
            export_data["segments"].append(seg_data)

        return json.dumps(export_data, ensure_ascii=False, indent=2)

    @staticmethod
    def _format_timestamp_srt(seconds: float) -> str:
        """Format seconds to SRT timestamp (HH:MM:SS,mmm)"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    @staticmethod
    def _format_timestamp_vtt(seconds: float) -> str:
        """Format seconds to VTT timestamp (HH:MM:SS.mmm)"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


if __name__ == "__main__":
    device = "MPS (Metal GPU)" if torch.backends.mps.is_available() else "CPU"
    print(f"Whisper Transcriber - Device: {device}")
    print(f"Supported models: {Transcriber.SUPPORTED_MODELS}")
