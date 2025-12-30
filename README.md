# Video Transcriber

A local web service for transcribing video and audio files using OpenAI Whisper.

## Features

- Drag & drop file upload
- Automatic language detection (or manual selection)
- Multiple model sizes (tiny/base/small/medium/large)
- Output formats: TXT, SRT, VTT, JSON
- Metal acceleration on Apple Silicon (M1/M2/M3/M4)
- Real-time transcription progress
- Queue support for multiple files

## Requirements

- Python 3.9+
- ffmpeg
- macOS with Apple Silicon (recommended) or Intel

## Installation

### 1. Clone and navigate to project

```bash
cd video-transcriber
```

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install ffmpeg

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Verify installation
ffmpeg -version
```

## Usage

### Start the server

```bash
source venv/bin/activate
python app.py
```

Open in browser: **http://localhost:8000**

### Quick start (macOS)

Double-click `start.command` to launch the server.
Double-click `stop.command` to stop it.

### Transcription workflow

1. Drag & drop a video/audio file into the upload zone
2. Select language (or leave "Auto-detect")
3. Choose model size:
   - **tiny** — fastest, least accurate
   - **base** — fast, basic accuracy
   - **small** — balanced speed/quality
   - **medium** — good quality, slower
   - **large** — best quality, slowest
4. Click "Transcribe"
5. Download result in your preferred format

## Output Formats

| Format | Description |
|--------|-------------|
| TXT | Plain text without timestamps |
| SRT | Subtitles with timestamps (standard for video editors) |
| VTT | WebVTT subtitles (for web) |
| JSON | Structured data with word-level timestamps |

## Supported File Formats

**Video:** mp4, mov, avi, mkv, webm
**Audio:** mp3, wav, m4a, flac, ogg

## Project Structure

```
video-transcriber/
├── app.py              # FastAPI server
├── transcriber.py      # Whisper transcription logic
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Web interface
├── static/
│   ├── app.js          # Frontend JavaScript
│   └── style.css       # Styles
├── uploads/            # Temporary files (auto-cleanup)
└── outputs/            # Transcription results
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web interface |
| POST | `/upload` | Upload file and start transcription |
| GET | `/status/{task_id}` | Get transcription progress |
| GET | `/download/{task_id}/{format}` | Download result (txt/srt/vtt/json) |
| GET | `/api/models` | List available models |
| GET | `/api/languages` | List supported languages |
| DELETE | `/task/{task_id}` | Delete task and files |

## Troubleshooting

### "No module named 'whisper'"

```bash
pip install openai-whisper
```

### "ffmpeg not found"

```bash
brew install ffmpeg
```

### Slow transcription

- Use a smaller model (`tiny`, `base`, or `small`)
- Ensure Metal acceleration is being used (Apple Silicon)

### Memory error

- Use a smaller model size
- Close other applications
- For very long files, consider splitting them

## License

MIT
