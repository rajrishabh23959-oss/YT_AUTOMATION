# Zero-Touch YouTube Shorts Automation

Automated Python pipeline that watches `input_videos/` for long-form videos (`.mp4`, `.mkv`, `.mov`), transcribes them with Groq Whisper (`whisper-large-v3-turbo`), selects viral 30–55s clips with Groq Llama 3.3 (`llama-3.3-70b-versatile`), renders 9:16 vertical Shorts (`1080x1920`, 30fps) with burned-in `.ass` subtitles using FFmpeg, and uploads/schedules 3–4 Shorts per day to YouTube automatically.

## Prerequisites
1. **Python 3.10+**
2. **FFmpeg & FFprobe** on PATH:
   - Windows: `winget install Gyan.FFmpeg`
   - macOS: `brew install ffmpeg`
   - Linux: `sudo apt install -y ffmpeg`
3. **Groq API Key** from [console.groq.com](https://console.groq.com/)
4. **Google Cloud OAuth Client Secret** (YouTube Data API v3 enabled, Desktop App OAuth client saved as `credentials/client_secret.json`)

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GROQ_API_KEY and your preferred UPLOAD_MODE / UPLOAD_SLOTS_IST
```

Run the one-time YouTube OAuth setup:
```bash
python auth_setup.py
```

## Usage
- **Verify environment (`--dry-run`):**
  ```bash
  python main.py --dry-run
  ```
- **Continuous zero-touch runner:**
  ```bash
  python main.py
  ```
- **Process a specific video URL via `yt-dlp`:**
  ```bash
  python main.py --url "https://www.youtube.com/watch?v=..."
  ```
- **Watch `links.txt` automatically:**
  Add one video URL per line in `links.txt` while `python main.py` is running (or before `--process-once`). New URLs are downloaded as MP4 into `input_videos/`, tracked in `state.db`, and processed automatically.
- **Process `input_videos/` and `links.txt` once and exit:**
  ```bash
  python main.py --process-once
  ```
- **Run one upload pass and exit:**
  ```bash
  python main.py --upload-once
  ```

## Upload Modes (`.env`)
- `UPLOAD_MODE=schedule_ahead` (default): Uploads queued Shorts immediately as `private` with `publishAt` set to the next open IST slots (`09:00,13:00,18:00,21:00`).
- `UPLOAD_MODE=cron_live`: Runs `APScheduler` and uploads 1 Short per configured IST slot as `DEFAULT_PRIVACY` (`public`).
