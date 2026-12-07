"""Configuration loader, validation, logging setup, and environment checks."""

from __future__ import annotations

import base64
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

SLOT_PATTERN = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
VALID_UPLOAD_MODES = {"schedule_ahead", "cron_live"}
VALID_PRIVACY_VALUES = {"public", "private", "unlisted"}
VALID_DISCOVERY_MODES = {"channels", "keywords"}


@dataclass(frozen=True)
class Config:
    """Validated runtime configuration loaded from `.env` and environment variables."""

    base_dir: Path
    input_dir: Path
    queue_dir: Path
    processed_dir: Path
    credentials_dir: Path
    logs_dir: Path
    db_path: Path
    links_file: Path
    sources_file: Path
    processed_ids_file: Path
    client_secret_path: Path
    token_path: Path

    groq_api_key: str
    pixabay_api_key: str
    niche_topics: str
    upload_slots_ist: tuple[str, ...]
    timezone: str
    max_daily_uploads: int
    upload_mode: str
    default_privacy: str
    youtube_category_id: str

    discovery_mode: str
    niche_keywords: tuple[str, ...]
    creative_commons_only: bool
    min_source_duration_sec: int
    max_source_duration_sec: int

    commentary_enabled: bool
    commentary_language: str
    tts_voice: str
    make_webhook_url: str

    watch_interval_seconds: int
    min_clip_duration: int
    max_clip_duration: int
    target_clips_min: int
    target_clips_max: int

    def ensure_directories(self) -> None:
        """Create all required runtime directories if they do not exist."""
        for directory in (
            self.input_dir,
            self.queue_dir,
            self.processed_dir,
            self.credentials_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def hydrate_credentials_from_env(self) -> None:
        """Decode base64 OAuth credentials from env vars if local files are absent."""
        self.credentials_dir.mkdir(parents=True, exist_ok=True)
        for env_name, target_path in (
            ("YOUTUBE_CLIENT_SECRET_B64", self.client_secret_path),
            ("YOUTUBE_TOKEN_B64", self.token_path),
        ):
            b64_val = os.getenv(env_name, "").strip()
            if b64_val and not target_path.exists():
                decoded = base64.b64decode(b64_val)
                target_path.write_bytes(decoded)


def _parse_slots(raw_slots: str) -> tuple[str, ...]:
    slots = [s.strip() for s in raw_slots.split(",") if s.strip()]
    if not slots:
        raise ValueError("UPLOAD_SLOTS_IST must contain at least one HH:MM slot.")
    for slot in slots:
        if not SLOT_PATTERN.match(slot):
            raise ValueError(
                f"Invalid time slot '{slot}' in UPLOAD_SLOTS_IST. Expected 24-hour HH:MM format."
            )
    return tuple(sorted(set(slots)))


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got '{raw}'.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def load_config(base_dir: Path | None = None, require_groq_key: bool = True) -> Config:
    """Load and validate configuration from `.env` in `base_dir`."""
    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    if require_groq_key and (not groq_api_key or groq_api_key == "your_groq_api_key_here"):
        raise ValueError(
            "GROQ_API_KEY is missing or still set to the placeholder value. "
            "Set a valid GROQ_API_KEY in .env."
        )

    pixabay_api_key = os.getenv("PIXABAY_API_KEY", "").strip()
    niche_topics = (
        os.getenv(
            "NICHE_TOPICS",
            "AI tools, tech secrets, psychology facts, money habits, productivity hacks",
        ).strip()
        or "AI tools, tech secrets, psychology facts, money habits, productivity hacks"
    )

    raw_slots = os.getenv("UPLOAD_SLOTS_IST", "09:00,12:30,16:00,19:00,21:30")
    upload_slots_ist = _parse_slots(raw_slots)

    timezone = os.getenv("TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata"
    try:
        ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Invalid TIMEZONE '{timezone}'.") from exc

    max_daily_uploads = _parse_int("MAX_DAILY_UPLOADS", 5, minimum=1)

    upload_mode = os.getenv("UPLOAD_MODE", "schedule_ahead").strip().lower()
    if upload_mode not in VALID_UPLOAD_MODES:
        raise ValueError(
            f"UPLOAD_MODE must be one of {sorted(VALID_UPLOAD_MODES)}, got '{upload_mode}'."
        )

    default_privacy = os.getenv("DEFAULT_PRIVACY", "public").strip().lower()
    if default_privacy not in VALID_PRIVACY_VALUES:
        raise ValueError(
            f"DEFAULT_PRIVACY must be one of {sorted(VALID_PRIVACY_VALUES)}, got '{default_privacy}'."
        )

    youtube_category_id = os.getenv("YOUTUBE_CATEGORY_ID", "22").strip() or "22"

    discovery_mode = os.getenv("DISCOVERY_MODE", "keywords").strip().lower()
    if discovery_mode not in VALID_DISCOVERY_MODES:
        raise ValueError(
            f"DISCOVERY_MODE must be one of {sorted(VALID_DISCOVERY_MODES)}, got '{discovery_mode}'."
        )

    raw_keywords = os.getenv("NICHE_KEYWORDS", "tech gadgets,ai tools,unboxing")
    niche_keywords = tuple(k.strip() for k in raw_keywords.split(",") if k.strip())
    creative_commons_only = (
        os.getenv("CREATIVE_COMMONS_ONLY", "false").strip().lower() in {"1", "true", "yes"}
    )
    min_source_duration_sec = _parse_int("MIN_SOURCE_DURATION_MIN", 5, minimum=3) * 60
    max_source_duration_sec = _parse_int("MAX_SOURCE_DURATION_MIN", 60, minimum=5) * 60

    commentary_enabled = (
        os.getenv("COMMENTARY_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
    )
    commentary_language = os.getenv("COMMENTARY_LANGUAGE", "Hinglish").strip() or "Hinglish"
    tts_voice = os.getenv("TTS_VOICE", "hi-IN-MadhurNeural").strip() or "hi-IN-MadhurNeural"
    make_webhook_url = os.getenv("MAKE_WEBHOOK_URL", "").strip()

    watch_interval_seconds = _parse_int("WATCH_INTERVAL_SECONDS", 30, minimum=5)
    min_clip_duration = _parse_int("MIN_CLIP_DURATION", 30, minimum=10)
    max_clip_duration = _parse_int("MAX_CLIP_DURATION", 50, minimum=min_clip_duration)
    target_clips_min = _parse_int("TARGET_CLIPS_MIN", 4, minimum=1)
    target_clips_max = _parse_int("TARGET_CLIPS_MAX", 5, minimum=target_clips_min)

    credentials_dir = root / "credentials"
    cfg = Config(
        base_dir=root,
        input_dir=root / "input_videos",
        queue_dir=root / "queue_shorts",
        processed_dir=root / "processed_videos",
        credentials_dir=credentials_dir,
        logs_dir=root / "logs",
        db_path=root / "state.db",
        links_file=root / "links.txt",
        sources_file=root / "sources.txt",
        processed_ids_file=root / "processed_ids.json",
        client_secret_path=credentials_dir / "client_secret.json",
        token_path=credentials_dir / "token.json",
        groq_api_key=groq_api_key,
        pixabay_api_key=pixabay_api_key,
        niche_topics=niche_topics,
        upload_slots_ist=upload_slots_ist,
        timezone=timezone,
        max_daily_uploads=max_daily_uploads,
        upload_mode=upload_mode,
        default_privacy=default_privacy,
        youtube_category_id=youtube_category_id,
        discovery_mode=discovery_mode,
        niche_keywords=niche_keywords,
        creative_commons_only=creative_commons_only,
        min_source_duration_sec=min_source_duration_sec,
        max_source_duration_sec=max_source_duration_sec,
        commentary_enabled=commentary_enabled,
        commentary_language=commentary_language,
        tts_voice=tts_voice,
        make_webhook_url=make_webhook_url,
        watch_interval_seconds=watch_interval_seconds,
        min_clip_duration=min_clip_duration,
        max_clip_duration=max_clip_duration,
        target_clips_min=target_clips_min,
        target_clips_max=target_clips_max,
    )
    cfg.ensure_directories()
    cfg.hydrate_credentials_from_env()
    return cfg


def setup_logging(logs_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure root logging to both `logs/automation.log` and stdout."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "automation.log"

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

    # Quiet noisy third-party loggers
    logging.getLogger("googleapiclient.discovery_cache").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("apscheduler").setLevel(logging.INFO)

    return logging.getLogger("yt_automation")


def check_ffmpeg() -> tuple[bool, str]:
    """Verify `ffmpeg` and `ffprobe` are available on PATH."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")

    if (not ffmpeg_path or not ffprobe_path) and os.name == "nt":
        local_app_data = os.getenv("LOCALAPPDATA", "")
        if local_app_data:
            winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            for bin_dir in winget_pkgs.glob("Gyan.FFmpeg*/*/bin"):
                if (bin_dir / "ffmpeg.exe").exists() and (bin_dir / "ffprobe.exe").exists():
                    os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
                    ffmpeg_path = shutil.which("ffmpeg")
                    ffprobe_path = shutil.which("ffprobe")
                    break

    if ffmpeg_path and ffprobe_path:
        return True, f"ffmpeg={ffmpeg_path}, ffprobe={ffprobe_path}"

    missing = []
    if not ffmpeg_path:
        missing.append("ffmpeg")
    if not ffprobe_path:
        missing.append("ffprobe")

    instructions = (
        f"Missing required binary: {', '.join(missing)}.\n"
        "Install FFmpeg and ensure both `ffmpeg` and `ffprobe` are in your PATH:\n"
        "  - Windows (winget): winget install Gyan.FFmpeg\n"
        "  - Windows (choco):  choco install ffmpeg\n"
        "  - macOS (Homebrew): brew install ffmpeg\n"
        "  - Ubuntu/Debian:    sudo apt update && sudo apt install -y ffmpeg"
    )
    return False, instructions
