"""yt-dlp video downloader and `links.txt` watcher integration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yt_dlp

from src.config import Config
from src.db import StateDB

logger = logging.getLogger(__name__)


def read_links_file(links_path: Path) -> list[str]:
    """Read unique non-empty video URLs from `links.txt`, ignoring `#` comments."""
    if not links_path.exists():
        return []

    seen: set[str] = set()
    urls: list[str] = []
    for raw_line in links_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line not in seen:
            seen.add(line)
            urls.append(line)
    return urls


def build_ytdlp_base_opts(cookies_path: Path | None = None) -> dict[str, Any]:
    """Return shared yt-dlp options with optional `credentials/cookies.txt`."""
    opts: dict[str, Any] = {}
    cookie_file = cookies_path or Path("credentials/cookies.txt")
    if cookie_file.exists():
        opts["cookiefile"] = str(cookie_file)
    return opts


def download_video_mp4(
    url: str, output_dir: Path, cookies_path: Path | None = None
) -> Path:
    """Download `url` as an MP4 into `output_dir` using `yt-dlp`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_opts: dict[str, Any] = {
        **build_ytdlp_base_opts(cookies_path),
        "format": (
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
            "bestvideo[height<=1080]+bestaudio/"
            "best[height<=1080][ext=mp4]/best[height<=1080]/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": str(output_dir / "%(title).80s_%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    logger.info("Downloading video via yt-dlp: %s", url)
    attempts: list[dict[str, Any]] = [
        base_opts,
        {**base_opts, "extractor_args": {"youtube": {"player_client": ["tv", "web"]}}},
    ]
    last_exc: Exception | None = None
    raw_filename: Path | None = None
    for idx, ydl_opts in enumerate(attempts):
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if not info:
                    raise RuntimeError(f"yt-dlp returned empty info for {url}")
                raw_filename = Path(ydl.prepare_filename(info))
                break
        except Exception as exc:
            last_exc = exc
            if idx == 0:
                logger.warning("Default yt-dlp client failed (%s); retrying with tv/web client...", exc)
            else:
                raise last_exc

    if raw_filename is None:
        raise RuntimeError(f"yt-dlp failed for {url}: {last_exc}")

    mp4_path = raw_filename.with_suffix(".mp4")
    if mp4_path.exists():
        return mp4_path
    if raw_filename.exists():
        return raw_filename

    raise FileNotFoundError(
        f"yt-dlp finished but output file was not found at {mp4_path} or {raw_filename}"
    )


def download_urls(urls: list[str], config: Config, db: StateDB) -> int:
    """Download any unseen URLs into `input_videos/` and record them in `state.db`."""
    downloaded_count = 0
    for url in urls:
        if db.is_url_downloaded(url):
            continue

        url_id = db.register_download_url(url)
        cookies_file = config.credentials_dir / "cookies.txt"
        try:
            mp4_path = download_video_mp4(url, config.input_dir, cookies_path=cookies_file)
            db.mark_url_downloaded(url_id, str(mp4_path.resolve()))
            logger.info("Downloaded %s -> %s", url, mp4_path.name)
            downloaded_count += 1
        except Exception as exc:
            db.mark_url_failed(url_id, str(exc))
            logger.exception("Failed downloading URL %s: %s", url, exc)

    return downloaded_count


def process_links_file(config: Config, db: StateDB) -> int:
    """Check `links.txt` for new URLs and download them into `input_videos/`."""
    urls = read_links_file(config.links_file)
    if not urls:
        return 0
    return download_urls(urls, config, db)
