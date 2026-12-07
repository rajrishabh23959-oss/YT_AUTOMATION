"""Autonomous YouTube long-form video discovery via channels (RSS/yt-dlp) or keywords."""

from __future__ import annotations

import json
import logging
import random
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yt_dlp
from googleapiclient.errors import HttpError

from src.config import Config
from src.db import StateDB
from src.downloader import build_ytdlp_base_opts
from src.youtube_uploader import get_authenticated_service

logger = logging.getLogger(__name__)

SHORTS_MIN_SECONDS = 180
YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})")
ISO_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


@dataclass(frozen=True)
class DiscoveredVideo:
    """Candidate long-form video selected for clipping."""

    video_id: str
    url: str
    title: str
    duration_sec: int


def extract_youtube_id(url: str) -> str | None:
    match = YT_ID_RE.search(url)
    return match.group(1) if match else None


def load_processed_ids(path: Path) -> set[str]:
    """Load processed YouTube video IDs from `processed_ids.json`."""
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(x).strip() for x in data if str(x).strip()}
        if isinstance(data, dict):
            items = data.get("processed_video_ids", [])
            return {str(x).strip() for x in items if str(x).strip()}
    except Exception as exc:
        logger.warning("Failed reading %s (%s); starting with empty history.", path, exc)
    return set()


def save_processed_id(path: Path, video_id: str) -> None:
    """Persist `video_id` into `processed_ids.json`."""
    existing = load_processed_ids(path)
    if video_id in existing:
        return
    existing.add(video_id)
    payload = {"processed_video_ids": sorted(existing)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _parse_iso_duration(iso_str: str) -> int:
    match = ISO_DURATION_RE.match(iso_str or "")
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def _is_valid_duration(duration: int | float | None, config: Config) -> bool:
    if not duration:
        return False
    dur = int(duration)
    return (
        dur >= SHORTS_MIN_SECONDS
        and config.min_source_duration_sec <= dur <= config.max_source_duration_sec
    )


def _probe_video_ytdlp(url: str) -> tuple[str, str, int] | None:
    """Probe video ID, title, and duration without downloading."""
    opts: dict[str, Any] = {
        **build_ytdlp_base_opts(),
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if not info:
                return None
            vid = str(info.get("id") or "")
            title = str(info.get("title") or vid)
            duration = int(info.get("duration") or 0)
            return vid, title, duration
    except Exception as exc:
        logger.debug("Probe failed for %s: %s", url, exc)
        return None


def _read_sources(sources_path: Path) -> list[str]:
    if not sources_path.exists():
        return []
    entries: list[str] = []
    for raw in sources_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            entries.append(line)
    return entries


def _fetch_rss_video_urls(channel_id: str) -> list[str]:
    feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    req = urllib.request.Request(feed_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015"}
    urls: list[str] = []
    for entry in root.findall("atom:entry", ns):
        vid_el = entry.find("yt:videoId", ns)
        if vid_el is not None and vid_el.text:
            urls.append(f"https://www.youtube.com/watch?v={vid_el.text.strip()}")
    return urls


def _discover_from_channels(
    config: Config, processed_ids: set[str], db: StateDB
) -> DiscoveredVideo | None:
    sources = _read_sources(config.sources_file)
    if not sources:
        logger.warning("DISCOVERY_MODE=channels but %s has no sources.", config.sources_file)
        return None

    random.shuffle(sources)
    for source in sources:
        # Handle raw UC... channel ID or /channel/UC... via zero-quota RSS feed
        channel_id: str | None = None
        if source.startswith("UC") and len(source) == 24:
            channel_id = source
        elif "/channel/UC" in source:
            channel_id = source.split("/channel/")[1].split("/")[0].split("?")[0]

        if channel_id:
            logger.info("Checking YouTube RSS feed for channel %s", channel_id)
            try:
                candidate_urls = _fetch_rss_video_urls(channel_id)
                for url in candidate_urls[:10]:
                    vid = extract_youtube_id(url)
                    if not vid or vid in processed_ids or db.is_url_downloaded(url):
                        continue
                    probed = _probe_video_ytdlp(url)
                    if not probed:
                        continue
                    p_id, title, duration = probed
                    if _is_valid_duration(duration, config):
                        return DiscoveredVideo(p_id, url, title, duration)
            except Exception as exc:
                logger.warning("RSS fetch failed for %s: %s", channel_id, exc)
            continue

        # Handle @handle or full channel URL via yt-dlp --flat-playlist
        target_url = source.rstrip("/")
        if not target_url.endswith("/videos"):
            target_url = f"{target_url}/videos"
        logger.info("Scanning channel uploads via yt-dlp: %s", target_url)
        opts: dict[str, Any] = {
            **build_ytdlp_base_opts(),
            "extract_flat": True,
            "playlistend": 10,
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target_url, download=False)
                for entry in (info or {}).get("entries", []) or []:
                    vid = str(entry.get("id") or "")
                    if not vid or vid in processed_ids:
                        continue
                    url = f"https://www.youtube.com/watch?v={vid}"
                    if db.is_url_downloaded(url):
                        continue
                    duration = entry.get("duration")
                    title = str(entry.get("title") or vid)
                    if duration is None:
                        probed = _probe_video_ytdlp(url)
                        if probed:
                            vid, title, duration = probed
                    if _is_valid_duration(duration, config):
                        return DiscoveredVideo(vid, url, title, int(duration))
        except Exception as exc:
            logger.warning("Channel scan failed for %s: %s", source, exc)

    return None


def _discover_via_youtube_api(
    keyword: str, config: Config, processed_ids: set[str], db: StateDB
) -> DiscoveredVideo | None:
    youtube = get_authenticated_service(config.token_path)
    search_kwargs: dict[str, Any] = {
        "part": "snippet",
        "q": keyword,
        "type": "video",
        "order": "relevance",
        "maxResults": 15,
        "videoDuration": "medium",  # 4-20 minutes; also catches 5-20m non-Shorts
    }
    if config.creative_commons_only:
        search_kwargs["videoLicense"] = "creativeCommon"

    resp = youtube.search().list(**search_kwargs).execute()
    items = resp.get("items", [])
    candidate_ids = [
        item["id"]["videoId"]
        for item in items
        if item.get("id", {}).get("videoId")
        and item["id"]["videoId"] not in processed_ids
    ]
    if not candidate_ids:
        return None

    details = (
        youtube.videos()
        .list(part="contentDetails,snippet", id=",".join(candidate_ids[:15]))
        .execute()
    )
    for item in details.get("items", []):
        vid = item["id"]
        url = f"https://www.youtube.com/watch?v={vid}"
        if vid in processed_ids or db.is_url_downloaded(url):
            continue
        dur = _parse_iso_duration(item.get("contentDetails", {}).get("duration", ""))
        title = item.get("snippet", {}).get("title", vid)
        if _is_valid_duration(dur, config):
            return DiscoveredVideo(vid, url, title, dur)
    return None


def _discover_from_keywords(
    config: Config, processed_ids: set[str], db: StateDB
) -> DiscoveredVideo | None:
    keywords = list(config.niche_keywords)
    if not keywords:
        logger.warning("DISCOVERY_MODE=keywords but NICHE_KEYWORDS is empty.")
        return None

    random.shuffle(keywords)
    for keyword in keywords:
        logger.info("Discovering videos for keyword: '%s'", keyword)
        if config.token_path.exists():
            try:
                found = _discover_via_youtube_api(keyword, config, processed_ids, db)
                if found:
                    return found
            except HttpError as exc:
                logger.warning(
                    "YouTube Data API search unavailable (%s); falling back to yt-dlp search.",
                    exc.resp.status,
                )
            except Exception as exc:
                logger.warning("YouTube API search failed (%s); falling back to yt-dlp.", exc)

        # Zero-scope fallback using yt-dlp search
        query = f"ytsearch15:{keyword}"
        opts: dict[str, Any] = {
            **build_ytdlp_base_opts(),
            "extract_flat": True,
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(query, download=False)
                for entry in (info or {}).get("entries", []) or []:
                    vid = str(entry.get("id") or "")
                    if not vid or vid in processed_ids:
                        continue
                    url = f"https://www.youtube.com/watch?v={vid}"
                    if db.is_url_downloaded(url):
                        continue
                    duration = entry.get("duration")
                    title = str(entry.get("title") or vid)
                    if duration is None:
                        probed = _probe_video_ytdlp(url)
                        if probed:
                            vid, title, duration = probed
                    if _is_valid_duration(duration, config):
                        return DiscoveredVideo(vid, url, title, int(duration))
        except Exception as exc:
            logger.warning("yt-dlp keyword search failed for '%s': %s", keyword, exc)

    return None


def discover_next_video(config: Config, db: StateDB) -> DiscoveredVideo | None:
    """Discover one fresh long-form video matching `DISCOVERY_MODE`."""
    processed_ids = load_processed_ids(config.processed_ids_file)
    if config.discovery_mode == "channels":
        return _discover_from_channels(config, processed_ids, db)
    return _discover_from_keywords(config, processed_ids, db)
