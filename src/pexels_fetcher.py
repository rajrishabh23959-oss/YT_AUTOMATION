"""Pexels portrait HD stock video fetcher for Faceless Shorts B-roll."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
FALLBACK_QUERIES = ("technology abstract", "business city", "future workspace")
MAX_CLIP_BYTES = 25 * 1024 * 1024


def _pick_best_mp4(video_files: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the best portrait HD MP4 file (preferring 1080x1920 or 720x1280)."""
    mp4s = [
        vf
        for vf in video_files
        if str(vf.get("file_type", "")).lower() == "video/mp4" and vf.get("link")
    ]
    if not mp4s:
        return None

    def _score(vf: dict[str, Any]) -> tuple[int, int, int]:
        w = int(vf.get("width") or 0)
        h = int(vf.get("height") or 0)
        is_portrait = 1 if h >= w else 0
        exact_1080 = 1 if (w == 1080 and h == 1920) else 0
        exact_720 = 1 if (w == 720 and h == 1280) else 0
        # Prefer portrait 1080x1920, then 720x1280, then other portrait HD <= 1920h
        capped_h = h if h <= 1920 else 1920 - (h - 1920)
        return (is_portrait, exact_1080 * 2 + exact_720, capped_h)

    return max(mp4s, key=_score)


def _search_pexels(query: str, api_key: str) -> list[dict[str, Any]]:
    headers = {"Authorization": api_key}
    params = {
        "query": query,
        "orientation": "portrait",
        "size": "medium",
        "per_page": 5,
    }
    resp = requests.get(PEXELS_SEARCH_URL, headers=headers, params=params, timeout=20)
    resp.raise_for_status()
    return list(resp.json().get("videos", []) or [])


def _download_file(url: str, dest: Path) -> bool:
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        content_len = resp.headers.get("Content-Length")
        if content_len and int(content_len) > MAX_CLIP_BYTES:
            logger.debug("Skipping Pexels file >25MB (%s bytes)", content_len)
            return False

        downloaded = 0
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > MAX_CLIP_BYTES:
                    fh.close()
                    dest.unlink(missing_ok=True)
                    return False
                fh.write(chunk)
    return dest.exists() and dest.stat().st_size > 0


def fetch_pexels_portrait_clip(
    query: str,
    api_key: str,
    output_path: Path,
    used_video_ids: set[int] | None = None,
) -> Path:
    """Search Pexels for a portrait HD MP4 matching `query` (with broad fallbacks)."""
    if not api_key:
        raise ValueError("PEXELS_API_KEY is missing. Set PEXELS_API_KEY in .env or GitHub Secrets.")

    used = used_video_ids if used_video_ids is not None else set()
    queries_to_try = [query.strip(), *FALLBACK_QUERIES]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for candidate_query in queries_to_try:
        if not candidate_query:
            continue
        try:
            videos = _search_pexels(candidate_query, api_key)
        except Exception as exc:
            logger.warning("Pexels search failed for '%s': %s", candidate_query, exc)
            continue

        # Prefer videos not already used in this Short
        ordered = sorted(
            videos, key=lambda v: 1 if int(v.get("id") or 0) in used else 0
        )
        for video in ordered:
            vid_id = int(video.get("id") or 0)
            best_file = _pick_best_mp4(video.get("video_files", []) or [])
            if not best_file:
                continue
            link = str(best_file["link"])
            try:
                if _download_file(link, output_path):
                    if vid_id:
                        used.add(vid_id)
                    logger.info(
                        "Downloaded Pexels clip #%d (%sx%s) for query '%s'",
                        vid_id,
                        best_file.get("width"),
                        best_file.get("height"),
                        candidate_query,
                    )
                    return output_path
            except Exception as exc:
                logger.warning("Failed downloading Pexels video %s: %s", link, exc)

    raise RuntimeError(
        f"Could not fetch any portrait Pexels clip for '{query}' or fallback queries."
    )
