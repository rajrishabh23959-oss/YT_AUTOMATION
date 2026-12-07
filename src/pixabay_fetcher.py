"""Pixabay HD stock video fetcher for Faceless Shorts B-roll."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

PIXABAY_VIDEOS_URL = "https://pixabay.com/api/videos/"
FALLBACK_QUERIES = ("technology", "business", "city", "abstract")
MAX_CLIP_BYTES = 25 * 1024 * 1024


def _search_pixabay(query: str, api_key: str) -> list[dict[str, Any]]:
    params = {
        "key": api_key,
        "q": query,
        "per_page": 5,
        "safesearch": "true",
    }
    resp = requests.get(PIXABAY_VIDEOS_URL, params=params, timeout=20)
    resp.raise_for_status()
    return list(resp.json().get("hits", []) or [])


def _pick_video_urls(videos_obj: dict[str, Any]) -> list[tuple[str, str]]:
    """Return candidate `(quality_label, url)` pairs preferring medium/large under 25MB."""
    candidates: list[tuple[str, str]] = []
    for quality in ("medium", "large", "small"):
        entry = videos_obj.get(quality) or {}
        url = str(entry.get("url") or "").strip()
        size = int(entry.get("size") or 0)
        if url and (size == 0 or size <= MAX_CLIP_BYTES):
            candidates.append((quality, url))
    return candidates


def _download_file(url: str, dest: Path) -> bool:
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        content_len = resp.headers.get("Content-Length")
        if content_len and int(content_len) > MAX_CLIP_BYTES:
            logger.debug("Skipping Pixabay file >25MB (%s bytes)", content_len)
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


def fetch_pixabay_clip(
    query: str,
    api_key: str,
    output_path: Path,
    used_video_ids: set[int] | None = None,
) -> Path:
    """Search Pixabay Videos API for an MP4 matching `query` (with broad fallbacks)."""
    if not api_key:
        raise ValueError("PIXABAY_API_KEY is missing. Set PIXABAY_API_KEY in .env or GitHub Secrets.")

    used = used_video_ids if used_video_ids is not None else set()
    queries_to_try = [query.strip(), *FALLBACK_QUERIES]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for candidate_query in queries_to_try:
        if not candidate_query:
            continue
        try:
            hits = _search_pixabay(candidate_query, api_key)
        except Exception as exc:
            logger.warning("Pixabay search failed for '%s': %s", candidate_query, exc)
            continue

        ordered = sorted(hits, key=lambda h: 1 if int(h.get("id") or 0) in used else 0)
        for hit in ordered:
            vid_id = int(hit.get("id") or 0)
            for quality, url in _pick_video_urls(hit.get("videos") or {}):
                try:
                    if _download_file(url, output_path):
                        if vid_id:
                            used.add(vid_id)
                        logger.info(
                            "Downloaded Pixabay clip #%d (%s) for query '%s'",
                            vid_id,
                            quality,
                            candidate_query,
                        )
                        return output_path
                except Exception as exc:
                    logger.warning("Failed downloading Pixabay video %s: %s", url, exc)

    raise RuntimeError(
        f"Could not fetch any Pixabay clip for '{query}' or fallback queries."
    )
