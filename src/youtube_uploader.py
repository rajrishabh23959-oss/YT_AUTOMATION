"""Unattended YouTube Data API v3 uploader with silent OAuth refresh and retry logic."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import httplib2
import requests
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}
RETRIABLE_EXCEPTIONS = (httplib2.HttpLib2Error, IOError, OSError, ConnectionError, TimeoutError)
MAX_RETRIES = 6


class QuotaExceededError(RuntimeError):
    """Raised when YouTube Data API reports `quotaExceeded` or `uploadLimitExceeded`."""


def _is_quota_error(exc: HttpError) -> bool:
    if exc.resp.status in (403, 429):
        raw = ""
        if exc.content:
            raw = exc.content.decode("utf-8", errors="ignore")
        if "quotaExceeded" in raw or "uploadLimitExceeded" in raw:
            return True
        try:
            data = json.loads(raw) if raw else {}
            for err in data.get("error", {}).get("errors", []):
                if err.get("reason") in {"quotaExceeded", "uploadLimitExceeded", "dailyLimitExceeded"}:
                    return True
        except json.JSONDecodeError:
            pass
    return False


def get_authenticated_service(token_path: Path) -> Any:
    """Load `token.json`, silently refresh if expired, and return YouTube API client."""
    if not token_path.exists():
        raise RuntimeError(
            f"OAuth token not found at {token_path}. "
            "Run `python auth_setup.py` once to authorize your YouTube channel."
        )

    creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            logger.info("Refreshing YouTube OAuth access token silently...")
            try:
                creds.refresh(Request())
            except RefreshError as exc:
                raise RuntimeError(
                    "Silent OAuth token refresh failed. Re-run `python auth_setup.py`."
                ) from exc
            token_path.write_text(creds.to_json(), encoding="utf-8")
        else:
            raise RuntimeError(
                "YouTube OAuth token is invalid and has no refresh_token. "
                "Re-run `python auth_setup.py`."
            )

    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_thumbnail(youtube: Any, video_id: str, thumbnail_path: Path | None) -> bool:
    """Attach a custom thumbnail to `video_id`, logging a warning on permission errors."""
    if not thumbnail_path or not thumbnail_path.exists():
        return False
    try:
        media = MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg")
        youtube.thumbnails().set(videoId=video_id, media_body=media).execute()
        logger.info("Custom thumbnail attached to %s (%s)", video_id, thumbnail_path.name)
        return True
    except Exception as exc:
        logger.warning(
            "Could not attach custom thumbnail for %s (continuing without failing upload): %s",
            video_id,
            exc,
        )
        return False


def _upload_to_temp_host(file_path: Path) -> str:
    """Upload MP4 to tmpfiles.org (direct /dl/ link) with fallback to litterbox.catbox.moe."""
    try:
        logger.info("Uploading %s to tmpfiles.org for Make.com webhook...", file_path.name)
        with file_path.open("rb") as fh:
            resp = requests.post(
                "https://tmpfiles.org/api/v1/upload",
                files={"file": (file_path.name, fh, "video/mp4")},
                timeout=120,
            )
        resp.raise_for_status()
        payload = resp.json()
        raw_url = str(payload.get("data", {}).get("url", "")).strip()
        if raw_url:
            if "tmpfiles.org/dl/" not in raw_url:
                raw_url = raw_url.replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)
            return raw_url
    except Exception as exc:
        logger.warning("tmpfiles.org upload failed (%s); falling back to litterbox.catbox.moe", exc)

    logger.info("Uploading %s to litterbox.catbox.moe (1h expiry)...", file_path.name)
    with file_path.open("rb") as fh:
        resp = requests.post(
            "https://litterbox.catbox.moe/resources/internals/api.php",
            data={"reqtype": "fileupload", "time": "1h"},
            files={"fileToUpload": (file_path.name, fh, "video/mp4")},
            timeout=120,
        )
    resp.raise_for_status()
    direct_url = resp.text.strip()
    if not direct_url.startswith("http"):
        raise RuntimeError(f"Unexpected litterbox response: {direct_url}")
    return direct_url


def upload_via_make_webhook(
    webhook_url: str,
    file_path: Path,
    title: str,
    description: str,
    tags: list[str],
    privacy: str = "public",
) -> str:
    """Upload Short to a temporary direct host and trigger a Make.com webhook."""
    if not file_path.exists():
        raise FileNotFoundError(f"Short video file not found: {file_path}")

    download_url = _upload_to_temp_host(file_path)
    payload = {
        "download_url": download_url,
        "title": title[:100],
        "description": description[:5000],
        "tags": ", ".join(tags[:15]),
        "privacy": privacy,
    }
    logger.info("Sending Short '%s' to Make.com webhook...", title)
    resp = requests.post(webhook_url, json=payload, timeout=30)
    resp.raise_for_status()
    logger.info("Make.com webhook response (%s): %s", resp.status_code, resp.text[:300])
    return f"make_webhook_{int(time.time())}"


def upload_short(
    youtube: Any,
    file_path: Path,
    title: str,
    description: str,
    tags: list[str],
    category_id: str = "22",
    privacy_status: str = "private",
    publish_at_utc: str | None = None,
    thumbnail_path: Path | None = None,
) -> str:
    """Upload a Short to YouTube with resumable chunking and exponential backoff.

    Returns the created YouTube video ID.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Short video file not found: {file_path}")

    status_body: dict[str, Any] = {
        "privacyStatus": "private" if publish_at_utc else privacy_status,
        "selfDeclaredMadeForKids": False,
    }
    if publish_at_utc:
        status_body["publishAt"] = publish_at_utc

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:15],
            "categoryId": category_id,
        },
        "status": status_body,
    }

    media = MediaFileUpload(
        str(file_path),
        mimetype="video/mp4",
        chunksize=4 * 1024 * 1024,
        resumable=True,
    )

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    logger.info(
        "Uploading '%s' (%s)%s",
        title,
        status_body["privacyStatus"],
        f" scheduled for {publish_at_utc}" if publish_at_utc else "",
    )

    response: dict[str, Any] | None = None
    retry = 0

    while response is None:
        error: Exception | None = None
        try:
            _, response = request.next_chunk()
            if response is not None:
                video_id = response.get("id")
                if not video_id:
                    raise RuntimeError(f"Unexpected YouTube upload response: {response}")
                logger.info("Upload succeeded: https://youtube.com/shorts/%s", video_id)
                upload_thumbnail(youtube, str(video_id), thumbnail_path)
                return str(video_id)
        except HttpError as exc:
            if _is_quota_error(exc):
                raise QuotaExceededError(
                    f"YouTube API quota exceeded: {exc}"
                ) from exc
            if exc.resp.status in RETRIABLE_STATUS_CODES:
                error = exc
            else:
                raise
        except RETRIABLE_EXCEPTIONS as exc:
            error = exc

        if error is not None:
            retry += 1
            if retry > MAX_RETRIES:
                raise RuntimeError(
                    f"Upload failed after {MAX_RETRIES} retries: {error}"
                ) from error
            sleep_seconds = min(64.0, (2 ** retry) + random.uniform(0.0, 1.5))
            logger.warning(
                "Transient upload error (%s). Retry %d/%d in %.1fs...",
                error,
                retry,
                MAX_RETRIES,
                sleep_seconds,
            )
            time.sleep(sleep_seconds)

    raise RuntimeError("Upload loop exited unexpectedly without response.")
