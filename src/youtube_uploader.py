"""Unattended YouTube Data API v3 uploader with silent OAuth refresh and retry logic."""

from __future__ import annotations

import json
import logging
import os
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


BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def _verify_direct_mp4_url(url: str) -> None:
    """Verify via streaming GET (0 bytes read) that `url` is a real MP4 (>100KB, not text/html)."""
    with requests.get(
        url, headers=BROWSER_HEADERS, stream=True, allow_redirects=True, timeout=15
    ) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        content_length = int(resp.headers.get("Content-Length", "0") or 0)
        if "text/html" in content_type:
            raise RuntimeError(f"Temp host returned text/html instead of MP4: {url}")
        if content_length <= 100_000:
            raise RuntimeError(
                f"Temp host Content-Length too small ({content_length} bytes) for {url}"
            )


def _upload_uguu(file_path: Path) -> str:
    with file_path.open("rb") as fh:
        resp = requests.post(
            "https://uguu.se/upload",
            headers=BROWSER_HEADERS,
            files={"files[]": (file_path.name, fh, "video/mp4")},
            timeout=120,
        )
    resp.raise_for_status()
    files = resp.json().get("files") or []
    url = str(files[0].get("url", "")).strip() if files else ""
    if not url.startswith("http"):
        raise RuntimeError(f"Unexpected uguu.se response: {resp.text[:200]}")
    return url


def _upload_tmpfiles(file_path: Path) -> str:
    with file_path.open("rb") as fh:
        resp = requests.post(
            "https://tmpfiles.org/api/v1/upload",
            headers=BROWSER_HEADERS,
            files={"file": (file_path.name, fh, "video/mp4")},
            timeout=120,
        )
    resp.raise_for_status()
    raw_url = str(resp.json().get("data", {}).get("url", "")).strip()
    if not raw_url.startswith("http"):
        raise RuntimeError(f"Unexpected tmpfiles.org response: {resp.text[:200]}")
    if raw_url.startswith("http://"):
        raw_url = "https://" + raw_url[len("http://"):]
    if "tmpfiles.org/dl/" not in raw_url:
        raw_url = raw_url.replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)
    return raw_url


def _upload_0x0(file_path: Path) -> str:
    with file_path.open("rb") as fh:
        resp = requests.post(
            "https://0x0.st",
            headers=BROWSER_HEADERS,
            files={"file": (file_path.name, fh, "video/mp4")},
            timeout=120,
        )
    resp.raise_for_status()
    url = resp.text.strip()
    if not url.startswith("http"):
        raise RuntimeError(f"Unexpected 0x0.st response: {url[:200]}")
    return url


def _raise_for_github_status(resp: requests.Response, action: str) -> None:
    if resp.status_code >= 400:
        raise RuntimeError(
            f"GitHub API {action} failed ({resp.status_code}): {resp.text[:500]}"
        )


def _upload_to_github_release(file_path: Path, token: str, media_repo: str) -> str:
    """Upload `file_path` as `short.mp4` on the `latest` release of `media_repo`."""
    api_base = f"https://api.github.com/repos/{media_repo}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    logger.info("Fetching/creating 'latest' release on %s...", media_repo)
    rel_resp = requests.get(f"{api_base}/releases/tags/latest", headers=headers, timeout=30)
    if rel_resp.status_code == 404:
        release_payload = {
            "tag_name": "latest",
            "name": "Latest Short",
            "body": "Automated YouTube Shorts media relay.",
            "draft": False,
            "prerelease": False,
        }
        rel_resp = requests.post(
            f"{api_base}/releases", headers=headers, json=release_payload, timeout=30
        )
        # If the media repo is completely empty (no commits yet), initialize README.md first
        if rel_resp.status_code == 422:
            logger.info("Initializing empty media repo %s with README.md...", media_repo)
            init_resp = requests.put(
                f"{api_base}/contents/README.md",
                headers=headers,
                json={
                    "message": "Initialize media relay repo",
                    "content": "IyBZVCBTaG9ydHMgQ0ROCg==",
                },
                timeout=30,
            )
            _raise_for_github_status(init_resp, "initialize README.md")
            rel_resp = requests.post(
                f"{api_base}/releases", headers=headers, json=release_payload, timeout=30
            )
    _raise_for_github_status(rel_resp, "get/create release 'latest'")
    release = rel_resp.json()

    for asset in release.get("assets", []) or []:
        if asset.get("name") == "short.mp4":
            asset_id = asset["id"]
            logger.info("Deleting existing short.mp4 asset (id=%s)...", asset_id)
            del_resp = requests.delete(
                f"{api_base}/releases/assets/{asset_id}",
                headers=headers,
                timeout=30,
            )
            _raise_for_github_status(del_resp, f"delete asset {asset_id}")

    upload_url_raw = str(release["upload_url"]).split("{", 1)[0]
    upload_headers = {**headers, "Content-Type": "video/mp4"}
    logger.info("Uploading %s as short.mp4 to %s release...", file_path.name, media_repo)
    with file_path.open("rb") as fh:
        up_resp = requests.post(
            f"{upload_url_raw}?name=short.mp4",
            headers=upload_headers,
            data=fh,
            timeout=180,
        )
    _raise_for_github_status(up_resp, "upload short.mp4 asset")
    download_url = str(up_resp.json().get("browser_download_url", "")).strip()
    if not download_url.startswith("http"):
        raise RuntimeError(f"GitHub Release upload missing browser_download_url: {up_resp.text[:200]}")

    _verify_direct_mp4_url(download_url)
    logger.info("Verified GitHub Release MP4 URL: %s", download_url)
    return download_url


def _upload_to_temp_host(file_path: Path) -> str:
    """Upload MP4 to GitHub Release CDN (if MEDIA_REPO_TOKEN set) or temp host fallback."""
    media_token = os.getenv("MEDIA_REPO_TOKEN", "").strip()
    media_repo = os.getenv("MEDIA_REPO", "rajrishabh23959-oss/yt-shorts-cdn").strip() or "rajrishabh23959-oss/yt-shorts-cdn"
    if media_token:
        return _upload_to_github_release(file_path, media_token, media_repo)

    hosts = [
        ("uguu.se", _upload_uguu),
        ("tmpfiles.org", _upload_tmpfiles),
        ("0x0.st", _upload_0x0),
    ]

    last_exc: Exception | None = None
    for name, uploader_fn in hosts:
        try:
            logger.info("Uploading %s to %s for Make.com webhook...", file_path.name, name)
            direct_url = uploader_fn(file_path)
            _verify_direct_mp4_url(direct_url)
            logger.info("Verified direct MP4 URL (%s): %s", name, direct_url)
            return direct_url
        except Exception as exc:
            logger.warning("%s upload/verification failed (%s)", name, exc)
            last_exc = exc

    raise RuntimeError(f"All temporary file hosts failed: {last_exc}")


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
