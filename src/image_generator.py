"""3D scene image generator using Cloudflare Workers AI (`flux-1-schnell`)."""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

MIN_IMAGE_BYTES = 20 * 1024
CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"


def generate_scene_image(
    prompt: str,
    output_path: Path,
    seed: int | None = None,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Generate a 1080x1920 3D scene image via Cloudflare Workers AI `flux-1-schnell`."""
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        raise ValueError(
            "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set in environment / GitHub Secrets."
        )

    endpoint = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_MODEL}"
    )
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt, "steps": 4}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            logger.info("Generating 3D scene image via Cloudflare Flux (attempt=%d/3)...", attempt)
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=90)
            resp.raise_for_status()
            data = resp.json()
            if not data.get("success", True):
                raise RuntimeError(f"Cloudflare AI error: {data.get('errors')}")

            b64_img = str(data.get("result", {}).get("image", "")).strip()
            if not b64_img:
                raise RuntimeError(f"Cloudflare AI response missing result.image: {str(data)[:200]}")

            raw_bytes = base64.b64decode(b64_img)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                fitted = ImageOps.fit(
                    img.convert("RGB"),
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                )
                fitted.save(output_path, format="JPEG", quality=92, optimize=True)

            if not output_path.exists() or output_path.stat().st_size <= MIN_IMAGE_BYTES:
                raise ValueError(f"Generated image too small: {output_path.name}")

            logger.info(
                "Generated Cloudflare Flux image: %s (%.1f KB)",
                output_path.name,
                output_path.stat().st_size / 1024.0,
            )
            return output_path
        except Exception as exc:
            last_exc = exc
            logger.warning("Cloudflare Flux failed (attempt=%d/3): %s", attempt, exc)
            output_path.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(4)

    raise RuntimeError(f"Failed generating Cloudflare Flux image after 3 attempts: {last_exc}")
