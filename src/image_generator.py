"""Free 3D scene image generator using Pollinations.ai (Flux + Turbo fallback)."""

from __future__ import annotations

import logging
import time
import urllib.parse
from pathlib import Path

import requests
from PIL import Image

logger = logging.getLogger(__name__)

MIN_IMAGE_BYTES = 20 * 1024  # 20 KB minimum valid image size
POLLINATIONS_BASE = "https://image.pollinations.ai/prompt"
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def _validate_image(path: Path) -> None:
    if not path.exists() or path.stat().st_size <= MIN_IMAGE_BYTES:
        size = path.stat().st_size if path.exists() else 0
        raise ValueError(f"Image too small ({size} bytes): {path.name}")
    with Image.open(path) as img:
        img.verify()


def generate_scene_image(
    prompt: str,
    output_path: Path,
    seed: int,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Generate a 1080x1920 3D scene image via Pollinations.ai (`flux` -> `turbo` fallback)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded_prompt = urllib.parse.quote(prompt, safe="")

    last_exc: Exception | None = None
    for model in ("flux", "turbo"):
        url = (
            f"{POLLINATIONS_BASE}/{encoded_prompt}"
            f"?width={width}&height={height}&model={model}&seed={seed}&nologo=true"
        )
        for attempt in range(1, 4):
            try:
                logger.info(
                    "Generating 3D scene image (model=%s, attempt=%d/3)...",
                    model,
                    attempt,
                )
                resp = requests.get(url, headers=BROWSER_HEADERS, timeout=90)
                resp.raise_for_status()
                output_path.write_bytes(resp.content)
                _validate_image(output_path)
                logger.info(
                    "Generated scene image: %s (%.1f KB, model=%s)",
                    output_path.name,
                    output_path.stat().st_size / 1024.0,
                    model,
                )
                return output_path
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Pollinations.ai failed (model=%s, attempt=%d/3): %s",
                    model,
                    attempt,
                    exc,
                )
                output_path.unlink(missing_ok=True)
                if attempt < 3:
                    time.sleep(4)

    raise RuntimeError(f"Failed generating scene image after retries: {last_exc}")
