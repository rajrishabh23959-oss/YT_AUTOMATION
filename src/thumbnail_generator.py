"""Custom Shorts thumbnail generator using FFmpeg frame extraction and Pillow."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat

logger = logging.getLogger(__name__)

MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024  # YouTube 2 MB limit

FONT_CANDIDATES = (
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _score_frame(image_path: Path) -> float:
    """Score frame sharpness and balanced brightness."""
    with Image.open(image_path) as img:
        gray = img.convert("L")
        edges = gray.filter(ImageFilter.FIND_EDGES)
        sharpness = ImageStat.Stat(edges).stddev[0]
        brightness = ImageStat.Stat(gray).mean[0]
        brightness_penalty = 0.0
        if brightness < 35:
            brightness_penalty = (35 - brightness) * 0.8
        elif brightness > 225:
            brightness_penalty = (brightness - 225) * 0.8
        return sharpness - brightness_penalty


def _extract_best_frame(video_path: Path, temp_dir: Path) -> Path:
    """Extract candidate frames from the first 5 seconds and return the sharpest one."""
    candidates: list[Path] = []
    for idx, ts in enumerate((0.5, 1.5, 2.5, 3.5, 4.5)):
        frame_path = temp_dir / f"frame_{idx}.jpg"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{ts:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(frame_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and frame_path.exists():
            candidates.append(frame_path)

    if not candidates:
        raise RuntimeError(f"Could not extract any thumbnail frames from {video_path.name}")

    return max(candidates, key=_score_frame)


def _wrap_hook_lines(
    draw: ImageDraw.ImageDraw,
    hook_text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = hook_text.strip().upper().split()
    if not words:
        return ["WAIT FOR IT"]

    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join([*current, word])
        bbox = draw.textbbox((0, 0), trial, font=font, stroke_width=8)
        if (bbox[2] - bbox[0]) <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines[:2]


def generate_thumbnail(short_video_path: Path, hook_text: str) -> Path:
    """Generate a high-contrast `<clip_name>_thumb.jpg` (< 2 MB) with bold hook text."""
    thumb_path = short_video_path.with_name(f"{short_video_path.stem}_thumb.jpg")

    with tempfile.TemporaryDirectory(prefix="yt_thumb_") as tmp_str:
        best_frame = _extract_best_frame(short_video_path, Path(tmp_str))
        with Image.open(best_frame) as raw_img:
            img = raw_img.convert("RGB")

        # Boost contrast and vibrancy
        img = ImageEnhance.Contrast(img).enhance(1.18)
        img = ImageEnhance.Color(img).enhance(1.22)

        width, height = img.size
        rgba = img.convert("RGBA")

        # Subtle dark gradient over lower 42% for crisp text legibility
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        grad_draw = ImageDraw.Draw(overlay)
        grad_start = int(height * 0.58)
        for y in range(grad_start, height):
            progress = (y - grad_start) / max(1, height - grad_start)
            alpha = int(185 * (progress ** 1.3))
            grad_draw.line([(0, y), (width, y)], fill=(0, 0, 0, alpha))

        rgba = Image.alpha_composite(rgba, overlay)
        draw = ImageDraw.Draw(rgba)

        font_size = max(56, int(width * 0.095))
        font = _load_bold_font(font_size)
        max_text_width = int(width * 0.84)
        lines = _wrap_hook_lines(draw, hook_text, font, max_text_width)

        line_heights: list[int] = []
        line_widths: list[int] = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font, stroke_width=8)
            line_widths.append(bbox[2] - bbox[0])
            line_heights.append(bbox[3] - bbox[1])

        line_spacing = int(font_size * 0.22)
        total_text_h = sum(line_heights) + line_spacing * max(0, len(lines) - 1)
        y_cursor = int(height * 0.78) - (total_text_h // 2)

        for idx, line in enumerate(lines):
            x = (width - line_widths[idx]) // 2
            fill_color = (255, 235, 0, 255) if idx == 0 else (255, 255, 255, 255)
            # Drop shadow
            draw.text(
                (x + 4, y_cursor + 6),
                line,
                font=font,
                fill=(0, 0, 0, 220),
                stroke_width=8,
                stroke_fill=(0, 0, 0, 220),
            )
            # Main outlined text
            draw.text(
                (x, y_cursor),
                line,
                font=font,
                fill=fill_color,
                stroke_width=8,
                stroke_fill=(0, 0, 0, 255),
            )
            y_cursor += line_heights[idx] + line_spacing

        final_rgb = rgba.convert("RGB")
        for quality in (92, 85, 78, 70):
            final_rgb.save(thumb_path, format="JPEG", quality=quality, optimize=True)
            if thumb_path.stat().st_size <= MAX_THUMBNAIL_BYTES:
                break

    logger.info(
        "Generated thumbnail: %s (%.1f KB)",
        thumb_path.name,
        thumb_path.stat().st_size / 1024.0,
    )
    return thumb_path
