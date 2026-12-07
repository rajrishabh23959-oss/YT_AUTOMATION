"""Neural TTS voiceover generator using Microsoft Edge TTS (`edge-tts`)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import edge_tts

from src.transcriber import TranscriptWord, probe_duration

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VoiceoverTrack:
    """Synthesized voiceover MP3, exact duration, and word-level timings."""

    audio_path: Path
    duration: float
    words: list[TranscriptWord]


async def _synthesize_async(
    text: str, output_mp3: Path, voice: str, rate: str = "+8%"
) -> list[TranscriptWord]:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    words: list[TranscriptWord] = []
    with output_mp3.open("wb") as fh:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                fh.write(chunk["data"])
            elif ctype == "WordBoundary":
                start = float(chunk.get("offset", 0)) / 10_000_000.0
                dur = float(chunk.get("duration", 0)) / 10_000_000.0
                w_text = str(chunk.get("text", "")).strip()
                if w_text:
                    words.append(
                        TranscriptWord(
                            word=w_text,
                            start=start,
                            end=max(start + 0.08, start + dur),
                        )
                    )
    return words


def _fallback_word_timings(text: str, duration: float) -> list[TranscriptWord]:
    tokens = [t for t in text.strip().split() if t]
    if not tokens or duration <= 0:
        return []
    step = duration / len(tokens)
    return [
        TranscriptWord(
            word=tok,
            start=round(i * step, 3),
            end=round((i + 1) * step, 3),
        )
        for i, tok in enumerate(tokens)
    ]


def generate_voiceover(
    text: str,
    output_mp3: Path,
    voice: str = "hi-IN-MadhurNeural",
    rate: str = "+10%",
) -> VoiceoverTrack:
    """Synthesize `text` to `output_mp3` via `edge-tts` and measure exact duration."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        raise ValueError("Voiceover text cannot be empty.")

    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    words = asyncio.run(_synthesize_async(cleaned, output_mp3, voice=voice, rate=rate))
    duration = probe_duration(output_mp3)
    if not words:
        words = _fallback_word_timings(cleaned, duration)

    logger.debug(
        "Synthesized voiceover (%s, %.2fs, %d words): %s",
        voice,
        duration,
        len(words),
        output_mp3.name,
    )
    return VoiceoverTrack(audio_path=output_mp3, duration=duration, words=words)
