"""Neural TTS voiceover generator using `edge-tts` with retries and `gTTS` fallback."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import edge_tts
from gtts import gTTS

from src.transcriber import TranscriptWord, probe_duration

logger = logging.getLogger(__name__)

FALLBACK_VOICES = (
    "hi-IN-MadhurNeural",
    "hi-IN-SwaraNeural",
    "en-IN-PrabhatNeural",
)


@dataclass(frozen=True)
class VoiceoverTrack:
    """Synthesized voiceover MP3, exact duration, and word-level timings."""

    audio_path: Path
    duration: float
    words: list[TranscriptWord]


async def _synthesize_async(
    text: str, output_mp3: Path, voice: str, rate: str = "+10%"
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
    """Synthesize `text` via `edge-tts` (with 3x retries & voice fallbacks) or `gTTS`."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        raise ValueError("Voiceover text cannot be empty.")

    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    voice_chain = list(dict.fromkeys([voice, *FALLBACK_VOICES]))

    for candidate_voice in voice_chain:
        for attempt in range(1, 4):
            try:
                words = asyncio.run(
                    _synthesize_async(cleaned, output_mp3, voice=candidate_voice, rate=rate)
                )
                if output_mp3.exists() and output_mp3.stat().st_size > 0:
                    duration = probe_duration(output_mp3)
                    if not words:
                        words = _fallback_word_timings(cleaned, duration)
                    logger.debug(
                        "Synthesized voiceover (%s, %.2fs, %d words): %s",
                        candidate_voice,
                        duration,
                        len(words),
                        output_mp3.name,
                    )
                    return VoiceoverTrack(audio_path=output_mp3, duration=duration, words=words)
            except Exception as exc:
                logger.warning(
                    "edge-tts failed (voice=%s, attempt=%d/3): %s",
                    candidate_voice,
                    attempt,
                    exc,
                )
                output_mp3.unlink(missing_ok=True)
                if attempt < 3:
                    time.sleep(2)

    # Final fallback: gTTS
    lang = "hi" if "hi-" in voice.lower() else "en"
    logger.warning("All edge-tts attempts failed; falling back to gTTS (lang=%s).", lang)
    gTTS(text=cleaned, lang=lang, slow=False).save(str(output_mp3))
    duration = probe_duration(output_mp3)
    words = _fallback_word_timings(cleaned, duration)
    return VoiceoverTrack(audio_path=output_mp3, duration=duration, words=words)
