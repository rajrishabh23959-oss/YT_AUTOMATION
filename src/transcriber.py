"""FFmpeg audio extraction, auto-chunking, and Groq Whisper transcription."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from groq import Groq

logger = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 24 * 1024 * 1024  # 24 MB safety margin below Groq's 25 MB limit
CHUNK_DURATION_SEC = 1800.0  # 30 minutes (~10.8 MB at 48 kbps mono MP3)
CHUNK_OVERLAP_SEC = 10.0


@dataclass(frozen=True)
class TranscriptWord:
    """Single word with start/end timestamps in seconds."""

    word: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptSegment:
    """Sentence or phrase segment with start/end timestamps in seconds."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptResult:
    """Merged transcription result with segment and word-level timestamps."""

    text: str
    segments: list[TranscriptSegment]
    words: list[TranscriptWord]
    duration: float


def _get_attr(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def probe_duration(media_path: Path) -> float:
    """Return media duration in seconds using `ffprobe`."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(proc.stdout.strip())


def extract_compressed_audio(video_path: Path, output_mp3: Path) -> Path:
    """Extract mono 16kHz 48kbps MP3 audio from `video_path` using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        "-f",
        "mp3",
        str(output_mp3),
    ]
    logger.info("Extracting compressed audio from %s", video_path.name)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{proc.stderr}")
    return output_mp3


def _split_audio_chunks(
    audio_path: Path, temp_dir: Path, total_duration: float
) -> list[tuple[Path, float, float]]:
    """Split `audio_path` into overlapping chunks under 24 MB.

    Returns list of `(chunk_path, start_offset_sec, end_offset_sec)`.
    """
    chunks: list[tuple[Path, float, float]] = []
    start = 0.0
    idx = 0

    while start < total_duration:
        end = min(total_duration, start + CHUNK_DURATION_SEC)
        chunk_path = temp_dir / f"chunk_{idx:03d}.mp3"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{(end - start):.3f}",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "48k",
            "-f",
            "mp3",
            str(chunk_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg audio chunking failed:\n{proc.stderr}")

        chunks.append((chunk_path, start, end))
        if end >= total_duration:
            break
        start = end - CHUNK_OVERLAP_SEC
        idx += 1

    return chunks


def _transcribe_single_file(client: Groq, audio_path: Path) -> Any:
    """Call Groq Whisper `whisper-large-v3-turbo` with word and segment timestamps."""
    with audio_path.open("rb") as audio_file:
        return client.audio.transcriptions.create(
            file=(audio_path.name, audio_file.read()),
            model="whisper-large-v3-turbo",
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
            temperature=0.0,
        )


def _merge_chunk_transcriptions(
    chunk_results: list[tuple[float, float, Any]],
) -> TranscriptResult:
    """Merge overlapping chunk transcriptions by partitioning at overlap midpoints."""
    merged_segments: list[TranscriptSegment] = []
    merged_words: list[TranscriptWord] = []
    full_text_parts: list[str] = []

    num_chunks = len(chunk_results)
    for idx, (chunk_start, chunk_end, raw) in enumerate(chunk_results):
        # Partition boundaries so each overlap window is owned cleanly
        min_mid = (
            chunk_start + (CHUNK_OVERLAP_SEC / 2.0) if idx > 0 else -1.0
        )
        max_mid = (
            chunk_end - (CHUNK_OVERLAP_SEC / 2.0)
            if idx < num_chunks - 1
            else float("inf")
        )

        segments = _get_attr(raw, "segments", []) or []
        for seg in segments:
            s_start = float(_get_attr(seg, "start", 0.0)) + chunk_start
            s_end = float(_get_attr(seg, "end", 0.0)) + chunk_start
            s_text = str(_get_attr(seg, "text", "")).strip()
            if not s_text:
                continue
            mid = (s_start + s_end) / 2.0
            if min_mid <= mid < max_mid:
                merged_segments.append(
                    TranscriptSegment(start=s_start, end=s_end, text=s_text)
                )
                full_text_parts.append(s_text)

        words = _get_attr(raw, "words", []) or []
        for w in words:
            w_start = float(_get_attr(w, "start", 0.0)) + chunk_start
            w_end = float(_get_attr(w, "end", 0.0)) + chunk_start
            w_text = str(_get_attr(w, "word", "")).strip()
            if not w_text:
                continue
            mid = (w_start + w_end) / 2.0
            if min_mid <= mid < max_mid:
                merged_words.append(
                    TranscriptWord(word=w_text, start=w_start, end=w_end)
                )

    total_duration = chunk_results[-1][1] if chunk_results else 0.0
    return TranscriptResult(
        text=" ".join(full_text_parts).strip(),
        segments=merged_segments,
        words=merged_words,
        duration=total_duration,
    )


def transcribe_video(video_path: Path, groq_api_key: str) -> TranscriptResult:
    """Extract audio from `video_path`, auto-chunk if >24MB, and transcribe via Groq."""
    client = Groq(api_key=groq_api_key)
    video_duration = probe_duration(video_path)

    with tempfile.TemporaryDirectory(prefix="yt_audio_") as tmp_str:
        tmp_dir = Path(tmp_str)
        mp3_path = tmp_dir / "extracted.mp3"
        extract_compressed_audio(video_path, mp3_path)
        size_bytes = mp3_path.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        logger.info("Extracted audio size: %.2f MB (duration: %.1fs)", size_mb, video_duration)

        if size_bytes <= MAX_AUDIO_BYTES:
            logger.info("Transcribing single audio file with Groq whisper-large-v3-turbo")
            raw = _transcribe_single_file(client, mp3_path)
            return _merge_chunk_transcriptions([(0.0, video_duration, raw)])

        logger.info(
            "Audio exceeds 24 MB (%.2f MB); splitting into overlapping chunks", size_mb
        )
        audio_duration = probe_duration(mp3_path)
        chunks = _split_audio_chunks(mp3_path, tmp_dir, audio_duration)
        logger.info("Created %d audio chunks for transcription", len(chunks))

        chunk_results: list[tuple[float, float, Any]] = []
        for idx, (chunk_path, start_off, end_off) in enumerate(chunks, start=1):
            logger.info(
                "Transcribing chunk %d/%d (%.1fs - %.1fs)",
                idx,
                len(chunks),
                start_off,
                end_off,
            )
            raw = _transcribe_single_file(client, chunk_path)
            chunk_results.append((start_off, end_off, raw))

        return _merge_chunk_transcriptions(chunk_results)
