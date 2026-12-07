"""Groq LLM viral clip selection with strict JSON parsing and validation."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from groq import Groq, NotFoundError

from src.transcriber import TranscriptResult

logger = logging.getLogger(__name__)

MODEL_CANDIDATES = (
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
)


@dataclass(frozen=True)
class ClipCandidate:
    """Validated viral Short clip metadata selected from a long-form transcript."""

    start_time: float
    end_time: float
    hook_text: str
    title: str
    description: str
    tags: list[str]
    intro_commentary: str = ""
    outro_commentary: str = ""


def _format_transcript_for_llm(transcript: TranscriptResult) -> str:
    """Format transcript segments with exact timestamps for LLM boundary selection."""
    if transcript.segments:
        lines = [
            f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text}"
            for seg in transcript.segments
        ]
        return "\n".join(lines)
    return transcript.text


def _sanitize_title(raw_title: str) -> str:
    """Ensure title is high-CTR, under 60 chars, and includes `#shorts`."""
    title = " ".join(raw_title.strip().split())
    if "#shorts" not in title.lower():
        suffix = " #shorts"
        max_base = 59 - len(suffix)
        title = title[:max_base].rstrip() + suffix
    elif len(title) >= 60:
        idx = title.lower().find("#shorts")
        before = title[:idx].strip()
        max_before = 59 - len(" #shorts")
        title = f"{before[:max_before].rstrip()} #shorts"
    return title[:59]


def _sanitize_hook_text(raw_hook: str, fallback_title: str) -> str:
    """Return 3-5 punchy ALL-CAPS words for thumbnail overlay."""
    cleaned = re.sub(r"#shorts", "", raw_hook or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"[^\w\s'!?-]", "", cleaned).strip()
    words = [w for w in cleaned.split() if w]
    if len(words) < 2:
        fallback = re.sub(r"#shorts", "", fallback_title, flags=re.IGNORECASE)
        words = [w for w in re.sub(r"[^\w\s'!?-]", "", fallback).split() if w]
    return " ".join(words[:5]).upper() or "WAIT FOR IT"


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    shortest = min(a_end - a_start, b_end - b_start)
    return inter / shortest if shortest > 0 else 0.0


def _validate_clips(
    raw_clips: list[Any],
    total_duration: float,
    min_duration: int,
    max_duration: int,
    max_clips: int,
) -> list[ClipCandidate]:
    validated: list[ClipCandidate] = []

    for item in raw_clips:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start_time"])
            end = float(item["end_time"])
            raw_title = str(item["title"])
            raw_hook = str(item.get("hook_text", ""))
            description = str(item.get("description", "")).strip()
            raw_tags = item.get("tags", [])
        except (KeyError, TypeError, ValueError):
            continue

        start = max(0.0, start)
        if total_duration > 0:
            end = min(total_duration, end)

        duration = end - start
        if duration < max(15.0, min_duration - 5.0) or duration > max_duration + 5.0:
            logger.debug(
                "Skipping clip [%.2f - %.2f] (duration %.2fs outside target %d-%ds)",
                start,
                end,
                duration,
                min_duration,
                max_duration,
            )
            continue

        if any(_overlap_ratio(start, end, c.start_time, c.end_time) > 0.5 for c in validated):
            continue

        tags = [str(t).strip() for t in raw_tags if str(t).strip()][:15]
        title = _sanitize_title(raw_title)
        hook_text = _sanitize_hook_text(raw_hook, title)
        intro_commentary = " ".join(str(item.get("intro_commentary", "")).strip().split())
        outro_commentary = " ".join(str(item.get("outro_commentary", "")).strip().split())
        if not description:
            description = f"{title}\nWatch till the end!\n\n#shorts #viral #fyp #trending #motivation"

        validated.append(
            ClipCandidate(
                start_time=round(start, 2),
                end_time=round(end, 2),
                hook_text=hook_text,
                title=title,
                description=description,
                tags=tags,
                intro_commentary=intro_commentary,
                outro_commentary=outro_commentary,
            )
        )
        if len(validated) >= max_clips:
            break

    return sorted(validated, key=lambda c: c.start_time)


def select_viral_clips(
    transcript: TranscriptResult,
    groq_api_key: str,
    min_duration: int = 30,
    max_duration: int = 50,
    target_min: int = 6,
    target_max: int = 10,
    commentary_enabled: bool = True,
    commentary_language: str = "Hinglish",
) -> list[ClipCandidate]:
    """Use Groq LLM in JSON mode as a viral YouTube Shorts strategist."""
    formatted_transcript = _format_transcript_for_llm(transcript)
    if not formatted_transcript:
        raise ValueError("Transcript is empty; cannot select clips.")

    eff_min = 15 if commentary_enabled else min_duration
    eff_max = min(30, max_duration) if commentary_enabled else max_duration

    commentary_rules = ""
    if commentary_enabled:
        commentary_rules = (
            f"   - \"intro_commentary\": string (a punchy 12-18 word spoken hook in natural {commentary_language} "
            "that frames the clip's insight or mistake with curiosity without spoiling the payoff)\n"
            f"   - \"outro_commentary\": string (a sharp 12-18 word spoken takeaway + comment-triggering question "
            f"in natural {commentary_language} that adds genuine value/opinion after the clip)\n"
        )

    system_prompt = (
        "You are an elite viral YouTube Shorts strategist and retention editor. "
        "Analyze the timestamped transcript and select "
        f"{target_min} to {target_max} of the highest-retention clips "
        f"({eff_min} to {eff_max} seconds each).\n\n"
        "STRICT VIRAL STRATEGY RULES:\n"
        "1. INSTANT HOOK: Every clip MUST start with an instant curiosity, shock, contrarian, or emotional hook in the first 2 seconds.\n"
        "2. COMPLETE PAYOFF: End on a strong punchline, insight, or emotional payoff. NEVER cut mid-sentence — align start_time and end_time strictly to segment boundaries.\n"
        f"3. DURATION: Each clip duration (end_time - start_time) MUST be between {eff_min} and {eff_max} seconds.\n"
        "4. SELF-CONTAINED: Clips must make complete sense standalone with zero prior context.\n"
        "5. NO OVERLAP: Do not select overlapping clips.\n"
        "6. Output ONLY a valid JSON object with key \"clips\" containing an array of objects, each with:\n"
        "   - \"start_time\": float (seconds)\n"
        "   - \"end_time\": float (seconds)\n"
        "   - \"hook_text\": string (3-5 punchy ALL-CAPS words for the thumbnail, e.g. \"NOBODY TELLS YOU THIS\")\n"
        "   - \"title\": string (high-CTR curiosity-gap title STRICTLY under 60 characters, MUST include #shorts)\n"
        "   - \"description\": string (2-line curiosity hook + 5-8 relevant hashtags)\n"
        "   - \"tags\": array of 5-10 keyword strings\n"
        f"{commentary_rules}"
    )

    user_prompt = (
        f"Video total duration: {transcript.duration:.2f} seconds.\n"
        f"Select {target_min} to {target_max} high-retention viral Shorts from this transcript:\n\n"
        f"{formatted_transcript}"
    )

    client = Groq(api_key=groq_api_key)
    response = None
    last_not_found: Exception | None = None
    for model_name in MODEL_CANDIDATES:
        logger.info("Requesting viral clip selection from Groq (%s)", model_name)
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.4,
                max_tokens=8192,
            )
            break
        except NotFoundError as exc:
            logger.warning("Model %s unavailable (%s); trying next fallback...", model_name, exc)
            last_not_found = exc

    if response is None:
        raise RuntimeError(f"No Groq LLM model available: {last_not_found}")

    content = response.choices[0].message.content or "{}"
    # Strip optional <think>...</think> or ```json ... ``` wrappers if present
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Groq LLM returned invalid JSON: {exc}") from exc

    raw_clips = payload.get("clips")
    if not isinstance(raw_clips, list):
        raise ValueError("Groq LLM JSON response missing 'clips' list.")

    clips = _validate_clips(
        raw_clips=raw_clips,
        total_duration=transcript.duration,
        min_duration=eff_min,
        max_duration=eff_max,
        max_clips=target_max,
    )
    if not clips:
        raise ValueError("No valid clips met duration and boundary constraints.")

    logger.info("Selected %d valid viral clips", len(clips))
    return clips
