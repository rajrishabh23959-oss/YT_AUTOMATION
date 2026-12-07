"""Groq LLM viral Sheru Bhai 3D story script & scene generator."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from groq import Groq, NotFoundError

from src.clip_selector import MODEL_CANDIDATES

logger = logging.getLogger(__name__)

SHERU_CHARACTER_PREFIX = (
    "3D Pixar-style animated cinematic render, Sheru Bhai a charismatic muscular "
    "anthropomorphic lion boss wearing a crisp white tailored suit, thick gold chain, "
    "and dark sunglasses"
)
SHERU_STYLE_SUFFIX = (
    "dramatic lighting, vibrant colors, vertical 9:16 composition, ultra detailed, 8k"
)


@dataclass(frozen=True)
class ScriptScene:
    """Single 3D animated scene with Hindi voiceover and English image prompt."""

    spoken_text: str
    image_prompt: str


@dataclass(frozen=True)
class ViralShortScript:
    """Complete generated script and metadata for one Sheru Bhai 3D Short."""

    topic_id: str
    title: str
    description: str
    tags: list[str]
    scenes: list[ScriptScene]


def load_processed_topics(processed_ids_path: Path) -> tuple[set[str], list[str]]:
    """Read past `topic_id`s and titles from `processed_ids.json` to avoid repeats."""
    if not processed_ids_path.exists():
        return set(), []
    try:
        data = json.loads(processed_ids_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return set(), []
        topic_ids = {str(x).strip() for x in data.get("processed_video_ids", []) if str(x).strip()}
        past_titles = [str(x).strip() for x in data.get("processed_titles", []) if str(x).strip()]
        return topic_ids, past_titles
    except Exception as exc:
        logger.warning("Failed reading %s (%s)", processed_ids_path, exc)
        return set(), []


def save_processed_topic(processed_ids_path: Path, topic_id: str, title: str) -> None:
    """Persist `topic_id` and `title` into `processed_ids.json`."""
    data: dict[str, Any] = {}
    if processed_ids_path.exists():
        try:
            loaded = json.loads(processed_ids_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}

    ids = sorted(
        {str(x).strip() for x in data.get("processed_video_ids", []) if str(x).strip()} | {topic_id}
    )
    titles = [str(x).strip() for x in data.get("processed_titles", []) if str(x).strip()]
    if title not in titles:
        titles.append(title)

    data["processed_video_ids"] = ids
    data["processed_titles"] = titles[-200:]
    processed_ids_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _slugify_topic_id(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (raw or "").lower()).strip("-")
    return slug[:50] or "sheru-bhai-story"


def _sanitize_sheru_title(raw_title: str) -> str:
    """Ensure title is catchy Hinglish, <60 chars, and includes `#sherubhai #shorts`."""
    title = " ".join((raw_title or "").strip().split())
    title = re.sub(r"#sherubhai\b", "", title, flags=re.IGNORECASE)
    title = re.sub(r"#shorts\b", "", title, flags=re.IGNORECASE)
    title = " ".join(title.split())
    suffix = " #sherubhai #shorts"
    max_base = 59 - len(suffix)
    base = title[:max_base].rstrip(" -|:,.")
    if not base:
        base = "Sheru Bhai Ka Swag"
    return f"{base}{suffix}"[:59]


def _enforce_character_prompt(raw_prompt: str) -> str:
    cleaned = " ".join((raw_prompt or "").strip().split())
    if "sheru bhai" not in cleaned.lower() or "anthropomorphic lion" not in cleaned.lower():
        cleaned = f"{SHERU_CHARACTER_PREFIX}, {cleaned}"
    if "9:16" not in cleaned.lower():
        cleaned = f"{cleaned}, {SHERU_STYLE_SUFFIX}"
    return cleaned


def _parse_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(t).strip() for t in raw_tags if str(t).strip()][:15]
    if isinstance(raw_tags, str):
        return [t.strip() for t in raw_tags.split(",") if t.strip()][:15]
    return ["sherubhai", "sherubhaistory", "shorts", "hindi comedy", "3d animation", "viral"]


def generate_viral_script(
    groq_api_key: str,
    niche_topics: str,
    commentary_language: str,
    processed_ids_path: Path,
) -> ViralShortScript:
    """Generate a fresh 35-45s Sheru Bhai 3D animated comedy story Short."""
    past_ids, past_titles = load_processed_topics(processed_ids_path)
    avoid_list = "\n".join(f"- {t}" for t in past_titles[-40:]) or "None yet"

    system_prompt = (
        "You are an elite viral Indian YouTube Shorts comedy writer. "
        "Write a fresh, hilarious 35-45 second 'Sheru Bhai' 3D animated story Short.\n\n"
        "CHARACTER & STORY FORMULA:\n"
        "- Protagonist: 'Sheru Bhai' — an ultra-rich, swag-filled anthropomorphic lion boss wearing a crisp white tailored suit, chunky gold chain, and black sunglasses.\n"
        "- Scene 1 (Instant Hook): An arrogant person (manager, guard, rich brat, broker, officer) underestimates or insults Sheru Bhai at an auction, luxury showroom, bank, 5-star hotel, airport, or mall.\n"
        "- Scenes 2-5 (Escalating Billionaire Twist): Sheru Bhai stays calm, drops a witty one-liner, and casually buys the entire showroom, mall, airline, bank, or company on the spot.\n"
        "- Final Scene (Punchline + Comment Bait): Hilarious final twist + a comment-triggering question (e.g. 'आप होते तो क्या खरीदते? कमेंट करो!').\n\n"
        "STRICT OUTPUT RULES:\n"
        "1. NEVER repeat any previously covered scenario or title.\n"
        "2. Generate EXACTLY 5 scenes (~85-115 total spoken words).\n"
        "3. `spoken_text`: Write in natural, expressive Hindi using Devanagari script so Hindi TTS (hi-IN-MadhurNeural) pronounces every word naturally and punchily.\n"
        "4. `image_prompt`: Write in English. EVERY scene's image_prompt MUST start with:\n"
        f"   \"{SHERU_CHARACTER_PREFIX}, <scene-specific action and dramatic Indian/luxury setting>, {SHERU_STYLE_SUFFIX}\"\n"
        "5. Output ONLY a valid JSON object with:\n"
        "   - \"topic_id\": short unique lowercase English slug (e.g. \"sheru-buys-airline\")\n"
        "   - \"title\": catchy Hinglish title STRICTLY under 60 chars including #sherubhai #shorts\n"
        "   - \"description\": 2-line story hook + #sherubhai #sherubhaistory #sherubhaiai #shorts #comedy #viral\n"
        "   - \"tags\": comma-separated keyword string\n"
        "   - \"scenes\": array of 5 objects with \"spoken_text\" and \"image_prompt\"\n"
    )

    user_prompt = (
        "Already covered Sheru Bhai stories (DO NOT REPEAT):\n"
        f"{avoid_list}\n\n"
        f"Already used topic_ids: {', '.join(sorted(past_ids)[-30:]) or 'none'}\n\n"
        "Generate 1 brand-new hilarious Sheru Bhai 3D story Short JSON now."
    )

    client = Groq(api_key=groq_api_key)
    response = None
    last_err: Exception | None = None
    for model_name in MODEL_CANDIDATES:
        logger.info("Generating Sheru Bhai script with Groq (%s)", model_name)
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.8,
                max_tokens=4096,
            )
            break
        except NotFoundError as exc:
            logger.warning("Model %s unavailable (%s); trying next...", model_name, exc)
            last_err = exc

    if response is None:
        raise RuntimeError(f"No Groq LLM model available: {last_err}")

    content = response.choices[0].message.content or "{}"
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()

    payload = json.loads(content)
    raw_scenes = payload.get("scenes")
    if not isinstance(raw_scenes, list) or len(raw_scenes) < 4:
        raise ValueError("Groq script JSON must contain at least 4 scenes.")

    scenes: list[ScriptScene] = []
    for item in raw_scenes[:5]:
        if not isinstance(item, dict):
            continue
        spoken = " ".join(str(item.get("spoken_text", "")).strip().split())
        raw_img_prompt = str(item.get("image_prompt", "")).strip()
        if spoken and raw_img_prompt:
            scenes.append(
                ScriptScene(
                    spoken_text=spoken,
                    image_prompt=_enforce_character_prompt(raw_img_prompt),
                )
            )

    if len(scenes) < 4:
        raise ValueError("Not enough valid scenes in Groq Sheru Bhai response.")

    title = _sanitize_sheru_title(str(payload.get("title", "Sheru Bhai Ka Swag")))
    topic_id = _slugify_topic_id(str(payload.get("topic_id", title)))
    if topic_id in past_ids:
        topic_id = f"{topic_id[:42]}-{len(past_ids) + 1}"

    description = str(payload.get("description", "")).strip()
    if not description:
        description = (
            f"{title}\nSheru Bhai se panga lena mehenga pad gaya!\n\n"
            "#sherubhai #sherubhaistory #sherubhaiai #shorts #comedy #viral"
        )

    tags = _parse_tags(payload.get("tags"))
    logger.info("Generated Sheru Bhai script '%s' (%s, %d scenes)", title, topic_id, len(scenes))
    return ViralShortScript(
        topic_id=topic_id,
        title=title,
        description=description,
        tags=tags,
        scenes=scenes,
    )
