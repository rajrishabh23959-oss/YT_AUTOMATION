"""Groq LLM viral script & multi-scene generator for Faceless YouTube Shorts."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from groq import Groq, NotFoundError

from src.clip_selector import MODEL_CANDIDATES, _sanitize_title

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScriptScene:
    """Single visual + spoken scene in a Faceless Short."""

    spoken_text: str
    pexels_query: str


@dataclass(frozen=True)
class ViralShortScript:
    """Complete generated script and metadata for one Faceless Short."""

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

    ids = sorted({str(x).strip() for x in data.get("processed_video_ids", []) if str(x).strip()} | {topic_id})
    titles = [str(x).strip() for x in data.get("processed_titles", []) if str(x).strip()]
    if title not in titles:
        titles.append(title)

    data["processed_video_ids"] = ids
    data["processed_titles"] = titles[-200:]  # Keep recent 200 titles for prompt context
    processed_ids_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _slugify_topic_id(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (raw or "").lower()).strip("-")
    return slug[:50] or "viral-short-topic"


def _parse_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(t).strip() for t in raw_tags if str(t).strip()][:15]
    if isinstance(raw_tags, str):
        return [t.strip() for t in raw_tags.split(",") if t.strip()][:15]
    return ["shorts", "viral", "facts", "tech", "hinglish"]


def generate_viral_script(
    groq_api_key: str,
    niche_topics: str,
    commentary_language: str,
    processed_ids_path: Path,
) -> ViralShortScript:
    """Generate a fresh 35-45s Faceless YouTube Short script with 5-7 scenes."""
    past_ids, past_titles = load_processed_topics(processed_ids_path)
    avoid_list = "\n".join(f"- {t}" for t in past_titles[-40:]) or "None yet"

    system_prompt = (
        "You are an elite viral faceless YouTube Shorts scriptwriter. "
        f"Write a fresh, high-retention 35-45 second Short in natural {commentary_language} "
        f"covering one specific, fascinating angle from these niches: {niche_topics}.\n\n"
        "STRICT RULES:\n"
        "1. NEVER repeat any previously covered topic or title.\n"
        "2. Generate 5 to 7 scenes total (~90-125 spoken words total across all scenes).\n"
        "3. Scene 1 MUST start with an instant 2-second curiosity/shock hook.\n"
        "4. Final scene MUST end with a sharp takeaway + comment-triggering question.\n"
        "5. Each scene has:\n"
        f"   - \"spoken_text\": 1-2 punchy spoken sentences in natural {commentary_language} (easy for TTS to pronounce).\n"
        "   - \"pexels_query\": 2-3 simple English visual keywords for stock portrait B-roll (e.g. \"typing laptop night\", \"futuristic neon server\", \"counting money desk\").\n"
        "6. Output ONLY a valid JSON object with:\n"
        "   - \"topic_id\": short unique lowercase slug (e.g. \"ai-voice-cloning-scam\")\n"
        "   - \"title\": high-CTR curiosity-gap title STRICTLY under 60 characters including #shorts\n"
        "   - \"description\": 2-line curiosity hook + 5-8 relevant hashtags\n"
        "   - \"tags\": comma-separated keyword string\n"
        "   - \"scenes\": array of 5-7 scene objects\n"
    )

    user_prompt = (
        "Already covered topics/titles (DO NOT REPEAT):\n"
        f"{avoid_list}\n\n"
        f"Already used topic_ids: {', '.join(sorted(past_ids)[-30:]) or 'none'}\n\n"
        "Generate 1 brand-new viral Short script JSON now."
    )

    client = Groq(api_key=groq_api_key)
    response = None
    last_err: Exception | None = None
    for model_name in MODEL_CANDIDATES:
        logger.info("Generating faceless Short script with Groq (%s)", model_name)
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.7,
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
    if not isinstance(raw_scenes, list) or len(raw_scenes) < 3:
        raise ValueError("Groq script JSON must contain at least 3 scenes.")

    scenes: list[ScriptScene] = []
    for item in raw_scenes[:7]:
        if not isinstance(item, dict):
            continue
        spoken = " ".join(str(item.get("spoken_text", "")).strip().split())
        query = " ".join(str(item.get("pexels_query", "")).strip().split())
        if spoken and query:
            scenes.append(ScriptScene(spoken_text=spoken, pexels_query=query))

    if len(scenes) < 3:
        raise ValueError("Not enough valid scenes in Groq script response.")

    title = _sanitize_title(str(payload.get("title", "Mind-Blowing Secret #shorts")))
    topic_id = _slugify_topic_id(str(payload.get("topic_id", title)))
    if topic_id in past_ids:
        topic_id = f"{topic_id[:42]}-{len(past_ids) + 1}"

    description = str(payload.get("description", "")).strip()
    if not description:
        description = f"{title}\nWatch till the end!\n\n#shorts #viral #facts #trending #india"

    tags = _parse_tags(payload.get("tags"))
    logger.info("Generated script '%s' (%s, %d scenes)", title, topic_id, len(scenes))
    return ViralShortScript(
        topic_id=topic_id,
        title=title,
        description=description,
        tags=tags,
        scenes=scenes,
    )
