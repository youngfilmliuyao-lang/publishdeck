from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from yt_autodub.config import Glossary, LanguageConfig
from yt_autodub.ollama_client import OllamaClient

_TIMESTAMP_RE = re.compile(r"\b(?:\d{1,2}:)?\d{1,2}:\d{2}\b")
_URL_RE = re.compile(r"https?://[^\s\)\]\>\"']+")


class YouTubeMetadata(BaseModel):
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    hashtags: list[str] = Field(default_factory=list)


def extract_timestamps(text: str) -> list[str]:
    return _TIMESTAMP_RE.findall(text)


def extract_urls(text: str) -> list[str]:
    return _URL_RE.findall(text)


def tags_total_length(tags: list[str]) -> int:
    if not tags:
        return 0
    return sum(len(t.strip()) for t in tags) + max(0, len(tags) - 1)


def _normalize_tags(raw_val: Any) -> list[str]:
    if isinstance(raw_val, str):
        return [t.strip() for t in re.split(r"[,，、;\n]+", raw_val) if t.strip()]
    if isinstance(raw_val, list):
        out: list[str] = []
        for item in raw_val:
            s = str(item).strip()
            if not s:
                continue
            if "," in s or "，" in s:
                out.extend(t.strip() for t in re.split(r"[,，、;\n]+", s) if t.strip())
            else:
                out.append(s)
        return out
    return []


def _normalize_hashtags(raw_val: Any) -> list[str]:
    if isinstance(raw_val, str):
        return [h.strip() for h in re.split(r"[\s,，、;]+", raw_val) if h.strip()]
    if isinstance(raw_val, list):
        out: list[str] = []
        for item in raw_val:
            s = str(item).strip()
            if not s:
                continue
            if any(sep in s for sep in (" ", ",", "，")):
                out.extend(h.strip() for h in re.split(r"[\s,，、;]+", s) if h.strip())
            else:
                out.append(s)
        return out
    return []


def validate_yt_copy(source: YouTubeMetadata, translated: YouTubeMetadata) -> list[str]:
    errors: list[str] = []
    title = translated.title.strip()
    desc = translated.description.strip()

    if not title:
        errors.append("Title is empty.")
    elif len(title) > 100:
        errors.append(f"Title exceeds 100 chars ({len(title)} chars).")

    if not desc:
        errors.append("Description is empty.")
    elif len(desc) > 5000:
        errors.append(f"Description exceeds 5000 chars ({len(desc)} chars).")

    for ts in extract_timestamps(source.description):
        if ts not in desc:
            errors.append(f"Missing chapter timestamp '{ts}' in translated description.")

    for url in extract_urls(source.description):
        if url not in desc:
            errors.append(f"Missing URL '{url}' in translated description.")

    tag_len = tags_total_length(translated.tags)
    if tag_len > 500:
        errors.append(f"Total tags length exceeds 500 chars ({tag_len} chars).")

    return errors


def translate_yt_copy(
    source: YouTubeMetadata,
    source_lang: str,
    target_lang_code: str,
    target_cfg: LanguageConfig,
    client: OllamaClient,
    glossary: Glossary | None = None,
    max_retries: int = 2,
) -> YouTubeMetadata:
    glossary_notes = ""
    if glossary:
        parts: list[str] = []
        if glossary.do_not_translate:
            parts.append("Do NOT translate: " + ", ".join(glossary.do_not_translate))
        terms = glossary.terms.get(target_lang_code, {})
        if terms:
            parts.append("Terms: " + "; ".join(f"{k} -> {v}" for k, v in terms.items()))
        glossary_notes = "\n".join(parts)

    system_prompt = (
        f"You are a YouTube SEO & localization expert translating metadata from {source_lang} to {target_cfg.name}.\n"
        f"Style guidance: {target_cfg.style_hint}\n"
        f"{glossary_notes}\n"
        "YOUTUBE RULES (STRICT):\n"
        "1. `title`: <= 100 characters, put the strongest hook in the first 60 characters.\n"
        "2. `description`: <= 5000 characters. Preserve ALL chapter timestamps (e.g. 00:00) and ALL URLs verbatim.\n"
        "3. `tags`: JSON array of localized search keyword strings (e.g. [\"keyword 1\", \"keyword 2\"]), total comma-joined length <= 500 characters.\n"
        "4. `hashtags`: JSON array of 3 to 5 localized hashtag strings (e.g. [\"#Kyoto\"]).\n"
        '5. Output ONLY a JSON object with keys: "title", "description", "tags", "hashtags".'
    ).strip()

    base_user_prompt = json.dumps(source.model_dump(), ensure_ascii=False, indent=2)
    feedback = ""

    for attempt in range(max_retries + 1):
        prompt = base_user_prompt if not feedback else f"{base_user_prompt}\n\nFIX THESE VALIDATION ERRORS:\n{feedback}"
        raw = client.chat_json(system_prompt=system_prompt, user_prompt=prompt, temperature=0.2)
        candidate = YouTubeMetadata.model_validate(
            {
                "title": str(raw.get("title", "")).strip(),
                "description": str(raw.get("description", "")).strip(),
                "tags": _normalize_tags(raw.get("tags", [])),
                "hashtags": _normalize_hashtags(raw.get("hashtags", [])),
            }
        )
        errors = validate_yt_copy(source, candidate)
        if not errors:
            return candidate
        feedback = "\n".join(f"- {e}" for e in errors)

    raise ValueError(f"YouTube metadata validation failed for {target_lang_code}:\n{feedback}")


def load_yt_metadata(path: str | Path) -> YouTubeMetadata:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return YouTubeMetadata.model_validate(data)
