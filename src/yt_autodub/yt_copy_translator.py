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
_CJK_LANGS = {"zh", "ja"}
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_ZH_ONLY_FOR_JA_RE = re.compile(
    r"[這們麼嗎呢從會說讓點關裡]|關於|免費|推薦|回饋|透過|訂閱|頻道|影片|謝謝|如果你|這是我的|這期|配樂來自|下面的連結|下方連結"
)
_DIVIDER_LINE_RE = re.compile(r"^\s*[━─═—\-_=*]{4,}\s*$")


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


def _normalize_punctuation(text: str, target_lang_code: str) -> str:
    if target_lang_code == "en":
        return text.replace("\u00b4", "'")
    return text


def _find_source_language_leaks(translated: YouTubeMetadata, target_lang_code: str | None) -> list[str]:
    if not target_lang_code or target_lang_code == "zh":
        return []

    errors: list[str] = []
    if target_lang_code not in _CJK_LANGS:
        for field_name, val in (("title", translated.title), ("description", translated.description)):
            cleaned = _URL_RE.sub("", val)
            m = _HAN_RE.search(cleaned)
            if m:
                start = max(0, m.start() - 10)
                snippet = cleaned[start : start + 40].replace("\n", " ")
                errors.append(
                    f"Untranslated Chinese characters in {field_name} ('{snippet}'). "
                    "Translate EVERY section including text below horizontal divider lines (━━━ / --- / ===)."
                )
        for field_name, items in (("tags", translated.tags), ("hashtags", translated.hashtags)):
            for item in items:
                cleaned = _URL_RE.sub("", item)
                if _HAN_RE.search(cleaned):
                    errors.append(f"Untranslated Chinese characters in {field_name} item '{item}'.")
                    break
        return errors

    if target_lang_code == "ja":
        for field_name, val in (("title", translated.title), ("description", translated.description)):
            cleaned = _URL_RE.sub("", val)
            for line in cleaned.splitlines():
                s = line.strip()
                if not s:
                    continue
                if _ZH_ONLY_FOR_JA_RE.search(s) or (len(_HAN_RE.findall(s)) >= 10 and not _KANA_RE.search(s)):
                    snippet = s[:40]
                    errors.append(
                        f"Untranslated Chinese text in Japanese {field_name} ('{snippet}'). "
                        "Translate EVERY section into natural Japanese (with Hiragana/Katakana), "
                        "including text below horizontal divider lines (━━━ / --- / ===)."
                    )
                    break
        for field_name, items in (("tags", translated.tags), ("hashtags", translated.hashtags)):
            joined = " ".join(_URL_RE.sub("", x) for x in items)
            if _ZH_ONLY_FOR_JA_RE.search(joined):
                errors.append(f"Untranslated Chinese text in Japanese {field_name}.")
    return errors


def validate_yt_copy(
    source: YouTubeMetadata,
    translated: YouTubeMetadata,
    target_lang_code: str | None = None,
) -> list[str]:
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

    errors.extend(_find_source_language_leaks(translated, target_lang_code))

    return errors


def _translate_description_by_sections(
    source_desc: str,
    source_lang: str,
    target_lang_code: str,
    target_cfg: LanguageConfig,
    client: OllamaClient,
    glossary_notes: str,
) -> str:
    segments: list[tuple[bool, list[str]]] = []
    buf: list[str] = []
    for line in source_desc.splitlines():
        if _DIVIDER_LINE_RE.match(line):
            if buf:
                segments.append((False, buf))
                buf = []
            segments.append((True, [line]))
        else:
            buf.append(line)
    if buf:
        segments.append((False, buf))

    sec_system = (
        f"You are a YouTube localization expert translating a description section from {source_lang} to {target_cfg.name}.\n"
        f"Style guidance: {target_cfg.style_hint}\n"
        f"{glossary_notes}\n"
        "RULES:\n"
        "1. Translate ALL text in this section completely into the target language. NEVER leave Chinese text untranslated.\n"
        "2. Preserve ALL URLs and chapter timestamps (e.g. 00:00) verbatim.\n"
        "3. For English, use standard ASCII apostrophe ' (e.g. Today's, Let's), never acute accent ´.\n"
        '4. Output ONLY a JSON object with a single key: {"text": "..."}.'
    ).strip()

    out_lines: list[str] = []
    for is_divider, lines in segments:
        if is_divider:
            out_lines.extend(lines)
            continue
        block = "\n".join(lines).strip()
        if not block:
            out_lines.extend(lines)
            continue

        block_urls = extract_urls(block)
        block_ts = extract_timestamps(block)
        feedback = ""
        translated_block = block
        for _ in range(3):
            prompt = block if not feedback else f"{block}\n\nFIX THESE ERRORS:\n{feedback}"
            raw = client.chat_json(system_prompt=sec_system, user_prompt=prompt, temperature=0.2)
            cand_text = _normalize_punctuation(str(raw.get("text", "")).strip(), target_lang_code)
            errs: list[str] = []
            if not cand_text:
                errs.append("Translated section is empty.")
            for ts in block_ts:
                if ts not in cand_text:
                    errs.append(f"Missing timestamp '{ts}'.")
            for u in block_urls:
                if u not in cand_text:
                    errs.append(f"Missing URL '{u}'.")
            errs.extend(_find_source_language_leaks(YouTubeMetadata(title="ok", description=cand_text), target_lang_code))
            if not errs:
                translated_block = cand_text
                break
            feedback = "\n".join(f"- {e}" for e in errs)
        out_lines.append(translated_block)
    return "\n".join(out_lines).strip()


def translate_yt_copy(
    source: YouTubeMetadata,
    source_lang: str,
    target_lang_code: str,
    target_cfg: LanguageConfig,
    client: OllamaClient,
    glossary: Glossary | None = None,
    max_retries: int = 3,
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
        "2. `description`: <= 5000 characters. Translate the ENTIRE description from top to bottom, INCLUDING every section below horizontal divider lines (━━━━━━━━━━━━━━, ---, ===), music credits, affiliate/referral blurbs, disclaimers, and references. NEVER stop at a divider line and NEVER copy Chinese text verbatim. Preserve ONLY exact chapter timestamps (e.g. 00:00), exact URLs, and brand names (e.g. Epidemic Sound) verbatim.\n"
        "3. For English, use standard ASCII apostrophe ' in contractions (e.g. Today's, Let's), never acute accent ´.\n"
        "4. `tags`: JSON array of localized search keyword strings (e.g. [\"keyword 1\", \"keyword 2\"]), total comma-joined length <= 500 characters.\n"
        "5. `hashtags`: JSON array of 3 to 5 localized hashtag strings (e.g. [\"#Kyoto\"]).\n"
        '6. Output ONLY a JSON object with keys: "title", "description", "tags", "hashtags".'
    ).strip()

    base_user_prompt = json.dumps(source.model_dump(), ensure_ascii=False, indent=2)
    feedback = ""
    last_candidate: YouTubeMetadata | None = None
    has_divider = any(_DIVIDER_LINE_RE.match(l) for l in source.description.splitlines())

    for attempt in range(max_retries + 1):
        prompt = base_user_prompt if not feedback else f"{base_user_prompt}\n\nFIX THESE VALIDATION ERRORS:\n{feedback}"
        raw = client.chat_json(system_prompt=system_prompt, user_prompt=prompt, temperature=0.2)
        candidate = YouTubeMetadata.model_validate(
            {
                "title": _normalize_punctuation(str(raw.get("title", "")).strip(), target_lang_code),
                "description": _normalize_punctuation(str(raw.get("description", "")).strip(), target_lang_code),
                "tags": _normalize_tags(raw.get("tags", [])),
                "hashtags": _normalize_hashtags(raw.get("hashtags", [])),
            }
        )
        last_candidate = candidate
        errors = validate_yt_copy(source, candidate, target_lang_code=target_lang_code)
        if not errors:
            return candidate
        if attempt >= 1 and has_divider:
            break
        feedback = "\n".join(f"- {e}" for e in errors)

    if last_candidate is not None and has_divider:
        split_desc = _translate_description_by_sections(
            source.description,
            source_lang,
            target_lang_code,
            target_cfg,
            client,
            glossary_notes,
        )
        repaired = last_candidate.model_copy(
            update={"description": _normalize_punctuation(split_desc, target_lang_code)}
        )
        errors = validate_yt_copy(source, repaired, target_lang_code=target_lang_code)
        if not errors:
            return repaired
        feedback = "\n".join(f"- {e}" for e in errors)

    raise ValueError(f"YouTube metadata validation failed for {target_lang_code}:\n{feedback}")


def load_yt_metadata(path: str | Path) -> YouTubeMetadata:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return YouTubeMetadata.model_validate(data)
