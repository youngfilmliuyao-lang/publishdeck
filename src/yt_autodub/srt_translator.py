from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import srt

from yt_autodub.config import Glossary, LanguageConfig
from yt_autodub.ollama_client import OllamaClient
from yt_autodub.tts_text_norm import normalize_tts_numbers

_CJK_LANGS = {"zh", "ja"}
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class TranslatedSegment:
    id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    source_text: str
    subtitle_text: str
    tts_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "source_text": self.source_text,
            "subtitle_text": self.subtitle_text,
            "tts_text": self.tts_text,
        }


def apply_pronunciation_map(text: str, pronunciation_map: dict[str, str]) -> str:
    result = text
    for src, dst in pronunciation_map.items():
        if src in result:
            result = result.replace(src, dst)
    return result


def _build_glossary_block(glossary: Glossary | None, target_lang_code: str) -> str:
    if not glossary:
        return ""
    lines: list[str] = []
    if glossary.channel_tone:
        lines.append(f"Channel tone: {glossary.channel_tone}")
    if glossary.do_not_translate:
        lines.append("Do NOT translate these terms: " + ", ".join(glossary.do_not_translate))
    lang_terms = glossary.terms.get(target_lang_code, {})
    if lang_terms:
        pairs = "; ".join(f"{k} -> {v}" for k, v in lang_terms.items())
        lines.append(f"Preferred terminology: {pairs}")
    return "\n".join(lines)


def _translate_chunk(
    cues: list[srt.Subtitle],
    context_cues: list[srt.Subtitle],
    source_lang: str,
    target_lang_code: str,
    target_cfg: LanguageConfig,
    client: OllamaClient,
    glossary: Glossary | None,
) -> dict[int, str]:
    expected_ids = [c.index for c in cues]
    glossary_block = _build_glossary_block(glossary, target_lang_code)

    non_cjk_rule = (
        f"5. Translate EVERY word into {target_cfg.name}; NEVER echo back or leave untranslated Chinese characters.\n"
        if target_lang_code not in _CJK_LANGS
        else ""
    )
    system_prompt = (
        f"You are a professional YouTube subtitle & dubbing script translator from {source_lang} to {target_cfg.name}.\n"
        f"Style guidance: {target_cfg.style_hint}\n"
        f"{glossary_block}\n"
        "STRICT RULES:\n"
        "1. Translate ONLY the items in `cues_to_translate`. `context_before` is read-only context.\n"
        "2. Keep each translation natural, spoken-style, and concise enough to be spoken within `duration_sec` "
        f"(and never exceeding ~{target_cfg.max_line_sec} seconds of speech).\n"
        "3. Do NOT merge, split, skip, or renumber IDs.\n"
        '4. Output ONLY a JSON object with schema: {"items": [{"id": <int>, "text": "<translated>"}]}.\n'
        f"{non_cjk_rule}"
    ).strip()

    payload = {
        "context_before": [{"id": c.index, "text": c.content} for c in context_cues],
        "cues_to_translate": [
            {
                "id": c.index,
                "duration_sec": round((c.end - c.start).total_seconds(), 2),
                "text": c.content,
            }
            for c in cues
        ],
    }

    mapped: dict[int, str] = {}

    def _collect(data: dict[str, Any]) -> None:
        items = data.get("items", [])
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and "id" in item and "text" in item:
                    cid = int(item["id"])
                    txt = str(item["text"]).strip()
                    if txt:
                        if target_lang_code not in _CJK_LANGS and _HAN_RE.search(txt):
                            continue
                        mapped[cid] = txt

    # Attempt 0: full chunk
    _collect(client.chat_json(system_prompt=system_prompt, user_prompt=json.dumps(payload, ensure_ascii=False)))
    missing = [cid for cid in expected_ids if cid not in mapped]

    # Attempt 1: retry ONLY missing cues
    if missing:
        cue_by_id = {c.index: c for c in cues}
        retry_payload = {
            "context_before": [{"id": c.index, "text": c.content} for c in cues if c.index not in missing][-3:],
            "cues_to_translate": [
                {
                    "id": cid,
                    "duration_sec": round((cue_by_id[cid].end - cue_by_id[cid].start).total_seconds(), 2),
                    "text": cue_by_id[cid].content,
                }
                for cid in missing
            ],
        }
        _collect(
            client.chat_json(
                system_prompt=system_prompt,
                user_prompt=json.dumps(retry_payload, ensure_ascii=False),
                temperature=0.25,
            )
        )
        missing = [cid for cid in expected_ids if cid not in mapped]

    # Attempt 2: per-cue fallback for any still-missing IDs
    if missing:
        cue_by_id = {c.index: c for c in cues}
        single_sys = (
            f"Translate this single subtitle line from {source_lang} to {target_cfg.name}.\n"
            f"Style: {target_cfg.style_hint}\n"
            + (f"Translate ALL Chinese characters into {target_cfg.name}.\n" if target_lang_code not in _CJK_LANGS else "")
            + 'Output ONLY JSON: {"text": "<translated>"}.'
        )
        for cid in missing:
            c = cue_by_id[cid]
            res = client.chat_json(
                system_prompt=single_sys,
                user_prompt=json.dumps({"id": cid, "text": c.content}, ensure_ascii=False),
                temperature=0.25,
            )
            txt = str(res.get("text", "")).strip()
            if txt and (target_lang_code in _CJK_LANGS or not _HAN_RE.search(txt)):
                mapped[cid] = txt

    still_missing = [cid for cid in expected_ids if cid not in mapped]
    if still_missing:
        raise ValueError(f"Ollama translation missing cue IDs after per-cue fallback: {still_missing}")
    return mapped


def translate_srt_file(
    srt_path: str | Path,
    source_lang: str,
    target_lang_code: str,
    target_cfg: LanguageConfig,
    client: OllamaClient,
    glossary: Glossary | None = None,
    chunk_size: int = 25,
    context_window: int = 3,
    out_dir: str | Path | None = None,
    on_chunk_progress: Callable[[int, int], None] | None = None,
) -> tuple[Path, Path]:
    src_path = Path(srt_path)
    cues = list(srt.parse(src_path.read_text(encoding="utf-8-sig")))
    if not cues:
        raise ValueError(f"No subtitle cues found in {src_path}")

    translated_cues: list[srt.Subtitle] = []
    segments: list[TranslatedSegment] = []
    total_chunks = (len(cues) + chunk_size - 1) // chunk_size

    for chunk_idx, start_idx in enumerate(range(0, len(cues), chunk_size), start=1):
        chunk = cues[start_idx : start_idx + chunk_size]
        ctx_start = max(0, start_idx - context_window)
        context_cues = cues[ctx_start:start_idx]

        translated_map = _translate_chunk(
            cues=chunk,
            context_cues=context_cues,
            source_lang=source_lang,
            target_lang_code=target_lang_code,
            target_cfg=target_cfg,
            client=client,
            glossary=glossary,
        )
        if on_chunk_progress:
            on_chunk_progress(chunk_idx, total_chunks)

        for cue in chunk:
            sub_text = translated_map[cue.index]
            tts_text = normalize_tts_numbers(
                apply_pronunciation_map(sub_text, target_cfg.pronunciation_map),
                target_lang_code,
            )
            translated_cues.append(
                srt.Subtitle(
                    index=cue.index,
                    start=cue.start,
                    end=cue.end,
                    content=sub_text,
                )
            )
            start_sec = cue.start.total_seconds()
            end_sec = cue.end.total_seconds()
            segments.append(
                TranslatedSegment(
                    id=cue.index,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    duration_sec=max(0.0, end_sec - start_sec),
                    source_text=cue.content,
                    subtitle_text=sub_text,
                    tts_text=tts_text,
                )
            )

    target_dir = Path(out_dir) if out_dir else src_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    srt_out = target_dir / f"draft_{target_lang_code}.srt"
    seg_out = target_dir / f"segments_{target_lang_code}.json"

    srt_out.write_text(srt.compose(translated_cues), encoding="utf-8")
    seg_out.write_text(
        json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return srt_out, seg_out
