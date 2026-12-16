from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Any

import srt
import uroman

from yt_autodub.config import LanguageConfig, Settings, resolve_runtime_paths

_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}
_PUNCT_BREAK_CHARS = set("。！？!?；;，,、.")
_CJK_LANGS = {"zh", "ja", "cmn", "jpn"}


def tokenize_display_text(text: str, lang_code: str) -> list[str]:
    """Split display text into 1-to-1 tokens for romanization while preserving exact characters."""
    text = text.strip()
    if not text:
        return []
    if lang_code in _CJK_LANGS:
        tokens: list[str] = []
        buf = ""
        for ch in text:
            if ch.isascii() and (ch.isalnum() or ch in ".-_"):
                buf += ch
            else:
                if buf:
                    tokens.append(buf)
                    buf = ""
                if not ch.isspace():
                    if ch in _PUNCT_BREAK_CHARS and tokens:
                        tokens[-1] += ch
                    else:
                        tokens.append(ch)
        if buf:
            tokens.append(buf)
        return tokens
    return [t for t in re.split(r"\s+", text) if t]


def _join_tokens(tokens: list[str], lang_code: str) -> str:
    if lang_code in _CJK_LANGS:
        out = ""
        for tok in tokens:
            if out and out[-1].isascii() and out[-1].isalnum() and tok[0].isascii() and tok[0].isalnum():
                out += " " + tok
            else:
                out += tok
        return out
    return " ".join(tokens)


def wrap_subtitle_lines(text: str, max_chars: int, lang_code: str) -> str:
    """Wrap text into at most 2 lines, each <= max_chars where possible."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if lang_code in _CJK_LANGS:
        mid = min(max_chars, max(1, len(text) // 2))
        return text[:mid] + "\n" + text[mid : mid + max_chars]
    words = text.split()
    line1: list[str] = []
    line2: list[str] = []
    for w in words:
        cand = " ".join(line1 + [w])
        if len(cand) <= max_chars or not line1:
            line1.append(w)
        else:
            line2.append(w)
    if not line2:
        return " ".join(line1)
    return " ".join(line1) + "\n" + " ".join(line2)


def _run_mms_aligner(
    dub_wav: Path,
    items: list[dict[str, Any]],
    settings: Settings,
) -> dict[int, list[dict[str, float]]]:
    rt = resolve_runtime_paths(settings)
    py_exe = rt["qwen_python"]
    worker_script = Path(__file__).resolve().parent / "_mms_align_worker.py"
    if not py_exe.exists():
        raise FileNotFoundError(f"Python not found for MMS_FA: {py_exe}")

    torch_cache = rt["torch_home"]
    torch_cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", TORCH_HOME=str(torch_cache))
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)

    payload = json.dumps({"audio_path": str(dub_wav), "items": items}, ensure_ascii=False)
    proc = subprocess.run(
        [str(py_exe), "-u", str(worker_script)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=300,
        **_NO_WINDOW,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MMS_FA worker failed (code {proc.returncode}): {proc.stderr}")

    for line in proc.stdout.splitlines():
        if line.startswith("@@ALIGN "):
            data = json.loads(line[8:])
            return {int(r["id"]): r["spans"] for r in data.get("results", [])}
    raise RuntimeError(f"MMS_FA worker produced no @@ALIGN output. stdout={proc.stdout[:300]}")


def _group_tokens_to_cues(
    tokens: list[str],
    spans: list[dict[str, float]],
    lang_code: str,
    max_chars: int,
) -> list[tuple[float, float, str]]:
    if not tokens:
        return []
    if len(spans) != len(tokens):
        return []

    cues: list[tuple[float, float, str]] = []
    cur_toks: list[str] = []
    cur_start = spans[0]["start"]

    for i, (tok, sp) in enumerate(zip(tokens, spans, strict=True)):
        cur_toks.append(tok)
        joined = _join_tokens(cur_toks, lang_code)
        dur = sp["end"] - cur_start
        is_last = i == len(tokens) - 1
        hit_punct = bool(tok) and tok[-1] in _PUNCT_BREAK_CHARS
        too_long = len(joined) >= max_chars * 2 or dur >= 6.5

        if is_last or too_long or (hit_punct and dur >= 1.2 and len(joined) >= max_chars * 0.6):
            wrapped = wrap_subtitle_lines(joined, max_chars, lang_code)
            cues.append((cur_start, sp["end"], wrapped))
            cur_toks = []
            if not is_last:
                cur_start = spans[i + 1]["start"]
    return cues


def _format_vtt_ts(td: timedelta) -> str:
    total_ms = max(0, int(round(td.total_seconds() * 1000)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def _compose_vtt(cues: list[srt.Subtitle]) -> str:
    lines = ["WEBVTT", ""]
    for c in cues:
        lines.append(f"{_format_vtt_ts(c.start)} --> {_format_vtt_ts(c.end)}")
        lines.append(c.content)
        lines.append("")
    return "\n".join(lines)


def regenerate_subtitles(
    dub_wav: str | Path,
    manifest_path: str | Path,
    lang_code: str,
    lang_cfg: LanguageConfig,
    settings: Settings,
    master_duration: float,
    out_dir: str | Path,
    use_forced_aligner: bool = True,
) -> tuple[Path, Path]:
    """Regenerate final_<lang>.srt and .vtt from newly dubbed audio via MMS_FA forced alignment."""
    manifest: list[dict[str, Any]] = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    ur = uroman.Uroman()

    align_items: list[dict[str, Any]] = []
    tokens_by_id: dict[int, list[str]] = {}
    for seg in manifest:
        sid = int(seg["id"])
        toks = tokenize_display_text(seg["subtitle_text"], lang_code)
        tokens_by_id[sid] = toks
        roman_toks = [ur.romanize_string(t, lcode=lang_cfg.aligner_lang) for t in toks]
        align_items.append(
            {
                "id": sid,
                "start_sec": float(seg["placed_start_sec"]),
                "end_sec": float(seg["placed_end_sec"]),
                "roman_tokens": roman_toks,
            }
        )

    aligned_spans: dict[int, list[dict[str, float]]] = {}
    if use_forced_aligner and align_items:
        aligned_spans = _run_mms_aligner(Path(dub_wav), align_items, settings)

    raw_cues: list[tuple[float, float, str]] = []
    for seg in manifest:
        sid = int(seg["id"])
        s0 = float(seg["placed_start_sec"])
        s1 = float(seg["placed_end_sec"])
        text = str(seg["subtitle_text"]).strip()
        if not text or s1 <= s0:
            continue

        toks = tokens_by_id.get(sid, [])
        spans = aligned_spans.get(sid, [])
        if spans and len(spans) == len(toks) and (len(text) > lang_cfg.subtitle_max_chars * 2 or (s1 - s0) > 6.5):
            raw_cues.extend(_group_tokens_to_cues(toks, spans, lang_code, lang_cfg.subtitle_max_chars))
        else:
            raw_cues.append((s0, s1, wrap_subtitle_lines(text, lang_cfg.subtitle_max_chars, lang_code)))

    # Snap small gaps (< 0.15s) and clamp strictly to [0, master_duration]
    final_cues: list[srt.Subtitle] = []
    for i, (t0, t1, content) in enumerate(raw_cues):
        t0 = max(0.0, min(t0, master_duration - 0.05))
        t1 = max(t0 + 0.05, min(t1, master_duration))
        if i + 1 < len(raw_cues):
            next_t0 = max(0.0, min(raw_cues[i + 1][0], master_duration))
            if 0.0 < next_t0 - t1 < 0.15:
                t1 = next_t0
        final_cues.append(
            srt.Subtitle(
                index=len(final_cues) + 1,
                start=timedelta(seconds=t0),
                end=timedelta(seconds=t1),
                content=content,
            )
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    srt_out = out_path / f"final_{lang_code}.srt"
    vtt_out = out_path / f"final_{lang_code}.vtt"
    srt_out.write_text(srt.compose(final_cues), encoding="utf-8")
    vtt_out.write_text(_compose_vtt(final_cues), encoding="utf-8")
    return srt_out, vtt_out
