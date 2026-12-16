from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from yt_autodub.config import sanitize_segment

_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


def list_voices(voices_dir: str | Path) -> list[dict[str, Any]]:
    vdir = Path(voices_dir)
    if not vdir.exists():
        return []
    items: list[dict[str, Any]] = []
    for wav in sorted(vdir.glob("*.wav")):
        txt_path = wav.with_suffix(".txt")
        transcript = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
        dur = 0.0
        sr = 24000
        try:
            info = sf.info(str(wav))
            dur = round(float(info.duration), 2)
            sr = int(info.samplerate)
        except Exception:
            pass
        items.append(
            {
                "name": wav.stem,
                "wav_path": str(wav),
                "duration_sec": dur,
                "sample_rate": sr,
                "size_kb": round(wav.stat().st_size / 1024.0, 1),
                "transcript": transcript,
                "has_transcript": bool(transcript),
                "supports_icl": bool(transcript),
            }
        )
    return items


def _clear_voice_caches(vdir: Path, name: str) -> None:
    for ext in ("x.safetensors", "x.sha256", "icl.safetensors", "icl.sha256"):
        p = vdir / f"{name}.{ext}"
        if p.exists():
            p.unlink()


def add_voice(
    voices_dir: str | Path,
    name: str,
    src_audio: str | Path,
    transcript: str = "",
    trim_start: float | None = None,
    trim_end: float | None = None,
) -> dict[str, Any]:
    clean_name = sanitize_segment(name)
    vdir = Path(voices_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    src = Path(src_audio)
    if not src.exists():
        raise FileNotFoundError(f"Source audio not found: {src}")

    dest_wav = vdir / f"{clean_name}.wav"
    cmd = ["ffmpeg", "-y"]
    if trim_start is not None and trim_start > 0:
        cmd += ["-ss", str(trim_start)]
    if trim_end is not None and trim_end > 0:
        cmd += ["-to", str(trim_end)]
    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dest_wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 音频转换失败: {proc.stderr[-400:]}")

    data, sr = sf.read(str(dest_wav), dtype="float32", always_2d=False)
    dur = len(data) / sr if sr > 0 else 0.0
    peak = float(np.abs(data).max()) if len(data) else 0.0
    if dur < 1.0 or dur > 60.0 or peak < 0.001:
        dest_wav.unlink(missing_ok=True)
        raise ValueError(f"参考音频时长必须在 1–60 秒之间且不能静音（当前 {dur:.2f}s, peak={peak:.4f}）")

    dest_wav.with_suffix(".txt").write_text(transcript.strip(), encoding="utf-8")
    _clear_voice_caches(vdir, clean_name)

    return {
        "name": clean_name,
        "wav_path": str(dest_wav),
        "duration_sec": round(dur, 2),
        "sample_rate": int(sr),
        "size_kb": round(dest_wav.stat().st_size / 1024.0, 1),
        "transcript": transcript.strip(),
        "has_transcript": bool(transcript.strip()),
        "supports_icl": bool(transcript.strip()),
    }


def update_voice_transcript(voices_dir: str | Path, name: str, transcript: str) -> dict[str, Any]:
    clean_name = sanitize_segment(name)
    vdir = Path(voices_dir)
    wav = vdir / f"{clean_name}.wav"
    if not wav.exists():
        raise FileNotFoundError(f"Voice not found: {clean_name}")
    wav.with_suffix(".txt").write_text(transcript.strip(), encoding="utf-8")
    _clear_voice_caches(vdir, clean_name)
    for item in list_voices(vdir):
        if item["name"] == clean_name:
            return item
    raise FileNotFoundError(clean_name)


def delete_voice(voices_dir: str | Path, name: str) -> None:
    clean_name = sanitize_segment(name)
    vdir = Path(voices_dir)
    wav = vdir / f"{clean_name}.wav"
    if not wav.exists():
        raise FileNotFoundError(f"Voice not found: {clean_name}")
    wav.unlink(missing_ok=True)
    wav.with_suffix(".txt").unlink(missing_ok=True)
    _clear_voice_caches(vdir, clean_name)
