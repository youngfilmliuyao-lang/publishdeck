from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from yt_autodub.config import Settings, resolve_runtime_paths

_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


def is_separator_available(settings: Settings) -> dict[str, Any]:
    rt = resolve_runtime_paths(settings)
    py_exe = rt["sep_python"]
    if not py_exe.exists():
        return {"ready": False, "python": str(py_exe), "model": settings.models.separator_model}
    proc = subprocess.run(
        [str(py_exe), "-c", "import audio_separator; print('ok')"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        **_NO_WINDOW,
    )
    return {
        "ready": proc.returncode == 0 and "ok" in proc.stdout,
        "python": str(py_exe),
        "model": settings.models.separator_model,
        "model_dir": str(rt["sep_model_dir"]),
    }


def _extract_stereo_wav(input_media: Path, out_wav: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_media),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 音频提取失败: {proc.stderr[-400:]}")
    return out_wav


def separate_vocals_and_bgm(
    input_media: str | Path,
    out_vo: str | Path,
    out_me: str | Path,
    settings: Settings,
    model_name: str | None = None,
    work_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    src = Path(input_media)
    if not src.exists():
        raise FileNotFoundError(f"Input media not found: {src}")

    rt = resolve_runtime_paths(settings)
    py_exe = rt["sep_python"]
    if not py_exe.exists():
        raise FileNotFoundError(f"Separator Python not found: {py_exe}")

    worker = Path(__file__).resolve().parent / "_vocal_sep_worker.py"
    chosen_model = (model_name or settings.models.separator_model).strip()
    vo_dest = Path(out_vo)
    me_dest = Path(out_me)
    vo_dest.parent.mkdir(parents=True, exist_ok=True)
    me_dest.parent.mkdir(parents=True, exist_ok=True)

    own_tmp = work_dir is None
    tmp_dir = Path(tempfile.mkdtemp(prefix="pd_sep_")) if own_tmp else Path(work_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        in_wav = _extract_stereo_wav(src, tmp_dir / "source_48k.wav")
        raw_vo = tmp_dir / "raw_vo.wav"
        raw_me = tmp_dir / "raw_me.wav"
        cmd = [
            str(py_exe),
            "-u",
            str(worker),
            "--input",
            str(in_wav),
            "--out-vo",
            str(raw_vo),
            "--out-me",
            str(raw_me),
            "--model-dir",
            str(rt["sep_model_dir"]),
            "--model-name",
            chosen_model,
            "--work-dir",
            str(tmp_dir / "stems"),
        ]
        env = dict(os.environ, PYTHONUTF8="1")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env, timeout=1800, **_NO_WINDOW)
        if proc.returncode != 0:
            raise RuntimeError(f"BS-RoFormer 人声分离失败 (code {proc.returncode}): {proc.stderr[-500:]}")
        if not raw_vo.exists() or not raw_me.exists():
            raise RuntimeError(f"BS-RoFormer 未输出分离音轨: {proc.stdout[-300:]}")

        for s_wav, d_wav in ((raw_vo, vo_dest), (raw_me, me_dest)):
            norm = subprocess.run(
                ["ffmpeg", "-y", "-i", str(s_wav), "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(d_wav)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                **_NO_WINDOW,
            )
            if norm.returncode != 0:
                raise RuntimeError(f"FFmpeg 音轨标准化失败: {norm.stderr[-300:]}")
        return vo_dest, me_dest
    finally:
        if own_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
