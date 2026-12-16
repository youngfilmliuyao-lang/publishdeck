from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

from yt_autodub.config import load_settings, save_settings


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def setup_models(
    models_root: str | Path,
    components: list[str] | None = None,
    settings_path: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, str]:
    root = Path(models_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    envs_dir = root / "envs"
    envs_dir.mkdir(parents=True, exist_ok=True)
    (root / "voices").mkdir(parents=True, exist_ok=True)

    selected = set(components or ["qwen", "omni", "separator", "mms"])
    results: dict[str, str] = {}

    if "qwen" in selected:
        qwen_env = envs_dir / "qwen_env"
        qwen_py = qwen_env / "Scripts" / "python.exe"
        if not qwen_py.exists():
            log("[1/4] Creating qwen_env (Python 3.12)...")
            _run(["uv", "venv", str(qwen_env), "--python", "3.12"])
        log("[1/4] Installing PyTorch CUDA 12.8 + Qwen3-TTS + torchaudio...")
        _run(["uv", "pip", "install", "--python", str(qwen_py), "torch==2.8.0", "torchaudio==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"])
        _run(["uv", "pip", "install", "--python", str(qwen_py), "qwen-tts==0.1.1", "huggingface_hub", "soundfile", "safetensors", "numpy"])
        qwen_dir = root / "qwen3_tts"
        if not (qwen_dir / "config.json").exists():
            log("[1/4] Downloading Qwen/Qwen3-TTS-12Hz-1.7B-Base...")
            _run([
                str(qwen_py), "-c",
                f"from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir=r'{qwen_dir}')",
            ])
        results["qwen"] = str(qwen_dir)

    if "omni" in selected:
        omni_env = envs_dir / "omni_env"
        omni_py = omni_env / "Scripts" / "python.exe"
        if not omni_py.exists():
            log("[2/4] Creating omni_env (Python 3.12)...")
            _run(["uv", "venv", str(omni_env), "--python", "3.12"])
        log("[2/4] Installing PyTorch CUDA 12.8 + OmniVoice...")
        _run(["uv", "pip", "install", "--python", str(omni_py), "torch==2.8.0", "torchaudio==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"])
        _run(["uv", "pip", "install", "--python", str(omni_py), "omnivoice==0.2.1", "huggingface_hub", "soundfile", "numpy"])
        omni_dir = root / "omnivoice"
        if not (omni_dir / "config.json").exists():
            log("[2/4] Downloading k2-fsa/OmniVoice...")
            _run([
                str(omni_py), "-c",
                f"from huggingface_hub import snapshot_download; snapshot_download('k2-fsa/OmniVoice', local_dir=r'{omni_dir}')",
            ])
        results["omni"] = str(omni_dir)

    if "separator" in selected:
        sep_env = envs_dir / "sep_env"
        sep_py = sep_env / "Scripts" / "python.exe"
        if not sep_py.exists():
            log("[3/4] Creating sep_env (Python 3.12)...")
            _run(["uv", "venv", str(sep_env), "--python", "3.12"])
        log("[3/4] Installing PyTorch CUDA 12.8 + audio-separator (BS-RoFormer)...")
        _run(["uv", "pip", "install", "--python", str(sep_py), "--link-mode=copy", "torch==2.8.0", "torchaudio==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"])
        _run(["uv", "pip", "install", "--python", str(sep_py), "--link-mode=copy", "audio-separator", "audioread", "onnxruntime"])
        sep_dir = root / "separator"
        sep_dir.mkdir(parents=True, exist_ok=True)
        log("[3/4] Pre-downloading BS-RoFormer model...")
        _run([
            str(sep_py), "-c",
            f"from audio_separator.separator import Separator; s = Separator(model_file_dir=r'{sep_dir}'); s.load_model('model_bs_roformer_ep_317_sdr_12.9755.ckpt')",
        ])
        results["separator"] = str(sep_dir)

    if "mms" in selected:
        qwen_py = envs_dir / "qwen_env" / "Scripts" / "python.exe"
        if qwen_py.exists():
            torch_dir = root / "torch"
            torch_dir.mkdir(parents=True, exist_ok=True)
            log("[4/4] Caching MMS_FA forced-alignment model...")
            env = dict(os.environ, TORCH_HOME=str(torch_dir))
            _run([str(qwen_py), "-c", "import torchaudio; torchaudio.pipelines.MMS_FA.get_model()"], env=env)
            results["mms"] = str(torch_dir)

    if settings_path and Path(settings_path).exists():
        s = load_settings(settings_path)
        s.models.models_root = str(root)
        save_settings(s, settings_path)

    return results
