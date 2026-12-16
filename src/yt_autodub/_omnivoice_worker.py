"""Standalone OmniVoice worker executed under D:\\VoiceRTX\\omni_env supporting all ISO language codes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.update(
    USE_HUB_KERNELS="NO",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    GRADIO_ANALYTICS_ENABLED="False",
)

import soundfile as sf
import torch
from omnivoice import OmniVoice


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default="omni")
    parser.add_argument("--voices-dir", default="voices")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    reply = sys.stdout
    log_path = Path(args.output_dir).parent / "omni_worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stderr = sys.stdout = open(log_path, "a", encoding="utf-8", buffering=1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    model = OmniVoice.from_pretrained(
        str(Path(args.models_dir).resolve()),
        device_map="cuda:0",
        dtype=torch.float16,
        use_kernels=False,
    ).eval()
    voices_dir = Path(args.voices_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[bytes, object] = {}

    @torch.inference_mode()
    def run(
        name: str,
        text: str,
        lang: str = "English",
        lang_code: str | None = None,
        mode: str = "icl",
        speed: float = 1.0,
        label: str | None = None,
    ) -> dict:
        f = voices_dir / f"{name}.wav"
        ref = f.with_suffix(".txt").read_text(encoding="utf-8").strip()
        if not ref:
            raise ValueError("OmniVoice 需要参考录音逐字稿")
        key = hashlib.sha256(f.read_bytes() + ref.encode()).digest()
        if key not in cache:
            a, s = sf.read(f, dtype="float32")
            cache[key] = model.create_voice_clone_prompt(
                ref_audio=(torch.from_numpy(a), s),
                ref_text=ref,
                preprocess_prompt=False,
            )
        code = lang_code or lang[:2].lower()
        w = model.generate(text=text, language=code, voice_clone_prompt=cache[key], speed=speed, num_step=32)[0]
        path = output_dir / f"{label or time.time_ns()}_{code}.wav"
        path.parent.mkdir(exist_ok=True)
        sf.write(path, w, 24000)
        return {"files": [str(path)], "audio": len(w) / 24000}

    for line in sys.stdin:
        try:
            r = run(**json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            r = {"error": str(exc)}
        print("@@RESULT " + json.dumps(r), file=reply, flush=True)


if __name__ == "__main__":
    main()
