"""Self-contained Qwen3-TTS worker supporting configurable models/voices/output/graph directories."""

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
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    GRADIO_ANALYTICS_ENABLED="False",
)

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--voices-dir", default="voices")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--graph-dir", default="graph")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()

    reply = sys.stdout
    log_path = Path(args.output_dir).parent / "qwen_worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stderr = sys.stdout = open(log_path, "a", encoding="utf-8", buffering=1)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Qwen3-TTS")

    dtype = torch.bfloat16 if (torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    models_dir = str(Path(args.models_dir).resolve())
    voices_dir = Path(args.voices_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fast_engine = None
    if args.graph and Path(args.graph_dir).exists():
        sys.path.insert(0, str(Path(args.graph_dir).resolve()))
        from faster_qwen3_tts import FasterQwen3TTS

        fast_engine = FasterQwen3TTS.from_pretrained(models_dir, device="cuda:0", dtype=dtype, max_seq_len=1024)
        base_model = fast_engine.model
    else:
        base_model = Qwen3TTSModel.from_pretrained(models_dir, device_map="cuda:0", dtype=dtype, attn_implementation="sdpa")

    prompt_cache: dict[str, object] = {}

    @torch.inference_mode()
    def get_prompt(name: str, mode: str):
        wav = voices_dir / f"{name}.wav"
        txt = wav.with_suffix(".txt").read_text(encoding="utf-8").strip() if mode == "icl" else ""
        if mode == "icl" and not txt:
            raise ValueError(f"Voice '{name}' requires a transcript (.txt) for ICL mode")
        key = hashlib.sha256(wav.read_bytes() + txt.encode()).hexdigest()
        if key not in prompt_cache:
            from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
            from safetensors.torch import load_file, save_file

            cpath = voices_dir / f"{name}.{mode}.safetensors"
            dpath = cpath.with_suffix(".sha256")
            if cpath.exists() and dpath.exists() and dpath.read_text(encoding="utf-8") == key:
                data = load_file(str(cpath), device="cuda:0")
                prompt_cache[key] = [VoiceClonePromptItem(data.get("code"), data["emb"], mode == "x", mode == "icl", txt or None)]
            else:
                prompt_cache[key] = base_model.create_voice_clone_prompt(
                    ref_audio=str(wav),
                    ref_text=txt or None,
                    x_vector_only_mode=mode == "x",
                )
                v = prompt_cache[key][0]
                data = {"emb": v.ref_spk_embedding.contiguous()}
                if v.ref_code is not None:
                    data["code"] = v.ref_code.contiguous()
                save_file(data, str(cpath))
                dpath.write_text(key, encoding="utf-8")
        return prompt_cache[key]

    @torch.inference_mode()
    def run(name: str, lang: str, text: str, mode: str = "x") -> dict:
        p = get_prompt(name, mode)
        if fast_engine is not None:
            waves, sr = fast_engine.generate_voice_clone(
                text=text,
                language=lang,
                voice_clone_prompt=p,
                xvec_only=mode == "x",
                max_new_tokens=512,
                non_streaming_mode=True,
            )
        else:
            waves, sr = base_model.generate_voice_clone(
                text=[text],
                language=[lang],
                voice_clone_prompt=p,
                max_new_tokens=512,
            )
        out_path = output_dir / f"{time.time_ns()}_{lang.lower()}.wav"
        sf.write(out_path, waves[0], sr)
        return {"files": [str(out_path)], "audio": len(waves[0]) / sr}

    for line in sys.stdin:
        try:
            res = run(**json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            res = {"error": str(exc)}
        print("@@RESULT " + json.dumps(res), file=reply, flush=True)


if __name__ == "__main__":
    main()
