"""Standalone MMS_FA forced-alignment worker executed under D:\\VoiceRTX\\env."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

_CLEAN_TOKEN_RE = re.compile(r"[^a-z']")


def _clean_roman(tok: str) -> str:
    cleaned = _CLEAN_TOKEN_RE.sub("", tok.lower())
    return cleaned if cleaned else "*"


def main() -> None:
    payload = json.loads(sys.stdin.read())
    audio_path = Path(payload["audio_path"])
    items = payload["items"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=True).to(device).eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    waveform_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if waveform_np.ndim > 1:
        waveform_np = waveform_np.mean(axis=1)
    waveform = torch.from_numpy(waveform_np).unsqueeze(0)
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)

    total_samples = waveform.shape[1]
    results: list[dict] = []

    with torch.inference_mode():
        for item in items:
            item_id = item["id"]
            start_sec = float(item["start_sec"])
            end_sec = float(item["end_sec"])
            roman_tokens = [_clean_roman(t) for t in item["roman_tokens"]]

            s_idx = max(0, int(round(start_sec * bundle.sample_rate)))
            e_idx = min(total_samples, int(round(end_sec * bundle.sample_rate)))
            if e_idx <= s_idx or not roman_tokens:
                results.append({"id": item_id, "spans": []})
                continue

            seg_wave = waveform[:, s_idx:e_idx].to(device)
            emission, _ = model(seg_wave)
            tokens = tokenizer(roman_tokens)
            token_spans = aligner(emission[0], tokens)

            ratio = ((e_idx - s_idx) / bundle.sample_rate) / max(1, emission.shape[1])
            spans_out: list[dict[str, float]] = []
            for word_spans in token_spans:
                if not word_spans:
                    spans_out.append({"start": start_sec, "end": start_sec})
                    continue
                t0 = start_sec + word_spans[0].start * ratio
                t1 = start_sec + word_spans[-1].end * ratio
                spans_out.append({"start": round(t0, 3), "end": round(max(t0 + 0.02, t1), 3)})

            results.append({"id": item_id, "spans": spans_out})

    print("@@ALIGN " + json.dumps({"results": results}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
