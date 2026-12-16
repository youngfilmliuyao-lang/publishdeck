"""Standalone BS-RoFormer vocal/instrumental separation worker using python-audio-separator."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-vo", required=True)
    parser.add_argument("--out-me", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-name", default="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()

    from audio_separator.separator import Separator

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    sep = Separator(
        output_dir=str(work_dir),
        output_format="WAV",
        model_file_dir=str(model_dir),
    )
    sep.load_model(model_filename=args.model_name)
    outputs = sep.separate(str(Path(args.input).resolve()))

    vo_src: Path | None = None
    me_src: Path | None = None
    for item in outputs:
        p = Path(item)
        if not p.is_absolute():
            p = work_dir / p
        low = p.name.lower()
        if "(vocals)" in low or "_vocals" in low:
            vo_src = p
        elif "(instrumental)" in low or "(no_vocals)" in low or "instrumental" in low:
            me_src = p

    if vo_src is None or me_src is None:
        raise RuntimeError(f"Could not identify Vocals and Instrumental stems from outputs: {outputs}")

    out_vo = Path(args.out_vo).resolve()
    out_me = Path(args.out_me).resolve()
    out_vo.parent.mkdir(parents=True, exist_ok=True)
    out_me.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vo_src, out_vo)
    shutil.copy2(me_src, out_me)

    print("@@SEP " + json.dumps({"vo": str(out_vo), "me": str(out_me), "model": args.model_name}), flush=True)


if __name__ == "__main__":
    main()
