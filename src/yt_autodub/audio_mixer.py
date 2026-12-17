from __future__ import annotations

import os
import subprocess
from pathlib import Path

_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


def probe_duration(media_path: str | Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, **_NO_WINDOW)
    return float(res.stdout.strip())


def probe_video_codec(video_path: str | Path) -> str:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, **_NO_WINDOW)
    return res.stdout.strip()


def _safe_probe_video_codec(video_path: str | Path) -> str:
    try:
        return probe_video_codec(video_path).lower()
    except Exception:
        return ""


def mix_audio_tracks(
    dub_wav: str | Path,
    out_wav: str | Path,
    master_duration: float,
    sfx_wav: str | Path | None = None,
    bgm_wav: str | Path | None = None,
    me_wav: str | Path | None = None,
    target_lufs: float = -14.0,
    true_peak: float = -1.0,
) -> Path:
    """Mix dubbed voice + optional M&E/BGM (with sidechain ducking) + optional SFX at -14 LUFS."""
    inputs: list[str] = ["-i", str(dub_wav)]
    filters: list[str] = ["[0:a]aformat=sample_rates=48000:channel_layouts=stereo[dub]"]

    idx = 1
    sfx_label: str | None = None
    bgm_label: str | None = None
    me_label: str | None = None

    if sfx_wav is not None:
        inputs.extend(["-i", str(sfx_wav)])
        sfx_label = "sfx"
        filters.append(f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo[{sfx_label}]")
        idx += 1

    if bgm_wav is not None:
        inputs.extend(["-i", str(bgm_wav)])
        bgm_label = "bgm"
        filters.append(f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo[{bgm_label}]")
        idx += 1

    if me_wav is not None:
        inputs.extend(["-i", str(me_wav)])
        me_label = "me"
        filters.append(f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo[{me_label}]")
        idx += 1

    mix_inputs: list[str] = []
    duck_targets: list[tuple[str, str, str]] = []
    if bgm_label is not None:
        duck_targets.append((bgm_label, "bgm_ducked", "threshold=0.02:ratio=6:attack=25:release=350:makeup=1"))
    if me_label is not None:
        duck_targets.append((me_label, "me_ducked", "threshold=0.025:ratio=4:attack=25:release=300:makeup=1"))

    if duck_targets:
        sc_labels = [f"[dub_sc{i}]" for i in range(len(duck_targets))]
        filters.append(f"[dub]asplit={1 + len(duck_targets)}[dub_mix]{''.join(sc_labels)}")
        mix_inputs.append("[dub_mix]")
        for i, (src_lbl, out_lbl, params) in enumerate(duck_targets):
            filters.append(f"[{src_lbl}][dub_sc{i}]sidechaincompress={params}[{out_lbl}]")
            mix_inputs.append(f"[{out_lbl}]")
    else:
        mix_inputs.append("[dub]")

    if sfx_label is not None:
        mix_inputs.append(f"[{sfx_label}]")

    if len(mix_inputs) > 1:
        filters.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=longest:normalize=0[mixed]"
        )
        mixed_tag = "[mixed]"
    else:
        mixed_tag = mix_inputs[0]

    filters.append(
        f"{mixed_tag}loudnorm=I={target_lufs}:TP={true_peak}:LRA=11,"
        f"apad=whole_dur={master_duration:.3f},atrim=0:{master_duration:.3f},asetpts=PTS-STARTPTS[outa]"
    )

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *inputs,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[outa]",
        "-c:a",
        "pcm_s24le",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(out_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True, **_NO_WINDOW)
    return out_path


def mux_video_audio(
    master_video: str | Path,
    mix_wav: str | Path,
    out_mp4: str | Path,
    master_duration: float,
) -> Path:
    """Losslessly mux master video (-c:v copy) with final mixed audio locked to master_duration."""
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(master_video),
        "-i",
        str(mix_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        *(["-tag:v", "hvc1"] if _safe_probe_video_codec(master_video) in ("hevc", "h265") else []),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-t",
        f"{master_duration:.3f}",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True, **_NO_WINDOW)
    return out_path
