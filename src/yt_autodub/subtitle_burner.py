"""Reliable burned-in subtitles for exported master videos.

DaVinci Resolve 21.2.1 accepts the scripting API's ``ExportSubtitle`` /
``SubtitleFormat=BurnIn`` settings but does not actually burn subtitles into the rendered
picture (verified locally with Resolve Studio 21.2.1.7).  The server therefore applies
the subtitle track after the master video has been rendered, using FFmpeg's libass
filter.  This keeps the Resolve export untouched until a verified replacement exists.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable

_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}
SUBTITLE_FONT = "Microsoft YaHei"

# libass scales FontSize/Margins against the SRT's virtual 288p canvas.  These values
# produce ~60px glyphs with a comfortable bottom margin on a 2160p master and remain
# readable on 1080p as well.
_FORCE_STYLE = (
    f"FontName={SUBTITLE_FONT},FontSize=18,PrimaryColour=&H00FFFFFF,"
    "OutlineColour=&H00000000,BackColour=&H80000000,BorderStyle=1,Outline=1.6,"
    "Shadow=0,Alignment=2,MarginV=28,MarginL=40,MarginR=40"
)


def _tool(name: str, override: str | None = None) -> str:
    exe = override or shutil.which(name)
    if not exe:
        raise RuntimeError(f"未找到 {name}，无法烧录字幕。请确认 PublishDeck 的运行环境中 FFmpeg 已加入 PATH。")
    return exe


def _probe_media(ffprobe: str, path: Path) -> dict[str, Any]:
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,pix_fmt,width,height",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **_NO_WINDOW)
    if res.returncode != 0:
        raise RuntimeError(f"无法读取视频信息: {res.stderr.strip()[:500]}")
    return json.loads(res.stdout or "{}")


def _subtitle_text_ok(srt_path: Path) -> None:
    text = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    if "-->" not in text or not any(line.strip() and not line.strip().isdigit() and "-->" not in line for line in text.splitlines()):
        raise RuntimeError("字幕轨为空或不是有效的 SRT，无法烧录字幕。请检查达芬奇时间线中的字幕轨。")


def _encoder_args(codec_name: str, pix_fmt: str) -> list[str]:
    """Prefer NVIDIA NVENC (this workstation has an RTX 4090) with a software fallback."""
    is_10bit = "10" in (pix_fmt or "")
    if codec_name in ("h264", "avc1"):
        if is_10bit:
            return [
                "-c:v", "hevc_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "19",
                "-b:v", "0", "-pix_fmt", "p010le", "-profile:v", "main10", "-tag:v", "hvc1",
            ]
        return [
            "-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "19",
            "-b:v", "0", "-pix_fmt", "yuv420p",
        ]
    if is_10bit:
        return [
            "-c:v", "hevc_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "19",
            "-b:v", "0", "-pix_fmt", "p010le", "-profile:v", "main10", "-tag:v", "hvc1",
        ]
    return [
        "-c:v", "hevc_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "19",
        "-b:v", "0", "-pix_fmt", "yuv420p", "-tag:v", "hvc1",
    ]


def _software_fallback_args(source_codec: str, pix_fmt: str) -> list[str]:
    is_10bit = "10" in (pix_fmt or "")
    if source_codec in ("h264", "avc1") and not is_10bit:
        return ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p"]
    return [
        "-c:v", "libx265", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p10le" if is_10bit else "yuv420p", "-tag:v", "hvc1",
    ]


def burn_subtitles_into_video(
    video_path: str | Path,
    srt_path: str | Path,
    *,
    output_path: str | Path | None = None,
    ffmpeg_exe: str | None = None,
    ffprobe_exe: str | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Burn ``srt_path`` into every frame of ``video_path``.

    The original video is only replaced (atomically, same directory) after FFmpeg succeeds
    and the temporary file probes as a valid video with its audio preserved.  Audio is
    stream-copied.  Video is re-encoded because burned-in subtitles change pixels.
    """
    src = Path(video_path).resolve()
    srt = Path(srt_path).resolve()
    if not src.is_file() or src.stat().st_size <= 0:
        raise RuntimeError(f"未找到有效的母版视频: {src}")
    if not srt.is_file():
        raise RuntimeError(f"未找到时间线字幕 source.srt，无法烧录字幕: {srt}")
    _subtitle_text_ok(srt)

    ffmpeg = _tool("ffmpeg", ffmpeg_exe)
    ffprobe = _tool("ffprobe", ffprobe_exe)
    info = _probe_media(ffprobe, src)
    streams = info.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError("母版文件里没有视频流，无法烧录字幕")
    source_codec = str(video_stream.get("codec_name") or "")
    pix_fmt = str(video_stream.get("pix_fmt") or "")
    had_audio = any(s.get("codec_type") == "audio" for s in streams)
    source_duration = float((info.get("format") or {}).get("duration") or 0)

    target = Path(output_path).resolve() if output_path else src.with_name(f"{src.stem}.subburn-{uuid.uuid4().hex[:8]}.tmp.mp4")
    work_dir = Path(tempfile.mkdtemp(prefix="publishdeck_subs_"))
    # A relative ASCII-only path inside the working directory avoids libass filter escaping
    # problems for NAS paths containing Chinese characters, spaces and colons.
    local_srt = work_dir / "subs.srt"
    shutil.copyfile(srt, local_srt)

    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            args, cwd=str(work_dir), capture_output=True, text=True, encoding="utf-8", errors="replace", **_NO_WINDOW
        )

    common = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(src),
        "-map", "0:v:0", "-map", "0:a?", "-map_metadata", "0",
        "-vf", f"subtitles=subs.srt:force_style='{_FORCE_STYLE}'",
        "-c:a", "copy", "-movflags", "+faststart", "-max_muxing_queue_size", "2048",
    ]
    attempts = [("nvenc", _encoder_args(source_codec, pix_fmt)), ("libx265/libx264", _software_fallback_args(source_codec, pix_fmt))]
    engine_used = ""
    last_error = ""
    completed = False
    try:
        for engine, enc_args in attempts:
            target.unlink(missing_ok=True)
            if on_log:
                on_log(f"[subtitle-burn] 正在烧录字幕 ({engine}) -> {target.name}")
            res = _run([*common, *enc_args, str(target)])
            if res.returncode == 0 and target.is_file() and target.stat().st_size > 0:
                engine_used = engine
                if res.stderr.strip():
                    last_error = res.stderr.strip()
                break
            last_error = (res.stderr or res.stdout or "").strip()
            if on_log:
                on_log(f"[subtitle-burn] {engine} 失败，尝试下一种编码器: {last_error[-400:]}")
        if not engine_used:
            raise RuntimeError(f"FFmpeg 烧录字幕失败: {last_error[-1200:]}")

        out_info = _probe_media(ffprobe, target)
        out_streams = out_info.get("streams") or []
        if not any(s.get("codec_type") == "video" for s in out_streams):
            raise RuntimeError("烧录后的文件没有视频流，已保留原母版文件")
        if had_audio and not any(s.get("codec_type") == "audio" for s in out_streams):
            raise RuntimeError("烧录后的文件丢失了原母版音频流，已保留原母版文件")
        out_duration = float((out_info.get("format") or {}).get("duration") or 0)
        if source_duration > 1 and abs(out_duration - source_duration) > 1.0:
            raise RuntimeError(
                f"烧录前后时长不一致 ({source_duration:.2f}s -> {out_duration:.2f}s)，已保留原母版文件"
            )
        if output_path is None:
            os.replace(target, src)
            final = src
        else:
            final = target
        completed = True
        return {
            "applied": True,
            "engine": engine_used,
            "font": SUBTITLE_FONT,
            "output": str(final),
            "duration_sec": round(out_duration, 3),
            "audio_preserved": had_audio,
            "output_size": final.stat().st_size,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if output_path is None or not completed:
            target.unlink(missing_ok=True)
