from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from yt_autodub.subtitle_burner import burn_subtitles_into_video


def _gray_frame(ffmpeg: str, video: Path, sec: float, width: int, height: int) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", str(sec), "-i", str(video), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width)


def test_burn_subtitles_draws_pixels_and_preserves_audio(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg not available")
    src = tmp_path / "silent_master.mp4"
    subprocess.run(
        [
            ffmpeg, "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=640x360:r=25:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src),
        ],
        check=True,
    )
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:00,200 --> 00:00:01,700\nBURN TEST 字幕\n", encoding="utf-8")
    out = tmp_path / "burned.mp4"
    result = burn_subtitles_into_video(src, srt, output_path=out)
    assert result["applied"] is True and result["audio_preserved"] is True
    assert out.exists() and out.stat().st_size > 0

    probe = json.loads(subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout)
    assert {s["codec_type"] for s in probe["streams"]} >= {"video", "audio"}
    assert abs(float(probe["format"]["duration"]) - 2.0) < 0.2

    before = _gray_frame(ffmpeg, src, 0.8, 640, 360)
    after = _gray_frame(ffmpeg, out, 0.8, 640, 360)
    assert int((before > 100).sum()) == 0  # black source frame
    assert int((after > 180).sum()) > 100  # subtitle glyph pixels are visibly burned in

    def audio_md5(p: Path) -> str:
        return subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(p), "-map", "0:a:0", "-c:a", "copy", "-f", "md5", "-"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    assert audio_md5(src) == audio_md5(out)


def test_burn_subtitles_rejects_empty_srt(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"not-a-video")
    srt = tmp_path / "empty.srt"
    srt.write_text("\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="字幕轨为空|未找到"):
        burn_subtitles_into_video(video, srt)
