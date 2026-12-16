from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import srt

from yt_autodub.audio_mixer import mix_audio_tracks, mux_video_audio, probe_duration, probe_video_codec
from yt_autodub.config import load_languages, load_settings
from yt_autodub.resolve_bridge import (
    build_export_stems_script,
    build_import_localized_script,
    markers_to_chapters,
)
from yt_autodub.subtitle_aligner import regenerate_subtitles
from yt_autodub.tts_dubber import compute_slot_durations, dub_language_segments, trim_silence


def test_compute_slot_durations_and_trim_silence(tmp_path: Path) -> None:
    segs = [
        {"id": 1, "start_sec": 0.0, "end_sec": 3.0, "duration_sec": 3.0},
        {"id": 2, "start_sec": 4.0, "end_sec": 8.0, "duration_sec": 4.0},
    ]
    slots = compute_slot_durations(segs, master_duration=10.0)
    assert slots[0] >= 3.9
    assert slots[1] >= 5.9

    sr = 24000
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(int(sr * 1.0)) / sr).astype(np.float32)
    wav_in = tmp_path / "in.wav"
    wav_out = tmp_path / "out.wav"
    sf.write(str(wav_in), np.concatenate([silence, tone, silence]), sr)
    dur = trim_silence(wav_in, wav_out)
    assert 0.95 <= dur <= 1.20


def test_dub_3tier_self_healing_mocked(tmp_path: Path) -> None:
    settings = load_settings("config/settings.yaml")
    langs = load_languages("config/languages.yaml")
    ja_cfg = langs.languages["ja"]

    seg_file = tmp_path / "segments_ja.json"
    seg_file.write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "start_sec": 0.0,
                    "end_sec": 2.0,
                    "duration_sec": 2.0,
                    "source_text": "你好",
                    "subtitle_text": "鴨川へ行く",
                    "tts_text": "かもがわへ行く",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    sr = 24000
    long_tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(int(sr * 3.5)) / sr).astype(np.float32)
    short_tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(int(sr * 1.2)) / sr).astype(np.float32)

    class _FakeWorker:
        def __init__(self) -> None:
            self.calls = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def synthesize(self, **kwargs) -> Path:
            self.calls += 1
            p = tmp_path / f"synth_{self.calls}.wav"
            sf.write(str(p), long_tone if self.calls == 1 else short_tone, sr)
            return p

    class _FakeOllama:
        def __init__(self) -> None:
            self.unloaded = False

        def chat_json(self, **kwargs) -> dict:
            return {"items": [{"id": 1, "text": "鴨川へ"}]}

        def unload(self) -> None:
            self.unloaded = True

    fake_ollama = _FakeOllama()
    dub_wav, manifest_path = dub_language_segments(
        segments_path=seg_file,
        lang_code="ja",
        lang_cfg=ja_cfg,
        settings=settings,
        master_duration=2.0,
        out_dir=tmp_path / "out",
        ollama_client=fake_ollama,  # type: ignore[arg-type]
        worker=_FakeWorker(),  # type: ignore[arg-type]
        condense_overtime=True,
    )
    assert fake_ollama.unloaded is True
    assert dub_wav.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest[0]["condensed"] is True
    assert manifest[0]["subtitle_text"] == "鴨川へ"
    assert manifest[0]["tts_text"] == "かもがわへ"


def test_subtitle_aligner_anchor_fallback(tmp_path: Path) -> None:
    settings = load_settings("config/settings.yaml")
    langs = load_languages("config/languages.yaml")
    ja_cfg = langs.languages["ja"]

    manifest_path = tmp_path / "dub_manifest_ja.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "placed_start_sec": 0.0,
                    "placed_end_sec": 3.2,
                    "subtitle_text": "京都駅に到着したら、まずは鴨川を散歩します。",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    dub_wav = tmp_path / "dub.wav"
    sf.write(str(dub_wav), np.zeros(48000 * 4, dtype=np.float32), 48000)

    srt_out, vtt_out = regenerate_subtitles(
        dub_wav=dub_wav,
        manifest_path=manifest_path,
        lang_code="ja",
        lang_cfg=ja_cfg,
        settings=settings,
        master_duration=3.5,
        out_dir=tmp_path / "sub_out",
        use_forced_aligner=False,
    )
    cues = list(srt.parse(srt_out.read_text(encoding="utf-8")))
    assert len(cues) == 1
    assert "鴨川" in cues[0].content
    assert cues[0].end.total_seconds() <= 3.5
    assert "WEBVTT" in vtt_out.read_text(encoding="utf-8")


def test_audio_mixer_and_lossless_mux(tmp_path: Path) -> None:
    master_mp4 = tmp_path / "master.mp4"
    dub_wav = tmp_path / "dub.wav"
    sfx_wav = tmp_path / "sfx.wav"
    bgm_wav = tmp_path / "bgm.wav"

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=30:d=6",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(master_mp4),
        ],
        check=True,
    )
    sr = 48000
    t = np.arange(sr * 6) / sr
    sf.write(str(dub_wav), (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)
    sf.write(str(sfx_wav), (0.05 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), sr)
    sf.write(str(bgm_wav), (0.08 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)

    mix_wav = mix_audio_tracks(dub_wav, tmp_path / "mix.wav", master_duration=6.0, sfx_wav=sfx_wav, bgm_wav=bgm_wav)
    out_mp4 = mux_video_audio(master_mp4, mix_wav, tmp_path / "final.mp4", master_duration=6.0)

    assert abs(probe_duration(out_mp4) - 6.0) < 0.05
    assert probe_video_codec(out_mp4) == "h264"


def test_resolve_bridge_scripts_and_chapters() -> None:
    chapters = markers_to_chapters({0: {"name": "Intro"}, 2250: {"name": "Main"}}, fps=30.0, start_frame=0)
    assert chapters == ["00:00 Intro", "01:15 Main"]

    ast.parse(build_export_stems_script(r"D:\exports\vid1"))
    ast.parse(build_import_localized_script("ja", r"D:\out\dub_ja.wav", r"D:\out\final_ja.srt"))
