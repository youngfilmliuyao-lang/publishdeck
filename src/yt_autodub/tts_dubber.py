from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from yt_autodub.config import LanguageConfig, Settings, resolve_runtime_paths
from yt_autodub.job_control import checkpoint
from yt_autodub.ollama_client import OllamaClient
from yt_autodub.srt_translator import apply_pronunciation_map
from yt_autodub.tts_text_norm import normalize_tts_numbers

_TARGET_SR = 48000
_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


class VoiceRTXWorker:
    """Context manager wrapping bundled Qwen3-TTS / OmniVoice workers via stdin/stdout JSON protocol."""

    def __init__(self, voice_rtx_root: str | Path, engine: str = "qwen", settings: Settings | None = None) -> None:
        self.root = Path(voice_rtx_root)
        self.engine = engine
        self.settings = settings
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> VoiceRTXWorker:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.settings is not None:
            rt = resolve_runtime_paths(self.settings)
            voices_dir = rt["voices_dir"]
            out_dir = Path(self.settings.paths.cache_root) / "tts_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            if self.engine == "omnivoice":
                py_exe = rt["omni_python"]
                worker = Path(__file__).resolve().parent / "_omnivoice_worker.py"
                cmd = [
                    str(py_exe), "-u", str(worker),
                    "--models-dir", str(rt["omni_model_dir"]),
                    "--voices-dir", str(voices_dir),
                    "--output-dir", str(out_dir),
                ]
            else:
                py_exe = rt["qwen_python"]
                worker = Path(__file__).resolve().parent / "_qwen_worker.py"
                cmd = [
                    str(py_exe), "-u", str(worker),
                    "--models-dir", str(rt["qwen_model_dir"]),
                    "--voices-dir", str(voices_dir),
                    "--output-dir", str(out_dir),
                    "--graph-dir", str(rt["qwen_graph_dir"]),
                    "--graph",
                ]
        else:
            if self.engine == "omnivoice":
                py_exe = self.root / "omni_env" / "Scripts" / "python.exe"
                omni_worker = Path(__file__).resolve().parent / "_omnivoice_worker.py"
                cmd = [str(py_exe), "-u", str(omni_worker)]
            else:
                py_exe = self.root / "env" / "Scripts" / "python.exe"
                cmd = [str(py_exe), "-u", "worker.py", "Qwen", "--graph"]

        if not py_exe.exists():
            raise FileNotFoundError(f"VoiceRTX Python not found: {py_exe}")

        env = dict(os.environ, PYTHONUTF8="1")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.root),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            **_NO_WINDOW,
        )

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        finally:
            if self.proc.stdout and not self.proc.stdout.closed:
                self.proc.stdout.close()
            self.proc = None

    def synthesize(
        self,
        voice: str,
        lang: str,
        text: str,
        mode: str = "x",
        speed: float = 1.0,
        label: str | None = None,
        lang_code: str | None = None,
    ) -> Path:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None

        payload: dict[str, Any] = {
            "name": voice,
            "lang": lang,
            "text": text,
            "mode": mode,
        }
        if self.engine == "omnivoice":
            payload["speed"] = float(speed)
            if lang_code:
                payload["lang_code"] = lang_code
            if label:
                payload["label"] = label

        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

        for line in self.proc.stdout:
            if line.startswith("@@RESULT "):
                res = json.loads(line[9:])
                if "error" in res:
                    raise RuntimeError(f"VoiceRTX worker error: {res['error']}")
                files = res.get("files", [])
                if not files:
                    raise RuntimeError("VoiceRTX returned no output files.")
                out_path = Path(files[0])
                if not out_path.is_absolute():
                    out_path = self.root / out_path
                return out_path

        raise RuntimeError("VoiceRTX worker exited unexpectedly. Check D:\\VoiceRTX\\worker.log.")


def trim_silence(
    wav_path: str | Path,
    out_path: str | Path,
    threshold_db: float = -42.0,
    pad_ms: int = 40,
) -> float:
    """Trim leading/trailing near-silence using 10ms RMS windows while preserving natural padding."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if len(data) == 0:
        sf.write(str(out_path), data, sr)
        return 0.0

    thresh = 10.0 ** (threshold_db / 20.0)
    win = max(1, int(sr * 0.010))
    n_wins = len(data) // win
    if n_wins == 0:
        sf.write(str(out_path), data, sr)
        return len(data) / sr

    trimmed = data[: n_wins * win].reshape(n_wins, win)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        sf.write(str(out_path), data, sr)
        return len(data) / sr

    pad_samples = int(sr * (pad_ms / 1000.0))
    start_idx = max(0, int(active[0]) * win - pad_samples)
    end_idx = min(len(data), int(active[-1] + 1) * win + pad_samples)
    sliced = data[start_idx:end_idx]
    sf.write(str(out_path), sliced, sr)
    return len(sliced) / sr


def time_stretch_wav(in_wav: str | Path, out_wav: str | Path, tempo: float) -> float:
    """Time-stretch WAV without pitch shift using FFmpeg rubberband (fallback to atempo)."""
    tempo = max(0.5, min(2.0, float(tempo)))
    for flt in (f"rubberband=tempo={tempo:.4f}", f"atempo={tempo:.4f}"):
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(in_wav),
            "-filter:a",
            flt,
            str(out_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, **_NO_WINDOW)
        if res.returncode == 0 and Path(out_wav).exists():
            info = sf.info(str(out_wav))
            return float(info.duration)
    raise RuntimeError(f"FFmpeg time-stretch failed for {in_wav} (tempo={tempo})")


def _resample_to_48k_mono(in_wav: Path, out_wav: Path) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(in_wav),
        "-ar",
        str(_TARGET_SR),
        "-ac",
        "1",
        "-c:a",
        "pcm_f32le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, **_NO_WINDOW)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg resample failed: {res.stderr}")
    data, _ = sf.read(str(out_wav), dtype="float32", always_2d=False)
    return data


def compute_slot_durations(segments: list[dict[str, Any]], master_duration: float) -> list[float]:
    slots: list[float] = []
    for i, seg in enumerate(segments):
        start = float(seg["start_sec"])
        dur = float(seg.get("duration_sec", float(seg["end_sec"]) - start))
        if i + 1 < len(segments):
            next_start = float(segments[i + 1]["start_sec"])
            gap_slot = max(0.2, next_start - start - 0.08)
            slots.append(max(dur, gap_slot))
        else:
            rem = max(0.2, master_duration - start)
            slots.append(max(dur, rem))
    return slots


def _condense_overtime_batch(
    overtime_items: list[dict[str, Any]],
    lang_code: str,
    lang_cfg: LanguageConfig,
    ollama_client: OllamaClient,
) -> dict[int, str]:
    system_prompt = (
        f"You are a professional {lang_cfg.name} dubbing script editor.\n"
        "The following lines are too long for their video time slots.\n"
        "Condense each line into natural, spoken-style text that fits comfortably within `target_sec`.\n"
        "Preserve core meaning and proper nouns. Do NOT skip or merge IDs.\n"
        'Output ONLY JSON: {"items": [{"id": <int>, "text": "<condensed>"}]}.'
    )
    user_payload = {
        "items": [
            {
                "id": item["id"],
                "target_sec": round(item["slot_sec"] * 0.90, 2),
                "current_sec": round(item["actual_dur"], 2),
                "text": item["subtitle_text"],
            }
            for item in overtime_items
        ]
    }
    resp = ollama_client.chat_json(
        system_prompt=system_prompt,
        user_prompt=json.dumps(user_payload, ensure_ascii=False),
        temperature=0.15,
    )
    ollama_client.unload()

    condensed: dict[int, str] = {}
    for entry in resp.get("items", []):
        if isinstance(entry, dict) and "id" in entry and "text" in entry:
            txt = str(entry["text"]).strip()
            if txt:
                condensed[int(entry["id"])] = txt
    return condensed


def dub_language_segments(
    segments_path: str | Path,
    lang_code: str,
    lang_cfg: LanguageConfig,
    settings: Settings,
    master_duration: float,
    out_dir: str | Path,
    ollama_client: OllamaClient | None = None,
    worker: VoiceRTXWorker | None = None,
    condense_overtime: bool = True,
    scratch_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Synthesize dubbed audio with 3-tier duration self-healing and assemble dub_aligned_<lang>.wav."""
    segments: list[dict[str, Any]] = json.loads(Path(segments_path).read_text(encoding="utf-8"))
    slots = compute_slot_durations(segments, master_duration)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    seg_dir = (Path(scratch_dir) / lang_code) if scratch_dir else (out_path / "segs" / lang_code)
    seg_dir.mkdir(parents=True, exist_ok=True)

    own_worker = worker is None
    active_worker = worker or VoiceRTXWorker(settings.voice_rtx.root, engine=lang_cfg.tts_engine, settings=settings)

    results: list[dict[str, Any]] = []
    overtime_queue: list[dict[str, Any]] = []

    try:
        active_worker.start()
        for seg, slot_sec in zip(segments, slots, strict=True):
            checkpoint()
            sid = int(seg["id"])
            seg_tts = normalize_tts_numbers(seg["tts_text"], lang_code)
            raw_wav = active_worker.synthesize(
                voice=lang_cfg.voice,
                lang=lang_cfg.voice_rtx_lang,
                text=seg_tts,
                mode=lang_cfg.tts_mode,
                speed=lang_cfg.default_speed,
                label=f"{lang_code}_{sid:04d}",
                lang_code=lang_code,
            )
            checkpoint()
            trimmed_wav = seg_dir / f"seg_{sid:04d}_trim.wav"
            actual_dur = trim_silence(raw_wav, trimmed_wav)
            ratio = actual_dur / max(0.2, slot_sec)
            final_wav = trimmed_wav
            speed_applied = 1.0

            if 1.0 < ratio <= 1.25:
                if lang_cfg.tts_engine == "omnivoice":
                    speed_applied = min(1.30, round(ratio * 1.03, 2))
                    raw2 = active_worker.synthesize(
                        voice=lang_cfg.voice,
                        lang=lang_cfg.voice_rtx_lang,
                        text=seg_tts,
                        mode=lang_cfg.tts_mode,
                        speed=speed_applied,
                        label=f"{lang_code}_{sid:04d}_spd",
                        lang_code=lang_code,
                    )
                    checkpoint()
                    actual_dur = trim_silence(raw2, trimmed_wav)
                else:
                    speed_applied = min(1.25, round(ratio * 1.02, 3))
                    stretched = seg_dir / f"seg_{sid:04d}_stretch.wav"
                    actual_dur = time_stretch_wav(trimmed_wav, stretched, speed_applied)
                    final_wav = stretched
            elif ratio > 1.25:
                overtime_queue.append(
                    {
                        "id": sid,
                        "slot_sec": slot_sec,
                        "actual_dur": actual_dur,
                        "subtitle_text": seg["subtitle_text"],
                    }
                )

            results.append(
                {
                    "id": sid,
                    "start_sec": float(seg["start_sec"]),
                    "end_sec": float(seg["end_sec"]),
                    "slot_sec": round(slot_sec, 3),
                    "subtitle_text": seg["subtitle_text"],
                    "tts_text": seg["tts_text"],
                    "wav_path": final_wav,
                    "actual_dur_sec": actual_dur,
                    "speed_applied": speed_applied,
                    "condensed": False,
                }
            )
    finally:
        if own_worker:
            active_worker.stop()

    # Tier 3: Batch-condense overtime lines via Ollama (while VoiceRTX is unloaded!)
    if overtime_queue and condense_overtime and ollama_client is not None:
        if not own_worker:
            active_worker.stop()
        condensed_map = _condense_overtime_batch(overtime_queue, lang_code, lang_cfg, ollama_client)
        if condensed_map:
            active_worker.start()
            try:
                for item in results:
                    checkpoint()
                    sid = item["id"]
                    if sid not in condensed_map:
                        continue
                    new_sub = condensed_map[sid]
                    new_tts = normalize_tts_numbers(
                        apply_pronunciation_map(new_sub, lang_cfg.pronunciation_map),
                        lang_code,
                    )
                    item["subtitle_text"] = new_sub
                    item["tts_text"] = new_tts
                    item["condensed"] = True

                    raw_wav = active_worker.synthesize(
                        voice=lang_cfg.voice,
                        lang=lang_cfg.voice_rtx_lang,
                        text=new_tts,
                        mode=lang_cfg.tts_mode,
                        speed=lang_cfg.default_speed,
                        label=f"{lang_code}_{sid:04d}_cond",
                        lang_code=lang_code,
                    )
                    checkpoint()
                    trimmed_wav = seg_dir / f"seg_{sid:04d}_cond_trim.wav"
                    actual_dur = trim_silence(raw_wav, trimmed_wav)
                    ratio = actual_dur / max(0.2, item["slot_sec"])
                    final_wav = trimmed_wav
                    if ratio > 1.0:
                        tempo = min(1.28, round(ratio * 1.02, 3))
                        stretched = seg_dir / f"seg_{sid:04d}_cond_stretch.wav"
                        actual_dur = time_stretch_wav(trimmed_wav, stretched, tempo)
                        final_wav = stretched
                        item["speed_applied"] = tempo
                    item["wav_path"] = final_wav
                    item["actual_dur_sec"] = actual_dur
            finally:
                if own_worker:
                    active_worker.stop()

    # Assemble 48kHz mono timeline buffer
    total_samples = max(1, int(round(master_duration * _TARGET_SR)))
    timeline = np.zeros(total_samples, dtype=np.float32)
    prev_end_sec = -0.04
    manifest: list[dict[str, Any]] = []

    for item in results:
        checkpoint()
        sid = item["id"]
        wav_48k = seg_dir / f"seg_{sid:04d}_48k.wav"
        samples = _resample_to_48k_mono(Path(item["wav_path"]), wav_48k)
        seg_dur = len(samples) / _TARGET_SR

        placed_start = max(item["start_sec"], prev_end_sec + 0.04)
        if placed_start + seg_dur > master_duration:
            avail = max(0.15, master_duration - placed_start)
            if seg_dur > avail and avail > 0.15:
                tempo = min(1.35, seg_dur / avail)
                clamped_wav = seg_dir / f"seg_{sid:04d}_clamp.wav"
                time_stretch_wav(wav_48k, clamped_wav, tempo)
                samples = _resample_to_48k_mono(clamped_wav, wav_48k)
                seg_dur = len(samples) / _TARGET_SR

        start_idx = min(total_samples, max(0, int(round(placed_start * _TARGET_SR))))
        end_idx = min(total_samples, start_idx + len(samples))
        copy_len = end_idx - start_idx
        if copy_len > 0:
            timeline[start_idx:end_idx] += samples[:copy_len]

        placed_end = start_idx / _TARGET_SR + copy_len / _TARGET_SR
        prev_end_sec = placed_end

        manifest.append(
            {
                "id": sid,
                "orig_start_sec": round(item["start_sec"], 3),
                "orig_end_sec": round(item["end_sec"], 3),
                "placed_start_sec": round(start_idx / _TARGET_SR, 3),
                "placed_end_sec": round(placed_end, 3),
                "actual_dur_sec": round(copy_len / _TARGET_SR, 3),
                "speed_applied": item["speed_applied"],
                "condensed": item["condensed"],
                "subtitle_text": item["subtitle_text"],
                "tts_text": item["tts_text"],
            }
        )

    peak = float(np.max(np.abs(timeline))) if len(timeline) else 0.0
    if peak > 0.99:
        timeline = timeline * (0.98 / peak)

    dub_wav = out_path / f"dub_aligned_{lang_code}.wav"
    manifest_path = out_path / f"dub_manifest_{lang_code}.json"
    sf.write(str(dub_wav), timeline, _TARGET_SR, subtype="PCM_24")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return dub_wav, manifest_path


def dub_multi_language(
    segments_by_lang: dict[str, Path],
    languages: dict[str, LanguageConfig],
    settings: Settings,
    master_duration: float,
    out_dir: str | Path,
    ollama_client: OllamaClient | None = None,
    condense_overtime: bool = True,
    scratch_dir: str | Path | None = None,
) -> dict[str, tuple[Path, Path]]:
    """Group languages by tts_engine (qwen first, then omnivoice) to avoid VRAM thrashing."""
    grouped: dict[str, list[str]] = {"qwen": [], "omnivoice": []}
    for code in segments_by_lang:
        engine = languages[code].tts_engine
        grouped.setdefault(engine, []).append(code)

    outputs: dict[str, tuple[Path, Path]] = {}
    for engine in ("qwen", "omnivoice"):
        codes = grouped.get(engine, [])
        if not codes:
            continue
        with VoiceRTXWorker(settings.voice_rtx.root, engine=engine, settings=settings) as worker:
            for code in codes:
                checkpoint()
                lang_out = Path(out_dir) / code
                outputs[code] = dub_language_segments(
                    segments_path=segments_by_lang[code],
                    lang_code=code,
                    lang_cfg=languages[code],
                    settings=settings,
                    master_duration=master_duration,
                    out_dir=lang_out,
                    ollama_client=ollama_client,
                    worker=worker,
                    condense_overtime=condense_overtime,
                    scratch_dir=scratch_dir,
                )
    return outputs
