from __future__ import annotations

import json
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from yt_autodub.config import LanguageConfig, Settings, resolve_episode_dir
from yt_autodub.pipeline import EpisodeJobSpec, execute_episode_pipeline


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobRecord(BaseModel):
    job_id: str
    task_type: str = "full_pipeline"
    channel: str
    episode: str
    output_root: str
    episode_dir: str
    source_lang: str
    targets: list[str]
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    stage: str = "queued"
    message: str = "Waiting in GPU queue"
    created_at: str = Field(default_factory=_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    submitted_by: str = "local"
    logs: list[str] = Field(default_factory=list)
    error: str | None = None


PipelineRunner = Callable[[EpisodeJobSpec, Settings, dict[str, LanguageConfig], Callable[[str, str], None]], dict[str, Any]]


class JobManager:
    """Single-GPU FIFO job queue so multiple LAN clients never collide on RTX 4090 VRAM."""

    def __init__(
        self,
        settings_loader: Callable[[], Settings],
        languages_loader: Callable[[], dict[str, LanguageConfig]],
        runner: PipelineRunner | None = None,
    ) -> None:
        self._settings_loader = settings_loader
        self._languages_loader = languages_loader
        self._runner: PipelineRunner = runner or execute_episode_pipeline
        self._queue: queue.Queue[tuple[str, EpisodeJobSpec | None, Callable[[Settings, dict[str, LanguageConfig], Callable[[str, str], None]], Any] | None]] = queue.Queue()
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.RLock()
        self._worker = threading.Thread(target=self._loop, daemon=True, name="yt-autodub-gpu-worker")
        self._worker.start()

    def submit(
        self,
        channel: str,
        episode: str,
        output_root: str | Path,
        spec: EpisodeJobSpec,
        submitted_by: str = "local",
    ) -> JobRecord:
        ep_dir = resolve_episode_dir(output_root, channel, episode)
        ep_dir.mkdir(parents=True, exist_ok=True)
        spec.episode_dir = ep_dir

        job_id = uuid.uuid4().hex[:10]
        rec = JobRecord(
            job_id=job_id,
            task_type="full_pipeline",
            channel=ep_dir.parent.name,
            episode=ep_dir.name,
            output_root=str(Path(output_root).resolve()),
            episode_dir=str(ep_dir),
            source_lang=spec.source_lang,
            targets=list(spec.targets),
            submitted_by=submitted_by,
            logs=[f"[{_now_iso()}] Queued by {submitted_by} -> {ep_dir}"],
        )
        with self._lock:
            self._jobs[job_id] = rec
            self._persist(rec)
        self._queue.put((job_id, spec, None))
        return rec

    def submit_task(
        self,
        channel: str,
        episode: str,
        output_root: str | Path,
        task_type: str,
        targets: list[str],
        fn: Callable[[Settings, dict[str, LanguageConfig], Callable[[str, str], None]], Any],
        source_lang: str = "zh",
        submitted_by: str = "local",
    ) -> JobRecord:
        ep_dir = resolve_episode_dir(output_root, channel, episode)
        ep_dir.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex[:10]
        rec = JobRecord(
            job_id=job_id,
            task_type=task_type,
            channel=ep_dir.parent.name,
            episode=ep_dir.name,
            output_root=str(Path(output_root).resolve()),
            episode_dir=str(ep_dir),
            source_lang=source_lang,
            targets=list(targets),
            submitted_by=submitted_by,
            logs=[f"[{_now_iso()}] Queued [{task_type}] by {submitted_by} -> {ep_dir}"],
        )
        with self._lock:
            self._jobs[job_id] = rec
            self._persist(rec)
        self._queue.put((job_id, None, fn))
        return rec

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _persist(self, rec: JobRecord) -> None:
        p = Path(rec.episode_dir) / "job.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    def _loop(self) -> None:
        while True:
            job_id, spec, custom_fn = self._queue.get()
            try:
                with self._lock:
                    rec = self._jobs[job_id]
                    rec.status = "running"
                    rec.stage = "starting"
                    rec.started_at = _now_iso()
                    rec.message = f"Starting {rec.task_type}"
                    rec.logs.append(f"[{rec.started_at}] Started")
                    self._persist(rec)

                def _on_progress(stage: str, msg: str) -> None:
                    with self._lock:
                        r = self._jobs[job_id]
                        r.stage = stage
                        r.message = msg
                        r.logs.append(f"[{_now_iso()}] [{stage}] {msg}")
                        self._persist(r)

                settings = self._settings_loader()
                langs = self._languages_loader()
                if custom_fn is not None:
                    custom_fn(settings, langs, _on_progress)
                else:
                    assert spec is not None
                    self._runner(spec, settings, langs, _on_progress)

                with self._lock:
                    rec = self._jobs[job_id]
                    rec.status = "completed"
                    rec.stage = "completed"
                    rec.finished_at = _now_iso()
                    rec.message = "Completed"
                    rec.logs.append(f"[{rec.finished_at}] Completed")
                    self._persist(rec)
            except Exception as exc:
                with self._lock:
                    rec = self._jobs[job_id]
                    rec.status = "failed"
                    rec.stage = "failed"
                    rec.finished_at = _now_iso()
                    rec.error = str(exc)
                    rec.message = f"Failed: {exc}"
                    rec.logs.append(f"[{rec.finished_at}] ERROR: {exc}")
                    self._persist(rec)
            finally:
                self._queue.task_done()


def scan_channels(output_root: str | Path) -> list[dict[str, Any]]:
    root = Path(output_root)
    if not root.exists():
        return []
    channels: list[dict[str, Any]] = []
    for ch_dir in sorted(root.iterdir()):
        if not ch_dir.is_dir() or ch_dir.name.startswith(("#", ".", "@")):
            continue
        episodes: list[dict[str, Any]] = []
        for ep_dir in sorted(ch_dir.iterdir()):
            if not ep_dir.is_dir() or ep_dir.name.startswith(("#", ".", "@")):
                continue
            job_file = ep_dir / "job.json"
            job_data = json.loads(job_file.read_text(encoding="utf-8")) if job_file.exists() else {}
            langs_found = [
                d.name
                for d in sorted(ep_dir.iterdir())
                if d.is_dir() and d.name != "inputs" and any((d / f).exists() for f in (f"final_{d.name}.mp4", f"thumb_{d.name}.png", f"meta_yt_{d.name}.json", f"final_{d.name}.srt"))
            ]
            has_board = (ep_dir / "review_board.html").exists()
            has_inputs = (ep_dir / "inputs").is_dir()
            linked_vid = None
            meta_file = ep_dir / "episode_meta.json"
            if meta_file.exists():
                try:
                    linked_vid = (json.loads(meta_file.read_text(encoding="utf-8")) or {}).get("video_id") or None
                except Exception:
                    linked_vid = None
            if not langs_found and not job_data and not has_board and not has_inputs:
                continue
            episodes.append(
                {
                    "episode": ep_dir.name,
                    "episode_dir": str(ep_dir),
                    "languages": langs_found,
                    "has_review_board": has_board,
                    "has_inputs": has_inputs,
                    "video_id": linked_vid,
                    "status": job_data.get(
                        "status",
                        "ready" if langs_found else ("inputs_only" if has_inputs else "unknown"),
                    ),
                    "updated_at": job_data.get("finished_at") or job_data.get("created_at"),
                }
            )
        if episodes:
            channels.append({"channel": ch_dir.name, "episodes": episodes})
    return channels
