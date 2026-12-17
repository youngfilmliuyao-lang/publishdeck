from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from yt_autodub.job_manager import JobManager
from yt_autodub.web_app import create_app
from yt_autodub.resolve_agent import (
    _assert_stems_distinct,
    _copy_export_file,
    _isolate_audio_tracks,
    _native_subtitle_burn_supported,
    _restore_audio_state,
    _select_audio_wav_format,
    _snapshot_audio_state,
)


def _wait_for(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not reached before timeout")


def test_running_job_pause_resume_and_delete(tmp_path: Path) -> None:
    jm = JobManager(lambda: None, lambda: {})
    first = threading.Event()
    proceed = threading.Event()
    resumed = threading.Event()
    finish = threading.Event()

    def task(settings: Any, langs: Any, on_progress: Any) -> None:
        on_progress("stage", "tick0")
        first.set()
        proceed.wait(5)
        on_progress("stage", "tick1")  # pauses here when pause was requested
        resumed.set()
        finish.wait(5)
        for i in range(20):
            on_progress("stage", f"after-resume-{i}")

    rec = jm.submit_task("Ch", "Ep", tmp_path, "fake", [], task)
    assert first.wait(2)
    paused = jm.pause_job(rec.job_id)
    assert paused.status == "pausing"
    proceed.set()
    _wait_for(lambda: jm.get_job(rec.job_id).status == "paused")
    time.sleep(0.05)
    assert not resumed.is_set()

    resumed_rec = jm.resume_job(rec.job_id)
    assert resumed_rec.status == "running"
    assert resumed.wait(2)
    deleting = jm.delete_job(rec.job_id)
    assert deleting.status == "cancelling"
    finish.set()
    _wait_for(lambda: jm.get_job(rec.job_id) is None)
    assert (tmp_path / "Ch" / "Ep" / "job.json").exists()


def test_queued_job_pause_resume_and_delete(tmp_path: Path) -> None:
    jm = JobManager(lambda: None, lambda: {})
    blocker_started = threading.Event()
    release = threading.Event()
    ran_second = threading.Event()

    def blocker(settings: Any, langs: Any, on_progress: Any) -> None:
        on_progress("stage", "blocking")
        blocker_started.set()
        release.wait(5)

    def second(settings: Any, langs: Any, on_progress: Any) -> None:
        ran_second.set()

    first = jm.submit_task("Ch", "Ep1", tmp_path, "fake", [], blocker)
    queued = jm.submit_task("Ch", "Ep2", tmp_path, "fake", [], second)
    assert blocker_started.wait(2)
    assert jm.get_job(queued.job_id).status == "queued"

    assert jm.pause_job(queued.job_id).status == "paused"
    time.sleep(0.1)
    assert jm.get_job(queued.job_id).status == "paused"
    assert jm.resume_job(queued.job_id).status == "queued"
    assert jm.pause_job(queued.job_id).status == "paused"
    removed = jm.delete_job(queued.job_id)
    assert removed.status == "cancelled"
    assert jm.get_job(queued.job_id) is None

    release.set()
    _wait_for(lambda: jm.get_job(first.job_id).status == "completed")
    time.sleep(0.1)
    assert not ran_second.is_set()
    jm.delete_job(first.job_id)  # finished history can be deleted without touching files
    assert jm.get_job(first.job_id) is None


def test_audio_isolation_uses_clip_state_and_restores_exactly(tmp_path: Path) -> None:
    class _Clip:
        def __init__(self, enabled: bool) -> None:
            self.enabled = enabled

        def GetClipEnabled(self) -> bool:
            return self.enabled

        def SetClipEnabled(self, value: bool) -> None:
            self.enabled = value

    class _Timeline:
        def __init__(self) -> None:
            self.track_states = {1: True, 2: True, 3: False}
            self.clips = {
                1: [_Clip(True), _Clip(False)],
                2: [_Clip(True)],
                3: [_Clip(False)],
            }

        def GetTrackCount(self, kind: str) -> int:
            return 3 if kind == "audio" else 0

        def GetIsTrackEnabled(self, kind: str, index: int) -> bool:
            return self.track_states[index]

        def SetTrackEnable(self, kind: str, index: int, value: bool) -> None:
            self.track_states[index] = value

        def GetItemListInTrack(self, kind: str, index: int):
            return list(self.clips[index])

    tl = _Timeline()
    snap = _snapshot_audio_state(tl)
    _isolate_audio_tracks(tl, snap, [1])
    assert tl.track_states == {1: True, 2: False, 3: False}
    assert [c.enabled for c in tl.clips[1]] == [True, False]  # disabled clip stays disabled
    assert [c.enabled for c in tl.clips[2]] == [False]
    assert [c.enabled for c in tl.clips[3]] == [False]

    _isolate_audio_tracks(tl, snap, [2])
    assert tl.track_states == {1: False, 2: True, 3: False}
    assert [c.enabled for c in tl.clips[1]] == [False, False]
    assert [c.enabled for c in tl.clips[2]] == [True]

    _restore_audio_state(tl, snap)
    assert tl.track_states == {1: True, 2: True, 3: False}
    assert [c.enabled for c in tl.clips[1]] == [True, False]
    assert [c.enabled for c in tl.clips[2]] == [True]
    assert [c.enabled for c in tl.clips[3]] == [False]


def test_assert_stems_distinct(tmp_path: Path) -> None:
    vo = tmp_path / "stem_vo.wav"
    me = tmp_path / "stem_me.wav"
    vo.write_bytes(b"\x02" * 5000)
    me.write_bytes(b"\x02" * 5000)
    with pytest.raises(RuntimeError, match="内容完全相同"):
        _assert_stems_distinct(vo, me)
    me.write_bytes(b"\x01" * 5000)
    _assert_stems_distinct(vo, me)
    _assert_stems_distinct(vo, None)
    me.write_bytes(b"\x00" * 5000)
    with pytest.raises(RuntimeError, match="是静音"):
        _assert_stems_distinct(vo, me)


def test_resolve_21_audio_wav_uses_audio_render_settings() -> None:
    class _Resolve21AudioProject:
        def __init__(self) -> None:
            self.settings: list[dict[str, Any]] = []

        def SetRenderSettings(self, value: dict[str, Any]) -> bool:
            self.settings.append(dict(value))
            return True

        def GetAudioRenderFormats(self) -> dict[str, str]:
            return {"FLAC": "flac", "MP3": "mp3", "Wave": "wav"}

        def GetAudioRenderCodecs(self, ext: str) -> dict[str, str]:
            return {"Linear PCM": "lpcm"} if ext == "wav" else {}

        def SetCurrentRenderFormatAndCodec(self, fmt: str, codec: str) -> bool:
            # Resolve 21.2.1 returns False here after a video format was selected.
            return False

    project = _Resolve21AudioProject()
    codec = _select_audio_wav_format(project)
    assert codec == "lpcm"
    assert project.settings[-1]["AudioFormat"] == "wav"
    assert project.settings[-1]["AudioCodec"] == "lpcm"


@pytest.mark.parametrize(
    ("version", "expected"),
    [("21.2.1.7", False), ("21.2.2.9", True), ("21.3.0.1", True), ("", False)],
)
def test_native_subtitle_burn_version_gate(version: str, expected: bool) -> None:
    assert _native_subtitle_burn_supported(version) is expected


def test_export_copy_does_not_touch_smb_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    src = tmp_path / "staged.mp4"
    dst = tmp_path / "inputs" / "master_video.mp4"
    dst.parent.mkdir()
    dst.write_bytes(b"old")
    src.write_bytes(b"new-video-bytes")

    def _deny_copystat(*args: Any, **kwargs: Any) -> None:
        raise PermissionError(13, "Permission denied", str(dst))

    # This is the exact SMB failure mode: chmod/utime fails after bytes were written.
    monkeypatch.setattr(shutil, "copystat", _deny_copystat)
    _copy_export_file(src, dst)
    assert dst.read_bytes() == b"new-video-bytes"


def test_job_control_http_endpoints(tmp_path: Path) -> None:
    jm = JobManager(lambda: None, lambda: {})
    app = create_app(settings_path="config/settings.yaml", languages_path="config/languages.yaml", job_manager=jm)
    client = TestClient(app)
    started = threading.Event()
    release = threading.Event()

    def task(settings: Any, langs: Any, on_progress: Any) -> None:
        on_progress("stage", "tick0")
        started.set()
        release.wait(5)
        on_progress("stage", "tick1")

    rec = jm.submit_task("Ch", "Ep", tmp_path, "fake", [], task)
    assert started.wait(2)
    r_pause = client.post(f"/api/jobs/{rec.job_id}/pause")
    assert r_pause.status_code == 200 and r_pause.json()["status"] == "pausing"
    release.set()
    _wait_for(lambda: jm.get_job(rec.job_id).status == "paused")
    r_resume = client.post(f"/api/jobs/{rec.job_id}/resume")
    assert r_resume.status_code == 200 and r_resume.json()["status"] == "running"
    _wait_for(lambda: jm.get_job(rec.job_id).status == "completed")
    r_delete = client.delete(f"/api/jobs/{rec.job_id}")
    assert r_delete.status_code == 200 and r_delete.json()["ok"] is True
    assert client.get(f"/api/jobs/{rec.job_id}").status_code == 404
    assert client.post("/api/jobs/missing/pause").status_code == 404
