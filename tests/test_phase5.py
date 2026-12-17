from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from yt_autodub.audio_mixer import mix_audio_tracks, probe_duration
from yt_autodub.config import (
    YouTubeConfig,
    load_languages,
    load_settings,
    resolve_episode_dir,
    sanitize_segment,
    save_settings,
)
from yt_autodub.job_manager import JobManager, scan_channels
from yt_autodub.resolve_bridge import export_current_timeline_to_episode, inspect_current_timeline
from yt_autodub.tts_dubber import dub_language_segments
from yt_autodub.web_app import create_app
from yt_autodub.youtube_sync import create_local_channel, sync_channel_episodes


def test_sanitize_and_scan_ignores_recycle(tmp_path: Path) -> None:
    assert sanitize_segment("科技频道:EP01?") == "科技频道_EP01_"
    ep = resolve_episode_dir(tmp_path, "科技频道", "EP001 京都")
    assert ep == (tmp_path / "科技频道" / "EP001 京都").resolve()
    with pytest.raises(ValueError):
        sanitize_segment("..")

    (tmp_path / "#recycle" / "EP01").mkdir(parents=True)
    (tmp_path / ".hidden" / "EP01").mkdir(parents=True)
    (tmp_path / "RealChannel" / "EP01" / "en").mkdir(parents=True)
    (tmp_path / "RealChannel" / "EP01" / "en" / "final_en.mp4").write_bytes(b"mp4")

    channels = scan_channels(tmp_path)
    assert [c["channel"] for c in channels] == ["RealChannel"]


def test_mix_with_me_wav_and_scratch_dir(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr * 2) / sr
    dub = tmp_path / "dub.wav"
    me = tmp_path / "stem_me.wav"
    sf.write(str(dub), (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)
    sf.write(str(me), (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)

    out_mix = mix_audio_tracks(dub, tmp_path / "mix.wav", master_duration=2.0, me_wav=me)
    assert abs(probe_duration(out_mix) - 2.0) < 0.05

    settings = load_settings("config/settings.yaml")
    langs = load_languages("config/languages.yaml")
    seg_file = tmp_path / "segs.json"
    seg_file.write_text(
        json.dumps([{"id": 1, "start_sec": 0.0, "end_sec": 1.5, "duration_sec": 1.5, "subtitle_text": "hi", "tts_text": "hi"}]),
        encoding="utf-8",
    )

    class _FakeWorker:
        def start(self) -> None: pass
        def stop(self) -> None: pass
        def synthesize(self, **kwargs) -> Path:
            p = tmp_path / "raw.wav"
            sf.write(str(p), (0.2 * np.sin(2 * np.pi * 440 * np.arange(24000) / 24000)).astype(np.float32), 24000)
            return p

    scratch = tmp_path / "local_cache"
    out_ep = tmp_path / "nas_ep" / "en"
    dub_wav, _ = dub_language_segments(seg_file, "en", langs.languages["en"], settings, 2.0, out_ep, worker=_FakeWorker(), scratch_dir=scratch)  # type: ignore[arg-type]
    assert dub_wav.exists()
    assert (scratch / "en").exists()
    assert not (out_ep / "segs").exists()


def test_resolve_bridge_mocked_live_export(tmp_path: Path) -> None:
    class _FakeClip:
        def __init__(self, track: int, label: str, enabled: bool = True):
            self.track = track
            self.label = label
            self.enabled = enabled

        def GetClipEnabled(self): return self.enabled

        def SetClipEnabled(self, value):
            self.enabled = bool(value)
            return True

    class _FakeTimeline:
        def __init__(self):
            self.states = {1: True, 2: True}
            self.clips = {1: [_FakeClip(1, "vo")], 2: [_FakeClip(2, "me")]}

        def GetName(self): return "MainEdit"
        def GetSetting(self, k): return "30"
        def GetStartFrame(self): return 0
        def GetEndFrame(self): return 300
        def GetMarkers(self): return {0: {"name": "Intro"}}
        def GetTrackCount(self, t): return 2 if t == "audio" else 1
        def GetTrackName(self, t, i): return "VO_Main" if i == 1 else "BGM_SFX"
        def GetIsTrackEnabled(self, t, i): return self.states[i]
        def SetTrackEnable(self, t, i, v): self.states[i] = v
        def GetItemListInTrack(self, t, i): return list(self.clips.get(i, [])) if t == "audio" else []
        def Export(self, path, et, es):
            Path(path).write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
            return True

    tl = _FakeTimeline()

    class _FakeProject:
        def __init__(self): self.renders = []; self.cur = {}
        def GetName(self): return "MyProject"
        def GetCurrentTimeline(self): return tl
        def SetCurrentRenderFormatAndCodec(self, fmt, codec): pass
        def SetRenderSettings(self, d): self.cur = d
        def AddRenderJob(self): return "job1"
        def StartRendering(self, ids):
            td = Path(self.cur["TargetDir"])
            name = self.cur["CustomName"]
            ext = "mp4" if self.cur.get("ExportVideo") else "wav"
            active = []
            for i in range(1, tl.GetTrackCount("audio") + 1):
                if tl.GetIsTrackEnabled("audio", i):
                    active += [c.label for c in tl.GetItemListInTrack("audio", i) if c.GetClipEnabled()]
            self.renders.append({"name": name, "settings": dict(self.cur), "active": active})
            # Simulate Resolve: only clips that are enabled on enabled tracks reach the file.
            (td / f"{name}.{ext}").write_bytes(("rendered:" + name + ":" + ",".join(active)).encode() * 1000)
        def IsRenderingInProgress(self): return False

    class _FakeResolve:
        EXPORT_SRT = 1
        EXPORT_NONE = 0

    project = _FakeProject()
    info = inspect_current_timeline(resolve=_FakeResolve(), project=project)
    assert info["audio_tracks"][0]["role"] == "vo"
    assert info["audio_tracks"][1]["role"] == "me"

    res = export_current_timeline_to_episode(
        inputs_dir=tmp_path / "inputs",
        cache_root=tmp_path / "cache",
        vo_tracks=[1],
        me_tracks=[2],
        resolve=_FakeResolve(),
        project=project,
    )
    assert (tmp_path / "inputs" / "master_video.mp4").exists()
    assert (tmp_path / "inputs" / "stem_vo.wav").exists()
    assert (tmp_path / "inputs" / "stem_me.wav").exists()
    assert (tmp_path / "inputs" / "source.srt").exists()
    assert tl.states == {1: True, 2: True}
    assert all(c.enabled for clips in tl.clips.values() for c in clips)
    assert res["timeline_name"] == "MainEdit"
    assert res["video_audio"] is False and res["video_burn_subs"] is False
    by_name = {r["name"]: r for r in project.renders}
    assert by_name["master_video"]["active"] == ["vo", "me"]
    assert by_name["stem_vo"]["active"] == ["vo"]
    assert by_name["stem_me"]["active"] == ["me"]
    assert by_name["master_video"]["settings"]["ExportAudio"] is False
    assert by_name["master_video"]["settings"]["ExportSubtitle"] is False

    # Opt-in master audio + burned subtitles are forwarded to Resolve's render settings.
    res2 = export_current_timeline_to_episode(
        inputs_dir=tmp_path / "inputs2",
        cache_root=tmp_path / "cache",
        vo_tracks=[1],
        me_tracks=[2],
        export_srt=False,
        video_audio=True,
        video_burn_subs=True,
        resolve=_FakeResolve(),
        project=project,
    )
    master2 = [r for r in project.renders if r["name"] == "master_video"][-1]
    assert master2["settings"]["ExportAudio"] is True
    # Resolve 21.2.1 ignores native BurnIn, so the server burns subtitles with FFmpeg after export.
    assert master2["settings"]["ExportSubtitle"] is False
    assert "SubtitleFormat" not in master2["settings"]
    assert res2["video_audio"] is True and res2["video_burn_subs"] is True
    assert tl.states == {1: True, 2: True}


def test_youtube_workspace_and_web_v2_api(tmp_path: Path) -> None:
    out_root = tmp_path / "nas_publish"
    cache_root = tmp_path / "ssd_cache"
    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    s.paths.output_root = str(out_root)
    s.paths.cache_root = str(cache_root)
    save_settings(s, settings_file)

    ch = create_local_channel("ABCineTech", out_root)
    assert ch["folder_name"] == "ABCineTech"

    class _FakeYT:
        def channels(self):
            class _C:
                def list(self, **kw):
                    class _E:
                        def execute(self):
                            return {"items": [{"snippet": {"title": "ABCineTech"}, "contentDetails": {"relatedPlaylists": {"uploads": "UU123"}}}]}
                    return _E()
            return _C()
        def playlistItems(self):
            class _P:
                def list(self, **kw):
                    class _E:
                        def execute(self):
                            return {"items": [{"contentDetails": {"videoId": "dQw4w9WgXcQ"}, "snippet": {"title": "Ep 1", "publishedAt": "2026-12-16T00:00:00Z"}}]}
                    return _E()
            return _P()

    eps = sync_channel_episodes(ch["channel_id"], YouTubeConfig(), out_root, youtube=_FakeYT())
    assert len(eps) == 1

    def _fake_runner(spec, settings, langs, on_progress):
        on_progress("translating", "mocked")
        for code in spec.targets:
            ld = spec.episode_dir / code
            ld.mkdir(parents=True, exist_ok=True)
            (ld / f"final_{code}.mp4").write_bytes(b"0123456789abcdefghij")
        (spec.episode_dir / "review_board.html").write_text("<html>board</html>", encoding="utf-8")
        return {"ok": True}

    jm = JobManager(
        settings_loader=lambda: load_settings(settings_file),
        languages_loader=lambda: load_languages("config/languages.yaml").languages,
        runner=_fake_runner,
    )
    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml", job_manager=jm)
    client = TestClient(app)

    assert client.get("/api/config").json()["cache_root"] == str(cache_root)
    assert client.post("/api/paths/test", json={"path": str(tmp_path)}).json()["writable"] is True

    prep = client.post("/api/episodes/prepare", json={"channel_folder": "ABCineTech", "mode": "new", "episode_name": "EP01"}).json()
    assert prep["episode_folder"] == "EP01"

    (out_root / "ABCineTech" / "EP01" / "inputs" / "source_meta.json").write_text(
        json.dumps({"title": "Demo Title", "description": "Demo Desc", "tags": ["t1", "t2"]}),
        encoding="utf-8",
    )
    prep2 = client.post("/api/episodes/prepare", json={"channel_folder": "ABCineTech", "mode": "new", "episode_name": "EP01"}).json()
    assert prep2["source_meta"]["title"] == "Demo Title"

    up = client.post(
        "/api/episodes/upload-inputs",
        data={"channel_folder": "ABCineTech", "episode_folder": "EP01"},
        files={
            "source_srt": ("s.srt", b"1\n00:00:00,000 --> 00:00:02,000\nhi\n", "text/plain"),
            "master_video": ("v.mp4", b"fake-mp4", "video/mp4"),
        },
    )
    assert up.status_code == 200
    assert up.json()["inputs"]["source_srt"] is True

    run = client.post("/api/episodes/run", json={"channel_folder": "ABCineTech", "episode_folder": "EP01", "targets": ["en"]})
    assert run.status_code == 202
    jid = run.json()["job_id"]
    for _ in range(30):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] == "completed":
            break
        time.sleep(0.05)
    assert j["status"] == "completed"

    r_range = client.get("/review/ABCineTech/EP01/en/final_en.mp4", headers={"Range": "bytes=0-9"})
    assert r_range.status_code == 206
    assert r_range.content == b"0123456789"


def test_upload_youtube_oauth_secret(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    s.youtube.client_secret_path = str(tmp_path / "youtube_client_secret.json")
    save_settings(s, settings_file)

    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)
    assert client.get("/api/config").json()["youtube_secret_exists"] is False

    bad_web = client.post(
        "/api/youtube/upload-secret",
        files={"file": ("client_secret_web.json", json.dumps({"web": {"client_id": "x"}}).encode(), "application/json")},
    )
    assert bad_web.status_code == 400

    good = client.post(
        "/api/youtube/upload-secret",
        files={
            "file": (
                "client_secret_123456.apps.googleusercontent.com.json",
                json.dumps({"installed": {"client_id": "cid-123", "client_secret": "sec-456"}}).encode(),
                "application/json",
            )
        },
    )
    assert good.status_code == 200
    assert good.json()["ok"] is True
    assert client.get("/api/config").json()["youtube_secret_exists"] is True


def test_extract_thumb_copy_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yt_autodub.web_app as wa

    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    out_root = tmp_path / "nas"
    s.paths.output_root = str(out_root)
    save_settings(s, settings_file)

    inputs = out_root / "ChanA" / "EP01" / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "thumb_ref.jpg").write_bytes(b"fake-jpg")

    monkeypatch.setattr(wa, "extract_thumbnail_text", lambda img, tmpl, client: {"badge": "NEW", "headline": "TEST", "subtext": "SUB"})

    class _DummyClient:
        def __init__(self, cfg): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def unload(self): pass

    monkeypatch.setattr(wa, "OllamaClient", _DummyClient)

    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)
    r = client.post("/api/episodes/extract-thumb-copy", json={"channel_folder": "ChanA", "episode_folder": "EP01"})
    assert r.status_code == 200
    assert r.json()["thumb_copy"]["headline"] == "TEST"
    assert (inputs / "thumb_copy.json").exists()


def test_llm_gemini_client_and_tts_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from yt_autodub.config import LLMConfig, save_languages
    from yt_autodub.ollama_client import OllamaClient
    from yt_autodub.tts_catalog import build_language_config, detect_qwen_tts_languages

    # 1. Qwen3-TTS 10-language detection & validation
    qwen_langs = detect_qwen_tts_languages(r"D:\VoiceRTX")
    assert "german" in qwen_langs and "french" in qwen_langs
    with pytest.raises(ValueError):
        build_language_config("th", tts_engine="qwen")
    th_cfg = build_language_config("th", tts_engine="omnivoice")
    assert th_cfg.tts_engine == "omnivoice"
    de_cfg = build_language_config("de", tts_engine="qwen")
    assert de_cfg.tts_engine == "qwen"

    # 2. Gemini / OpenAI-compatible client mode
    captured: dict = {}

    def _fake_post(self, url, json=None, **kw):
        captured["url"] = url
        captured["json"] = json
        captured["auth"] = self.headers.get("Authorization")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}}]},
            request=httpx.Request("POST", "https://example.com" + url),
        )

    with monkeypatch.context() as mp:
        mp.setattr(httpx.Client, "post", _fake_post)
        with OllamaClient(LLMConfig(provider="gemini", model="gemini-3.1-flash-lite"), api_key="test-key") as c:
            res = c.chat_json("sys", "usr", images=["YWJj"])
            c.unload()  # no-op for gemini
    assert res == {"ok": True}
    assert captured["url"] == "/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert captured["json"]["response_format"] == {"type": "json_object"}
    assert captured["json"]["messages"][1]["content"][1]["type"] == "image_url"

    # 3. Web API LLM & language management
    settings_file = tmp_path / "settings.yaml"
    langs_file = tmp_path / "languages.yaml"
    s = load_settings("config/settings.yaml")
    s.ollama.model = "qwen3.5:27b"
    save_settings(s, settings_file)
    save_languages(load_languages("config/languages.yaml"), langs_file)

    app = create_app(settings_path=settings_file, languages_path=langs_file)
    client = TestClient(app)
    assert client.post("/api/languages", json={"code": "th", "tts_engine": "omnivoice", "voice": "ruina"}).status_code == 200
    assert "th" in client.get("/api/languages/catalog").json()["configured"]
    assert client.delete("/api/languages/th").status_code == 200
    assert "th" not in client.get("/api/languages/catalog").json()["configured"]


def test_edit_thumbnail_gemini_mocked(tmp_path: Path) -> None:
    import base64
    import io
    import httpx
    from PIL import Image
    from yt_autodub.thumbnail_localizer import edit_thumbnail_gemini

    langs = load_languages("config/languages.yaml").languages
    src_img = tmp_path / "src.jpg"
    Image.new("RGB", (640, 360), (10, 20, 30)).save(src_img, format="JPEG")

    # Passthrough when target == source
    out_same = edit_thumbnail_gemini(src_img, "zh", "zh", langs["en"], tmp_path / "same.png", api_key="")
    assert out_same.exists()
    with Image.open(out_same) as im:
        assert im.size == (1280, 720)

    # Mocked Gemini image edit response (skips thought=True part)
    buf_thought = io.BytesIO()
    Image.new("RGB", (320, 180), (255, 0, 0)).save(buf_thought, format="PNG")
    buf_final = io.BytesIO()
    Image.new("RGB", (1280, 720), (0, 255, 0)).save(buf_final, format="PNG")

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "gem-key"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "draft", "thought": True},
                                {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(buf_thought.getvalue()).decode()}, "thought": True},
                                {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(buf_final.getvalue()).decode()}},
                            ]
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as hc:
        out_en = edit_thumbnail_gemini(src_img, "zh", "en", langs["en"], tmp_path / "en.png", api_key="gem-key", http_client=hc)
    assert out_en.exists()
    with Image.open(out_en) as im:
        assert im.size == (1280, 720)
        assert im.getpixel((10, 10)) == (0, 255, 0)


def test_pipeline_incremental_skip_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yt_autodub.pipeline as pl
    from yt_autodub.pipeline import EpisodeJobSpec, execute_episode_pipeline, inspect_episode_language_status

    ep_dir = tmp_path / "ep"
    (ep_dir / "inputs").mkdir(parents=True)
    srt_p = ep_dir / "inputs" / "source.srt"
    srt_p.write_text("1\n00:00:00,000 --> 00:00:02,000\nhi\n", encoding="utf-8")
    vid_p = ep_dir / "inputs" / "master_video.mp4"
    vid_p.write_bytes(b"mp4")

    # Pre-populate completed 'en'
    en_dir = ep_dir / "en"
    en_dir.mkdir(parents=True)
    (en_dir / "segments_en.json").write_text("[]", encoding="utf-8")
    (en_dir / "dub_aligned_en.wav").write_bytes(b"wav")
    (en_dir / "dub_manifest_en.json").write_text("[]", encoding="utf-8")
    (en_dir / "final_en.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nen\n", encoding="utf-8")
    (en_dir / "final_en.vtt").write_text("WEBVTT\n", encoding="utf-8")
    (en_dir / "final_en.mp4").write_bytes(b"keep-en-mp4")

    st = inspect_episode_language_status(ep_dir)
    assert st["en"]["completed"] is True
    assert st["en"]["has_bgm_sfx"] is False

    # Simulate mix_meta_en.json with has_bgm_sfx=True
    (en_dir / "mix_meta_en.json").write_text(json.dumps({"has_bgm_sfx": True}), encoding="utf-8")
    assert inspect_episode_language_status(ep_dir)["en"]["has_bgm_sfx"] is True

    called_langs: list[str] = []
    monkeypatch.setattr(pl, "probe_duration", lambda p: 2.0)
    monkeypatch.setattr(pl, "translate_srt_file", lambda **kw: (called_langs.append(kw["target_lang_code"]), kw["out_dir"] / f"segments_{kw['target_lang_code']}.json")[1:] and (None, kw["out_dir"] / f"segments_{kw['target_lang_code']}.json"))

    def _fake_dub(segments_by_lang, **kw):
        return {c: (ep_dir / c / f"dub_aligned_{c}.wav", ep_dir / c / f"dub_manifest_{c}.json") for c in segments_by_lang}

    monkeypatch.setattr(pl, "dub_multi_language", _fake_dub)
    monkeypatch.setattr(pl, "regenerate_subtitles", lambda **kw: ((kw["out_dir"] / f"final_{kw['lang_code']}.srt").write_text("srt", encoding="utf-8"), (kw["out_dir"] / f"final_{kw['lang_code']}.vtt").write_text("vtt", encoding="utf-8")))
    monkeypatch.setattr(pl, "mix_audio_tracks", lambda **kw: kw["out_wav"])
    monkeypatch.setattr(pl, "mux_video_audio", lambda **kw: kw["out_mp4"].write_bytes(b"new-mp4"))
    monkeypatch.setattr(pl, "build_review_board", lambda *a, **kw: ep_dir / "review_board.html")

    s = load_settings("config/settings.yaml")
    s.paths.cache_root = str(tmp_path / "cache")
    langs = load_languages("config/languages.yaml").languages

    spec = EpisodeJobSpec(episode_dir=ep_dir, source_srt=srt_p, master_video=vid_p, targets=["en", "ja"], skip_existing=True)
    execute_episode_pipeline(spec, s, langs)
    assert called_langs == ["ja"]
    assert (en_dir / "final_en.mp4").read_bytes() == b"keep-en-mp4"
    assert (ep_dir / "ja" / "final_ja.mp4").read_bytes() == b"new-mp4"


def test_web_thumbnail_config_and_standalone_generate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image
    import yt_autodub.pipeline as pl

    out_root = tmp_path / "nas"
    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    s.paths.output_root = str(out_root)
    s.paths.cache_root = str(tmp_path / "cache")
    save_settings(s, settings_file)

    ep_dir = out_root / "DemoCh" / "EP01"
    (ep_dir / "inputs").mkdir(parents=True)
    Image.new("RGB", (640, 360), (20, 30, 40)).save(ep_dir / "inputs" / "thumb_ref.jpg", format="JPEG")
    (ep_dir / "en").mkdir(parents=True)
    (ep_dir / "en" / "final_en.mp4").write_bytes(b"mp4")

    monkeypatch.setattr(pl, "edit_thumbnail_gemini", lambda **kw: (Image.new("RGB", (1280, 720), (0, 128, 255)).save(kw["out_png"], format="PNG"), kw["out_png"])[1])

    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)

    r_cfg = client.post("/api/config/thumbnail", json={"mode": "gemini_edit", "gemini_image_model": "gemini-3.1-flash-image-preview", "image_size": "2K"})
    assert r_cfg.status_code == 200
    assert client.get("/api/config").json()["thumbnail"]["image_size"] == "2K"

    r_gen = client.post("/api/episodes/generate-thumbnails", json={"channel_folder": "DemoCh", "episode_folder": "EP01", "targets": ["en", "ja"], "force": True})
    assert r_gen.status_code == 202
    assert r_gen.json()["task_type"] == "thumbnails"
    jid = r_gen.json()["job_id"]
    for _ in range(30):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] == "completed":
            break
        time.sleep(0.05)
    assert j["status"] == "completed"
    assert (ep_dir / "en" / "thumb_en.png").exists()
    assert (ep_dir / "ja" / "thumb_ja.png").exists()
    assert (ep_dir / "review_board.html").exists()


def test_voice_manager_and_api(tmp_path: Path) -> None:
    from yt_autodub.voice_manager import add_voice, delete_voice, list_voices, update_voice_transcript

    vdir = tmp_path / "voices"
    src_wav = tmp_path / "raw_sample.wav"
    sr = 44100
    t = np.arange(int(sr * 2.5)) / sr
    sf.write(str(src_wav), (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)

    added = add_voice(vdir, "neil_test", src_wav, transcript="你好世界", trim_start=0.2, trim_end=2.2)
    assert added["name"] == "neil_test"
    assert added["sample_rate"] == 24000
    assert 1.5 <= added["duration_sec"] <= 2.1
    assert added["supports_icl"] is True

    listed = list_voices(vdir)
    assert len(listed) == 1 and listed[0]["name"] == "neil_test"

    updated = update_voice_transcript(vdir, "neil_test", "更新后的逐字稿")
    assert updated["transcript"] == "更新后的逐字稿"

    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    s.models.voices_dir = str(vdir)
    save_settings(s, settings_file)
    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)
    assert client.get("/api/voices").json()["voices"][0]["name"] == "neil_test"
    assert client.get("/api/voices/neil_test/audio").status_code == 200
    assert client.delete("/api/voices/neil_test").status_code == 200
    assert list_voices(vdir) == []


def test_runtime_paths_and_vocal_separator_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yt_autodub.vocal_separator as vs
    from yt_autodub.config import resolve_runtime_paths

    # load_settings fallback to settings.example.yaml
    (tmp_path / "settings.example.yaml").write_text(Path("config/settings.example.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    s_fallback = load_settings(tmp_path / "settings.yaml")
    assert s_fallback.models.models_root == r"D:\PublishDeckModels"

    s = load_settings("config/settings.yaml")
    s.models.models_root = str(tmp_path / "CustomModels")
    (tmp_path / "CustomModels" / "qwen3_tts").mkdir(parents=True)
    (tmp_path / "CustomModels" / "qwen3_tts" / "config.json").write_text("{}", encoding="utf-8")
    rt = resolve_runtime_paths(s)
    assert rt["qwen_model_dir"] == tmp_path / "CustomModels" / "qwen3_tts"

    # Mocked /api/episodes/separate-vocals
    out_root = tmp_path / "nas"
    settings_file = tmp_path / "settings.yaml"
    s.paths.output_root = str(out_root)
    save_settings(s, settings_file)
    inp = out_root / "Ch" / "Ep1" / "inputs"
    inp.mkdir(parents=True)
    (inp / "master_video.mp4").write_bytes(b"mp4")

    def _fake_sep(src, out_vo, out_me, settings, model_name=None, work_dir=None):
        Path(out_vo).write_bytes(b"vo")
        Path(out_me).write_bytes(b"me")
        return Path(out_vo), Path(out_me)

    monkeypatch.setattr("yt_autodub.web_app.separate_vocals_and_bgm", _fake_sep)
    monkeypatch.setattr("yt_autodub.web_app.remix_episode_audio", lambda ep_dir, targets, settings, on_progress=None: ((ep_dir / "en" / "final_mix_en.wav").write_bytes(b"mix"), {"remixed": ["en"]})[1])
    (out_root / "Ch" / "Ep1" / "en").mkdir(parents=True)
    (out_root / "Ch" / "Ep1" / "en" / "dub_aligned_en.wav").write_bytes(b"dub")

    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)
    res = client.post("/api/episodes/separate-vocals", json={"channel_folder": "Ch", "episode_folder": "Ep1"})
    assert res.status_code == 202
    assert res.json()["task_type"] == "separate_vocals"
    jid1 = res.json()["job_id"]
    for _ in range(30):
        j1 = client.get(f"/api/jobs/{jid1}").json()
        if j1["status"] == "completed":
            break
        time.sleep(0.05)
    assert j1["status"] == "completed"
    assert (inp / "stem_vo.wav").exists()
    assert (inp / "stem_me.wav").exists()

    res2 = client.post("/api/episodes/remix-audio", json={"channel_folder": "Ch", "episode_folder": "Ep1", "targets": ["en"]})
    assert res2.status_code == 202
    assert res2.json()["task_type"] == "remix_audio"
    jid2 = res2.json()["job_id"]
    for _ in range(30):
        j2 = client.get(f"/api/jobs/{jid2}").json()
        if j2["status"] == "completed":
            break
        time.sleep(0.05)
    assert j2["status"] == "completed"
    assert (out_root / "Ch" / "Ep1" / "en" / "final_mix_en.wav").exists()


def test_tts_number_normalization_and_dubber(tmp_path: Path) -> None:
    from yt_autodub.tts_text_norm import normalize_tts_numbers

    assert normalize_tts_numbers("Nhóm thiếu niên 15, 16 tuổi.", "vi") == "Nhóm thiếu niên mười lăm, mười sáu tuổi."
    assert normalize_tts_numbers("20 năm trước", "vi") == "hai mươi năm trước"
    assert normalize_tts_numbers("21 và 105 và 2026", "vi") == "hai mươi mốt và một trăm lẻ năm và hai nghìn không trăm hai mươi sáu"
    assert normalize_tts_numbers("50%", "vi") == "năm mươi phần trăm"
    assert normalize_tts_numbers("11 và 20", "th") == "สิบเอ็ด và ยี่สิบ"
    assert normalize_tts_numbers("2026", "en") == "two thousand twenty six"

    settings = load_settings("config/settings.yaml")
    langs = load_languages("config/languages.yaml").languages
    vi_cfg = langs["vi"]
    seg_file = tmp_path / "segs_vi.json"
    seg_file.write_text(
        json.dumps([{"id": 1, "start_sec": 0.0, "end_sec": 2.0, "duration_sec": 2.0, "subtitle_text": "Năm 15 tuổi", "tts_text": "Năm 15 tuổi"}]),
        encoding="utf-8",
    )
    seen_texts: list[str] = []

    class _FakeWorker:
        def start(self) -> None: pass
        def stop(self) -> None: pass
        def synthesize(self, **kwargs) -> Path:
            seen_texts.append(kwargs["text"])
            p = tmp_path / "raw.wav"
            sf.write(str(p), (0.2 * np.sin(2 * np.pi * 440 * np.arange(24000) / 24000)).astype(np.float32), 24000)
            return p

    dub_language_segments(seg_file, "vi", vi_cfg, settings, 2.0, tmp_path / "out", worker=_FakeWorker(), scratch_dir=tmp_path / "sc")  # type: ignore[arg-type]
    assert seen_texts == ["Năm mười lăm tuổi"]


def test_resolve_agent_hub_and_remote_routing(tmp_path: Path) -> None:
    import threading
    from yt_autodub.resolve_agent_hub import ResolveAgentHub, is_local_client, normalize_ip

    assert normalize_ip("::ffff:192.168.1.50") == "192.168.1.50"
    assert is_local_client("127.0.0.1") is True
    assert is_local_client("198.51.100.42") is False

    hub = ResolveAgentHub()
    hub.touch_agent("win-edit-1", "EDITOR-PC", "::ffff:198.51.100.42", "Windows")
    mode, ag = hub.resolve_target("198.51.100.42", "auto")
    assert mode == "agent" and ag is not None and ag.agent_id == "win-edit-1"
    mode_miss, _ = hub.resolve_target("198.51.100.99", "auto")
    assert mode_miss == "missing_agent"

    out_root = tmp_path / "nas"
    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    s.paths.output_root = str(out_root)
    s.paths.cache_root = str(tmp_path / "cache")
    save_settings(s, settings_file)

    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)

    st = client.get("/api/resolve/status")
    assert st.status_code == 200
    assert st.json()["is_local"] is True

    sc = client.get("/api/resolve/agent/script.py")
    assert sc.status_code == 200
    compile(sc.text, "publishdeck_resolve_agent.py", "exec")

    bat = client.get("/api/resolve/agent/download?os=windows")
    assert bat.status_code == 200 and "publishdeck_resolve_agent.py" in bat.text
    import io, zipfile
    cmd_mac = client.get("/api/resolve/agent/download?os=macos")
    assert cmd_mac.status_code == 200
    with zipfile.ZipFile(io.BytesIO(cmd_mac.content)) as zf:
        zi = zf.getinfo("PublishDeck-Resolve-Agent.command")
        assert ((zi.external_attr >> 16) & 0o777) == 0o755
        assert "python3" in zf.read(zi).decode("utf-8")

    # Register remote agent and dispatch inspect command via background poll
    assert client.post("/api/resolve/agent/heartbeat", json={"agent_id": "mac-1", "hostname": "MacStudio", "os_name": "Darwin"}).status_code == 200

    def _agent_worker() -> None:
        r_poll = client.post("/api/resolve/agent/poll", json={"agent_id": "mac-1", "hostname": "MacStudio", "os_name": "Darwin", "timeout": 2.0})
        cmd = r_poll.json()["command"]
        if cmd:
            client.post(
                f"/api/resolve/agent/result/{cmd['cmd_id']}",
                json={
                    "ok": True,
                    "result": {
                        "running": True,
                        "project_name": "RemoteProj",
                        "timeline_name": "TL_1",
                        "fps": 30.0,
                        "duration_sec": 12.0,
                        "audio_tracks": [{"index": 1, "name": "VO", "enabled": True, "role": "vo"}],
                    },
                },
            )

    t = threading.Thread(target=_agent_worker, daemon=True)
    t.start()
    r_tl = client.get("/api/resolve/timeline?agent_id=mac-1")
    t.join(timeout=3.0)
    assert r_tl.status_code == 200
    data = r_tl.json()
    assert data["running"] is True
    assert data["project_name"] == "RemoteProj"
    assert "MacStudio" in data["host_label"]


def test_resolve_agent_unc_and_wav_status_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yt_autodub.resolve_agent as ra

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ra.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(ra.os.path, "ismount", lambda p: False)

    res = ra._resolve_direct_dir(r"\\DXP4800-ABCINE\Publish\ch\ep\inputs")
    assert res is None
    # Must NEVER create literal backslash directories on POSIX
    assert list(tmp_path.iterdir()) == []

    class _StatusMockProject:
        def __init__(self) -> None:
            self.export_video = True
            self.events: list[tuple[str, Any]] = []
            self._polls = 0

        def GetRenderPresetList(self): return ["H.264 Master", "Audio Only"]
        def LoadRenderPreset(self, name): self.events.append(("preset", name))
        def SetRenderSettings(self, d):
            if "ExportVideo" in d:
                self.export_video = bool(d["ExportVideo"])
            self.events.append(("settings", dict(d)))
            return True
        def GetRenderFormats(self): return {"Wave": "wav"} if not self.export_video else {"MP4": "mp4"}
        def GetRenderCodecs(self, ext): return {"Linear PCM": "LinearPCM"} if ext == "wav" else {"H.264": "H264"}
        def SetCurrentRenderFormatAndCodec(self, fmt, codec):
            assert self.export_video is False, "ExportVideo must be False before selecting WAV format!"
            self.events.append(("format", fmt, codec))
            return True
        def AddRenderJob(self): return "job-wav-1"
        def StartRendering(self, ids): return True
        def IsRenderingInProgress(self): return self._polls < 2
        def GetRenderJobStatus(self, job_id):
            self._polls += 1
            if self._polls == 1:
                return {"JobStatus": "Ready", "CompletionPercentage": 0}
            if self._polls == 2:
                return {"JobStatus": "Rendering", "CompletionPercentage": 55}
            return {"JobStatus": "Complete", "CompletionPercentage": 100}

    mp = _StatusMockProject()
    codec = ra._select_audio_wav_format(mp)
    assert codec == "LinearPCM"
    assert ("format", "wav", "LinearPCM") in mp.events
    ra._render_and_wait(mp, {"CustomName": "stem_vo", "ExportVideo": False, "ExportAudio": True})
    assert mp._polls == 3


def test_select_video_format_h265_and_h264_fallback() -> None:
    import yt_autodub.resolve_agent as ra

    class _VideoMockProject:
        def __init__(self, accept_h265: bool) -> None:
            self.accept_h265 = accept_h265
            self.calls: list[tuple[str, str]] = []

        def SetRenderSettings(self, d): return True
        def GetRenderCodecs(self, ext): return {"H.264": "H264", "H.265": "H265"}
        def SetCurrentRenderFormatAndCodec(self, fmt, codec):
            self.calls.append((fmt, codec))
            if "265" in codec and not self.accept_h265:
                return False
            return True

    p_hevc = _VideoMockProject(accept_h265=True)
    assert ra._select_video_format(p_hevc, "h265") == "H265"
    assert p_hevc.calls == [("mp4", "H265")]

    p_fallback = _VideoMockProject(accept_h265=False)
    assert ra._select_video_format(p_fallback, "h265") == "H264"
    assert p_fallback.calls == [("mp4", "H265"), ("mp4", "H264")]


def test_resolve_export_timeline_srt_from_subtitle_track(tmp_path: Path) -> None:
    import yt_autodub.resolve_agent as ra
    import yt_autodub.resolve_bridge as rb

    class _SubItem:
        def __init__(self, start: float, end: float, text: str) -> None:
            self._s, self._e, self._t = start, end, text
        def GetStart(self): return self._s
        def GetEnd(self): return self._e
        def GetName(self): return self._t

    class _SubTimeline:
        def GetTrackCount(self, t): return 1 if t == "subtitle" else 0
        def GetIsTrackEnabled(self, t, i): return True
        def GetItemListInTrack(self, t, i):
            return [_SubItem(25, 75, "第一句字幕"), _SubItem(100, 160, "第二句字幕")] if (t == "subtitle" and i == 1) else []

    class _NoExportConstResolve:
        pass

    tl = _SubTimeline()
    res_obj = _NoExportConstResolve()
    out_a = tmp_path / "agent_source.srt"
    out_b = tmp_path / "bridge_source.srt"

    assert ra._export_timeline_srt(tl, res_obj, 0, 25.0, out_a) == 2
    assert rb._export_timeline_srt(tl, res_obj, 0, 25.0, out_b) == 2
    txt = out_a.read_text(encoding="utf-8")
    assert "00:00:01,000 --> 00:00:03,000" in txt
    assert "00:00:04,000 --> 00:00:06,400" in txt
    assert "第一句字幕" in txt and "第二句字幕" in txt


def test_episode_rename_and_delete_endpoints(tmp_path: Path) -> None:
    out_root = tmp_path / "nas"
    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    s.paths.output_root = str(out_root)
    s.paths.cache_root = str(tmp_path / "cache")
    save_settings(s, settings_file)

    ep1 = out_root / "MyCh" / "EP01"
    (ep1 / "inputs").mkdir(parents=True)
    (ep1 / "inputs" / "source.srt").write_text("srt", encoding="utf-8")
    (ep1 / "en").mkdir(parents=True)
    (ep1 / "en" / "final_en.mp4").write_bytes(b"mp4")
    (ep1 / "ja").mkdir(parents=True)
    (ep1 / "ja" / "final_ja.mp4").write_bytes(b"mp4")

    ep2 = out_root / "MyCh" / "EP02"
    (ep2 / "inputs").mkdir(parents=True)

    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)

    # Duplicate rename rejected
    r_dup = client.post("/api/episodes/rename", json={"channel_folder": "MyCh", "episode_folder": "EP01", "new_name": "EP02"})
    assert r_dup.status_code == 400

    # Rename EP01 -> EP01_New
    r_ren = client.post("/api/episodes/rename", json={"channel_folder": "MyCh", "episode_folder": "EP01", "new_name": "EP01_New"})
    assert r_ren.status_code == 200
    assert r_ren.json()["new_episode"] == "EP01_New"
    assert not ep1.exists() and (out_root / "MyCh" / "EP01_New" / "en" / "final_en.mp4").exists()

    # Reject deleting inputs via lang_code
    r_bad = client.post("/api/episodes/delete", json={"channel_folder": "MyCh", "episode_folder": "EP01_New", "lang_code": "inputs"})
    assert r_bad.status_code == 400

    # Delete single language (en)
    r_dl = client.post("/api/episodes/delete", json={"channel_folder": "MyCh", "episode_folder": "EP01_New", "lang_code": "en"})
    assert r_dl.status_code == 200
    assert not (out_root / "MyCh" / "EP01_New" / "en").exists()
    assert (out_root / "MyCh" / "EP01_New" / "ja" / "final_ja.mp4").exists()

    # Delete entire episode
    r_de = client.post("/api/episodes/delete", json={"channel_folder": "MyCh", "episode_folder": "EP01_New"})
    assert r_de.status_code == 200
    assert not (out_root / "MyCh" / "EP01_New").exists()


def test_scan_channels_includes_inputs_only_and_normalizes_trailing_dots(tmp_path: Path) -> None:
    from yt_autodub.youtube_sync import save_workspace_channels

    out_root = tmp_path / "nas"
    ch_dir = out_root / "TestCh_UC123456"
    (ch_dir / "ep_new" / "inputs").mkdir(parents=True)
    (ch_dir / "20261126_j9cKsqyK-QY_TestTitle" / "inputs").mkdir(parents=True)

    channels = scan_channels(out_root)
    eps_by_name = {e["episode"]: e for e in channels[0]["episodes"]}
    assert "ep_new" in eps_by_name
    assert eps_by_name["ep_new"]["status"] == "inputs_only"
    assert eps_by_name["ep_new"]["has_inputs"] is True

    save_workspace_channels(
        out_root,
        [{"channel_id": "UC123456", "title": "TestCh", "folder_name": "TestCh_UC123456", "enabled": True, "source": "youtube"}],
    )
    (ch_dir / "channel_index.json").write_text(
        json.dumps([{"video_id": "j9cKsqyK-QY", "title": "TestTitle.", "episode_folder": "20261126_j9cKsqyK-QY_TestTitle."}]),
        encoding="utf-8",
    )

    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    s.paths.output_root = str(out_root)
    s.paths.cache_root = str(tmp_path / "cache")
    save_settings(s, settings_file)

    client = TestClient(create_app(settings_path=settings_file, languages_path="config/languages.yaml"))
    data = client.get("/api/channels").json()["channels"][0]
    assert data["synced_episodes"][0]["episode_folder"] == "20261126_j9cKsqyK-QY_TestTitle"
    assert any(e["episode"] == "ep_new" for e in data["local_episodes"])


def test_smart_incremental_detects_changed_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image
    import yt_autodub.pipeline as pl
    from yt_autodub.pipeline import EpisodeJobSpec, execute_episode_pipeline

    ep_dir = tmp_path / "ep"
    (ep_dir / "inputs").mkdir(parents=True)
    srt_p = ep_dir / "inputs" / "source.srt"
    srt_p.write_text("1\n00:00:00,000 --> 00:00:02,000\nhi\n", encoding="utf-8")
    vid_p = ep_dir / "inputs" / "master_video.mp4"
    vid_p.write_bytes(b"mp4-v1")
    thumb_p = ep_dir / "inputs" / "thumb_ref.jpg"
    Image.new("RGB", (640, 360), (10, 20, 30)).save(thumb_p, format="JPEG")

    counts = {"srt": 0, "dub": 0, "align": 0, "mix": 0, "thumb": 0}
    monkeypatch.setattr(pl, "probe_duration", lambda p: 2.0)
    monkeypatch.setattr(pl, "load_llm_api_key", lambda *a, **kw: "fake-gemini-key")

    def _fake_srt(**kw):
        counts["srt"] += 1
        p = kw["out_dir"] / f"segments_{kw['target_lang_code']}.json"
        p.write_text("[]", encoding="utf-8")
        return kw["out_dir"] / "t.srt", p

    def _fake_dub(segments_by_lang, **kw):
        counts["dub"] += len(segments_by_lang)
        res = {}
        for c in segments_by_lang:
            w = ep_dir / c / f"dub_aligned_{c}.wav"
            m = ep_dir / c / f"dub_manifest_{c}.json"
            w.write_bytes(b"wav")
            m.write_text("[]", encoding="utf-8")
            res[c] = (w, m)
        return res

    def _fake_align(**kw):
        counts["align"] += 1
        (kw["out_dir"] / f"final_{kw['lang_code']}.srt").write_text("srt", encoding="utf-8")
        (kw["out_dir"] / f"final_{kw['lang_code']}.vtt").write_text("vtt", encoding="utf-8")

    def _fake_mix(**kw):
        counts["mix"] += 1
        kw["out_wav"].write_bytes(b"mix")
        return kw["out_wav"]

    def _fake_thumb(**kw):
        counts["thumb"] += 1
        Image.new("RGB", (1280, 720), (0, 128, 255)).save(kw["out_png"], format="PNG")
        return kw["out_png"]

    monkeypatch.setattr(pl, "translate_srt_file", _fake_srt)
    monkeypatch.setattr(pl, "dub_multi_language", _fake_dub)
    monkeypatch.setattr(pl, "regenerate_subtitles", _fake_align)
    monkeypatch.setattr(pl, "mix_audio_tracks", _fake_mix)
    monkeypatch.setattr(pl, "mux_video_audio", lambda **kw: kw["out_mp4"].write_bytes(b"final-mp4"))
    monkeypatch.setattr(pl, "edit_thumbnail_gemini", _fake_thumb)
    monkeypatch.setattr(pl, "build_review_board", lambda *a, **kw: ep_dir / "review_board.html")

    s = load_settings("config/settings.yaml")
    s.paths.cache_root = str(tmp_path / "cache")
    langs = load_languages("config/languages.yaml").languages

    # 1st run: builds everything
    spec = EpisodeJobSpec(episode_dir=ep_dir, source_srt=srt_p, master_video=vid_p, thumb_ref=thumb_p, targets=["en"], skip_existing=True)
    execute_episode_pipeline(spec, s, langs)
    assert counts == {"srt": 1, "dub": 1, "align": 1, "mix": 1, "thumb": 1}
    assert (ep_dir / "en" / "build_fingerprints_en.json").exists()

    # 2nd run: identical inputs -> skips everything
    execute_episode_pipeline(spec, s, langs)
    assert counts == {"srt": 1, "dub": 1, "align": 1, "mix": 1, "thumb": 1}

    # 3rd run: add stem_me.wav -> ONLY mix re-runs
    me_p = ep_dir / "inputs" / "stem_me.wav"
    me_p.write_bytes(b"me-wav")
    spec_me = spec.model_copy(update={"me_wav": me_p})
    execute_episode_pipeline(spec_me, s, langs)
    assert counts == {"srt": 1, "dub": 1, "align": 1, "mix": 2, "thumb": 1}

    # 4th run: update thumb_ref.jpg -> ONLY thumb re-runs
    Image.new("RGB", (640, 360), (200, 50, 10)).save(thumb_p, format="JPEG")
    execute_episode_pipeline(spec_me, s, langs)
    assert counts == {"srt": 1, "dub": 1, "align": 1, "mix": 2, "thumb": 2}


def test_episode_inspect_readonly_endpoint(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    out_root = tmp_path / "nas"
    s.paths.output_root = str(out_root)
    save_settings(s, settings_file)

    app = create_app(settings_path=settings_file, languages_path="config/languages.yaml")
    client = TestClient(app)

    # 1. Non-existent episode -> returns exists=False and does NOT create directory on disk
    r1 = client.get("/api/episodes/inspect", params={"channel_folder": "ChanA", "episode_folder": "GhostEp"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["exists"] is False
    assert all(v is False for v in d1["inputs"].values())
    assert d1["lang_status"] == {}
    assert not (out_root / "ChanA" / "GhostEp").exists()

    # 2. Existing episode -> returns inputs checklist, lang_status, and source_meta
    ep_dir = out_root / "ChanA" / "RealEp"
    (ep_dir / "inputs").mkdir(parents=True)
    (ep_dir / "inputs" / "source.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    (ep_dir / "inputs" / "source_meta.json").write_text('{"title": "Real Title", "tags": ["a"], "description": "desc"}', encoding="utf-8")
    (ep_dir / "en").mkdir()
    (ep_dir / "en" / "final_en.mp4").write_bytes(b"mp4")
    (ep_dir / "en" / "final_en.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")

    r2 = client.get("/api/episodes/inspect", params={"channel_folder": "ChanA", "episode_folder": "RealEp"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["exists"] is True
    assert d2["inputs"]["source_srt"] is True
    assert d2["inputs"]["master_video"] is False
    assert d2["lang_status"]["en"]["completed"] is True
    assert d2["source_meta"]["title"] == "Real Title"


def test_link_youtube_endpoint_and_scan_video_id(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.yaml"
    s = load_settings("config/settings.yaml")
    out_root = tmp_path / "nas"
    s.paths.output_root = str(out_root)
    save_settings(s, settings_file)
    ch = out_root / "ChanA"
    (ch / "EP001" / "inputs").mkdir(parents=True)
    (ch / "channel_index.json").write_text(
        '[{"video_id": "abc123", "title": "My Title", "episode_folder": "20261201_abc123_My Title"}]', encoding="utf-8"
    )
    client = TestClient(create_app(settings_path=settings_file, languages_path="config/languages.yaml"))

    r = client.post("/api/episodes/link-youtube", json={"channel_folder": "ChanA", "episode_folder": "EP001", "video_id": "abc123"})
    assert r.status_code == 200
    assert (ch / "EP001" / "episode_meta.json").exists()
    eps = {c["channel"]: c["episodes"] for c in __import__("yt_autodub.job_manager", fromlist=["x"]).scan_channels(out_root)}
    assert eps["ChanA"][0]["video_id"] == "abc123"

    (ch / "EP002" / "inputs").mkdir(parents=True)
    dup = client.post("/api/episodes/link-youtube", json={"channel_folder": "ChanA", "episode_folder": "EP002", "video_id": "abc123"})
    assert dup.status_code == 400

    r2 = client.post("/api/episodes/link-youtube", json={"channel_folder": "ChanA", "episode_folder": "EP001", "video_id": "abc123", "rename_to_yt": True})
    assert r2.status_code == 200
    assert (ch / "20261201_abc123_My Title" / "episode_meta.json").exists()
