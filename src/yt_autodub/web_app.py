from __future__ import annotations

import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from yt_autodub.config import (
    LLMConfig,
    load_languages,
    load_llm_api_key,
    load_settings,
    resolve_episode_dir,
    resolve_runtime_paths,
    sanitize_segment,
    save_languages,
    save_llm_api_key,
    save_settings,
)
from yt_autodub.job_manager import JobManager, scan_channels
from yt_autodub.ollama_client import OllamaClient, create_llm_client
from yt_autodub.pipeline import (
    EpisodeJobSpec,
    generate_episode_thumbnails,
    inspect_episode_language_status,
    remix_episode_audio,
    retranslate_episode_metadata,
)
from yt_autodub.resolve_agent_hub import ResolveAgentHub, is_local_client, normalize_ip
from yt_autodub.resolve_agent import AGENT_VERSION
from yt_autodub.resolve_bridge import (
    export_current_timeline_to_episode,
    import_localized_to_resolve,
    inspect_current_timeline,
)
from yt_autodub.review_board import build_review_board, get_lan_ipv4_addresses
from yt_autodub.subtitle_burner import burn_subtitles_into_video
from yt_autodub.thumbnail_localizer import extract_thumbnail_text, load_thumbnail_template, render_thumbnail
from yt_autodub.tts_catalog import (
    TTS_LANGUAGE_CATALOG,
    build_language_config,
    detect_qwen_tts_languages,
    list_available_voices,
)
from yt_autodub.vocal_separator import is_separator_available, separate_vocals_and_bgm
from yt_autodub.voice_manager import add_voice, delete_voice, list_voices, update_voice_transcript
from yt_autodub.youtube_sync import (
    bind_youtube_channel,
    create_local_channel,
    get_channel_youtube_service,
    load_workspace_channels,
    prepare_episode_workspace,
    probe_ytdlp_info,
    pull_caption_srt_api,
    pull_caption_srt_ytdlp,
    pull_metadata_ytdlp,
    pull_thumbnail_image,
    pull_video_metadata,
    pull_video_ytdlp,
    save_workspace_channels,
    sync_channel_episodes,
)
from yt_autodub.yt_copy_translator import YouTubeMetadata

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class PathsUpdate(BaseModel):
    output_root: str
    cache_root: str
    create_if_missing: bool = True


class LLMConfigUpdate(BaseModel):
    provider: Literal["ollama", "gemini", "openai_compatible"] = "ollama"
    base_url: str = ""
    model: str = "qwen3.5:27b"
    api_key: str = ""
    chunk_size: int = 25
    temperature: float = 0.15
    num_ctx: int = 8192
    think: bool = False


class AddLanguageRequest(BaseModel):
    code: str
    tts_engine: Literal["qwen", "omnivoice"] | None = None
    voice: str = "ruina"


class PathTestRequest(BaseModel):
    path: str


class LocalChannelRequest(BaseModel):
    title: str


class ToggleChannelRequest(BaseModel):
    channel_id: str
    enabled: bool


class SyncChannelRequest(BaseModel):
    channel_id: str


class PrepareEpisodeRequest(BaseModel):
    channel_folder: str
    mode: Literal["new", "existing"] = "new"
    episode_name: str
    video_id: str | None = None
    title: str | None = None


class RenameEpisodeRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    new_name: str


class LinkYouTubeRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    video_id: str
    rename_to_yt: bool = False


class DeleteEpisodeRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    lang_code: str | None = None


class PullYouTubeEpisodeRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    video_id: str
    channel_id: str | None = None
    lang_code: str = "zh"
    use_api: bool = False
    pull_srt: bool = True
    pull_video: bool = False
    pull_meta: bool = True
    pull_thumb: bool = True
    pull_thumb_ocr: bool = False
    max_height: int = 1080


class ExtractThumbCopyRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    video_id: str | None = None


class ResolveExportRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    vo_tracks: list[int] = Field(default_factory=list)
    me_tracks: list[int] = Field(default_factory=list)
    export_video: bool = True
    export_srt: bool = True
    video_codec: Literal["h265", "h264"] = "h265"
    video_audio: bool = False
    video_burn_subs: bool = False
    agent_id: str | None = None


class ResolveImportRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    lang_code: str
    use_mix: bool = False
    vo_tracks: list[int] | None = None
    agent_id: str | None = None


class ResolveAgentPollRequest(BaseModel):
    agent_id: str
    hostname: str = ""
    os_name: str = ""
    agent_version: str = ""
    timeout: float = 20.0


class ResolveAgentHeartbeatRequest(BaseModel):
    agent_id: str
    hostname: str = ""
    os_name: str = ""
    agent_version: str = ""


class ResolveAgentResultRequest(BaseModel):
    ok: bool = True
    result: Any = None
    error: str = ""


class RunEpisodeRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    source_lang: str = "zh"
    targets: list[str] = Field(default_factory=lambda: ["en", "ja"])
    meta_title: str = ""
    meta_description: str = ""
    meta_tags: str = ""
    thumb_badge: str = ""
    thumb_headline: str = ""
    thumb_subtext: str = ""
    skip_existing: bool = True
    thumb_mode: Literal["auto", "gemini_edit", "template"] | None = None
    auto_separate_vocals: bool = False


class ModelsConfigUpdate(BaseModel):
    models_root: str
    voices_dir: str = ""
    separator_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


class VoiceTranscriptUpdate(BaseModel):
    transcript: str = ""


class VoiceFromEpisodeRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    name: str
    transcript: str = ""
    trim_start: float | None = None
    trim_end: float | None = None


class SeparateVocalsRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    model_name: str | None = None


class RemixAudioRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    targets: list[str] = Field(default_factory=list)


class RetranslateMetaRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    source_lang: str = "zh"
    targets: list[str] = Field(default_factory=list)


class ThumbnailConfigUpdate(BaseModel):
    mode: Literal["auto", "gemini_edit", "template"] = "auto"
    gemini_image_model: str = "gemini-3.1-flash-image-preview"
    image_size: Literal["1K", "2K"] = "1K"


class GenerateThumbnailsRequest(BaseModel):
    channel_folder: str
    episode_folder: str
    source_lang: str = "zh"
    targets: list[str] = Field(default_factory=list)
    mode: Literal["auto", "gemini_edit", "template"] | None = None
    force: bool = True
    video_id: str | None = None
    thumb_badge: str = ""
    thumb_headline: str = ""
    thumb_subtext: str = ""


class RerenderThumbRequest(BaseModel):
    channel: str
    episode: str
    lang: str
    slots: dict[str, str]


async def _stream_upload(upload: UploadFile, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        while chunk := await upload.read(1024 * 1024):
            f.write(chunk)
    await upload.close()
    return dest


def _inputs_checklist(inputs_dir: Path) -> dict[str, bool]:
    return {
        "source_srt": (inputs_dir / "source.srt").exists(),
        "master_video": (inputs_dir / "master_video.mp4").exists(),
        "stem_vo": (inputs_dir / "stem_vo.wav").exists(),
        "stem_me": (inputs_dir / "stem_me.wav").exists(),
        "stem_sfx": (inputs_dir / "stem_sfx.wav").exists(),
        "stem_bgm": (inputs_dir / "stem_bgm.wav").exists(),
        "thumb_base": (inputs_dir / "thumb_base.png").exists(),
        "thumb_ref": (inputs_dir / "thumb_ref.jpg").exists(),
        "source_meta": (inputs_dir / "source_meta.json").exists(),
        "thumb_copy": (inputs_dir / "thumb_copy.json").exists(),
        "glossary": (inputs_dir / "glossary.json").exists(),
    }


def _read_episode_form_data(inputs_dir: Path) -> dict[str, Any]:
    meta = None
    meta_file = inputs_dir / "source_meta.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            meta = None
    thumb_copy = None
    tc_file = inputs_dir / "thumb_copy.json"
    if tc_file.exists():
        try:
            thumb_copy = json.loads(tc_file.read_text(encoding="utf-8"))
        except Exception:
            thumb_copy = None
    return {"source_meta": meta, "thumb_copy": thumb_copy}


def create_app(
    settings_path: str | Path = "config/settings.yaml",
    languages_path: str | Path = "config/languages.yaml",
    job_manager: JobManager | None = None,
) -> FastAPI:
    s_path = Path(settings_path)
    l_path = Path(languages_path)

    jm = job_manager or JobManager(
        settings_loader=lambda: load_settings(s_path),
        languages_loader=lambda: load_languages(l_path).languages,
    )
    resolve_hub = ResolveAgentHub()

    app = FastAPI(title="PublishDeck", version="0.2.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (_STATIC_DIR / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/favicon.svg")
    def favicon_svg() -> FileResponse:
        return FileResponse(path=str(_STATIC_DIR / "favicon.svg"), media_type="image/svg+xml")

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        settings = load_settings(s_path)
        langs = load_languages(l_path).languages
        llm_cfg = settings.effective_llm()
        api_key = load_llm_api_key(llm_cfg.provider, llm_cfg.secrets_path)
        masked = f"{api_key[:4]}...{api_key[-4:]}" if len(api_key) >= 10 else ("***" if api_key else "")
        rt = resolve_runtime_paths(settings)
        sep_info = is_separator_available(settings)
        return {
            "version": "0.3.0-beta.1",
            "output_root": settings.paths.output_root,
            "cache_root": settings.paths.cache_root,
            "ollama_model": llm_cfg.model,
            "llm": {
                "provider": llm_cfg.provider,
                "base_url": llm_cfg.base_url,
                "model": llm_cfg.model,
                "temperature": llm_cfg.temperature,
                "num_ctx": llm_cfg.num_ctx,
                "think": llm_cfg.think,
                "chunk_size": settings.srt.chunk_size,
                "api_key_set": bool(api_key),
                "api_key_masked": masked,
            },
            "models": {
                "models_root": settings.models.models_root,
                "voices_dir": str(rt["voices_dir"]),
                "separator_model": settings.models.separator_model,
                "separator_ready": sep_info["ready"],
                "qwen_ready": rt["qwen_python"].exists() and (rt["qwen_model_dir"] / "config.json").exists(),
                "omni_ready": rt["omni_python"].exists() and (rt["omni_model_dir"] / "config.json").exists(),
            },
            "voices": list_available_voices(settings.voice_rtx.root, voices_dir_override=rt["voices_dir"]),
            "lan_ips": get_lan_ipv4_addresses(),
            "youtube_secret_exists": Path(settings.youtube.client_secret_path).exists(),
            "thumbnail": {
                "mode": settings.thumbnail.mode,
                "gemini_image_model": settings.thumbnail.gemini_image_model,
                "image_size": settings.thumbnail.image_size,
                "gemini_key_set": bool(load_llm_api_key("gemini", llm_cfg.secrets_path)),
            },
            "languages": {
                code: {"name": cfg.name, "tts_engine": cfg.tts_engine, "voice": cfg.voice}
                for code, cfg in langs.items()
            },
        }

    @app.post("/api/config/llm")
    def update_llm_config(body: LLMConfigUpdate) -> dict[str, Any]:
        settings = load_settings(s_path)
        base_url = body.base_url.strip()
        if body.provider == "gemini" and not base_url:
            base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
        elif body.provider == "ollama" and not base_url:
            base_url = "http://127.0.0.1:11434"
        llm_cfg = LLMConfig(
            provider=body.provider,
            base_url=base_url,
            model=body.model.strip(),
            temperature=body.temperature,
            num_ctx=body.num_ctx,
            think=body.think,
            timeout_sec=settings.ollama.timeout_sec,
            keep_alive_after_task=settings.ollama.keep_alive_after_task,
        )
        settings.llm = llm_cfg
        settings.srt.chunk_size = max(5, min(300, body.chunk_size))
        if body.api_key.strip():
            save_llm_api_key(body.provider, body.api_key.strip(), llm_cfg.secrets_path)
        save_settings(settings, s_path)
        return {"ok": True, "provider": llm_cfg.provider, "model": llm_cfg.model, "chunk_size": settings.srt.chunk_size}

    @app.post("/api/config/models")
    def update_models_config(body: ModelsConfigUpdate) -> dict[str, Any]:
        settings = load_settings(s_path)
        settings.models.models_root = body.models_root.strip() or r"D:\PublishDeckModels"
        settings.models.voices_dir = body.voices_dir.strip()
        settings.models.separator_model = body.separator_model.strip() or "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
        save_settings(settings, s_path)
        rt = resolve_runtime_paths(settings)
        return {
            "ok": True,
            "models_root": settings.models.models_root,
            "voices_dir": str(rt["voices_dir"]),
            "separator_model": settings.models.separator_model,
        }

    @app.get("/api/voices")
    def api_list_voices() -> dict[str, Any]:
        settings = load_settings(s_path)
        rt = resolve_runtime_paths(settings)
        items = list_voices(rt["voices_dir"])
        for it in items:
            it["audio_url"] = f"/api/voices/{it['name']}/audio"
        return {"voices_dir": str(rt["voices_dir"]), "voices": items}

    @app.post("/api/voices")
    async def api_add_voice(
        name: str = Form(...),
        transcript: str = Form(""),
        trim_start: float | None = Form(None),
        trim_end: float | None = Form(None),
        audio: UploadFile = File(...),
    ) -> dict[str, Any]:
        settings = load_settings(s_path)
        rt = resolve_runtime_paths(settings)
        suffix = Path(audio.filename or "voice.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
        try:
            await _stream_upload(audio, tmp_path)
            item = add_voice(rt["voices_dir"], name, tmp_path, transcript=transcript, trim_start=trim_start, trim_end=trim_end)
            item["audio_url"] = f"/api/voices/{item['name']}/audio"
            return {"ok": True, "voice": item}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.put("/api/voices/{name}")
    def api_update_voice(name: str, body: VoiceTranscriptUpdate) -> dict[str, Any]:
        settings = load_settings(s_path)
        rt = resolve_runtime_paths(settings)
        try:
            item = update_voice_transcript(rt["voices_dir"], name, body.transcript)
            item["audio_url"] = f"/api/voices/{item['name']}/audio"
            return {"ok": True, "voice": item}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/voices/{name}")
    def api_delete_voice(name: str) -> dict[str, Any]:
        settings = load_settings(s_path)
        rt = resolve_runtime_paths(settings)
        try:
            delete_voice(rt["voices_dir"], name)
            return {"ok": True, "deleted": name}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/voices/{name}/audio")
    def api_get_voice_audio(name: str) -> FileResponse:
        settings = load_settings(s_path)
        rt = resolve_runtime_paths(settings)
        wav = rt["voices_dir"] / f"{name}.wav"
        if not wav.is_file():
            raise HTTPException(status_code=404, detail=f"Voice audio not found: {name}")
        return FileResponse(path=str(wav), media_type="audio/wav")

    @app.post("/api/voices/from-episode")
    def api_add_voice_from_episode(body: VoiceFromEpisodeRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        rt = resolve_runtime_paths(settings)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        src_vo = ep_dir / "inputs" / "stem_vo.wav"
        if not src_vo.exists():
            raise HTTPException(status_code=404, detail="本期 inputs/stem_vo.wav 不存在，请先分离人声或上传干声。")
        try:
            item = add_voice(rt["voices_dir"], body.name, src_vo, transcript=body.transcript, trim_start=body.trim_start, trim_end=body.trim_end)
            item["audio_url"] = f"/api/voices/{item['name']}/audio"
            return {"ok": True, "voice": item}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/episodes/separate-vocals", status_code=202)
    def api_separate_vocals(request: Request, body: SeparateVocalsRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        inputs_dir = ep_dir / "inputs"
        src_media = inputs_dir / "master_video.mp4"
        if not src_media.exists():
            raise HTTPException(status_code=400, detail="请先拉取或上传母版视频 inputs/master_video.mp4")

        def _task(cur_settings, cur_langs, on_progress):
            on_progress("separating", "Separating vocals & BGM via BS-RoFormer...")
            separate_vocals_and_bgm(
                src_media,
                inputs_dir / "stem_vo.wav",
                inputs_dir / "stem_me.wav",
                cur_settings,
                model_name=body.model_name,
            )
            on_progress("separating", "Saved inputs/stem_vo.wav & inputs/stem_me.wav")

        client_host = request.client.host if request.client else "lan"
        rec = jm.submit_task(
            body.channel_folder,
            body.episode_folder,
            settings.paths.output_root,
            task_type="separate_vocals",
            targets=[],
            fn=_task,
            submitted_by=client_host,
        )
        return rec.model_dump()

    @app.post("/api/episodes/remix-audio", status_code=202)
    def api_remix_audio(request: Request, body: RemixAudioRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        if not (ep_dir / "inputs" / "master_video.mp4").exists():
            raise HTTPException(status_code=400, detail="请先拉取或上传母版视频 inputs/master_video.mp4")

        targets = list(body.targets)
        if not targets:
            targets = [
                code
                for code, st in inspect_episode_language_status(ep_dir).items()
                if st.get("has_dub")
            ]

        def _task(cur_settings, cur_langs, on_progress):
            remix_episode_audio(ep_dir, targets, cur_settings, on_progress=on_progress)

        client_host = request.client.host if request.client else "lan"
        rec = jm.submit_task(
            body.channel_folder,
            body.episode_folder,
            settings.paths.output_root,
            task_type="remix_audio",
            targets=targets,
            fn=_task,
            submitted_by=client_host,
        )
        return rec.model_dump()

    @app.post("/api/config/thumbnail")
    def update_thumbnail_config(body: ThumbnailConfigUpdate) -> dict[str, Any]:
        settings = load_settings(s_path)
        settings.thumbnail.mode = body.mode
        settings.thumbnail.gemini_image_model = body.gemini_image_model.strip() or "gemini-3.1-flash-image-preview"
        settings.thumbnail.image_size = body.image_size
        save_settings(settings, s_path)
        return {
            "ok": True,
            "mode": settings.thumbnail.mode,
            "gemini_image_model": settings.thumbnail.gemini_image_model,
            "image_size": settings.thumbnail.image_size,
        }

    @app.post("/api/config/llm/test")
    def test_llm_config(body: LLMConfigUpdate) -> dict[str, Any]:
        settings = load_settings(s_path)
        llm_cfg = LLMConfig(
            provider=body.provider,
            base_url=body.base_url.strip(),
            model=body.model.strip(),
            temperature=body.temperature,
            num_ctx=body.num_ctx,
            think=body.think,
            timeout_sec=30,
        )
        api_key = body.api_key.strip() or load_llm_api_key(body.provider, llm_cfg.secrets_path)
        try:
            with OllamaClient(llm_cfg, api_key=api_key) as client:
                return client.test_connection()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/languages/catalog")
    def get_languages_catalog() -> dict[str, Any]:
        settings = load_settings(s_path)
        reg = load_languages(l_path)
        rt = resolve_runtime_paths(settings)
        return {
            "configured": {code: cfg.model_dump() for code, cfg in reg.languages.items()},
            "catalog": list(TTS_LANGUAGE_CATALOG.values()),
            "voices": list_available_voices(settings.voice_rtx.root, voices_dir_override=rt["voices_dir"]),
            "qwen_supported": detect_qwen_tts_languages(settings.voice_rtx.root, qwen_model_dir=rt["qwen_model_dir"]),
        }

    @app.post("/api/languages")
    def add_or_update_language(body: AddLanguageRequest) -> dict[str, Any]:
        reg = load_languages(l_path)
        try:
            cfg = build_language_config(body.code, tts_engine=body.tts_engine, voice=body.voice)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        reg.languages[body.code] = cfg
        save_languages(reg, l_path)
        return {"ok": True, "code": body.code, "language": cfg.model_dump()}

    @app.delete("/api/languages/{code}")
    def delete_language(code: str) -> dict[str, Any]:
        reg = load_languages(l_path)
        if code not in reg.languages:
            raise HTTPException(status_code=404, detail=f"Language not found: {code}")
        if len(reg.languages) <= 1:
            raise HTTPException(status_code=400, detail="至少保留 1 种语言")
        del reg.languages[code]
        save_languages(reg, l_path)
        return {"ok": True, "removed": code}

    @app.post("/api/config/paths")
    def update_paths(body: PathsUpdate) -> dict[str, Any]:
        out_raw = body.output_root.strip()
        cache_raw = body.cache_root.strip()
        if not out_raw or not cache_raw:
            raise HTTPException(status_code=400, detail="output_root and cache_root cannot be empty")
        out_root = Path(out_raw)
        cache_root = Path(cache_raw)
        for label, p in (("output_root", out_root), ("cache_root", cache_root)):
            if not p.exists():
                if body.create_if_missing:
                    try:
                        p.mkdir(parents=True, exist_ok=True)
                    except OSError as exc:
                        raise HTTPException(status_code=400, detail=f"Cannot create {label} ({p}): {exc}") from exc
                else:
                    raise HTTPException(status_code=400, detail=f"{label} does not exist: {p}")
        settings = load_settings(s_path)
        settings.paths.output_root = str(out_root)
        settings.paths.cache_root = str(cache_root)
        settings.paths.torch_cache_dir = str(cache_root / "torch")
        save_settings(settings, s_path)
        return {"output_root": settings.paths.output_root, "cache_root": settings.paths.cache_root}

    @app.post("/api/paths/test")
    def test_path(body: PathTestRequest) -> dict[str, Any]:
        p = Path(body.path.strip())
        exists = p.exists()
        writable = False
        if exists and p.is_dir():
            probe = p / ".ytautodub_write_test"
            try:
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
                writable = True
            except OSError:
                writable = False
        return {"path": str(p), "exists": exists, "writable": writable}

    @app.get("/api/channels")
    def get_channels() -> dict[str, Any]:
        settings = load_settings(s_path)
        root = Path(settings.paths.output_root)
        ws = load_workspace_channels(root)
        ws_by_folder = {c["folder_name"]: c for c in ws if "folder_name" in c}
        scanned = scan_channels(root)
        scanned_by_folder = {c["channel"]: c["episodes"] for c in scanned}

        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for folder, c in ws_by_folder.items():
            seen.add(folder)
            idx_file = root / folder / "channel_index.json"
            yt_eps = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else []
            norm_yt_eps: list[dict[str, Any]] = []
            for e in yt_eps:
                item = dict(e)
                raw_ep = str(item.get("episode_folder") or "")
                if raw_ep:
                    try:
                        item["episode_folder"] = sanitize_segment(raw_ep)
                    except ValueError:
                        item["episode_folder"] = raw_ep.strip(". ")
                norm_yt_eps.append(item)
            merged.append({**c, "synced_episodes": norm_yt_eps, "local_episodes": scanned_by_folder.get(folder, [])})

        for folder, eps in scanned_by_folder.items():
            if folder not in seen:
                merged.append({
                    "channel_id": f"local_{folder}",
                    "title": folder,
                    "folder_name": folder,
                    "enabled": True,
                    "source": "local",
                    "synced_episodes": [],
                    "local_episodes": eps,
                })
        return {"output_root": str(root), "channels": merged}

    @app.post("/api/channels/local")
    def api_create_local_channel(body: LocalChannelRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        try:
            return create_local_channel(body.title, settings.paths.output_root)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/channels/toggle")
    def api_toggle_channel(body: ToggleChannelRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        channels = load_workspace_channels(settings.paths.output_root)
        for c in channels:
            if c.get("channel_id") == body.channel_id:
                c["enabled"] = body.enabled
        save_workspace_channels(settings.paths.output_root, channels)
        return {"ok": True}

    @app.post("/api/youtube/upload-secret")
    async def api_upload_youtube_secret(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        await file.close()
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无效的 JSON 文件：{exc}") from exc
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="OAuth 密钥文件格式错误：根节点必须是 JSON 对象")
        if "installed" not in data:
            if "web" in data:
                raise HTTPException(
                    status_code=400,
                    detail="检测到 Web 应用密钥（web）。请在 Google Cloud Console 创建「桌面应用 (Desktop app)」OAuth 客户端并下载其 JSON。",
                )
            raise HTTPException(status_code=400, detail="缺少 'installed' 字段，请上传 Google Cloud 桌面端 OAuth JSON")
        installed = data["installed"]
        if not isinstance(installed, dict) or not installed.get("client_id") or not installed.get("client_secret"):
            raise HTTPException(status_code=400, detail="OAuth JSON 缺少 client_id 或 client_secret")

        settings = load_settings(s_path)
        dest = Path(settings.youtube.client_secret_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "client_id": installed["client_id"], "saved_to": str(dest)}

    @app.post("/api/youtube/bind-channel")
    def api_bind_youtube_channel() -> dict[str, Any]:
        settings = load_settings(s_path)
        try:
            return bind_youtube_channel(settings.youtube, settings.paths.output_root)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/youtube/sync-channel")
    def api_sync_youtube_channel(body: SyncChannelRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        try:
            eps = sync_channel_episodes(body.channel_id, settings.youtube, settings.paths.output_root)
            return {"channel_id": body.channel_id, "episode_count": len(eps), "episodes": eps}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/episodes/prepare")
    def api_prepare_episode(body: PrepareEpisodeRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = prepare_episode_workspace(
            settings.paths.output_root,
            body.channel_folder,
            body.mode,
            body.episode_name,
            video_id=body.video_id,
            title=body.title,
        )
        return {
            "episode_dir": str(ep_dir),
            "episode_folder": ep_dir.name,
            "inputs": _inputs_checklist(ep_dir / "inputs"),
            "lang_status": inspect_episode_language_status(ep_dir),
            **_read_episode_form_data(ep_dir / "inputs"),
        }

    @app.get("/api/episodes/inspect")
    def api_inspect_episode(channel_folder: str, episode_folder: str) -> dict[str, Any]:
        if not channel_folder.strip() or not episode_folder.strip():
            raise HTTPException(status_code=400, detail="channel_folder and episode_folder are required")
        settings = load_settings(s_path)
        try:
            ep_dir = resolve_episode_dir(settings.paths.output_root, channel_folder, episode_folder)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        exists = ep_dir.is_dir()
        inputs_dir = ep_dir / "inputs"
        return {
            "exists": exists,
            "episode_dir": str(ep_dir),
            "episode_folder": ep_dir.name,
            "inputs": _inputs_checklist(inputs_dir),
            "lang_status": inspect_episode_language_status(ep_dir) if exists else {},
            **(_read_episode_form_data(inputs_dir) if exists else {"source_meta": None, "thumb_copy": None}),
        }

    def _ensure_no_active_job(channel_folder: str, episode_folder: str) -> None:
        ch_clean = sanitize_segment(channel_folder)
        ep_clean = sanitize_segment(episode_folder)
        for j in jm.list_jobs():
            if j.status in ("queued", "running") and j.channel == ch_clean and j.episode == ep_clean:
                raise HTTPException(status_code=409, detail="该节目有正在运行或排队中的任务，请等待完成后再操作。")

    @app.post("/api/episodes/rename")
    def api_rename_episode(body: RenameEpisodeRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        new_raw = body.new_name.strip()
        if not new_raw:
            raise HTTPException(status_code=400, detail="新节目名称不能为空")
        old_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        if not old_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"未找到原节目目录: {old_dir}")
        new_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, new_raw)
        if new_dir == old_dir:
            raise HTTPException(status_code=400, detail="新节目名称与原名称相同")
        if new_dir.exists():
            raise HTTPException(status_code=400, detail=f"目标节目名称已存在: {new_dir.name}")
        _ensure_no_active_job(body.channel_folder, body.episode_folder)
        old_dir.rename(new_dir)
        return {
            "ok": True,
            "old_episode": old_dir.name,
            "new_episode": new_dir.name,
            "episode_dir": str(new_dir),
        }

    @app.post("/api/episodes/link-youtube")
    def api_link_youtube(body: LinkYouTubeRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        vid = body.video_id.strip()
        if not vid:
            raise HTTPException(status_code=400, detail="video_id 不能为空")
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        if not ep_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"未找到节目目录: {ep_dir}")
        _ensure_no_active_job(body.channel_folder, body.episode_folder)
        ch_dir = ep_dir.parent
        for sib in ch_dir.iterdir():
            if sib.is_dir() and sib != ep_dir and (sib / "episode_meta.json").exists():
                try:
                    if (json.loads((sib / "episode_meta.json").read_text(encoding="utf-8")) or {}).get("video_id") == vid:
                        raise HTTPException(status_code=400, detail=f"该 YT 视频已关联到另一本地节目: {sib.name}")
                except HTTPException:
                    raise
                except Exception:
                    pass
        yt_ep: dict[str, Any] = {}
        idx_file = ch_dir / "channel_index.json"
        if idx_file.exists():
            try:
                yt_ep = next((e for e in json.loads(idx_file.read_text(encoding="utf-8")) if e.get("video_id") == vid), {})
            except Exception:
                yt_ep = {}
        meta_file = ep_dir / "episode_meta.json"
        meta: dict[str, Any] = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8")) or {}
            except Exception:
                meta = {}
        meta.update({"mode": "existing", "video_id": vid, "channel_folder": body.channel_folder})
        if yt_ep.get("title"):
            meta["title"] = yt_ep["title"]
        final_dir = ep_dir
        if body.rename_to_yt and yt_ep.get("episode_folder"):
            target = resolve_episode_dir(settings.paths.output_root, body.channel_folder, str(yt_ep["episode_folder"]))
            if target != ep_dir:
                if target.exists():
                    raise HTTPException(status_code=400, detail=f"目标文件夹已存在: {target.name}")
                ep_dir.rename(target)
                final_dir = target
        meta["episode_folder"] = final_dir.name
        (final_dir / "episode_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "episode_folder": final_dir.name, "episode_dir": str(final_dir), "video_id": vid}

    @app.post("/api/episodes/delete")
    def api_delete_episode(body: DeleteEpisodeRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        root = Path(settings.paths.output_root).resolve()
        ch_dir = (root / sanitize_segment(body.channel_folder)).resolve()
        ep_dir = resolve_episode_dir(root, body.channel_folder, body.episode_folder).resolve()
        if not ep_dir.is_dir() or ep_dir == root or ep_dir == ch_dir or ep_dir.parent != ch_dir:
            raise HTTPException(status_code=404, detail="未找到可删除的节目目录")
        _ensure_no_active_job(body.channel_folder, body.episode_folder)

        if body.lang_code is not None and body.lang_code.strip():
            code = body.lang_code.strip()
            if code in ("inputs", ".", "..") or "/" in code or "\\" in code:
                raise HTTPException(status_code=400, detail=f"非法的语种目录名: {code}")
            lang_dir = (ep_dir / code).resolve()
            if lang_dir.parent != ep_dir or not lang_dir.is_dir():
                raise HTTPException(status_code=404, detail=f"未找到语种目录: {code}")
            shutil.rmtree(lang_dir)
            if (ep_dir / "review_board.html").exists():
                meta_p = ep_dir / "inputs" / "source_meta.json"
                build_review_board(ep_dir, source_meta_path=meta_p if meta_p.exists() else None)
            return {
                "ok": True,
                "deleted": f"{ep_dir.name}/{code}",
                "lang_status": inspect_episode_language_status(ep_dir),
            }

        shutil.rmtree(ep_dir)
        return {"ok": True, "deleted": ep_dir.name}

    @app.post("/api/episodes/upload-inputs")
    async def api_upload_inputs(
        channel_folder: str = Form(...),
        episode_folder: str = Form(...),
        source_srt: UploadFile | None = File(None),
        master_video: UploadFile | None = File(None),
        stem_vo: UploadFile | None = File(None),
        stem_me: UploadFile | None = File(None),
        stem_sfx: UploadFile | None = File(None),
        stem_bgm: UploadFile | None = File(None),
        thumb_base: UploadFile | None = File(None),
        thumb_ref: UploadFile | None = File(None),
        glossary_file: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, channel_folder, episode_folder)
        inputs_dir = ep_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        mapping = [
            (source_srt, "source.srt"),
            (master_video, "master_video.mp4"),
            (stem_vo, "stem_vo.wav"),
            (stem_me, "stem_me.wav"),
            (stem_sfx, "stem_sfx.wav"),
            (stem_bgm, "stem_bgm.wav"),
            (thumb_base, "thumb_base.png"),
            (thumb_ref, "thumb_ref.jpg"),
            (glossary_file, "glossary.json"),
        ]
        for up, fname in mapping:
            if up is not None and up.filename:
                await _stream_upload(up, inputs_dir / fname)
        return {"episode_dir": str(ep_dir), "inputs": _inputs_checklist(inputs_dir)}

    @app.post("/api/episodes/pull-youtube")
    def api_pull_youtube(body: PullYouTubeEpisodeRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        inputs_dir = ep_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        pulled: list[str] = []
        try:
            if body.use_api and body.channel_id:
                yt = get_channel_youtube_service(body.channel_id, settings.youtube)
                if body.pull_meta:
                    pull_video_metadata(yt, body.video_id, inputs_dir / "source_meta.json")
                    pulled.append("source_meta.json")
                if body.pull_srt:
                    pull_caption_srt_api(yt, body.video_id, inputs_dir / "source.srt", lang_code=body.lang_code)
                    pulled.append("source.srt")
            else:
                info = probe_ytdlp_info(body.video_id) if (body.pull_meta or body.pull_srt) else None
                if body.pull_meta:
                    pull_metadata_ytdlp(body.video_id, inputs_dir / "source_meta.json", info=info)
                    pulled.append("source_meta.json")
                if body.pull_srt:
                    pull_caption_srt_ytdlp(body.video_id, inputs_dir / "source.srt", lang_code=body.lang_code, info=info)
                    pulled.append("source.srt")
            if body.pull_video:
                pull_video_ytdlp(
                    body.video_id,
                    inputs_dir / "master_video.mp4",
                    cache_root=settings.paths.cache_root,
                    max_height=body.max_height,
                )
                pulled.append("master_video.mp4")
            if body.pull_thumb or body.pull_thumb_ocr:
                ref_img = pull_thumbnail_image(body.video_id, inputs_dir / "thumb_ref.jpg")
                pulled.append("thumb_ref.jpg")
                if body.pull_thumb_ocr:
                    tmpl = load_thumbnail_template("config/thumbnail_template.example.yaml")
                    with create_llm_client(settings) as client:
                        slots = extract_thumbnail_text(ref_img, tmpl, client)
                        client.unload()
                    (inputs_dir / "thumb_copy.json").write_text(
                        json.dumps(slots, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    pulled.append("thumb_copy.json")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "episode_dir": str(ep_dir),
            "pulled": pulled,
            "inputs": _inputs_checklist(inputs_dir),
            **_read_episode_form_data(inputs_dir),
        }

    @app.post("/api/episodes/extract-thumb-copy")
    def api_extract_thumb_copy(body: ExtractThumbCopyRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        inputs_dir = ep_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        ref_img = inputs_dir / "thumb_ref.jpg"
        if not ref_img.exists():
            if body.video_id:
                pull_thumbnail_image(body.video_id, ref_img)
            elif (inputs_dir / "thumb_base.png").exists():
                ref_img = inputs_dir / "thumb_base.png"
            else:
                raise HTTPException(status_code=400, detail="请先拉取视频封面或上传封面图片")
        tmpl = load_thumbnail_template("config/thumbnail_template.example.yaml")
        with create_llm_client(settings) as client:
            slots = extract_thumbnail_text(ref_img, tmpl, client)
            client.unload()
        (inputs_dir / "thumb_copy.json").write_text(json.dumps(slots, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"inputs": _inputs_checklist(inputs_dir), **_read_episode_form_data(inputs_dir)}

    @app.get("/api/resolve/status")
    def api_resolve_status(request: Request) -> dict[str, Any]:
        client_ip = normalize_ip(request.client.host if request.client else "")
        local = is_local_client(client_ip)
        matched = resolve_hub.find_agent_for_ip(client_ip)
        return {
            "client_ip": client_ip,
            "is_local": local,
            "matched_agent": (
                {
                    "agent_id": matched.agent_id,
                    "hostname": matched.hostname,
                    "client_ip": matched.client_ip,
                    "os_name": matched.os_name,
                    "agent_version": matched.agent_version,
                }
                if matched
                else None
            ),
            "agents": resolve_hub.list_agents(),
            "server_url": str(request.base_url).rstrip("/"),
            "agent_version_required": AGENT_VERSION,
        }

    @app.post("/api/resolve/agent/poll")
    def api_resolve_agent_poll(request: Request, body: ResolveAgentPollRequest) -> dict[str, Any]:
        client_ip = request.client.host if request.client else ""
        cmd = resolve_hub.register_or_poll(
            agent_id=body.agent_id,
            hostname=body.hostname,
            client_ip=client_ip,
            os_name=body.os_name,
            agent_version=body.agent_version,
            timeout=body.timeout,
        )
        return {"command": cmd}

    @app.post("/api/resolve/agent/heartbeat")
    def api_resolve_agent_heartbeat(request: Request, body: ResolveAgentHeartbeatRequest) -> dict[str, Any]:
        client_ip = request.client.host if request.client else ""
        resolve_hub.touch_agent(body.agent_id, body.hostname, client_ip, body.os_name, body.agent_version)
        return {"ok": True}

    @app.post("/api/resolve/agent/result/{cmd_id}")
    def api_resolve_agent_result(cmd_id: str, body: ResolveAgentResultRequest) -> dict[str, Any]:
        ok = resolve_hub.submit_result(cmd_id, ok=body.ok, result=body.result, error=body.error)
        if not ok:
            raise HTTPException(status_code=404, detail="Unknown or expired command ID")
        return {"ok": True}

    @app.get("/api/resolve/agent/script.py", response_class=PlainTextResponse)
    def api_resolve_agent_script() -> PlainTextResponse:
        script_path = Path(__file__).resolve().parent / "resolve_agent.py"
        return PlainTextResponse(
            content=script_path.read_text(encoding="utf-8"),
            headers={"Content-Disposition": 'attachment; filename="publishdeck_resolve_agent.py"'},
        )

    @app.get("/api/resolve/agent/download")
    def api_resolve_agent_download(request: Request, os: str = "windows") -> Response:
        server_url = str(request.base_url).rstrip("/")
        kind = os.lower().strip()
        if kind == "macos":
            content = (
                "#!/bin/bash\n"
                "set -e\n"
                f'SERVER="{server_url}"\n'
                'TMP="/tmp/publishdeck_resolve_agent.py"\n'
                'curl -fsSL "$SERVER/api/resolve/agent/script.py" -o "$TMP"\n'
                'exec python3 "$TMP" --server "$SERVER"\n'
            )
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zi = zipfile.ZipInfo("PublishDeck-Resolve-Agent.command")
                zi.create_system = 3
                zi.external_attr = 0o100755 << 16
                zf.writestr(zi, content.encode("utf-8"))
            return Response(
                content=buf.getvalue(),
                media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="PublishDeck-Resolve-Agent-macOS.zip"'},
            )
        if kind == "py":
            script_path = Path(__file__).resolve().parent / "resolve_agent.py"
            return PlainTextResponse(
                content=script_path.read_text(encoding="utf-8"),
                headers={"Content-Disposition": 'attachment; filename="publishdeck_resolve_agent.py"'},
            )
        bat = (
            "@echo off\r\n"
            "chcp 65001 >nul\r\n"
            f'set "SERVER={server_url}"\r\n'
            'set "SCRIPT=%TEMP%\\publishdeck_resolve_agent.py"\r\n'
            "echo [PublishDeck] Downloading Resolve Bridge Agent...\r\n"
            'curl.exe -fsSL "%SERVER%/api/resolve/agent/script.py" -o "%SCRIPT%"\r\n'
            "if errorlevel 1 (\r\n"
            '  powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing \'%SERVER%/api/resolve/agent/script.py\' -OutFile \'%SCRIPT%\'"\r\n'
            ")\r\n"
            "where py >nul 2>nul && (py -3 \"%SCRIPT%\" --server \"%SERVER%\" & goto :eof)\r\n"
            "where python >nul 2>nul && (python \"%SCRIPT%\" --server \"%SERVER%\" & goto :eof)\r\n"
            "echo [ERROR] Python 3 not found. Please install Python 3 from https://www.python.org/\r\n"
            "pause\r\n"
        )
        return PlainTextResponse(
            content=bat,
            headers={"Content-Disposition": 'attachment; filename="PublishDeck-Resolve-Agent.bat"'},
        )

    @app.get("/api/resolve/timeline")
    def api_resolve_timeline(request: Request, agent_id: str | None = None) -> dict[str, Any]:
        client_ip = normalize_ip(request.client.host if request.client else "")
        try:
            mode, agent = resolve_hub.resolve_target(client_ip, agent_id)
            if mode == "missing_agent":
                return {
                    "running": False,
                    "needs_agent": True,
                    "client_ip": client_ip,
                    "message": (
                        f"当前电脑 ({client_ip}) 尚未运行 PublishDeck 达芬奇桥接代理。"
                        "请点击下方按钮下载并在本机双击运行（无需安装依赖）。"
                    ),
                }
            if mode == "agent" and agent is not None:
                res = resolve_hub.dispatch(agent.agent_id, {"action": "inspect"}, timeout=30.0)
                return {**res, "host_label": f"{agent.hostname} ({agent.client_ip})"}
            res = inspect_current_timeline()
            return {**res, "host_label": "服务器本机"}
        except Exception as exc:
            return {"running": False, "message": str(exc)}

    @app.post("/api/resolve/export")
    def api_resolve_export(request: Request, body: ResolveExportRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        inputs_dir = ep_dir / "inputs"
        client_ip = normalize_ip(request.client.host if request.client else "")
        burn_subs = bool(body.export_video and body.video_burn_subs)
        # The subtitle text is needed to burn it after Resolve finishes; always extract it
        # when burning is requested, even if the user did not separately tick "export SRT".
        export_srt = bool(body.export_srt or burn_subs)
        try:
            mode, agent = resolve_hub.resolve_target(client_ip, body.agent_id)
            if mode == "missing_agent":
                raise RuntimeError(
                    f"当前电脑 ({client_ip}) 未连接达芬奇桥接代理，请先在本机下载并运行桥接代理后再导出。"
                )
            if mode == "agent" and agent is not None:
                res = resolve_hub.dispatch(
                    agent.agent_id,
                    {
                        "action": "export",
                        "channel_folder": body.channel_folder,
                        "episode_folder": body.episode_folder,
                        "inputs_dir": str(inputs_dir),
                        "vo_tracks": body.vo_tracks,
                        "me_tracks": body.me_tracks,
                        "export_video": body.export_video,
                        "export_srt": export_srt,
                        "video_codec": body.video_codec,
                        "video_audio": body.video_audio,
                        "video_burn_subs": body.video_burn_subs,
                    },
                    timeout=1800.0,
                )
                inputs_dir.mkdir(parents=True, exist_ok=True)
                tinfo_path = inputs_dir / "timeline_info.json"
                if not tinfo_path.exists():
                    tinfo_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                chk = _inputs_checklist(inputs_dir)
                exported_keys = list((res.get("exported") or {}).keys())
                if exported_keys and not any(chk.get(k) for k in exported_keys):
                    raise RuntimeError("远程达芬奇报告导出完成，但服务器 inputs 目录未收到文件，请检查代理终端日志。")
            else:
                res = export_current_timeline_to_episode(
                    inputs_dir=inputs_dir,
                    cache_root=settings.paths.cache_root,
                    vo_tracks=body.vo_tracks,
                    me_tracks=body.me_tracks,
                    export_video=body.export_video,
                    export_srt=export_srt,
                    video_codec=body.video_codec,
                    video_audio=body.video_audio,
                    video_burn_subs=body.video_burn_subs,
                )
            if burn_subs:
                if res.get("native_subtitle_burned"):
                    # Resolve 21.2.2+ already burned the subtitles natively: no re-encode,
                    # no quality loss, and no second subtitle pass.
                    print("[PublishDeck] 字幕已由达芬奇 21.2.2+ 原生烧录完成")
                    res = {**res, "subtitle_burn": {"applied": True, "engine": "resolve-native"}}
                else:
                    # Resolve Studio 21.2.1 accepts ExportSubtitle/BurnIn but renders no
                    # subtitle pixels. Burn with libass here, after the master has arrived,
                    # and only replace it once FFmpeg output passes validation.
                    print(f"[PublishDeck] 烧录母版字幕: {inputs_dir / 'master_video.mp4'}")
                    burn_info = burn_subtitles_into_video(
                        inputs_dir / "master_video.mp4",
                        inputs_dir / "source.srt",
                        on_log=print,
                    )
                    print(f"[PublishDeck] 字幕烧录完成: {burn_info}")
                    res = {**res, "subtitle_burn": burn_info}
            return {**res, "inputs": _inputs_checklist(inputs_dir)}
        except Exception as exc:
            # Keep the real reason in the server log: the browser alert only shows it to
            # the person who clicked export, which is not enough to debug remote agents.
            import traceback

            print(f"[PublishDeck] Resolve export FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/resolve/import")
    def api_resolve_import(request: Request, body: ResolveImportRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        lang_dir = ep_dir / body.lang_code
        audio_name = f"final_mix_{body.lang_code}.wav" if body.use_mix else f"dub_aligned_{body.lang_code}.wav"
        srt_name = f"final_{body.lang_code}.srt"
        audio_wav = lang_dir / audio_name
        srt_path = lang_dir / srt_name
        if not audio_wav.exists() or not srt_path.exists():
            raise HTTPException(status_code=404, detail=f"Missing {audio_wav.name} or {srt_path.name} in {lang_dir}")
        client_ip = normalize_ip(request.client.host if request.client else "")
        try:
            mode, agent = resolve_hub.resolve_target(client_ip, body.agent_id)
            if mode == "missing_agent":
                raise RuntimeError(
                    f"当前电脑 ({client_ip}) 未连接达芬奇桥接代理，请先在本机运行桥接代理后再回导。"
                )
            if mode == "agent" and agent is not None:
                ch_q = quote(body.channel_folder, safe="")
                ep_q = quote(body.episode_folder, safe="")
                return resolve_hub.dispatch(
                    agent.agent_id,
                    {
                        "action": "import",
                        "channel_folder": body.channel_folder,
                        "episode_folder": body.episode_folder,
                        "lang_code": body.lang_code,
                        "audio_path": str(audio_wav),
                        "srt_path": str(srt_path),
                        "audio_url": f"/review/{ch_q}/{ep_q}/{body.lang_code}/{audio_name}",
                        "srt_url": f"/review/{ch_q}/{ep_q}/{body.lang_code}/{srt_name}",
                        "vo_tracks": body.vo_tracks,
                    },
                    timeout=180.0,
                )
            return import_localized_to_resolve(body.lang_code, audio_wav, srt_path, vo_tracks=body.vo_tracks)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/episodes/run", status_code=202)
    def api_run_episode(request: Request, body: RunEpisodeRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        inputs_dir = ep_dir / "inputs"
        srt_path = inputs_dir / "source.srt"
        video_path = inputs_dir / "master_video.mp4"
        if not srt_path.exists() or not video_path.exists():
            raise HTTPException(status_code=400, detail="inputs/source.srt and inputs/master_video.mp4 are required")

        inline_meta = None
        if body.meta_title.strip():
            inline_meta = YouTubeMetadata(
                title=body.meta_title.strip(),
                description=body.meta_description.strip() or body.meta_title.strip(),
                tags=[t.strip() for t in body.meta_tags.split(",") if t.strip()],
                hashtags=[],
            )
        inline_slots = None
        if any(x.strip() for x in (body.thumb_badge, body.thumb_headline, body.thumb_subtext)):
            inline_slots = {
                k: v.strip()
                for k, v in (("badge", body.thumb_badge), ("headline", body.thumb_headline), ("subtext", body.thumb_subtext))
                if v.strip()
            }

        spec = EpisodeJobSpec(
            episode_dir=ep_dir,
            source_srt=srt_path,
            master_video=video_path,
            source_lang=body.source_lang,
            targets=body.targets,
            sfx_wav=inputs_dir / "stem_sfx.wav" if (inputs_dir / "stem_sfx.wav").exists() else None,
            bgm_wav=inputs_dir / "stem_bgm.wav" if (inputs_dir / "stem_bgm.wav").exists() else None,
            me_wav=inputs_dir / "stem_me.wav" if (inputs_dir / "stem_me.wav").exists() else None,
            vo_wav=inputs_dir / "stem_vo.wav" if (inputs_dir / "stem_vo.wav").exists() else None,
            meta_json=inputs_dir / "source_meta.json" if (inputs_dir / "source_meta.json").exists() else None,
            source_meta_inline=inline_meta,
            thumb_base=inputs_dir / "thumb_base.png" if (inputs_dir / "thumb_base.png").exists() else None,
            thumb_ref=inputs_dir / "thumb_ref.jpg" if (inputs_dir / "thumb_ref.jpg").exists() else None,
            thumb_mode=body.thumb_mode,
            thumb_copy=inputs_dir / "thumb_copy.json" if (inputs_dir / "thumb_copy.json").exists() else None,
            thumb_copy_inline=inline_slots,
            glossary_path=inputs_dir / "glossary.json" if (inputs_dir / "glossary.json").exists() else None,
            skip_existing=body.skip_existing,
            auto_separate_vocals=body.auto_separate_vocals,
        )
        client_host = request.client.host if request.client else "lan"
        rec = jm.submit(body.channel_folder, body.episode_folder, settings.paths.output_root, spec, submitted_by=client_host)
        return rec.model_dump()

    @app.post("/api/episodes/generate-thumbnails", status_code=202)
    def api_generate_thumbnails(request: Request, body: GenerateThumbnailsRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        langs = load_languages(l_path).languages
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        targets = list(body.targets)
        if not targets:
            existing = [c for c in inspect_episode_language_status(ep_dir).keys() if c != body.source_lang and c in langs]
            targets = existing or [c for c in langs.keys() if c != body.source_lang]
        inline_slots = None
        if any(x.strip() for x in (body.thumb_badge, body.thumb_headline, body.thumb_subtext)):
            inline_slots = {
                k: v.strip()
                for k, v in (("badge", body.thumb_badge), ("headline", body.thumb_headline), ("subtext", body.thumb_subtext))
                if v.strip()
            }

        def _task(cur_settings, cur_langs, on_progress):
            generate_episode_thumbnails(
                episode_dir=ep_dir,
                source_lang=body.source_lang,
                targets=targets,
                settings=cur_settings,
                langs=cur_langs,
                mode=body.mode,
                force=body.force,
                video_id=body.video_id,
                source_slots=inline_slots,
                on_progress=on_progress,
            )

        client_host = request.client.host if request.client else "lan"
        rec = jm.submit_task(
            body.channel_folder,
            body.episode_folder,
            settings.paths.output_root,
            task_type="thumbnails",
            targets=targets,
            fn=_task,
            source_lang=body.source_lang,
            submitted_by=client_host,
        )
        return rec.model_dump()

    @app.post("/api/episodes/retranslate-meta", status_code=202)
    def api_retranslate_meta(request: Request, body: RetranslateMetaRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        langs = load_languages(l_path).languages
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel_folder, body.episode_folder)
        targets = list(body.targets)
        if not targets:
            existing = [c for c in inspect_episode_language_status(ep_dir).keys() if c != body.source_lang and c in langs]
            targets = existing or [c for c in langs.keys() if c != body.source_lang]

        def _task(cur_settings, cur_langs, on_progress):
            retranslate_episode_metadata(
                episode_dir=ep_dir,
                source_lang=body.source_lang,
                targets=targets,
                settings=cur_settings,
                langs=cur_langs,
                on_progress=on_progress,
            )

        client_host = request.client.host if request.client else "lan"
        rec = jm.submit_task(
            body.channel_folder,
            body.episode_folder,
            settings.paths.output_root,
            task_type="retranslate_meta",
            targets=targets,
            fn=_task,
            source_lang=body.source_lang,
            submitted_by=client_host,
        )
        return rec.model_dump()

    @app.get("/api/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        return [j.model_dump() for j in jm.list_jobs()]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        rec = jm.get_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found")
        return rec.model_dump()

    @app.post("/api/jobs/{job_id}/pause")
    def pause_job(job_id: str) -> dict[str, Any]:
        try:
            return jm.pause_job(job_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/resume")
    def resume_job(job_id: str) -> dict[str, Any]:
        try:
            return jm.resume_job(job_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        try:
            rec = jm.delete_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        return {"ok": True, "job": rec.model_dump()}

    @app.post("/api/episode/rerender-thumb")
    def rerender_thumb(body: RerenderThumbRequest) -> dict[str, Any]:
        settings = load_settings(s_path)
        langs = load_languages(l_path).languages
        if body.lang not in langs:
            raise HTTPException(status_code=400, detail=f"Unknown language: {body.lang}")
        ep_dir = resolve_episode_dir(settings.paths.output_root, body.channel, body.episode)
        base_img = ep_dir / "inputs" / "thumb_base.png"
        if not base_img.exists():
            raise HTTPException(status_code=404, detail=f"Thumbnail base image not found: {base_img}")

        lang_dir = ep_dir / body.lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        copy_path = lang_dir / f"thumb_copy_{body.lang}.json"
        copy_path.write_text(json.dumps(body.slots, ensure_ascii=False, indent=2), encoding="utf-8")
        tmpl = load_thumbnail_template("config/thumbnail_template.example.yaml")
        out_png = render_thumbnail(base_img, body.slots, tmpl, body.lang, langs[body.lang], lang_dir / f"thumb_{body.lang}.png")
        return {"thumb_png": str(out_png), "copy_json": str(copy_path)}

    @app.get("/review/{channel}/{episode}/{subpath:path}")
    def serve_episode_file(channel: str, episode: str, subpath: str) -> FileResponse:
        settings = load_settings(s_path)
        ep_dir = resolve_episode_dir(settings.paths.output_root, channel, episode)
        target = (ep_dir / subpath).resolve()
        if not target.is_relative_to(ep_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path=str(target))

    return app
