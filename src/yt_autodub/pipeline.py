from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from yt_autodub.audio_mixer import mix_audio_tracks, mux_video_audio, probe_duration
from yt_autodub.config import LanguageConfig, Settings, load_glossary, load_llm_api_key
from yt_autodub.ollama_client import create_llm_client
from yt_autodub.review_board import build_review_board
from yt_autodub.srt_translator import translate_srt_file
from yt_autodub.subtitle_aligner import regenerate_subtitles
from yt_autodub.thumbnail_localizer import (
    edit_thumbnail_gemini,
    load_thumbnail_template,
    render_thumbnail,
    transcreate_thumbnail_copy,
)
from yt_autodub.tts_dubber import dub_multi_language
from yt_autodub.vocal_separator import separate_vocals_and_bgm
from yt_autodub.youtube_sync import pull_thumbnail_image
from yt_autodub.yt_copy_translator import YouTubeMetadata, load_yt_metadata, translate_yt_copy


class EpisodeJobSpec(BaseModel):
    episode_dir: Path
    source_srt: Path
    master_video: Path
    source_lang: str = "zh"
    targets: list[str] = Field(default_factory=lambda: ["en", "ja"])
    sfx_wav: Path | None = None
    bgm_wav: Path | None = None
    me_wav: Path | None = None
    vo_wav: Path | None = None
    work_dir: Path | None = None
    meta_json: Path | None = None
    source_meta_inline: YouTubeMetadata | None = None
    thumb_base: Path | None = None
    thumb_ref: Path | None = None
    thumb_mode: Literal["auto", "gemini_edit", "template"] | None = None
    thumb_template: Path = Path("config/thumbnail_template.example.yaml")
    thumb_copy: Path | None = None
    thumb_copy_inline: dict[str, str] | None = None
    glossary_path: Path | None = None
    skip_existing: bool = True
    auto_separate_vocals: bool = False


def _file_sig(p: Path | None, hash_small_bytes: int = 2_000_000) -> str:
    if p is None or not p.exists() or not p.is_file():
        return ""
    st = p.stat()
    if st.st_size <= hash_small_bytes:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        return f"{st.st_size}:{digest}"
    return f"{st.st_size}:{st.st_mtime_ns}"


def _json_sig(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_fp(lang_dir: Path, code: str) -> dict[str, str]:
    fp_file = lang_dir / f"build_fingerprints_{code}.json"
    if not fp_file.exists():
        return {}
    try:
        data = json.loads(fp_file.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_fp(lang_dir: Path, code: str, fp: dict[str, str]) -> None:
    lang_dir.mkdir(parents=True, exist_ok=True)
    (lang_dir / f"build_fingerprints_{code}.json").write_text(
        json.dumps(fp, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _compute_lang_fingerprints(
    spec: EpisodeJobSpec,
    code: str,
    lang_cfg: LanguageConfig,
    settings: Settings,
    master_dur: float,
    glossary_path: Path | None,
    source_meta: YouTubeMetadata | None,
    source_slots: dict[str, str] | None,
    thumb_strategy: str | None,
) -> dict[str, str]:
    gl_sig = _file_sig(glossary_path)
    srt_fp = _json_sig({"src": _file_sig(spec.source_srt), "lang": code, "src_lang": spec.source_lang, "glossary": gl_sig})
    meta_fp = _json_sig({"meta": source_meta.model_dump() if source_meta else None, "lang": code, "src_lang": spec.source_lang, "glossary": gl_sig})
    dub_fp = _json_sig({
        "srt_fp": srt_fp,
        "voice": lang_cfg.voice,
        "engine": lang_cfg.tts_engine,
        "lang": lang_cfg.voice_rtx_lang,
        "pron": lang_cfg.pronunciation_map,
        "dur": round(master_dur, 2),
    })
    mix_fp = _json_sig({
        "dub_fp": dub_fp,
        "vid": _file_sig(spec.master_video),
        "me": _file_sig(spec.me_wav),
        "bgm": _file_sig(spec.bgm_wav),
        "sfx": _file_sig(spec.sfx_wav),
    })
    thumb_fp = _json_sig({
        "strategy": thumb_strategy,
        "ref": _file_sig(spec.thumb_ref),
        "base": _file_sig(spec.thumb_base),
        "slots": source_slots,
        "model": settings.thumbnail.gemini_image_model,
        "size": settings.thumbnail.image_size,
        "lang": code,
    })
    return {"srt": srt_fp, "meta": meta_fp, "dub": dub_fp, "mix": mix_fp, "thumb": thumb_fp}


def _stage_unchanged(
    prev_fp: dict[str, str],
    cur_fp: dict[str, str],
    key: str,
    output_exists: bool,
    skip_existing: bool,
    extra_force: bool = False,
) -> bool:
    if not skip_existing or not output_exists or extra_force:
        return False
    if key in prev_fp:
        return prev_fp[key] == cur_fp[key]
    return True


def _write_mix_meta(
    lang_dir: Path,
    code: str,
    me_wav: Path | None,
    bgm_wav: Path | None,
    sfx_wav: Path | None,
) -> None:
    has_bg = any(p is not None and p.exists() for p in (me_wav, bgm_wav, sfx_wav))
    (lang_dir / f"mix_meta_{code}.json").write_text(
        json.dumps(
            {
                "has_bgm_sfx": has_bg,
                "me_wav": str(me_wav) if me_wav else None,
                "bgm_wav": str(bgm_wav) if bgm_wav else None,
                "sfx_wav": str(sfx_wav) if sfx_wav else None,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def inspect_episode_language_status(episode_dir: str | Path) -> dict[str, dict[str, bool]]:
    root = Path(episode_dir)
    if not root.exists():
        return {}
    inputs_dir = root / "inputs"
    bg_stems = [p for p in (inputs_dir / "stem_me.wav", inputs_dir / "stem_bgm.wav", inputs_dir / "stem_sfx.wav") if p.exists()]
    status: dict[str, dict[str, bool]] = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name == "inputs" or d.name.startswith((".", "#", "@")):
            continue
        code = d.name
        has_srt = (d / f"final_{code}.srt").exists()
        has_video = (d / f"final_{code}.mp4").exists()
        mix_wav = d / f"final_mix_{code}.wav"
        has_mix = mix_wav.exists()
        mix_meta_file = d / f"mix_meta_{code}.json"
        if mix_meta_file.exists():
            try:
                has_bgm_sfx = bool(json.loads(mix_meta_file.read_text(encoding="utf-8")).get("has_bgm_sfx", False))
            except Exception:
                has_bgm_sfx = False
        elif not bg_stems:
            has_bgm_sfx = False
        else:
            ref_out = mix_wav if has_mix else (d / f"final_{code}.mp4")
            if ref_out.exists():
                out_mtime = ref_out.stat().st_mtime
                oldest_bg = min(p.stat().st_mtime for p in bg_stems)
                has_bgm_sfx = out_mtime >= oldest_bg
            else:
                has_bgm_sfx = False
        status[code] = {
            "has_segments": (d / f"segments_{code}.json").exists(),
            "has_meta": (d / f"meta_yt_{code}.json").exists(),
            "has_dub": (d / f"dub_aligned_{code}.wav").exists() and (d / f"dub_manifest_{code}.json").exists(),
            "has_srt": has_srt,
            "has_vtt": (d / f"final_{code}.vtt").exists(),
            "has_mix": has_mix,
            "has_bgm_sfx": has_bgm_sfx,
            "has_video": has_video,
            "has_thumb": (d / f"thumb_{code}.png").exists(),
            "completed": has_video and has_srt,
        }
    return status


def _resolve_thumb_strategy(
    mode: Literal["auto", "gemini_edit", "template"],
    thumb_ref: Path | None,
    thumb_base: Path | None,
    source_slots: dict[str, str] | None,
    gemini_key: str,
) -> Literal["gemini_edit", "template"] | None:
    has_ref = bool(thumb_ref and thumb_ref.exists())
    has_base = bool(thumb_base and thumb_base.exists())
    if mode == "gemini_edit":
        return "gemini_edit" if (has_ref or has_base) else None
    if mode == "template":
        return "template" if (has_base and source_slots) else None
    # auto
    if has_ref and gemini_key.strip():
        return "gemini_edit"
    if has_base and source_slots:
        return "template"
    return None


def execute_episode_pipeline(
    spec: EpisodeJobSpec,
    settings: Settings,
    langs: dict[str, LanguageConfig],
    on_progress: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    def _emit(stage: str, msg: str) -> None:
        if on_progress:
            on_progress(stage, msg)

    out = spec.episode_dir
    out.mkdir(parents=True, exist_ok=True)
    channel_dir = out.parent
    glossary_path = spec.glossary_path or (channel_dir / "glossary.json" if (channel_dir / "glossary.json").exists() else None)
    glossary_obj = load_glossary(glossary_path) if glossary_path else None
    thumb_tmpl_path = spec.thumb_template
    if not thumb_tmpl_path.exists() and (channel_dir / "thumb_template.yaml").exists():
        thumb_tmpl_path = channel_dir / "thumb_template.yaml"

    work_dir = spec.work_dir or (Path(settings.paths.cache_root) / "work" / uuid.uuid4().hex[:8])
    work_dir.mkdir(parents=True, exist_ok=True)

    _emit("probing", f"Probing master video: {spec.master_video.name}")
    master_dur = probe_duration(spec.master_video)

    if spec.auto_separate_vocals and spec.me_wav is None and spec.sfx_wav is None and spec.bgm_wav is None:
        inputs_dir = out / "inputs"
        auto_vo = inputs_dir / "stem_vo.wav"
        auto_me = inputs_dir / "stem_me.wav"
        if not auto_me.exists():
            _emit("separating", "Separating vocals & BGM via BS-RoFormer")
            separate_vocals_and_bgm(spec.master_video, auto_vo, auto_me, settings, work_dir=work_dir / "sep")
        spec.me_wav = auto_me
        if spec.vo_wav is None and auto_vo.exists():
            spec.vo_wav = auto_vo

    source_meta = spec.source_meta_inline
    if source_meta is None and spec.meta_json and spec.meta_json.exists():
        source_meta = load_yt_metadata(spec.meta_json)

    source_slots = spec.thumb_copy_inline
    if source_slots is None and spec.thumb_copy and spec.thumb_copy.exists():
        source_slots = json.loads(spec.thumb_copy.read_text(encoding="utf-8"))

    tmpl = (
        load_thumbnail_template(thumb_tmpl_path)
        if (spec.thumb_base and spec.thumb_base.exists() and source_slots)
        else None
    )
    gemini_key = load_llm_api_key("gemini", settings.effective_llm().secrets_path)
    thumb_mode = spec.thumb_mode or settings.thumbnail.mode
    thumb_strategy = _resolve_thumb_strategy(thumb_mode, spec.thumb_ref, spec.thumb_base, source_slots, gemini_key)
    if thumb_strategy == "template" and tmpl is None:
        tmpl = load_thumbnail_template(thumb_tmpl_path)

    segments_by_lang: dict[str, Path] = {}
    thumb_copies_by_lang: dict[str, dict[str, str]] = {}
    lang_plan: dict[str, dict[str, Any]] = {}

    try:
        with create_llm_client(settings) as client:
            did_llm_work = False
            try:
                for code in spec.targets:
                    lang_dir = out / code
                    lang_dir.mkdir(parents=True, exist_ok=True)
                    seg_file = lang_dir / f"segments_{code}.json"
                    meta_out = lang_dir / f"meta_yt_{code}.json"
                    thumb_out = lang_dir / f"thumb_{code}.png"
                    thumb_copy_out = lang_dir / f"thumb_copy_{code}.json"

                    prev_fp = _load_fp(lang_dir, code)
                    cur_fp = _compute_lang_fingerprints(
                        spec, code, langs[code], settings, master_dur, glossary_path, source_meta, source_slots, thumb_strategy
                    )

                    need_srt = not _stage_unchanged(prev_fp, cur_fp, "srt", seg_file.exists(), spec.skip_existing)
                    need_meta = source_meta is not None and not _stage_unchanged(prev_fp, cur_fp, "meta", meta_out.exists(), spec.skip_existing)
                    need_thumb = thumb_strategy is not None and not _stage_unchanged(prev_fp, cur_fp, "thumb", thumb_out.exists(), spec.skip_existing)
                    need_thumb_copy = thumb_strategy == "template" and tmpl is not None and source_slots is not None and need_thumb

                    dub_wav = lang_dir / f"dub_aligned_{code}.wav"
                    manifest_path = lang_dir / f"dub_manifest_{code}.json"
                    need_dub = need_srt or not _stage_unchanged(
                        prev_fp, cur_fp, "dub", dub_wav.exists() and manifest_path.exists(), spec.skip_existing
                    )
                    final_srt = lang_dir / f"final_{code}.srt"
                    final_vtt = lang_dir / f"final_{code}.vtt"
                    need_align = need_dub or not (spec.skip_existing and final_srt.exists() and final_vtt.exists())

                    final_mp4 = lang_dir / f"final_{code}.mp4"
                    has_bg_now = any(p is not None and p.exists() for p in (spec.me_wav, spec.bgm_wav, spec.sfx_wav))
                    legacy_dry_upgrade = False
                    if has_bg_now and "mix" not in prev_fp:
                        mm_file = lang_dir / f"mix_meta_{code}.json"
                        if mm_file.exists():
                            try:
                                legacy_dry_upgrade = not bool(json.loads(mm_file.read_text(encoding="utf-8")).get("has_bgm_sfx", False))
                            except Exception:
                                pass
                    need_mix = need_dub or not _stage_unchanged(
                        prev_fp, cur_fp, "mix", final_mp4.exists(), spec.skip_existing, extra_force=legacy_dry_upgrade
                    )

                    lang_plan[code] = {
                        "prev_fp": prev_fp,
                        "cur_fp": cur_fp,
                        "need_dub": need_dub,
                        "need_align": need_align,
                        "need_mix": need_mix,
                        "need_thumb": need_thumb,
                    }

                    if not (need_srt or need_meta or need_thumb_copy):
                        _emit("translating", f"Skipping LLM translation for [{code}] (unchanged)")
                        segments_by_lang[code] = seg_file
                        continue

                    did_llm_work = True
                    _emit("translating", f"Translating SRT/copy/thumbnail for [{code}]")
                    if need_srt:
                        _, seg_out = translate_srt_file(
                            srt_path=spec.source_srt,
                            source_lang=spec.source_lang,
                            target_lang_code=code,
                            target_cfg=langs[code],
                            client=client,
                            glossary=glossary_obj,
                            chunk_size=settings.srt.chunk_size,
                            context_window=settings.srt.context_window,
                            out_dir=lang_dir,
                            on_chunk_progress=lambda done, total, c=code: _emit("translating", f"[{c}] SRT chunk {done}/{total}"),
                        )
                        segments_by_lang[code] = seg_out
                        prev_fp["srt"] = cur_fp["srt"]
                        _save_fp(lang_dir, code, prev_fp)
                    else:
                        segments_by_lang[code] = seg_file

                    if need_meta and source_meta is not None:
                        t_meta = translate_yt_copy(
                            source=source_meta,
                            source_lang=spec.source_lang,
                            target_lang_code=code,
                            target_cfg=langs[code],
                            client=client,
                            glossary=glossary_obj,
                        )
                        meta_out.write_text(
                            json.dumps(t_meta.model_dump(), ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        prev_fp["meta"] = cur_fp["meta"]
                        _save_fp(lang_dir, code, prev_fp)

                    if need_thumb_copy and tmpl is not None and source_slots is not None:
                        t_slots = transcreate_thumbnail_copy(
                            source_slots=source_slots,
                            source_lang=spec.source_lang,
                            target_lang_code=code,
                            target_cfg=langs[code],
                            template=tmpl,
                            client=client,
                            glossary=glossary_obj,
                        )
                        thumb_copies_by_lang[code] = t_slots
                        thumb_copy_out.write_text(
                            json.dumps(t_slots, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
            finally:
                if did_llm_work:
                    _emit("unloading_llm", f"Unloading {settings.effective_llm().model} from VRAM")
                    try:
                        client.unload()
                    except Exception:
                        pass

            pending_dub: dict[str, Path] = {}
            dub_outputs: dict[str, tuple[Path, Path]] = {}
            for code, seg_path in segments_by_lang.items():
                dub_wav = out / code / f"dub_aligned_{code}.wav"
                manifest_path = out / code / f"dub_manifest_{code}.json"
                if not lang_plan[code]["need_dub"] and dub_wav.exists() and manifest_path.exists():
                    _emit("dubbing", f"Skipping VoiceRTX dubbing for [{code}] (unchanged)")
                    dub_outputs[code] = (dub_wav, manifest_path)
                else:
                    pending_dub[code] = seg_path

            if pending_dub:
                _emit("dubbing", f"Dubbing {len(pending_dub)} language(s) via VoiceRTX")
                new_dubs = dub_multi_language(
                    segments_by_lang=pending_dub,
                    languages=langs,
                    settings=settings,
                    master_duration=master_dur,
                    out_dir=out,
                    ollama_client=client,
                    condense_overtime=True,
                    scratch_dir=work_dir / "segs",
                )
                dub_outputs.update(new_dubs)
                for code in new_dubs:
                    lp = lang_plan[code]
                    lp["prev_fp"]["dub"] = lp["cur_fp"]["dub"]
                    _save_fp(out / code, code, lp["prev_fp"])

        for code in spec.targets:
            dub_wav, manifest_path = dub_outputs[code]
            lang_dir = out / code
            lp = lang_plan[code]
            prev_fp = lp["prev_fp"]
            cur_fp = lp["cur_fp"]

            if not lp["need_align"]:
                _emit("aligning", f"Skipping forced-alignment for [{code}] (unchanged)")
            else:
                _emit("aligning", f"Forced-aligning subtitles for [{code}] via MMS_FA")
                regenerate_subtitles(
                    dub_wav=dub_wav,
                    manifest_path=manifest_path,
                    lang_code=code,
                    lang_cfg=langs[code],
                    settings=settings,
                    master_duration=master_dur,
                    out_dir=lang_dir,
                    use_forced_aligner=True,
                )

            final_mp4 = lang_dir / f"final_{code}.mp4"
            if not lp["need_mix"]:
                _emit("mixing", f"Skipping audio mix & mux for [{code}] (unchanged)")
            else:
                _emit("mixing", f"Mixing audio & lossless muxing for [{code}]")
                mix_wav = mix_audio_tracks(
                    dub_wav=dub_wav,
                    out_wav=lang_dir / f"final_mix_{code}.wav",
                    master_duration=master_dur,
                    sfx_wav=spec.sfx_wav,
                    bgm_wav=spec.bgm_wav,
                    me_wav=spec.me_wav,
                )
                _write_mix_meta(lang_dir, code, spec.me_wav, spec.bgm_wav, spec.sfx_wav)
                mux_video_audio(
                    master_video=spec.master_video,
                    mix_wav=mix_wav,
                    out_mp4=final_mp4,
                    master_duration=master_dur,
                )
                prev_fp["mix"] = cur_fp["mix"]
                _save_fp(lang_dir, code, prev_fp)

            thumb_png = lang_dir / f"thumb_{code}.png"
            if not lp["need_thumb"]:
                _emit("thumbnails", f"Skipping thumbnail for [{code}] (unchanged)")
            elif thumb_strategy == "gemini_edit":
                src_img = spec.thumb_ref if (spec.thumb_ref and spec.thumb_ref.exists()) else spec.thumb_base
                if src_img is not None:
                    _emit("thumbnails", f"Editing thumbnail for [{code}] via Gemini ({settings.thumbnail.gemini_image_model})")
                    meta_hint = None
                    meta_file = lang_dir / f"meta_yt_{code}.json"
                    if meta_file.exists():
                        try:
                            meta_hint = {"title": json.loads(meta_file.read_text(encoding="utf-8")).get("title", "")}
                        except Exception:
                            meta_hint = None
                    edit_thumbnail_gemini(
                        source_image=src_img,
                        source_lang=spec.source_lang,
                        target_lang_code=code,
                        target_cfg=langs[code],
                        out_png=thumb_png,
                        api_key=gemini_key,
                        model=settings.thumbnail.gemini_image_model,
                        image_size=settings.thumbnail.image_size,
                        target_copy_hint=meta_hint,
                        glossary=glossary_obj,
                    )
                    prev_fp["thumb"] = cur_fp["thumb"]
                    _save_fp(lang_dir, code, prev_fp)
            elif thumb_strategy == "template" and spec.thumb_base is not None and tmpl is not None and code in thumb_copies_by_lang:
                _emit("thumbnails", f"Rendering 1280x720 thumbnail for [{code}]")
                render_thumbnail(
                    base_image=spec.thumb_base,
                    slot_texts=thumb_copies_by_lang[code],
                    template=tmpl,
                    lang_code=code,
                    lang_cfg=langs[code],
                    out_png=thumb_png,
                )
                prev_fp["thumb"] = cur_fp["thumb"]
                _save_fp(lang_dir, code, prev_fp)
    finally:
        if spec.work_dir is None:
            shutil.rmtree(work_dir, ignore_errors=True)

    _emit("review_board", "Building HTML review board")
    meta_for_board = spec.meta_json
    if meta_for_board is None and source_meta is not None:
        meta_for_board = out / "inputs" / "source_meta.json"
        meta_for_board.parent.mkdir(parents=True, exist_ok=True)
        meta_for_board.write_text(json.dumps(source_meta.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    board_path = build_review_board(out, source_meta_path=meta_for_board)
    return {
        "episode_dir": str(out),
        "master_duration": master_dur,
        "languages": list(dub_outputs.keys()),
        "review_board": str(board_path),
    }


def generate_episode_thumbnails(
    episode_dir: str | Path,
    source_lang: str,
    targets: list[str],
    settings: Settings,
    langs: dict[str, LanguageConfig],
    mode: Literal["auto", "gemini_edit", "template"] | None = None,
    force: bool = True,
    video_id: str | None = None,
    source_slots: dict[str, str] | None = None,
    thumb_template: str | Path = "config/thumbnail_template.example.yaml",
    on_progress: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    def _emit(stage: str, msg: str) -> None:
        if on_progress:
            on_progress(stage, msg)

    out = Path(episode_dir)
    inputs_dir = out / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    channel_dir = out.parent
    glossary_path = inputs_dir / "glossary.json"
    if not glossary_path.exists() and (channel_dir / "glossary.json").exists():
        glossary_path = channel_dir / "glossary.json"
    glossary_obj = load_glossary(glossary_path) if glossary_path.exists() else None

    if not video_id and (out / "episode_meta.json").exists():
        try:
            ep_meta = json.loads((out / "episode_meta.json").read_text(encoding="utf-8"))
            video_id = ep_meta.get("video_id") or None
        except Exception:
            video_id = None

    thumb_ref = inputs_dir / "thumb_ref.jpg"
    thumb_base = inputs_dir / "thumb_base.png"
    effective_mode = mode or settings.thumbnail.mode

    if effective_mode in ("auto", "gemini_edit") and not thumb_ref.exists() and video_id:
        _emit("thumbnails", f"Pulling original YouTube thumbnail for {video_id}")
        pull_thumbnail_image(video_id, thumb_ref)

    if source_slots is None and (inputs_dir / "thumb_copy.json").exists():
        try:
            source_slots = json.loads((inputs_dir / "thumb_copy.json").read_text(encoding="utf-8"))
        except Exception:
            source_slots = None

    gemini_key = load_llm_api_key("gemini", settings.effective_llm().secrets_path)
    strategy = _resolve_thumb_strategy(effective_mode, thumb_ref, thumb_base, source_slots, gemini_key)
    if strategy is None:
        raise ValueError(
            "无法生成封面：缺少原封面图 inputs/thumb_ref.jpg（或未配置 Gemini API Key），"
            "也未上传无字底图 inputs/thumb_base.png + 封面文案。"
        )

    tmpl_path = Path(thumb_template)
    if not tmpl_path.exists() and (channel_dir / "thumb_template.yaml").exists():
        tmpl_path = channel_dir / "thumb_template.yaml"
    tmpl = load_thumbnail_template(tmpl_path) if strategy == "template" else None

    generated: list[str] = []
    skipped: list[str] = []

    if strategy == "gemini_edit":
        src_img = thumb_ref if thumb_ref.exists() else thumb_base
        for code in targets:
            if code not in langs:
                continue
            lang_dir = out / code
            lang_dir.mkdir(parents=True, exist_ok=True)
            out_png = lang_dir / f"thumb_{code}.png"
            if not force and out_png.exists():
                skipped.append(code)
                continue
            meta_hint = None
            meta_file = lang_dir / f"meta_yt_{code}.json"
            if meta_file.exists():
                try:
                    meta_hint = {"title": json.loads(meta_file.read_text(encoding="utf-8")).get("title", "")}
                except Exception:
                    meta_hint = None
            _emit("thumbnails", f"Editing thumbnail for [{code}] via Gemini")
            edit_thumbnail_gemini(
                source_image=src_img,
                source_lang=source_lang,
                target_lang_code=code,
                target_cfg=langs[code],
                out_png=out_png,
                api_key=gemini_key,
                model=settings.thumbnail.gemini_image_model,
                image_size=settings.thumbnail.image_size,
                target_copy_hint=meta_hint,
                glossary=glossary_obj,
            )
            generated.append(code)
    else:
        assert tmpl is not None and source_slots is not None
        with create_llm_client(settings) as client:
            try:
                for code in targets:
                    if code not in langs:
                        continue
                    lang_dir = out / code
                    lang_dir.mkdir(parents=True, exist_ok=True)
                    out_png = lang_dir / f"thumb_{code}.png"
                    if not force and out_png.exists():
                        skipped.append(code)
                        continue
                    _emit("thumbnails", f"Rendering template thumbnail for [{code}]")
                    t_slots = transcreate_thumbnail_copy(
                        source_slots=source_slots,
                        source_lang=source_lang,
                        target_lang_code=code,
                        target_cfg=langs[code],
                        template=tmpl,
                        client=client,
                        glossary=glossary_obj,
                    )
                    (lang_dir / f"thumb_copy_{code}.json").write_text(
                        json.dumps(t_slots, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    render_thumbnail(
                        base_image=thumb_base,
                        slot_texts=t_slots,
                        template=tmpl,
                        lang_code=code,
                        lang_cfg=langs[code],
                        out_png=out_png,
                    )
                    generated.append(code)
            finally:
                try:
                    client.unload()
                except Exception:
                    pass

    meta_for_board = inputs_dir / "source_meta.json"
    board_path = build_review_board(out, source_meta_path=meta_for_board if meta_for_board.exists() else None)
    return {
        "mode_used": strategy,
        "generated": generated,
        "skipped": skipped,
        "review_board": str(board_path),
        "inputs_thumb_ref": str(thumb_ref) if thumb_ref.exists() else None,
    }


def remix_episode_audio(
    episode_dir: str | Path,
    targets: list[str],
    settings: Settings,
    on_progress: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    def _emit(stage: str, msg: str) -> None:
        if on_progress:
            on_progress(stage, msg)

    out = Path(episode_dir)
    inputs_dir = out / "inputs"
    master_video = inputs_dir / "master_video.mp4"
    if not master_video.exists():
        raise FileNotFoundError("缺少母版视频 inputs/master_video.mp4，无法重新混音封装。")

    _emit("probing", f"Probing master video: {master_video.name}")
    master_dur = probe_duration(master_video)

    me_wav = inputs_dir / "stem_me.wav" if (inputs_dir / "stem_me.wav").exists() else None
    sfx_wav = inputs_dir / "stem_sfx.wav" if (inputs_dir / "stem_sfx.wav").exists() else None
    bgm_wav = inputs_dir / "stem_bgm.wav" if (inputs_dir / "stem_bgm.wav").exists() else None

    target_list = list(targets)
    if not target_list:
        target_list = [
            d.name
            for d in sorted(out.iterdir())
            if d.is_dir() and d.name != "inputs" and (d / f"dub_aligned_{d.name}.wav").exists()
        ]

    remixed: list[str] = []
    skipped: list[str] = []
    for code in target_list:
        lang_dir = out / code
        dub_wav = lang_dir / f"dub_aligned_{code}.wav"
        if not dub_wav.exists():
            _emit("mixing", f"Skipping [{code}]: dub_aligned_{code}.wav not found")
            skipped.append(code)
            continue
        _emit("mixing", f"Re-mixing audio & lossless muxing for [{code}]")
        mix_wav = mix_audio_tracks(
            dub_wav=dub_wav,
            out_wav=lang_dir / f"final_mix_{code}.wav",
            master_duration=master_dur,
            sfx_wav=sfx_wav,
            bgm_wav=bgm_wav,
            me_wav=me_wav,
        )
        _write_mix_meta(lang_dir, code, me_wav, bgm_wav, sfx_wav)
        mux_video_audio(
            master_video=master_video,
            mix_wav=mix_wav,
            out_mp4=lang_dir / f"final_{code}.mp4",
            master_duration=master_dur,
        )
        remixed.append(code)

    _emit("review_board", "Rebuilding HTML review board")
    meta_for_board = inputs_dir / "source_meta.json"
    board_path = build_review_board(out, source_meta_path=meta_for_board if meta_for_board.exists() else None)
    return {
        "remixed": remixed,
        "skipped": skipped,
        "review_board": str(board_path),
    }


def retranslate_episode_metadata(
    episode_dir: str | Path,
    source_lang: str,
    targets: list[str],
    settings: Settings,
    langs: dict[str, LanguageConfig],
    on_progress: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    def _emit(stage: str, msg: str) -> None:
        if on_progress:
            on_progress(stage, msg)

    out = Path(episode_dir)
    inputs_dir = out / "inputs"
    meta_path = inputs_dir / "source_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError("缺少原始文案 inputs/source_meta.json，无法重翻文案。")

    source_meta = load_yt_metadata(meta_path)
    glossary_path = inputs_dir / "glossary.json"
    glossary_obj = load_glossary(glossary_path) if glossary_path.exists() else None

    target_list = [c for c in targets if c in langs and c != source_lang]
    if not target_list:
        existing = [
            d.name
            for d in sorted(out.iterdir())
            if d.is_dir() and d.name != "inputs" and d.name in langs and d.name != source_lang
        ]
        target_list = existing or [c for c in langs.keys() if c != source_lang]

    retranslated: list[str] = []
    with create_llm_client(settings) as client:
        try:
            for code in target_list:
                _emit("metadata", f"Retranslating YouTube metadata for [{code}]")
                lang_dir = out / code
                lang_dir.mkdir(parents=True, exist_ok=True)
                translated = translate_yt_copy(
                    source=source_meta,
                    source_lang=source_lang,
                    target_lang_code=code,
                    target_cfg=langs[code],
                    client=client,
                    glossary=glossary_obj,
                )
                (lang_dir / f"meta_yt_{code}.json").write_text(
                    translated.model_dump_json(indent=2),
                    encoding="utf-8",
                )
                retranslated.append(code)
        finally:
            try:
                client.unload()
            except Exception:
                pass

    _emit("review_board", "Rebuilding HTML review board")
    board_path = build_review_board(out, source_meta_path=meta_path)
    return {
        "retranslated": retranslated,
        "review_board": str(board_path),
    }
