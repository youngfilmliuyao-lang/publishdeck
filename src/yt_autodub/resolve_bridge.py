from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

_VO_NAME_RE = re.compile(r"(?:^|\b)(?:VO|VOICE|DIALOG|人声|干声|旁白|配音)", re.IGNORECASE)
_RESOLVE_MODULES = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting\Modules"
_RESOLVE_LIB = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"


def markers_to_chapters(
    markers: dict[int, dict[str, Any]],
    fps: float,
    start_frame: int = 0,
) -> list[str]:
    """Convert DaVinci Resolve timeline markers into sorted YouTube chapter lines."""
    if fps <= 0:
        raise ValueError(f"Invalid fps: {fps}")
    chapters: list[tuple[float, str]] = []
    for frame_id, info in markers.items():
        rel_sec = max(0.0, (int(frame_id) - int(start_frame)) / fps)
        name = str(info.get("name") or info.get("note") or f"Chapter {len(chapters) + 1}").strip()
        chapters.append((rel_sec, name))
    chapters.sort(key=lambda x: x[0])

    total_max = chapters[-1][0] if chapters else 0.0
    use_hours = total_max >= 3600.0
    lines: list[str] = []
    for sec, name in chapters:
        total_s = int(round(sec))
        hrs, rem = divmod(total_s, 3600)
        mins, s = divmod(rem, 60)
        ts = f"{hrs}:{mins:02d}:{s:02d}" if use_hours else f"{mins:02d}:{s:02d}"
        lines.append(f"{ts} {name}")
    return lines


def build_export_stems_script(
    export_dir: str,
    vo_prefixes: tuple[str, ...] = ("VO",),
    sfx_prefixes: tuple[str, ...] = ("SFX",),
    bgm_prefixes: tuple[str, ...] = ("BGM",),
) -> str:
    """Generate a DaVinci Resolve 21.2.1 script (for MCP run_script_unsafe) to export master video & stems."""
    return f'''import json, time
from pathlib import Path

export_dir = Path(r"{export_dir}")
export_dir.mkdir(parents=True, exist_ok=True)

tl = project.GetCurrentTimeline()
if not tl:
    raise RuntimeError("No active timeline in DaVinci Resolve")

fps = float(tl.GetSetting("timelineFrameRate") or project.GetSetting("timelineFrameRate") or 30.0)
start_frame = int(tl.GetStartFrame())
end_frame = int(tl.GetEndFrame())
duration_sec = max(0.0, (end_frame - start_frame) / fps)
markers = tl.GetMarkers() or {{}}

track_count = int(tl.GetTrackCount("audio"))
orig_states = {{i: bool(tl.GetIsTrackEnabled("audio", i)) for i in range(1, track_count + 1)}}

def _set_tracks(prefixes):
    for i in range(1, track_count + 1):
        name = (tl.GetTrackName("audio", i) or "").upper()
        tl.SetTrackEnable("audio", i, any(name.startswith(p.upper()) for p in prefixes))

def _render_and_wait(settings_dict):
    project.SetRenderSettings(settings_dict)
    job_id = project.AddRenderJob()
    project.StartRendering([job_id])
    while project.IsRenderingInProgress():
        time.sleep(0.5)

try:
    project.SetCurrentRenderFormatAndCodec("mp4", "H264")
    _render_and_wait({{
        "TargetDir": str(export_dir),
        "CustomName": "master_video",
        "ExportVideo": True,
        "ExportAudio": False,
    }})

    project.SetCurrentRenderFormatAndCodec("wav", "LinearPCM")
    _set_tracks({list(sfx_prefixes)!r})
    _render_and_wait({{
        "TargetDir": str(export_dir),
        "CustomName": "stem_sfx",
        "ExportVideo": False,
        "ExportAudio": True,
    }})

    _set_tracks({list(bgm_prefixes)!r})
    _render_and_wait({{
        "TargetDir": str(export_dir),
        "CustomName": "stem_bgm",
        "ExportVideo": False,
        "ExportAudio": True,
    }})
finally:
    for i, enabled in orig_states.items():
        tl.SetTrackEnable("audio", i, enabled)

if int(tl.GetTrackCount("subtitle")) > 0:
    tl.Export(str(export_dir / "source.srt"), resolve.EXPORT_SRT, resolve.EXPORT_NONE)

info = {{
    "timeline_name": tl.GetName(),
    "fps": fps,
    "start_frame": start_frame,
    "end_frame": end_frame,
    "duration_sec": round(duration_sec, 3),
    "markers": markers,
}}
(export_dir / "timeline_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
result = info
'''


def build_import_localized_script(
    lang_code: str,
    dub_wav: str,
    srt_path: str,
    mix_wav: str | None = None,
    vo_prefixes: tuple[str, ...] = ("VO",),
) -> str:
    """Generate a DaVinci Resolve 21.2.1 script to round-trip import localized audio & SRT."""
    audio_to_import = mix_wav or dub_wav
    return f'''tl = project.GetCurrentTimeline()
if not tl:
    raise RuntimeError("No active timeline in DaVinci Resolve")

mp = project.GetMediaPool()
root = mp.GetRootFolder()

def _get_or_create(parent, name):
    for sub in parent.GetSubFolderList() or []:
        if sub.GetName() == name:
            return sub
    return mp.AddSubFolder(parent, name)

loc_folder = _get_or_create(root, "Localized")
lang_folder = _get_or_create(loc_folder, "{lang_code}")
mp.SetCurrentFolder(lang_folder)

imported = mp.ImportMedia([r"{audio_to_import}", r"{srt_path}"])
new_tl = tl.DuplicateTimeline(f"{{tl.GetName()}}_{lang_code}")
project.SetCurrentTimeline(new_tl)

for i in range(1, int(new_tl.GetTrackCount("audio")) + 1):
    tname = (new_tl.GetTrackName("audio", i) or "").upper()
    if any(tname.startswith(p.upper()) for p in {list(vo_prefixes)!r}):
        new_tl.SetTrackEnable("audio", i, False)

new_tl.AddTrack("audio")
new_tl.AddTrack("subtitle")
if imported:
    mp.AppendToTimeline(imported)
result = {{"timeline": new_tl.GetName(), "imported_count": len(imported or [])}}
'''


def connect_resolve() -> tuple[Any, Any]:
    """Connect directly to a running DaVinci Resolve instance on this machine."""
    os.environ.setdefault("RESOLVE_SCRIPT_API", r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting")
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", _RESOLVE_LIB)
    if _RESOLVE_MODULES not in sys.path:
        sys.path.append(_RESOLVE_MODULES)
    import DaVinciResolveScript as dvr  # type: ignore[import-not-found]

    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        raise RuntimeError("DaVinci Resolve 未运行或未开启外部脚本访问（Preferences -> System -> General -> External scripting: Local）")
    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject() if pm else None
    if project is None:
        raise RuntimeError("DaVinci Resolve 当前没有打开任何工程")
    return resolve, project


def _guess_track_role(name: str, index: int, has_explicit_vo: bool) -> str:
    if _VO_NAME_RE.search(name or ""):
        return "vo"
    if not has_explicit_vo and index == 1:
        return "vo"
    return "me"


def inspect_current_timeline(resolve: Any = None, project: Any = None) -> dict[str, Any]:
    if resolve is None or project is None:
        resolve, project = connect_resolve()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise RuntimeError("当前达芬奇工程没有打开任何时间线")

    fps = float(tl.GetSetting("timelineFrameRate") or project.GetSetting("timelineFrameRate") or 30.0)
    start_frame = int(tl.GetStartFrame())
    end_frame = int(tl.GetEndFrame())
    duration_sec = max(0.0, (end_frame - start_frame) / fps)
    markers = tl.GetMarkers() or {}
    chapters = markers_to_chapters(markers, fps=fps, start_frame=start_frame)

    track_count = int(tl.GetTrackCount("audio"))
    raw_tracks = [
        (i, str(tl.GetTrackName("audio", i) or f"Audio {i}"), bool(tl.GetIsTrackEnabled("audio", i)))
        for i in range(1, track_count + 1)
    ]
    has_explicit_vo = any(_VO_NAME_RE.search(name) for _, name, _ in raw_tracks)
    audio_tracks = [
        {"index": i, "name": name, "enabled": enabled, "role": _guess_track_role(name, i, has_explicit_vo)}
        for i, name, enabled in raw_tracks
    ]

    return {
        "running": True,
        "project_name": str(project.GetName() or ""),
        "timeline_name": str(tl.GetName() or ""),
        "fps": fps,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "duration_sec": round(duration_sec, 3),
        "subtitle_track_count": int(tl.GetTrackCount("subtitle")),
        "chapters": chapters,
        "audio_tracks": audio_tracks,
    }


def _select_video_format(project: Any, video_codec: str = "h265") -> str:
    project.SetRenderSettings({"ExportVideo": True, "ExportAudio": False})
    want_h265 = video_codec.lower().strip() in ("h265", "hevc", "265")
    vals: list[str] = []
    if hasattr(project, "GetRenderCodecs"):
        try:
            codecs = project.GetRenderCodecs("mp4") or {}
            vals = [str(v) for v in codecs.values()]
        except Exception:
            vals = []

    def _pick(targets: tuple[str, ...], default_name: str) -> str:
        for exact in targets:
            if exact in vals:
                return exact
        for v in vals:
            low = v.lower()
            if any(t.lower() in low for t in targets):
                return v
        return default_name

    if want_h265:
        c265 = _pick(("H265", "hevc", "265"), "H265")
        ok = project.SetCurrentRenderFormatAndCodec("mp4", c265)
        if ok is not False:
            return c265

    c264 = _pick(("H264", "264"), "H264")
    project.SetCurrentRenderFormatAndCodec("mp4", c264)
    return c264


def _select_audio_wav_format(project: Any) -> str:
    if hasattr(project, "GetRenderPresetList") and hasattr(project, "LoadRenderPreset"):
        try:
            presets = project.GetRenderPresetList() or []
            for p in presets:
                low = str(p).lower()
                if "audio only" in low or "仅音频" in str(p) or "僅音訊" in str(p):
                    project.LoadRenderPreset(p)
                    break
        except Exception:
            pass

    project.SetRenderSettings({"ExportVideo": False, "ExportAudio": True})

    wav_ext = "wav"
    if hasattr(project, "GetRenderFormats"):
        try:
            formats = project.GetRenderFormats() or {}
            vals = [str(v) for v in formats.values()]
            if "wav" in vals:
                wav_ext = "wav"
            else:
                for k, v in formats.items():
                    if "wave" in str(k).lower() or "wav" in str(v).lower():
                        wav_ext = str(v)
                        break
        except Exception:
            pass

    wav_codec = "LinearPCM"
    if hasattr(project, "GetRenderCodecs"):
        try:
            codecs = project.GetRenderCodecs(wav_ext) or {}
            vals = [str(v) for v in codecs.values()]
            if "LinearPCM" in vals:
                wav_codec = "LinearPCM"
            else:
                for v in vals:
                    if "pcm" in v.lower():
                        wav_codec = v
                        break
                else:
                    if vals:
                        wav_codec = vals[0]
        except Exception:
            pass

    ok = project.SetCurrentRenderFormatAndCodec(wav_ext, wav_codec)
    if not ok:
        project.SetCurrentRenderFormatAndCodec("wav", "LinearPCM")
    return wav_codec


def _render_and_wait(project: Any, settings_dict: dict[str, Any]) -> None:
    full_settings = {
        "SelectAllFrames": True,
        "ReplaceExistingFilesInPlace": True,
        **settings_dict,
    }
    project.SetRenderSettings(full_settings)
    job_id = project.AddRenderJob()
    if not job_id:
        raise RuntimeError(f"DaVinci Resolve AddRenderJob failed for {settings_dict.get('CustomName')}")
    started = project.StartRendering([job_id])
    if started is False:
        raise RuntimeError(f"DaVinci Resolve StartRendering refused job {job_id} ({settings_dict.get('CustomName')})")

    if not hasattr(project, "GetRenderJobStatus"):
        while project.IsRenderingInProgress():
            time.sleep(0.4)
        return

    name = str(settings_dict.get("CustomName") or job_id)
    start_ts = time.monotonic()
    retried_start = False
    fail_states = {"Failed", "Cancelled", "Background Render Cancelled", "Remote Render Cancelled"}
    while True:
        st = project.GetRenderJobStatus(job_id) or {}
        job_status = str(st.get("JobStatus") or "")
        if job_status == "Complete":
            return
        if job_status in fail_states:
            err = st.get("Error") or job_status
            raise RuntimeError(f"达芬奇渲染 {name} 失败 ({job_status}): {err}")
        elapsed = time.monotonic() - start_ts
        if job_status in ("", "Ready") and not project.IsRenderingInProgress():
            if not retried_start and elapsed > 20.0:
                retried_start = True
                project.StartRendering([job_id])
            elif elapsed > 40.0:
                raise RuntimeError(f"达芬奇渲染队列 {name} 停留在 {job_status or 'Ready'} 状态未启动: {st}")
        time.sleep(0.5)


def _format_srt_timestamp(sec: float) -> str:
    ms_total = max(0, int(round(max(0.0, float(sec)) * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _export_timeline_srt(tl: Any, resolve: Any, start_frame: int, fps: float, out_srt: Path) -> int:
    if hasattr(tl, "GetItemListInTrack") and fps > 0:
        sub_count = int(tl.GetTrackCount("subtitle") or 0)
        enabled_tracks: list[int] = []
        other_tracks: list[int] = []
        for idx in range(1, sub_count + 1):
            is_on = True
            if hasattr(tl, "GetIsTrackEnabled"):
                try:
                    is_on = bool(tl.GetIsTrackEnabled("subtitle", idx))
                except Exception:
                    is_on = True
            (enabled_tracks if is_on else other_tracks).append(idx)

        for idx in [*enabled_tracks, *other_tracks]:
            items = tl.GetItemListInTrack("subtitle", idx) or []
            cues: list[tuple[float, float, str]] = []
            for item in items:
                text = str(item.GetName() or "").strip() if hasattr(item, "GetName") else ""
                if not text:
                    continue
                s_frame = float(item.GetStart()) if hasattr(item, "GetStart") else float(start_frame)
                e_frame = float(item.GetEnd()) if hasattr(item, "GetEnd") else s_frame + fps
                s_sec = max(0.0, (s_frame - float(start_frame)) / float(fps))
                e_sec = max(s_sec + 0.05, (e_frame - float(start_frame)) / float(fps))
                cues.append((s_sec, e_sec, text))
            if cues:
                cues.sort(key=lambda c: (c[0], c[1]))
                blocks = [
                    f"{n}\n{_format_srt_timestamp(s)} --> {_format_srt_timestamp(e)}\n{txt}\n"
                    for n, (s, e, txt) in enumerate(cues, start=1)
                ]
                out_srt.parent.mkdir(parents=True, exist_ok=True)
                out_srt.write_text("\n".join(blocks), encoding="utf-8")
                return len(cues)

    if hasattr(resolve, "EXPORT_SRT"):
        try:
            exp_type = getattr(resolve, "EXPORT_SRT")
            if exp_type is not None:
                ok = tl.Export(str(out_srt), exp_type, getattr(resolve, "EXPORT_NONE", 0))
                if ok and out_srt.exists() and out_srt.stat().st_size > 0:
                    return 1
        except Exception:
            pass
    return 0


def export_current_timeline_to_episode(
    inputs_dir: str | Path,
    cache_root: str | Path,
    vo_tracks: list[int],
    me_tracks: list[int],
    export_video: bool = True,
    export_srt: bool = True,
    video_codec: str = "h265",
    resolve: Any = None,
    project: Any = None,
) -> dict[str, Any]:
    """Export master_video.mp4, stem_vo.wav, stem_me.wav, source.srt into inputs_dir via local staging."""
    if resolve is None or project is None:
        resolve, project = connect_resolve()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise RuntimeError("当前达芬奇工程没有打开任何时间线")

    info = inspect_current_timeline(resolve=resolve, project=project)
    dest_dir = Path(inputs_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(cache_root) / "resolve_stage" / uuid.uuid4().hex[:8]
    stage_dir.mkdir(parents=True, exist_ok=True)

    track_count = int(tl.GetTrackCount("audio"))
    orig_states = {i: bool(tl.GetIsTrackEnabled("audio", i)) for i in range(1, track_count + 1)}

    def _enable_only(indices: list[int]) -> None:
        allowed = set(indices)
        for i in range(1, track_count + 1):
            tl.SetTrackEnable("audio", i, i in allowed)

    exported: dict[str, str] = {}
    try:
        if export_video:
            _select_video_format(project, video_codec)
            _render_and_wait(project, {
                "TargetDir": str(stage_dir),
                "CustomName": "master_video",
                "ExportVideo": True,
                "ExportAudio": False,
            })
            vid_src = next((p for p in stage_dir.glob("master_video.*") if p.stat().st_size > 0), None)
            if not vid_src:
                raise RuntimeError("达芬奇未生成有效的 master_video 视频文件")
            shutil.copy2(vid_src, dest_dir / "master_video.mp4")
            exported["master_video"] = str(dest_dir / "master_video.mp4")

        if vo_tracks:
            wav_codec = _select_audio_wav_format(project)
            _enable_only(vo_tracks)
            _render_and_wait(project, {
                "TargetDir": str(stage_dir),
                "CustomName": "stem_vo",
                "ExportVideo": False,
                "ExportAudio": True,
                "AudioCodec": wav_codec,
                "AudioBitDepth": 24,
                "AudioSampleRate": 48000,
            })
            vo_src = next((p for p in stage_dir.glob("stem_vo.*") if p.stat().st_size > 0), None)
            if not vo_src:
                raise RuntimeError("达芬奇未生成有效的 stem_vo 音频文件")
            shutil.copy2(vo_src, dest_dir / "stem_vo.wav")
            exported["stem_vo"] = str(dest_dir / "stem_vo.wav")

        if me_tracks:
            wav_codec = _select_audio_wav_format(project)
            _enable_only(me_tracks)
            _render_and_wait(project, {
                "TargetDir": str(stage_dir),
                "CustomName": "stem_me",
                "ExportVideo": False,
                "ExportAudio": True,
                "AudioCodec": wav_codec,
                "AudioBitDepth": 24,
                "AudioSampleRate": 48000,
            })
            me_src = next((p for p in stage_dir.glob("stem_me.*") if p.stat().st_size > 0), None)
            if not me_src:
                raise RuntimeError("达芬奇未生成有效的 stem_me 音频文件")
            shutil.copy2(me_src, dest_dir / "stem_me.wav")
            exported["stem_me"] = str(dest_dir / "stem_me.wav")

        if export_srt and info["subtitle_track_count"] > 0:
            srt_stage = stage_dir / "source.srt"
            cue_count = _export_timeline_srt(tl, resolve, info["start_frame"], info["fps"], srt_stage)
            if cue_count > 0 and srt_stage.exists():
                shutil.copy2(srt_stage, dest_dir / "source.srt")
                exported["source_srt"] = str(dest_dir / "source.srt")
            elif not export_video and not vo_tracks and not me_tracks:
                raise RuntimeError("当前达芬奇时间线的字幕轨为空，未读取到任何字幕条目。")
        elif export_srt and not export_video and not vo_tracks and not me_tracks:
            raise RuntimeError("当前达芬奇时间线没有字幕轨，请先将字幕拖入时间线后再提取。")
    finally:
        for i, enabled in orig_states.items():
            tl.SetTrackEnable("audio", i, enabled)
        shutil.rmtree(stage_dir, ignore_errors=True)

    tinfo_path = dest_dir / "timeline_info.json"
    prev_exported: dict[str, str] = {}
    if tinfo_path.exists():
        try:
            prev_exported = dict(json.loads(tinfo_path.read_text(encoding="utf-8")).get("exported") or {})
        except Exception:
            prev_exported = {}
    meta_out = {**info, "vo_tracks": vo_tracks, "me_tracks": me_tracks, "exported": {**prev_exported, **exported}}
    tinfo_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_out


def import_localized_to_resolve(
    lang_code: str,
    audio_wav: str | Path,
    srt_path: str | Path,
    vo_tracks: list[int] | None = None,
    resolve: Any = None,
    project: Any = None,
) -> dict[str, Any]:
    """Import localized dubbed audio & regenerated SRT into a duplicated Resolve timeline."""
    if resolve is None or project is None:
        resolve, project = connect_resolve()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise RuntimeError("当前达芬奇工程没有打开任何时间线")

    mp = project.GetMediaPool()
    root = mp.GetRootFolder()

    def _get_or_create(parent: Any, name: str) -> Any:
        for sub in parent.GetSubFolderList() or []:
            if sub.GetName() == name:
                return sub
        return mp.AddSubFolder(parent, name)

    loc_folder = _get_or_create(root, "Localized")
    lang_folder = _get_or_create(loc_folder, lang_code)
    mp.SetCurrentFolder(lang_folder)

    media_list = [str(Path(audio_wav)), str(Path(srt_path))]
    imported = mp.ImportMedia(media_list)
    new_tl = tl.DuplicateTimeline(f"{tl.GetName()}_{lang_code}")
    project.SetCurrentTimeline(new_tl)

    track_count = int(new_tl.GetTrackCount("audio"))
    disable_set = set(vo_tracks or [])
    if not disable_set:
        for i in range(1, track_count + 1):
            tname = str(new_tl.GetTrackName("audio", i) or "")
            if _VO_NAME_RE.search(tname):
                disable_set.add(i)
    for i in disable_set:
        if 1 <= i <= track_count:
            new_tl.SetTrackEnable("audio", i, False)

    new_tl.AddTrack("audio")
    new_tl.AddTrack("subtitle")
    if imported:
        mp.AppendToTimeline(imported)
    return {"timeline": str(new_tl.GetName()), "imported_count": len(imported or []), "disabled_vo_tracks": sorted(disable_set)}
