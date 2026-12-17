from __future__ import annotations

import argparse
import http.client
import json
import os
import platform
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

_VO_NAME_RE = re.compile(r"(?:^|\b)(?:VO|VOICE|DIALOG|人声|干声|旁白|配音)", re.IGNORECASE)


def connect_resolve() -> tuple[Any, Any]:
    """Connect to the DaVinci Resolve instance running on THIS workstation (Windows/macOS/Linux)."""
    sys_name = platform.system()
    if sys_name == "Windows":
        mod_dir = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting\Modules"
        lib_path = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"
        api_dir = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting"
    elif sys_name == "Darwin":
        mod_dir = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules"
        lib_path = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
        api_dir = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
    else:
        mod_dir = "/opt/resolve/Developer/Scripting/Modules"
        lib_path = "/opt/resolve/libs/Fusion/fusionscript.so"
        api_dir = "/opt/resolve/Developer/Scripting"

    os.environ.setdefault("RESOLVE_SCRIPT_API", api_dir)
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", lib_path)
    if mod_dir not in sys.path:
        sys.path.append(mod_dir)

    import DaVinciResolveScript as dvr  # type: ignore[import-not-found]

    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        raise RuntimeError(
            "本机 DaVinci Resolve 未运行或未开启外部脚本访问"
            "（Preferences -> System -> General -> External scripting: Local）"
        )
    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject() if pm else None
    if project is None:
        raise RuntimeError("本机 DaVinci Resolve 当前没有打开任何工程")
    return resolve, project


def _markers_to_chapters(markers: dict[Any, dict[str, Any]], fps: float, start_frame: int = 0) -> list[str]:
    if fps <= 0:
        return []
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


def _guess_track_role(name: str, index: int, has_explicit_vo: bool) -> str:
    if _VO_NAME_RE.search(name or ""):
        return "vo"
    if not has_explicit_vo and index == 1:
        return "vo"
    return "me"


def handle_inspect() -> dict[str, Any]:
    resolve, project = connect_resolve()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise RuntimeError("本机达芬奇工程当前没有打开任何时间线")

    fps = float(tl.GetSetting("timelineFrameRate") or project.GetSetting("timelineFrameRate") or 30.0)
    start_frame = int(tl.GetStartFrame())
    end_frame = int(tl.GetEndFrame())
    duration_sec = max(0.0, (end_frame - start_frame) / fps)
    markers = tl.GetMarkers() or {}
    chapters = _markers_to_chapters(markers, fps=fps, start_frame=start_frame)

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
        "hostname": socket.gethostname(),
        "os_name": platform.system(),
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
    last_log = ""
    fail_states = {"Failed", "Cancelled", "Background Render Cancelled", "Remote Render Cancelled"}
    while True:
        st = project.GetRenderJobStatus(job_id) or {}
        job_status = str(st.get("JobStatus") or "")
        pct = int(st.get("CompletionPercentage") or 0)
        tag = f"{job_status}:{pct // 10}"
        if tag != last_log:
            print(f"[PublishDeck Resolve Agent] 渲染 {name}: {pct}% ({job_status or 'Waiting'})")
            last_log = tag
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


def _unc_to_local_posix(path_str: str) -> Path | None:
    """Translate \\\\host\\share\\subpath to /Volumes/share/subpath on macOS only if actually mounted."""
    s = path_str.replace("\\", "/")
    if not s.startswith("//"):
        return None
    parts = [p for p in s.lstrip("/").split("/") if p]
    if len(parts) < 2:
        return None
    share, rest = parts[1], parts[2:]
    mount = Path("/Volumes") / share
    if os.path.ismount(str(mount)):
        return mount.joinpath(*rest) if rest else mount
    return None


def _resolve_direct_dir(path_str: str) -> Path | None:
    if not path_str:
        return None
    sys_name = platform.system()
    if sys_name != "Windows":
        if path_str.startswith("\\\\") or path_str.startswith("//"):
            candidate = _unc_to_local_posix(path_str)
            if candidate is None:
                return None
        elif re.match(r"^[A-Za-z]:[/\\]", path_str):
            return None
        else:
            p = Path(path_str)
            if not p.is_absolute():
                return None
            candidate = p
    else:
        p = Path(path_str)
        if not p.is_absolute():
            return None
        candidate = p

    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / f".pd_probe_{uuid.uuid4().hex[:6]}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return candidate
    except Exception:
        return None


def _resolve_direct_file(path_str: str) -> Path | None:
    if not path_str:
        return None
    sys_name = platform.system()
    if sys_name != "Windows":
        if path_str.startswith("\\\\") or path_str.startswith("//"):
            candidate = _unc_to_local_posix(path_str)
            if candidate is None:
                return None
        elif re.match(r"^[A-Za-z]:[/\\]", path_str):
            return None
        else:
            p = Path(path_str)
            if not p.is_absolute():
                return None
            candidate = p
    else:
        p = Path(path_str)
        if not p.is_absolute():
            return None
        candidate = p
    return candidate if candidate.is_file() else None


def _stream_upload_inputs(
    server_url: str,
    channel_folder: str,
    episode_folder: str,
    files: dict[str, Path],
) -> None:
    if not files:
        return
    parsed = urllib.parse.urlparse(server_url)
    boundary = f"----PublishDeckBoundary{uuid.uuid4().hex}"
    parts_head: list[bytes] = []
    for k, v in (("channel_folder", channel_folder), ("episode_folder", episode_folder)):
        parts_head.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n"
            ).encode("utf-8")
        )

    file_entries: list[tuple[bytes, Path, bytes]] = []
    for field_name, file_path in files.items():
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        file_entries.append((head, file_path, b"\r\n"))

    closing = f"--{boundary}--\r\n".encode("utf-8")
    total_len = sum(len(x) for x in parts_head) + len(closing)
    for head, fpath, tail in file_entries:
        total_len += len(head) + fpath.stat().st_size + len(tail)

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=600)
    try:
        path = (parsed.path.rstrip("/") + "/api/episodes/upload-inputs")
        conn.putrequest("POST", path)
        conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
        conn.putheader("Content-Length", str(total_len))
        conn.endheaders()
        for b in parts_head:
            conn.send(b)
        for head, fpath, tail in file_entries:
            conn.send(head)
            with fpath.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    conn.send(chunk)
            conn.send(tail)
        conn.send(closing)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"上传导出文件到服务器失败 ({resp.status}): {body}")
    finally:
        conn.close()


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


def handle_export(server_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    resolve, project = connect_resolve()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise RuntimeError("本机达芬奇工程当前没有打开任何时间线")

    info = handle_inspect()
    vo_tracks = [int(x) for x in payload.get("vo_tracks", [])]
    me_tracks = [int(x) for x in payload.get("me_tracks", [])]
    export_video = bool(payload.get("export_video", True))
    export_srt = bool(payload.get("export_srt", True))
    video_codec = str(payload.get("video_codec") or "h265")
    inputs_dir_str = str(payload.get("inputs_dir", ""))
    channel_folder = str(payload.get("channel_folder", ""))
    episode_folder = str(payload.get("episode_folder", ""))

    stage_dir = Path(tempfile.gettempdir()) / "publishdeck_resolve_stage" / uuid.uuid4().hex[:8]
    stage_dir.mkdir(parents=True, exist_ok=True)

    track_count = int(tl.GetTrackCount("audio"))
    orig_states = {i: bool(tl.GetIsTrackEnabled("audio", i)) for i in range(1, track_count + 1)}

    def _enable_only(indices: list[int]) -> None:
        allowed = set(indices)
        for i in range(1, track_count + 1):
            tl.SetTrackEnable("audio", i, i in allowed)

    staged_files: dict[str, Path] = {}
    try:
        if export_video:
            selected_codec = _select_video_format(project, video_codec)
            print(f"[PublishDeck Resolve Agent] [1/4] 渲染无声母版视频 (master_video.mp4, 编码: {selected_codec})...")
            _render_and_wait(
                project,
                {
                    "TargetDir": str(stage_dir),
                    "CustomName": "master_video",
                    "ExportVideo": True,
                    "ExportAudio": False,
                },
            )
            vid_src = next(stage_dir.glob("master_video.*"), None)
            if not vid_src or vid_src.stat().st_size == 0:
                raise RuntimeError("达芬奇未生成有效的 master_video 视频文件")
            staged_files["master_video"] = vid_src

        if vo_tracks:
            print(f"[PublishDeck Resolve Agent] [2/4] 渲染人声干声 VO ({vo_tracks}) -> stem_vo.wav...")
            wav_codec = _select_audio_wav_format(project)
            _enable_only(vo_tracks)
            _render_and_wait(
                project,
                {
                    "TargetDir": str(stage_dir),
                    "CustomName": "stem_vo",
                    "ExportVideo": False,
                    "ExportAudio": True,
                    "AudioCodec": wav_codec,
                    "AudioBitDepth": 24,
                    "AudioSampleRate": 48000,
                },
            )
            vo_src = next((p for p in stage_dir.glob("stem_vo.*") if p.stat().st_size > 0), None)
            if not vo_src:
                raise RuntimeError("达芬奇未生成有效的 stem_vo 音频文件")
            staged_files["stem_vo"] = vo_src

        if me_tracks:
            print(f"[PublishDeck Resolve Agent] [3/4] 渲染音乐+音效 M&E ({me_tracks}) -> stem_me.wav...")
            wav_codec = _select_audio_wav_format(project)
            _enable_only(me_tracks)
            _render_and_wait(
                project,
                {
                    "TargetDir": str(stage_dir),
                    "CustomName": "stem_me",
                    "ExportVideo": False,
                    "ExportAudio": True,
                    "AudioCodec": wav_codec,
                    "AudioBitDepth": 24,
                    "AudioSampleRate": 48000,
                },
            )
            me_src = next((p for p in stage_dir.glob("stem_me.*") if p.stat().st_size > 0), None)
            if not me_src:
                raise RuntimeError("达芬奇未生成有效的 stem_me 音频文件")
            staged_files["stem_me"] = me_src

        if export_srt and info["subtitle_track_count"] > 0:
            srt_stage = stage_dir / "source.srt"
            cue_count = _export_timeline_srt(tl, resolve, info["start_frame"], info["fps"], srt_stage)
            if cue_count > 0 and srt_stage.exists():
                print(f"[PublishDeck Resolve Agent] 已提取 {cue_count} 条时间线字幕 -> source.srt")
                staged_files["source_srt"] = srt_stage
            elif not export_video and not vo_tracks and not me_tracks:
                raise RuntimeError("当前达芬奇时间线的字幕轨为空，未读取到任何字幕条目。")
        elif export_srt and not export_video and not vo_tracks and not me_tracks:
            raise RuntimeError("当前达芬奇时间线没有字幕轨，请先将字幕拖入时间线后再提取。")

        if not staged_files:
            raise RuntimeError("未产生任何可导出的素材文件")

        print(f"[PublishDeck Resolve Agent] [4/4] 同步 {len(staged_files)} 个文件到服务器 inputs...")
        exported: dict[str, str] = {}
        dest_dir = _resolve_direct_dir(inputs_dir_str)
        if dest_dir is not None:
            name_map = {
                "master_video": "master_video.mp4",
                "stem_vo": "stem_vo.wav",
                "stem_me": "stem_me.wav",
                "source_srt": "source.srt",
            }
            for key, src_file in staged_files.items():
                dst = dest_dir / name_map[key]
                shutil.copy2(src_file, dst)
                exported[key] = str(dst)
            tinfo_path = dest_dir / "timeline_info.json"
            prev_exported: dict[str, str] = {}
            if tinfo_path.exists():
                try:
                    prev_exported = dict(json.loads(tinfo_path.read_text(encoding="utf-8")).get("exported") or {})
                except Exception:
                    prev_exported = {}
            merged_exported = {**prev_exported, **exported}
            meta_out = {**info, "vo_tracks": vo_tracks, "me_tracks": me_tracks, "exported": merged_exported}
            tinfo_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            _stream_upload_inputs(server_url, channel_folder, episode_folder, staged_files)
            for key in staged_files:
                exported[key] = f"uploaded://{channel_folder}/{episode_folder}/{key}"
            meta_out = {**info, "vo_tracks": vo_tracks, "me_tracks": me_tracks, "exported": exported}
        print("[PublishDeck Resolve Agent] 导出与同步完成！")
        return meta_out
    finally:
        for i, enabled in orig_states.items():
            tl.SetTrackEnable("audio", i, enabled)
        shutil.rmtree(stage_dir, ignore_errors=True)


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=180) as resp, dest.open("wb") as f:
        while chunk := resp.read(1024 * 1024):
            f.write(chunk)
    return dest


def handle_import(server_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    resolve, project = connect_resolve()
    tl = project.GetCurrentTimeline()
    if not tl:
        raise RuntimeError("本机达芬奇工程当前没有打开任何时间线")

    lang_code = str(payload["lang_code"])
    channel_folder = str(payload.get("channel_folder", "channel"))
    episode_folder = str(payload.get("episode_folder", "episode"))
    audio_path = _resolve_direct_file(str(payload.get("audio_path", "")))
    srt_path = _resolve_direct_file(str(payload.get("srt_path", "")))

    cache_dir = Path.home() / "PublishDeckResolveCache" / channel_folder / episode_folder / lang_code
    if audio_path is None:
        audio_url = server_url.rstrip("/") + str(payload["audio_url"])
        audio_path = _download_file(audio_url, cache_dir / Path(str(payload["audio_url"]).split("?")[0]).name)
    if srt_path is None:
        srt_url = server_url.rstrip("/") + str(payload["srt_url"])
        srt_path = _download_file(srt_url, cache_dir / Path(str(payload["srt_url"]).split("?")[0]).name)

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

    imported = mp.ImportMedia([str(audio_path), str(srt_path)])
    new_tl = tl.DuplicateTimeline(f"{tl.GetName()}_{lang_code}")
    project.SetCurrentTimeline(new_tl)

    track_count = int(new_tl.GetTrackCount("audio"))
    disable_set = set(int(x) for x in (payload.get("vo_tracks") or []))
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
    return {
        "timeline": str(new_tl.GetName()),
        "imported_count": len(imported or []),
        "disabled_vo_tracks": sorted(disable_set),
        "hostname": socket.gethostname(),
    }


def _post_json(url: str, data: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _execute_command(server_url: str, agent_id: str, hostname: str, os_name: str, cmd: dict[str, Any]) -> None:
    cmd_id = str(cmd["cmd_id"])
    action = str(cmd.get("action", ""))
    stop_hb = threading.Event()

    def _hb_loop() -> None:
        while not stop_hb.wait(12.0):
            try:
                _post_json(
                    f"{server_url}/api/resolve/agent/heartbeat",
                    {"agent_id": agent_id, "hostname": hostname, "os_name": os_name},
                    timeout=5.0,
                )
            except Exception:
                pass

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()
    try:
        if action == "inspect":
            res = handle_inspect()
        elif action == "export":
            res = handle_export(server_url, cmd)
        elif action == "import":
            res = handle_import(server_url, cmd)
        else:
            raise RuntimeError(f"Unknown command action: {action}")
        _post_json(
            f"{server_url}/api/resolve/agent/result/{cmd_id}",
            {"ok": True, "result": res, "error": ""},
            timeout=15.0,
        )
    except Exception as exc:
        try:
            _post_json(
                f"{server_url}/api/resolve/agent/result/{cmd_id}",
                {"ok": False, "result": None, "error": str(exc)},
                timeout=15.0,
            )
        except Exception:
            pass
    finally:
        stop_hb.set()


def run_agent(server_url: str, agent_id: str | None = None) -> None:
    base = server_url.rstrip("/")
    hostname = socket.gethostname()
    os_name = platform.system()
    aid = agent_id or f"{hostname}-{uuid.getnode() & 0xFFFFFF:06x}"
    print(f"[PublishDeck Resolve Agent] 已启动 | 本机: {hostname} ({os_name}) | ID: {aid}")
    print(f"[PublishDeck Resolve Agent] 正在连接服务器: {base}")

    while True:
        try:
            resp = _post_json(
                f"{base}/api/resolve/agent/poll",
                {"agent_id": aid, "hostname": hostname, "os_name": os_name, "timeout": 20.0},
                timeout=28.0,
            )
            cmd = resp.get("command")
            if cmd:
                print(f"[PublishDeck Resolve Agent] 收到指令: {cmd.get('action')} ({cmd.get('cmd_id')})")
                t = threading.Thread(
                    target=_execute_command,
                    args=(base, aid, hostname, os_name, cmd),
                    daemon=True,
                )
                t.start()
        except KeyboardInterrupt:
            print("\n[PublishDeck Resolve Agent] 已退出。")
            break
        except Exception as exc:
            print(f"[PublishDeck Resolve Agent] 连接重试中 ({exc})...")
            time.sleep(3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="PublishDeck LAN DaVinci Resolve Bridge Agent")
    parser.add_argument("--server", required=True, help="PublishDeck server URL, e.g. http://192.168.1.20:8788")
    parser.add_argument("--agent-id", default=None, help="Optional custom agent ID")
    args = parser.parse_args()
    run_agent(args.server, agent_id=args.agent_id)


if __name__ == "__main__":
    main()
