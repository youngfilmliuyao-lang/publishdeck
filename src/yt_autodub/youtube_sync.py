from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from yt_autodub.config import LanguageConfig, YouTubeConfig, sanitize_segment
from yt_autodub.yt_copy_translator import YouTubeMetadata

_SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]
_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})")
_HASHTAG_RE = re.compile(r"#[^\s#]+")
_NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


def parse_video_id(video_id_or_url: str) -> str:
    raw = video_id_or_url.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", raw):
        return raw
    m = _VIDEO_ID_RE.search(raw)
    if m:
        return m.group(1)
    raise ValueError(f"Could not extract 11-character YouTube video ID from: {video_id_or_url}")


def get_youtube_service(yt_cfg: YouTubeConfig) -> Any:
    token_path = Path(yt_cfg.token_path)
    secret_path = Path(yt_cfg.client_secret_path)
    creds: Credentials | None = None

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")
    elif not creds or not creds.valid:
        if not secret_path.exists():
            raise FileNotFoundError(
                f"YouTube OAuth client secret not found at '{secret_path}'. "
                "Download Desktop App OAuth2 JSON from Google Cloud Console and place it there."
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), _SCOPES)
        creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("youtube", "v3", credentials=creds)


def pull_video_metadata(youtube: Any, video_id: str, out_json: str | Path) -> YouTubeMetadata:
    resp = youtube.videos().list(part="snippet,localizations", id=video_id).execute()
    items = resp.get("items", [])
    if not items:
        raise ValueError(f"Video not found on YouTube: {video_id}")
    snippet = items[0].get("snippet", {})
    desc = str(snippet.get("description", ""))
    meta = YouTubeMetadata(
        title=str(snippet.get("title", "")),
        description=desc,
        tags=[str(t) for t in snippet.get("tags", [])],
        hashtags=_HASHTAG_RE.findall(desc),
    )
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(meta.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def pull_caption_srt_api(
    youtube: Any,
    video_id: str,
    out_srt: str | Path,
    lang_code: str | None = None,
) -> Path:
    resp = youtube.captions().list(part="snippet", videoId=video_id).execute()
    items = resp.get("items", [])
    if not items:
        raise ValueError(f"No caption tracks found via API for video {video_id}")
    chosen = items[0]
    if lang_code:
        for it in items:
            if it.get("snippet", {}).get("language", "").startswith(lang_code):
                chosen = it
                break
    raw_bytes = youtube.captions().download(id=chosen["id"], tfmt="srt").execute()
    text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else str(raw_bytes)
    out_path = Path(out_srt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def _run_ytdlp(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **_NO_WINDOW)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip().splitlines()[-6:]
        raise RuntimeError(f"yt-dlp failed (code {res.returncode}): " + " | ".join(err_tail))
    return res


def probe_ytdlp_info(video_id_or_url: str) -> dict[str, Any]:
    vid = parse_video_id(video_id_or_url)
    url = f"https://www.youtube.com/watch?v={vid}"
    res = _run_ytdlp(["yt-dlp", "--dump-single-json", "--no-warnings", url])
    return json.loads(res.stdout)


def select_best_sub_key(info: dict[str, Any], lang_code: str) -> tuple[str, bool]:
    """Pick one exact subtitle key (manual > auto; exact/single-region > multi-hyphen auto-translate)."""
    base = lang_code.lower().split("-")[0]

    def _pick(pool: dict[str, Any]) -> str | None:
        if not isinstance(pool, dict) or not pool:
            return None
        for exact in (lang_code, base):
            if exact in pool:
                return exact
        # Prefer single-suffix variants like zh-Hans, zh-Hant, zh-CN over auto-translated a-b-c
        single_region = [k for k in pool if k.lower().startswith(base + "-") and k.count("-") == 1]
        if single_region:
            for pref in ("zh-Hans", "zh-Hant", "zh-CN", "zh-TW"):
                if pref in single_region:
                    return pref
            return sorted(single_region)[0]
        return None

    manual = _pick(info.get("subtitles") or {})
    if manual:
        return manual, True
    auto = _pick(info.get("automatic_captions") or {})
    if auto:
        return auto, False
    raise FileNotFoundError(f"No subtitle track found matching '{lang_code}'")


def pull_caption_srt_ytdlp(
    video_id_or_url: str,
    out_srt: str | Path,
    lang_code: str = "zh",
    info: dict[str, Any] | None = None,
) -> Path:
    vid = parse_video_id(video_id_or_url)
    url = f"https://www.youtube.com/watch?v={vid}"
    meta_info = info or probe_ytdlp_info(vid)
    sub_key, is_manual = select_best_sub_key(meta_info, lang_code)

    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-sub" if is_manual else "--write-auto-sub",
            "--sub-langs",
            sub_key,
            "--convert-subs",
            "srt",
            "-o",
            str(Path(tmp) / "%(id)s.%(ext)s"),
            url,
        ]
        _run_ytdlp(cmd)
        srts = list(Path(tmp).glob("*.srt"))
        if not srts:
            raise FileNotFoundError(f"yt-dlp did not produce .srt for {vid} ({sub_key})")
        out_path = Path(out_srt)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(srts[0], out_path)
        return out_path


def pull_metadata_ytdlp(
    video_id_or_url: str,
    out_json: str | Path,
    info: dict[str, Any] | None = None,
) -> YouTubeMetadata:
    meta_info = info or probe_ytdlp_info(video_id_or_url)
    desc = str(meta_info.get("description") or "")
    meta = YouTubeMetadata(
        title=str(meta_info.get("title") or ""),
        description=desc,
        tags=[str(t) for t in (meta_info.get("tags") or [])],
        hashtags=_HASHTAG_RE.findall(desc),
    )
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(meta.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def pull_video_ytdlp(
    video_id_or_url: str,
    out_mp4: str | Path,
    cache_root: str | Path | None = None,
    max_height: int = 1080,
) -> Path:
    vid = parse_video_id(video_id_or_url)
    url = f"https://www.youtube.com/watch?v={vid}"
    fmt = f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/bv*[height<={max_height}]+ba/b[ext=mp4]/b"
    stage_parent = Path(cache_root) / "yt_stage" if cache_root else None
    if stage_parent:
        stage_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(stage_parent) if stage_parent else None) as tmp:
        cmd = [
            "yt-dlp",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "-o",
            str(Path(tmp) / "%(id)s.%(ext)s"),
            url,
        ]
        _run_ytdlp(cmd)
        mp4s = list(Path(tmp).glob("*.mp4"))
        if not mp4s:
            raise FileNotFoundError(f"yt-dlp did not produce .mp4 for {vid}")
        out_path = Path(out_mp4)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mp4s[0], out_path)
        return out_path


def pull_thumbnail_image(
    video_id_or_url: str,
    out_path: str | Path,
    info: dict[str, Any] | None = None,
) -> Path:
    vid = parse_video_id(video_id_or_url)
    candidates = [f"https://i.ytimg.com/vi/{vid}/maxresdefault.jpg"]
    if info and info.get("thumbnail"):
        candidates.append(str(info["thumbnail"]))
    candidates.append(f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for url in candidates:
            try:
                resp = client.get(url)
                if resp.status_code == 200 and len(resp.content) > 2048:
                    dest.write_bytes(resp.content)
                    return dest
            except Exception:
                continue
    raise FileNotFoundError(f"Could not download YouTube thumbnail for {vid}")


def push_localized_metadata(
    youtube: Any,
    video_id: str,
    metas_by_lang: dict[str, YouTubeMetadata],
    langs: dict[str, LanguageConfig],
    dry_run: bool = False,
) -> dict[str, Any]:
    new_locs = {
        langs[code].youtube_code: {
            "title": meta.title,
            "description": meta.description,
        }
        for code, meta in metas_by_lang.items()
        if code in langs
    }
    if dry_run:
        return {"action": "dry_run_localizations", "video_id": video_id, "localizations": new_locs}

    existing_resp = youtube.videos().list(part="localizations", id=video_id).execute()
    items = existing_resp.get("items", [])
    if not items:
        raise ValueError(f"Video not found on YouTube: {video_id}")
    merged = dict(items[0].get("localizations") or {})
    merged.update(new_locs)
    return (
        youtube.videos()
        .update(part="localizations", body={"id": video_id, "localizations": merged})
        .execute()
    )


def push_caption_srt(
    youtube: Any,
    video_id: str,
    srt_path: str | Path,
    yt_lang_code: str,
    name: str = "",
    replace_existing: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    srt_file = Path(srt_path)
    if dry_run:
        return {
            "action": "dry_run_caption",
            "video_id": video_id,
            "language": yt_lang_code,
            "srt_path": str(srt_file),
        }

    media = MediaFileUpload(str(srt_file), mimetype="application/x-subrip")
    existing_id: str | None = None
    if replace_existing:
        cap_list = youtube.captions().list(part="snippet", videoId=video_id).execute()
        for item in cap_list.get("items", []):
            if item.get("snippet", {}).get("language") == yt_lang_code:
                existing_id = item["id"]
                break

    if existing_id:
        return youtube.captions().update(part="snippet", body={"id": existing_id}, media_body=media).execute()
    return (
        youtube.captions()
        .insert(
            part="snippet",
            body={"snippet": {"videoId": video_id, "language": yt_lang_code, "name": name}},
            media_body=media,
        )
        .execute()
    )


def upload_video_draft(
    youtube: Any,
    video_path: str | Path,
    meta: YouTubeMetadata,
    thumb_path: str | Path | None = None,
    srt_path: str | Path | None = None,
    yt_lang_code: str | None = None,
    category_id: str = "22",
    privacy_status: str = "private",
    dry_run: bool = False,
) -> dict[str, Any]:
    snippet: dict[str, Any] = {
        "title": meta.title,
        "description": meta.description,
        "tags": meta.tags,
        "categoryId": category_id,
    }
    if yt_lang_code:
        snippet["defaultLanguage"] = yt_lang_code
        snippet["defaultAudioLanguage"] = yt_lang_code

    body = {"snippet": snippet, "status": {"privacyStatus": privacy_status}}
    if dry_run:
        return {
            "action": "dry_run_upload_draft",
            "video_path": str(video_path),
            "thumb_path": str(thumb_path) if thumb_path else None,
            "srt_path": str(srt_path) if srt_path else None,
            "body": body,
        }

    media = MediaFileUpload(str(video_path), chunksize=8 * 1024 * 1024, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    video_id = resp["id"]

    if thumb_path and Path(thumb_path).exists():
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(str(thumb_path)),
        ).execute()

    if srt_path and Path(srt_path).exists() and yt_lang_code:
        push_caption_srt(youtube, video_id, srt_path, yt_lang_code, dry_run=False)

    return resp


def load_workspace_channels(output_root: str | Path) -> list[dict[str, Any]]:
    p = Path(output_root) / "workspace_channels.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def save_workspace_channels(output_root: str | Path, channels: list[dict[str, Any]]) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    p = root / "workspace_channels.json"
    p.write_text(json.dumps(channels, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def get_channel_youtube_service(channel_id: str, yt_cfg: YouTubeConfig) -> Any:
    token_path = Path(yt_cfg.tokens_dir) / f"{channel_id}.json"
    if not token_path.exists():
        return get_youtube_service(yt_cfg)
    creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=creds)


def bind_youtube_channel(yt_cfg: YouTubeConfig, output_root: str | Path) -> dict[str, Any]:
    secret_path = Path(yt_cfg.client_secret_path)
    if not secret_path.exists():
        raise FileNotFoundError(
            f"未找到 YouTube OAuth 密钥文件：{secret_path}。请先从 Google Cloud Console 下载桌面端 OAuth JSON 并放到该路径。"
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), _SCOPES)
    creds = flow.run_local_server(port=0)
    yt = build("youtube", "v3", credentials=creds)
    resp = yt.channels().list(mine=True, part="snippet,contentDetails").execute()
    items = resp.get("items", [])
    if not items:
        raise RuntimeError("授权账号下未找到任何 YouTube 频道")

    ch = items[0]
    cid = ch["id"]
    title = str(ch["snippet"]["title"])
    folder_name = f"{sanitize_segment(title)}_{cid[:8]}"

    tokens_dir = Path(yt_cfg.tokens_dir)
    tokens_dir.mkdir(parents=True, exist_ok=True)
    token_file = tokens_dir / f"{cid}.json"
    token_file.write_text(creds.to_json(), encoding="utf-8")

    (Path(output_root) / folder_name).mkdir(parents=True, exist_ok=True)
    channels = load_workspace_channels(output_root)
    entry = {
        "channel_id": cid,
        "title": title,
        "folder_name": folder_name,
        "enabled": True,
        "source": "youtube",
        "token_file": str(token_file),
        "synced_at": None,
        "episode_count": 0,
    }
    channels = [c for c in channels if c.get("channel_id") != cid and c.get("folder_name") != folder_name]
    channels.append(entry)
    save_workspace_channels(output_root, channels)
    return entry


def sync_channel_episodes(
    channel_id: str,
    yt_cfg: YouTubeConfig,
    output_root: str | Path,
    max_results: int = 50,
    youtube: Any = None,
) -> list[dict[str, Any]]:
    yt = youtube or get_channel_youtube_service(channel_id, yt_cfg)
    ch_resp = yt.channels().list(id=channel_id, part="snippet,contentDetails").execute()
    ch_items = ch_resp.get("items", [])
    if not ch_items:
        raise ValueError(f"Channel not found: {channel_id}")

    uploads_id = ch_items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    pl_resp = yt.playlistItems().list(playlistId=uploads_id, part="snippet,contentDetails", maxResults=min(50, max_results)).execute()

    episodes: list[dict[str, Any]] = []
    for item in pl_resp.get("items", []):
        vid = item["contentDetails"]["videoId"]
        title = str(item["snippet"]["title"])
        pub = str(item["snippet"].get("publishedAt", ""))[:10].replace("-", "")
        ep_folder = sanitize_segment(f"{pub or 'YT'}_{vid}_{sanitize_segment(title)[:28]}")
        episodes.append({
            "video_id": vid,
            "title": title,
            "published_at": item["snippet"].get("publishedAt", ""),
            "episode_folder": ep_folder,
            "thumbnail_url": item["snippet"].get("thumbnails", {}).get("medium", {}).get("url", ""),
        })

    channels = load_workspace_channels(output_root)
    folder_name = next((c["folder_name"] for c in channels if c.get("channel_id") == channel_id), f"{sanitize_segment(ch_items[0]['snippet']['title'])}_{channel_id[:8]}")
    ch_dir = Path(output_root) / folder_name
    ch_dir.mkdir(parents=True, exist_ok=True)
    (ch_dir / "channel_index.json").write_text(json.dumps(episodes, ensure_ascii=False, indent=2), encoding="utf-8")

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for c in channels:
        if c.get("channel_id") == channel_id:
            c["synced_at"] = now_iso
            c["episode_count"] = len(episodes)
    save_workspace_channels(output_root, channels)
    return episodes


def create_local_channel(title: str, output_root: str | Path) -> dict[str, Any]:
    folder_name = sanitize_segment(title)
    (Path(output_root) / folder_name).mkdir(parents=True, exist_ok=True)
    channels = load_workspace_channels(output_root)
    existing = next((c for c in channels if c.get("folder_name") == folder_name), None)
    if existing:
        existing["enabled"] = True
        save_workspace_channels(output_root, channels)
        return existing
    entry = {
        "channel_id": f"local_{folder_name}",
        "title": title.strip(),
        "folder_name": folder_name,
        "enabled": True,
        "source": "local",
        "token_file": None,
        "synced_at": None,
        "episode_count": 0,
    }
    channels.append(entry)
    save_workspace_channels(output_root, channels)
    return entry


def prepare_episode_workspace(
    output_root: str | Path,
    channel_folder: str,
    mode: Literal["new", "existing"],
    episode_name: str,
    video_id: str | None = None,
    title: str | None = None,
) -> Path:
    ep_folder = sanitize_segment(episode_name)
    ep_dir = Path(output_root) / sanitize_segment(channel_folder) / ep_folder
    (ep_dir / "inputs").mkdir(parents=True, exist_ok=True)
    meta = {
        "mode": mode,
        "video_id": video_id,
        "title": title or episode_name,
        "channel_folder": channel_folder,
        "episode_folder": ep_folder,
    }
    (ep_dir / "episode_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return ep_dir
