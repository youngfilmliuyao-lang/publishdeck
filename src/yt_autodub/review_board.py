from __future__ import annotations

import html
import json
import os
import re
import socket
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import srt
from PIL import Image

from yt_autodub.yt_copy_translator import YouTubeMetadata, load_yt_metadata, tags_total_length, validate_yt_copy


def _rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def _srt_to_vtt(srt_path: Path, vtt_path: Path) -> Path:
    cues = list(srt.parse(srt_path.read_text(encoding="utf-8")))
    lines = ["WEBVTT", ""]
    for cue in cues:
        s_ms = int(round(cue.start.total_seconds() * 1000))
        e_ms = int(round(cue.end.total_seconds() * 1000))
        sh, rem = divmod(s_ms, 3600000)
        sm, rem = divmod(rem, 60000)
        ss, sms = divmod(rem, 1000)
        eh, rem = divmod(e_ms, 3600000)
        em, rem = divmod(rem, 60000)
        es, ems = divmod(rem, 1000)
        lines.append(f"{sh:02d}:{sm:02d}:{ss:02d}.{sms:03d} --> {eh:02d}:{em:02d}:{es:02d}.{ems:03d}")
        lines.append(cue.content.strip())
        lines.append("")
    vtt_path.write_text("\n".join(lines), encoding="utf-8")
    return vtt_path


def _build_source_card_html(root: Path, inputs_dir: Path, source_meta: YouTubeMetadata | None) -> str:
    if not inputs_dir.exists() and source_meta is None:
        return ""

    thumb_src = inputs_dir / "thumb_ref.jpg"
    if not thumb_src.exists():
        thumb_src = inputs_dir / "thumb_base.png"
    if thumb_src.exists():
        with Image.open(thumb_src) as im:
            w, h = im.size
        kb = thumb_src.stat().st_size / 1024.0
        ver = thumb_src.stat().st_mtime_ns
        thumb_html = (
            f"<img src='{html.escape(_rel(thumb_src, root))}?v={ver}' alt='source thumb' class='thumb'/>"
            f"<div class='meta-line'>{w}x{h} · {kb:.1f} KB</div>"
        )
    else:
        thumb_html = "<div class='muted'>No original thumbnail</div>"

    src_video = inputs_dir / "master_video.mp4"
    src_srt = inputs_dir / "source.srt"
    src_vtt = inputs_dir / "source.vtt"
    if src_video.exists():
        track_tag = ""
        if src_srt.exists():
            _srt_to_vtt(src_srt, src_vtt)
            track_tag = f"<track kind='subtitles' src='{html.escape(_rel(src_vtt, root))}' srclang='source' default>"
        video_html = (
            f"<video controls preload='metadata' class='video'>"
            f"<source src='{html.escape(_rel(src_video, root))}' type='video/mp4'>"
            f"{track_tag}</video>"
        )
    else:
        video_html = "<div class='muted'>No original video</div>"

    audio_parts: list[str] = []
    for label, fname in (("VO:", "stem_vo.wav"), ("M&E:", "stem_me.wav")):
        ap = inputs_dir / fname
        if ap.exists():
            audio_parts.append(
                f"<div class='audio-row'><span>{label}</span><audio controls src='{html.escape(_rel(ap, root))}'></audio></div>"
            )

    meta_block = "<div class='muted'>No original YouTube metadata</div>"
    if source_meta is not None:
        tag_len = tags_total_length(source_meta.tags)
        meta_block = (
            f"<div class='meta-box'>"
            f"<div><strong>Title ({len(source_meta.title)}/100):</strong> {html.escape(source_meta.title)}</div>"
            f"<div><strong>Tags ({tag_len}/500):</strong> {html.escape(', '.join(source_meta.tags))}</div>"
            f"<details><summary>Description ({len(source_meta.description)}/5000)</summary>"
            f"<pre>{html.escape(source_meta.description)}</pre></details>"
            f"</div>"
        )

    srt_block = ""
    if src_srt.exists():
        cues = list(srt.parse(src_srt.read_text(encoding="utf-8")))
        rows = "".join(
            f"<tr><td>{c.index}</td><td>{c.start} → {c.end}</td><td>{html.escape(c.content)}</td></tr>"
            for c in cues
        )
        srt_block = f"<details><summary>Original Subtitles ({len(cues)} cues)</summary><table>{rows}</table></details>"

    return (
        "<section class='card source-card'>"
        "<div class='card-head'><h2>[SOURCE / 原版对照] <span class='badge src'>ORIGINAL</span></h2></div>"
        f"<div class='grid'><div>{thumb_html}</div><div>{video_html}{''.join(audio_parts)}</div></div>"
        f"{meta_block}{srt_block}"
        "</section>"
    )


def build_review_board(
    bundle_dir: str | Path,
    source_meta_path: str | Path | None = None,
    out_html: str | Path | None = None,
) -> Path:
    root = Path(bundle_dir)
    inputs_dir = root / "inputs"
    if source_meta_path is None and (inputs_dir / "source_meta.json").exists():
        source_meta_path = inputs_dir / "source_meta.json"
    source_meta = load_yt_metadata(source_meta_path) if source_meta_path and Path(source_meta_path).exists() else None
    source_card_html = _build_source_card_html(root, inputs_dir, source_meta)

    cards_html: list[str] = []
    lang_codes: list[str] = []
    qa_pass_count = 0

    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name == "inputs":
            continue
        code = sub.name
        thumb_png = sub / f"thumb_{code}.png"
        meta_json = sub / f"meta_yt_{code}.json"
        final_mp4 = sub / f"final_{code}.mp4"
        final_vtt = sub / f"final_{code}.vtt"
        final_srt = sub / f"final_{code}.srt"
        dub_wav = sub / f"dub_aligned_{code}.wav"
        mix_wav = sub / f"final_mix_{code}.wav"
        manifest_json = sub / f"dub_manifest_{code}.json"

        if not any(p.exists() for p in (thumb_png, meta_json, final_mp4, final_srt, manifest_json)):
            continue
        lang_codes.append(code)

        # Thumbnail block
        thumb_html = "<div class='muted'>No thumbnail</div>"
        if thumb_png.exists():
            with Image.open(thumb_png) as im:
                w, h = im.size
            kb = thumb_png.stat().st_size / 1024.0
            ver = thumb_png.stat().st_mtime_ns
            thumb_html = (
                f"<img src='{html.escape(_rel(thumb_png, root))}?v={ver}' alt='{html.escape(code)} thumb' class='thumb'/>"
                f"<div class='meta-line'>{w}x{h} · {kb:.1f} KB</div>"
            )

        # Video + VTT block
        video_html = "<div class='muted'>No video</div>"
        if final_mp4.exists():
            mp4_ver = final_mp4.stat().st_mtime_ns
            track_tag = (
                f"<track kind='subtitles' src='{html.escape(_rel(final_vtt, root))}?v={final_vtt.stat().st_mtime_ns}' srclang='{html.escape(code)}' default>"
                if final_vtt.exists()
                else ""
            )
            video_html = (
                f"<video controls preload='metadata' class='video'>"
                f"<source src='{html.escape(_rel(final_mp4, root))}?v={mp4_ver}' type='video/mp4'>"
                f"{track_tag}</video>"
            )

        # Audio stems
        audio_parts: list[str] = []
        if dub_wav.exists():
            audio_parts.append(
                f"<div class='audio-row'><span>Dub:</span><audio controls src='{html.escape(_rel(dub_wav, root))}?v={dub_wav.stat().st_mtime_ns}'></audio></div>"
            )
        if mix_wav.exists():
            audio_parts.append(
                f"<div class='audio-row'><span>Mix:</span><audio controls src='{html.escape(_rel(mix_wav, root))}?v={mix_wav.stat().st_mtime_ns}'></audio></div>"
            )

        # Metadata & QA
        qa_errors: list[str] = []
        meta_block = "<div class='muted'>No YouTube metadata</div>"
        if meta_json.exists():
            meta = YouTubeMetadata.model_validate(json.loads(meta_json.read_text(encoding="utf-8")))
            if source_meta:
                qa_errors = validate_yt_copy(source_meta, meta)
            else:
                qa_errors = validate_yt_copy(meta, meta)
            tag_len = tags_total_length(meta.tags)
            meta_block = (
                f"<div class='meta-box'>"
                f"<div><strong>Title ({len(meta.title)}/100):</strong> {html.escape(meta.title)}</div>"
                f"<div><strong>Tags ({tag_len}/500):</strong> {html.escape(', '.join(meta.tags))}</div>"
                f"<details><summary>Description ({len(meta.description)}/5000)</summary>"
                f"<pre>{html.escape(meta.description)}</pre></details>"
                f"</div>"
            )

        if not qa_errors:
            qa_pass_count += 1
            qa_badge = "<span class='badge ok'>QA PASS</span>"
        else:
            qa_badge = f"<span class='badge err'>QA {len(qa_errors)} ERR</span>"

        mix_meta_file = sub / f"mix_meta_{code}.json"
        has_bgm_sfx = False
        if mix_meta_file.exists():
            try:
                has_bgm_sfx = bool(json.loads(mix_meta_file.read_text(encoding="utf-8")).get("has_bgm_sfx", False))
            except Exception:
                has_bgm_sfx = False
        else:
            inp_dir = root / "inputs"
            bg_stems = [p for p in (inp_dir / "stem_me.wav", inp_dir / "stem_bgm.wav", inp_dir / "stem_sfx.wav") if p.exists()]
            ref_out = mix_wav if mix_wav.exists() else final_mp4
            if bg_stems and ref_out.exists():
                has_bgm_sfx = ref_out.stat().st_mtime >= min(p.stat().st_mtime for p in bg_stems)
        mix_badge = "<span class='badge ok'>✓ 含音乐音效</span>" if has_bgm_sfx else "<span class='badge warn'>仅干声</span>"

        # Manifest stats
        manifest_line = ""
        if manifest_json.exists():
            mdata: list[dict[str, Any]] = json.loads(manifest_json.read_text(encoding="utf-8"))
            t2 = sum(1 for x in mdata if float(x.get("speed_applied", 1.0)) > 1.0)
            t3 = sum(1 for x in mdata if x.get("condensed"))
            manifest_line = f"<div class='meta-line'>Segments: {len(mdata)} · Tier2 Sped-up: {t2} · Tier3 Condensed: {t3}</div>"

        # SRT cues
        srt_block = ""
        if final_srt.exists():
            cues = list(srt.parse(final_srt.read_text(encoding="utf-8")))
            rows = "".join(
                f"<tr><td>{c.index}</td><td>{c.start} → {c.end}</td><td>{html.escape(c.content)}</td></tr>"
                for c in cues
            )
            srt_block = f"<details><summary>Aligned Subtitles ({len(cues)} cues)</summary><table>{rows}</table></details>"

        cards_html.append(
            f"""
            <section class="card" data-lang="{html.escape(code)}">
              <div class="card-head">
                <h2>[{html.escape(code.upper())}] {qa_badge} {mix_badge}</h2>
                <button class="approve-btn" onclick="toggleApprove('{html.escape(code)}', this)">Approve</button>
              </div>
              <div class="grid">
                <div>{thumb_html}{manifest_line}</div>
                <div>{video_html}{''.join(audio_parts)}</div>
              </div>
              {meta_block}
              {srt_block}
            </section>
            """
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>PublishDeck Review Board</title>
  <style>
    :root {{ --bg:#f4f4f2; --panel:#ffffff; --line:#d4d5d4; --muted:#646866; --text:#323534; --accent:#2866b2; --font:"Inter","PingFang SC","Microsoft YaHei",sans-serif; }}
    body {{ font-family: var(--font); background:var(--bg); color:var(--text); margin:0; padding:22px; font-size:14px; line-height:1.5; }}
    .topbar {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; background:var(--panel); border:1px solid var(--line); padding:14px 18px; border-radius:12px; margin-bottom:18px; }}
    .card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:18px; margin-bottom:16px; box-shadow:0 2px 4px #202b391b; }}
    .card.source-card {{ border-color:#b8d1ef; background:radial-gradient(ellipse at 98% 0%,#eaf2fc 0%,transparent 55%),#ffffff; }}
    .card.approved {{ border-color:#277458; }}
    .card-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; }}
    .card-head h2 {{ margin:0; font-size:18px; }}
    .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:12px; }}
    .thumb, .video {{ width:100%; border-radius:8px; background:#f7f7f5; border:1px solid var(--line); }}
    .badge {{ padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; margin-left:8px; }}
    .badge.ok {{ background:#e5f4ed; color:#277458; }}
    .badge.src {{ background:#eaf2fc; color:#2866b2; }}
    .badge.warn {{ background:#fff2d9; color:#946016; }}
    .badge.err {{ background:#fff3ee; color:#b43b29; }}
    .approve-btn {{ background:#ffffff; color:var(--text); border:1px solid var(--line); padding:7px 14px; border-radius:7px; cursor:pointer; font-weight:600; }}
    .approve-btn:hover {{ border-color:#949896; }}
    .card.approved .approve-btn {{ background:#277458; border-color:#277458; color:#ffffff; }}
    .meta-line {{ font-size:12px; color:var(--muted); margin-top:6px; }}
    .audio-row {{ display:flex; align-items:center; gap:8px; margin-top:8px; font-size:13px; color:var(--muted); }}
    .meta-box {{ background:#f7f7f5; border:1px solid var(--line); padding:12px; border-radius:8px; margin-bottom:10px; font-size:13px; line-height:1.5; }}
    pre {{ white-space:pre-wrap; font-family:inherit; color:var(--text); }}
    table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }}
    td {{ border-bottom:1px solid #edeeec; padding:6px 8px; vertical-align:top; }}
    code {{ background:#f4f4f2; border:1px solid var(--line); padding:3px 7px; border-radius:5px; font-size:12px; color:var(--text); }}
    .muted {{ color:var(--muted); font-size:13px; }}
  </style>
</head>
<body>
  <div class="topbar">
    <div style="display:flex;align-items:center;gap:8px;">
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="24" height="24" style="flex:none;"><circle cx="50" cy="50" r="50" fill="#11110F"/><g transform="translate(0,13)"><path d="M47 -3 L49 2 L54 3.5 L49 5 L47 10 L45 5 L40 3.5 L45 2 Z" fill="#FFFFFF"/><path d="M26 52 C18 30 32 14 50 14 C68 14 82 30 74 52 Q50 58 26 52 Z" fill="#FFFFFF"/><circle cx="50" cy="35" r="14" fill="#11110F"/><path d="M45 29.5 Q45 27.5 47 28.5 L56.6 33.7 Q58.8 35 56.6 36.3 L47 41.5 Q45 42.5 45 40.5 Z" fill="#FFFFFF"/><rect x="22" y="62" width="16" height="16" rx="4" transform="rotate(-7 30 70)" fill="#FFFFFF"/><rect x="42" y="62" width="16" height="16" rx="4" fill="#FFFFFF"/><rect x="62" y="62" width="16" height="16" rx="4" transform="rotate(7 70 70)" fill="#FFFFFF"/></g></svg>
      <strong>PublishDeck Review Board</strong> · Languages: {len(lang_codes)} · QA Passed: {qa_pass_count}/{len(lang_codes)}
    </div>
    <div>Publish Command: <code id="pub-cmd">yt-autodub yt-push . --video-id &lt;VIDEO_ID&gt; --targets {','.join(lang_codes)}</code></div>
  </div>
  {source_card_html}{''.join(cards_html)}
  <script>
    const key = 'ytautodub_approved_' + location.pathname;
    let approved = new Set(JSON.parse(localStorage.getItem(key) || '[]'));
    function syncUI() {{
      document.querySelectorAll('.card[data-lang]').forEach(c => {{
        const l = c.dataset.lang;
        c.classList.toggle('approved', approved.has(l));
        c.querySelector('.approve-btn').textContent = approved.has(l) ? 'Approved ✓' : 'Approve';
      }});
      const list = approved.size ? Array.from(approved).join(',') : '{','.join(lang_codes)}';
      document.getElementById('pub-cmd').textContent = 'yt-autodub yt-push . --video-id <VIDEO_ID> --targets ' + list;
    }}
    function toggleApprove(lang, btn) {{
      if (approved.has(lang)) approved.delete(lang); else approved.add(lang);
      localStorage.setItem(key, JSON.stringify(Array.from(approved)));
      syncUI();
    }}
    syncUI();
  </script>
</body>
</html>"""

    out_path = Path(out_html) if out_html else (root / "review_board.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def get_lan_ipv4_addresses() -> list[str]:
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
                ips.append(ip)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class RangeHTTPRequestHandler(SimpleHTTPRequestHandler):
    """Static handler with HTTP Range (206) support for smooth LAN video/audio seeking."""

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path in ("/", "/?") and (Path(self.directory) / "review_board.html").exists():
            self.send_response(302)
            self.send_header("Location", "/review_board.html")
            self.end_headers()
            return

        range_hdr = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        if not range_hdr or not path.is_file():
            try:
                super().do_GET()
            except (ConnectionResetError, BrokenPipeError):
                pass
            return

        m = _RANGE_RE.match(range_hdr.strip())
        if not m:
            self.send_error(416, "Invalid Range")
            return

        file_size = path.stat().st_size
        start_s, end_s = m.groups()
        if start_s == "" and end_s == "":
            self.send_error(416, "Invalid Range")
            return
        if start_s == "":
            length = int(end_s)
            start = max(0, file_size - length)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
        if start > end or start >= file_size:
            self.send_error(416, "Requested Range Not Satisfiable")
            return

        chunk_len = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(chunk_len))
        self.end_headers()

        try:
            with path.open("rb") as f:
                f.seek(start)
                remaining = chunk_len
                while remaining > 0:
                    buf = f.read(min(65536, remaining))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    remaining -= len(buf)
        except (ConnectionResetError, BrokenPipeError):
            pass


def find_free_port(host: str, start_port: int, max_tries: int = 20) -> int:
    """Probe for an available TCP port using SO_EXCLUSIVEADDRUSE on Windows."""
    for candidate in range(start_port, start_port + max_tries + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    raise OSError(f"No free port found in range {start_port}-{start_port + max_tries}")


def create_review_server(
    bundle_dir: str | Path,
    host: str = "0.0.0.0",
    port: int = 8788,
    auto_fallback: bool = True,
) -> ThreadingHTTPServer:
    handler = partial(RangeHTTPRequestHandler, directory=str(Path(bundle_dir).resolve()))
    if port == 0 or not auto_fallback:
        return ThreadingHTTPServer((host, port), handler)
    last_err: OSError | None = None
    for candidate in range(port, port + 21):
        try:
            return ThreadingHTTPServer((host, candidate), handler)
        except OSError as exc:
            last_err = exc
    assert last_err is not None
    raise last_err
