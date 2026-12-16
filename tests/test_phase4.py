from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import pytest
from PIL import Image

from yt_autodub.config import YouTubeConfig, load_languages
from yt_autodub.review_board import build_review_board, create_review_server
from yt_autodub.thumbnail_localizer import load_thumbnail_template, transcreate_thumbnail_copy
from yt_autodub.youtube_sync import (
    get_youtube_service,
    parse_video_id,
    pull_caption_srt_api,
    pull_video_metadata,
    push_caption_srt,
    push_localized_metadata,
    select_best_sub_key,
    upload_video_draft,
)
from yt_autodub.yt_copy_translator import YouTubeMetadata


def test_select_best_sub_key_prefers_manual_and_avoids_translated_spam() -> None:
    info_auto = {
        "subtitles": {},
        "automatic_captions": {"zh-Hant": [{}], "zh-Hans-zh-Hant": [{}], "es": [{}]},
    }
    assert select_best_sub_key(info_auto, "zh") == ("zh-Hant", False)

    info_manual = {
        "subtitles": {"zh-Hans": [{}]},
        "automatic_captions": {"zh-Hant": [{}]},
    }
    assert select_best_sub_key(info_manual, "zh") == ("zh-Hans", True)


def test_transcreate_thumbnail_cjk_leakage_guard() -> None:
    langs = load_languages("config/languages.yaml")
    tmpl = load_thumbnail_template("config/thumbnail_template.example.yaml")
    src = {"badge": "RTX 4090 实测", "headline": "本地配音", "subtext": "零费用"}

    class _LeakyOllama:
        def __init__(self) -> None:
            self.calls = 0

        def chat_json(self, **kwargs) -> dict:
            self.calls += 1
            if self.calls == 1:
                return {"badge": "RTX 4090实测", "headline": "로컬 더빙", "subtext": "비용 제로"}
            return {"badge": "RTX 4090 테스트", "headline": "로컬 더빙", "subtext": "비용 제로"}

    client = _LeakyOllama()
    res = transcreate_thumbnail_copy(src, "zh", "ko", langs.languages["ko"], tmpl, client)  # type: ignore[arg-type]
    assert client.calls == 2
    assert res["badge"] == "RTX 4090 테스트"


def test_youtube_sync_helpers_and_mocked_api(tmp_path: Path) -> None:
    assert parse_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert parse_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s") == "dQw4w9WgXcQ"
    assert parse_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    with pytest.raises(FileNotFoundError):
        get_youtube_service(
            YouTubeConfig(
                client_secret_path=str(tmp_path / "missing_secret.json"),
                token_path=str(tmp_path / "missing_token.json"),
            )
        )

    langs = load_languages("config/languages.yaml").languages
    meta = YouTubeMetadata(title="Test EN", description="00:00 Intro", tags=["rtx"], hashtags=["#AI"])
    dry_loc = push_localized_metadata(None, "dQw4w9WgXcQ", {"en": meta}, langs, dry_run=True)
    assert dry_loc["action"] == "dry_run_localizations"
    assert dry_loc["localizations"]["en"]["title"] == "Test EN"

    dry_cap = push_caption_srt(None, "dQw4w9WgXcQ", tmp_path / "en.srt", "en", dry_run=True)
    assert dry_cap["action"] == "dry_run_caption"

    dry_up = upload_video_draft(None, tmp_path / "v.mp4", meta, privacy_status="private", dry_run=True)
    assert dry_up["body"]["status"]["privacyStatus"] == "private"


def test_build_review_board(tmp_path: Path) -> None:
    for code in ("en", "ja"):
        d = tmp_path / code
        d.mkdir()
        Image.new("RGB", (1280, 720), (10, 20, 30)).save(d / f"thumb_{code}.png")
        (d / f"meta_yt_{code}.json").write_text(
            json.dumps({"title": f"Title {code}", "description": "00:00 Intro", "tags": ["a"], "hashtags": []}),
            encoding="utf-8",
        )
        (d / f"final_{code}.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nHello <world>\n", encoding="utf-8")

    out_html = build_review_board(tmp_path)
    text = out_html.read_text(encoding="utf-8")
    assert "PublishDeck Review Board" in text
    assert "QA PASS" in text
    assert "Hello &lt;world&gt;" in text

    # With inputs/ source files
    inp = tmp_path / "inputs"
    inp.mkdir()
    Image.new("RGB", (640, 360), (50, 60, 70)).save(inp / "thumb_ref.jpg")
    (inp / "master_video.mp4").write_bytes(b"mp4")
    (inp / "source.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\n原文字幕\n", encoding="utf-8")
    (inp / "source_meta.json").write_text(
        json.dumps({"title": "原标题", "description": "00:00 Intro", "tags": ["原标签"], "hashtags": []}),
        encoding="utf-8",
    )
    text2 = build_review_board(tmp_path).read_text(encoding="utf-8")
    assert "[SOURCE / 原版对照]" in text2
    assert "inputs/source.vtt" in text2
    assert "原文字幕" in text2
    assert "Languages: 2" in text2


def test_review_server_lan_and_range_requests(tmp_path: Path) -> None:
    (tmp_path / "review_board.html").write_text("<html>ok</html>", encoding="utf-8")
    (tmp_path / "sample.bin").write_bytes(b"0123456789abcdefghij")

    server = create_review_server(tmp_path, host="0.0.0.0", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", follow_redirects=False) as client:
            r_root = client.get("/")
            assert r_root.status_code == 302
            assert r_root.headers["location"] == "/review_board.html"

            r_board = client.get("/review_board.html")
            assert r_board.status_code == 200

            r_range = client.get("/sample.bin", headers={"Range": "bytes=0-9"})
            assert r_range.status_code == 206
            assert r_range.headers["content-range"] == "bytes 0-9/20"
            assert r_range.content == b"0123456789"
    finally:
        server.shutdown()
        server.server_close()


def test_review_server_port_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yt_autodub.review_board as rb

    attempted: list[int] = []

    class _FakeServer:
        def __init__(self, addr, handler) -> None:
            attempted.append(addr[1])
            if addr[1] == 8788:
                raise OSError("Address already in use")
            self.server_address = addr

    monkeypatch.setattr(rb, "ThreadingHTTPServer", _FakeServer)
    srv = create_review_server(tmp_path, host="0.0.0.0", port=8788, auto_fallback=True)
    assert attempted == [8788, 8789]
    assert srv.server_address[1] == 8789
