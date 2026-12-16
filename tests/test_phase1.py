from __future__ import annotations

import json
from pathlib import Path

import srt

from yt_autodub.config import load_languages, load_settings
from yt_autodub.srt_translator import translate_srt_file
from yt_autodub.yt_copy_translator import YouTubeMetadata, validate_yt_copy


class _MockOllamaClient:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat_json(self, system_prompt: str, user_prompt: str, **kwargs) -> dict:
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


def test_load_configs() -> None:
    settings = load_settings("config/settings.yaml")
    assert settings.ollama.model == "qwen3.5:27b"
    assert settings.paths.ollama_models_dir == r"D:\OllamaModels"

    langs = load_languages("config/languages.yaml")
    assert {"zh", "ja", "en", "ko", "es"}.issubset(set(langs.languages.keys()))
    assert langs.languages["ja"].voice_rtx_lang == "Japanese"
    assert langs.languages["ja"].pronunciation_map["鴨川"] == "かもがわ"


def test_srt_translation_preserves_timestamps_and_pronunciation_map(tmp_path: Path) -> None:
    langs = load_languages("config/languages.yaml")
    ja_cfg = langs.languages["ja"]

    src_srt = tmp_path / "src.srt"
    src_srt.write_text(
        "1\n00:00:00,000 --> 00:00:03,500\n去鴨川散步\n\n2\n00:00:04,000 --> 00:00:07,000\n今天天气真好\n",
        encoding="utf-8",
    )

    # First call misses ID 2; second call retries ONLY ID 2.
    mock_client = _MockOllamaClient(
        [
            {"items": [{"id": 1, "text": "鴨川へ散歩に行く"}]},
            {"items": [{"id": 2, "text": "今日はいい天気ですね"}]},
        ]
    )

    srt_out, seg_out = translate_srt_file(
        srt_path=src_srt,
        source_lang="zh",
        target_lang_code="ja",
        target_cfg=ja_cfg,
        client=mock_client,  # type: ignore[arg-type]
        out_dir=tmp_path / "out",
    )

    assert mock_client.calls == 2
    cues = list(srt.parse(srt_out.read_text(encoding="utf-8")))
    assert len(cues) == 2
    assert cues[0].index == 1
    assert cues[0].content == "鴨川へ散歩に行く"
    assert cues[0].start.total_seconds() == 0.0
    assert cues[0].end.total_seconds() == 3.5

    segs = json.loads(seg_out.read_text(encoding="utf-8"))
    assert segs[0]["subtitle_text"] == "鴨川へ散歩に行く"
    assert segs[0]["tts_text"] == "かもがわへ散歩に行く"


def test_validate_yt_copy_rules() -> None:
    source = YouTubeMetadata(
        title="原标题",
        description="00:00 Intro\n01:15 Main\nhttps://example.com/gear",
        tags=["tag1", "tag2"],
        hashtags=["#Test"],
    )

    valid = YouTubeMetadata(
        title="Valid Title",
        description="00:00 Intro\n01:15 Main\nhttps://example.com/gear",
        tags=["tag1", "tag2"],
        hashtags=["#Test"],
    )
    assert validate_yt_copy(source, valid) == []

    invalid = YouTubeMetadata(
        title="x" * 101,
        description="00:00 Intro\nNo second timestamp or url",
        tags=["a" * 300, "b" * 250],
        hashtags=[],
    )
    errors = validate_yt_copy(source, invalid)
    assert len(errors) == 4


def test_translate_yt_copy_normalizes_string_tags() -> None:
    from yt_autodub.config import LanguageConfig
    from yt_autodub.yt_copy_translator import translate_yt_copy

    class _FakeClient:
        def chat_json(self, **kw):
            return {
                "title": "Localized Title",
                "description": "00:00 Intro\n01:15 Main\nhttps://example.com/gear",
                "tags": "tag one, tag two, tag three",
                "hashtags": "#a #b",
            }

    source = YouTubeMetadata(
        title="原标题",
        description="00:00 Intro\n01:15 Main\nhttps://example.com/gear",
        tags=["原标签"],
        hashtags=["#原"],
    )
    cfg = LanguageConfig(name="English", voice_rtx_lang="english", youtube_code="en")
    out = translate_yt_copy(source, "zh", "en", cfg, _FakeClient())  # type: ignore[arg-type]
    assert out.tags == ["tag one", "tag two", "tag three"]
    assert out.hashtags == ["#a", "#b"]


def test_translate_chunk_rejects_untranslated_chinese_for_thai() -> None:
    import srt as srt_lib
    from datetime import timedelta
    from yt_autodub.config import LanguageConfig
    from yt_autodub.srt_translator import _translate_chunk

    calls = 0

    class _FakeClient:
        def chat_json(self, **kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"items": [{"id": 1, "text": "沒有柏油路"}]}
            return {"items": [{"id": 1, "text": "ไม่มีถนนลาดยาง"}]}

    cue = srt_lib.Subtitle(index=1, start=timedelta(seconds=0), end=timedelta(seconds=2), content="沒有柏油路")
    cfg = LanguageConfig(name="Thai", voice_rtx_lang="Thai", youtube_code="th", tts_engine="omnivoice")
    mapped = _translate_chunk([cue], [], "zh", "th", cfg, _FakeClient(), None)  # type: ignore[arg-type]
    assert mapped[1] == "ไม่มีถนนลาดยาง"
    assert calls == 2


def test_validate_yt_copy_rejects_chinese_leak_below_divider() -> None:
    source = YouTubeMetadata(
        title="原标题",
        description=(
            "今天的故事來自2ch。\n\n"
            "━━━━━━━━━━━━━━\n"
            "**關於影片配樂 MUSIC**\n"
            "這期影片的配樂來自 Epidemic Sound。\n"
            "https://share.epidemicsound.com/uw3luf"
        ),
        tags=["怪談"],
        hashtags=["#2ch"],
    )
    leaked_en = YouTubeMetadata(
        title="2ch Horror Story",
        description=(
            "Today's story comes from 2ch.\n\n"
            "━━━━━━━━━━━━━━\n"
            "**關於影片配樂 MUSIC**\n"
            "這期影片的配樂來自 Epidemic Sound。\n"
            "https://share.epidemicsound.com/uw3luf"
        ),
        tags=["horror"],
        hashtags=["#2ch"],
    )
    en_errs = validate_yt_copy(source, leaked_en, target_lang_code="en")
    assert any("description" in e.lower() for e in en_errs)

    leaked_ja = YouTubeMetadata(
        title="2chの怖い話",
        description=(
            "今日の話は2chからです。\n\n"
            "━━━━━━━━━━━━━━\n"
            "**關於影片配樂 MUSIC**\n"
            "這期影片的配樂來自 Epidemic Sound。\n"
            "https://share.epidemicsound.com/uw3luf"
        ),
        tags=["怖い話"],
        hashtags=["#2ch"],
    )
    ja_errs = validate_yt_copy(source, leaked_ja, target_lang_code="ja")
    assert any("japanese description" in e.lower() for e in ja_errs)

    clean_ja = YouTubeMetadata(
        title="2chの怖い話",
        description=(
            "今日の話は2chからです。\n\n"
            "━━━━━━━━━━━━━━\n"
            "**使用楽曲 MUSIC**\n"
            "この動画のBGMは Epidemic Sound を使用しています。\n"
            "https://share.epidemicsound.com/uw3luf"
        ),
        tags=["怖い話"],
        hashtags=["#2ch"],
    )
    assert validate_yt_copy(source, clean_ja, target_lang_code="ja") == []


def test_translate_yt_copy_splits_sections_on_divider_leak_and_fixes_apostrophe() -> None:
    from yt_autodub.config import LanguageConfig
    from yt_autodub.yt_copy_translator import translate_yt_copy

    class _FakeClient:
        def chat_json(self, system_prompt: str, user_prompt: str, **kw):
            if '{"text": "..."}' in system_prompt:
                if "Epidemic Sound" in user_prompt:
                    return {
                        "text": "**ABOUT THE MUSIC**\nThis video's music is from Epidemic Sound.\nhttps://share.epidemicsound.com/uw3luf"
                    }
                return {"text": "Today´s story comes from 2ch."}
            return {
                "title": "Today´s 2ch Story",
                "description": (
                    "Today´s story comes from 2ch.\n\n"
                    "━━━━━━━━━━━━━━\n"
                    "**關於影片配樂 MUSIC**\n"
                    "這期影片的配樂來自 Epidemic Sound。\n"
                    "https://share.epidemicsound.com/uw3luf"
                ),
                "tags": ["2ch", "horror"],
                "hashtags": ["#2ch"],
            }

    source = YouTubeMetadata(
        title="今天的故事",
        description=(
            "今天的故事來自2ch。\n\n"
            "━━━━━━━━━━━━━━\n"
            "**關於影片配樂 MUSIC**\n"
            "這期影片的配樂來自 Epidemic Sound。\n"
            "https://share.epidemicsound.com/uw3luf"
        ),
        tags=["怪談"],
        hashtags=["#2ch"],
    )
    cfg = LanguageConfig(name="English", voice_rtx_lang="english", youtube_code="en")
    out = translate_yt_copy(source, "zh", "en", cfg, _FakeClient())  # type: ignore[arg-type]
    assert "\u00b4" not in out.title
    assert "\u00b4" not in out.description
    assert "Today's" in out.title
    assert "ABOUT THE MUSIC" in out.description
    assert "━━━━━━━━━━━━━━" in out.description
    assert "https://share.epidemicsound.com/uw3luf" in out.description
