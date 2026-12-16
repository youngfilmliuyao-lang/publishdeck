from __future__ import annotations

from pathlib import Path

from PIL import Image

from yt_autodub.config import load_languages
from yt_autodub.thumbnail_localizer import (
    fit_text_to_box,
    load_thumbnail_template,
    render_thumbnail,
    resolve_font_path,
    transcreate_thumbnail_copy,
)


def test_resolve_font_paths_all_languages() -> None:
    langs = load_languages("config/languages.yaml")
    for code, cfg in langs.languages.items():
        font_path = resolve_font_path(cfg)
        assert font_path.exists(), f"Missing font for {code}: {font_path}"


def test_fit_text_to_box_respects_bounds() -> None:
    langs = load_languages("config/languages.yaml")
    tmpl = load_thumbnail_template("config/thumbnail_template.example.yaml")
    style = tmpl.slots["headline"]
    font_path = resolve_font_path(langs.languages["en"])

    font, fitted, bbox = fit_text_to_box(
        "THIS IS A VERY LONG YOUTUBE HEADLINE THAT MUST STILL FIT CLEANLY",
        font_path,
        style,
        "en",
    )
    assert font.size >= style.min_font_size
    assert (bbox[2] - bbox[0]) <= style.width
    assert (bbox[3] - bbox[1]) <= style.height
    assert "\n" in fitted


def test_render_thumbnail_all_5_languages(tmp_path: Path) -> None:
    langs = load_languages("config/languages.yaml")
    tmpl = load_thumbnail_template("config/thumbnail_template.example.yaml")

    base = tmp_path / "base.png"
    Image.new("RGB", (1280, 720), (20, 45, 70)).save(base)

    samples = {
        "zh": {"badge": "RTX 4090 实测", "headline": "本地全自动\n多语言配音", "subtext": "零云端费用 · 音字同步"},
        "ja": {"badge": "RTX 4090 実測", "headline": "ローカル全自動\n多言語吹き替え", "subtext": "クラウド不要・完全同期"},
        "en": {"badge": "RTX 4090 TEST", "headline": "LOCAL AUTO\nMULTI-DUBBING", "subtext": "ZERO CLOUD COST · SYNCED"},
        "ko": {"badge": "RTX 4090 테스트", "headline": "로컬 완전 자동\n다국어 더빙", "subtext": "클라우드 비용 제로"},
        "es": {"badge": "PRUEBA RTX 4090", "headline": "DOBLAJE LOCAL\nAUTOMÁTICO", "subtext": "SIN COSTO EN LA NUBE"},
    }

    for code, copy_dict in samples.items():
        out_png = tmp_path / f"thumb_{code}.png"
        render_thumbnail(base, copy_dict, tmpl, code, langs.languages[code], out_png)
        assert out_png.exists()
        assert out_png.stat().st_size < 2 * 1024 * 1024
        with Image.open(out_png) as rendered:
            assert rendered.size == (1280, 720)


def test_transcreate_thumbnail_copy_skips_source_and_mocked() -> None:
    langs = load_languages("config/languages.yaml")
    tmpl = load_thumbnail_template("config/thumbnail_template.example.yaml")
    src = {"badge": "RTX 4090", "headline": "本地配音", "subtext": "零费用"}

    class _MockClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat_json(self, **kwargs) -> dict:
            self.calls += 1
            return {"badge": "RTX 4090", "headline": "LOCAL\nDUBBING", "subtext": "ZERO COST"}

    client = _MockClient()
    same = transcreate_thumbnail_copy(src, "zh", "zh", langs.languages["zh"], tmpl, client)  # type: ignore[arg-type]
    assert same == src
    assert client.calls == 0

    en = transcreate_thumbnail_copy(src, "zh", "en", langs.languages["en"], tmpl, client)  # type: ignore[arg-type]
    assert en["headline"] == "LOCAL\nDUBBING"
    assert client.calls == 1
