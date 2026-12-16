from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Literal

import httpx
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from pydantic import BaseModel, Field

from yt_autodub.config import Glossary, LanguageConfig
from yt_autodub.ollama_client import OllamaClient

_CJK_LANGS = {"zh", "ja"}
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_MAX_YT_THUMB_BYTES = 2 * 1024 * 1024


class TextSlotStyle(BaseModel):
    x: int
    y: int
    width: int
    height: int
    align: Literal["left", "center", "right"] = "left"
    valign: Literal["top", "middle", "bottom"] = "middle"
    max_font_size: int = 96
    min_font_size: int = 24
    max_lines: int = 2
    max_chars_hint: int = 16
    line_spacing: int = 10
    fill: str = "#FFFFFF"
    stroke_color: str = "#000000"
    stroke_width: int = 0
    shadow_color: list[int] | None = None
    shadow_offset: list[int] = Field(default_factory=lambda: [4, 6])
    shadow_blur: int = 6
    bg_pill_color: list[int] | None = None
    bg_pill_padding: list[int] = Field(default_factory=lambda: [18, 10])
    bg_pill_radius: int = 12
    uppercase: bool = False


class ThumbnailTemplate(BaseModel):
    width: int = 1280
    height: int = 720
    scrim_left_alpha: int = 140
    slots: dict[str, TextSlotStyle]


def load_thumbnail_template(path: str | Path) -> ThumbnailTemplate:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return ThumbnailTemplate.model_validate(data)


def resolve_font_path(lang_cfg: LanguageConfig, base_dir: Path = Path(".")) -> Path:
    candidates = [lang_cfg.thumb_font, *lang_cfg.thumb_font_fallbacks]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if p.exists():
            return p
        rel = base_dir / p
        if rel.exists():
            return rel
    raise FileNotFoundError(
        f"No valid thumbnail font found for {lang_cfg.name}. Checked: {candidates}"
    )


def extract_thumbnail_text(
    image_path: str | Path,
    template: ThumbnailTemplate,
    client: OllamaClient,
) -> dict[str, str]:
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    slot_names = list(template.slots.keys())
    system_prompt = (
        "You are an OCR & YouTube thumbnail analyst.\n"
        f"Extract the visible text from the thumbnail image and map it to these slot keys: {slot_names}.\n"
        "- `badge`: small corner tag/label (if any)\n"
        "- `headline`: largest primary title text (preserve line breaks with \\n if multi-line)\n"
        "- `subtext`: smaller secondary subtitle/bar text (if any)\n"
        "Return empty string \"\" for any slot not visibly present. Output ONLY a JSON object with those exact keys."
    )
    user_prompt = f"Extract the thumbnail text into JSON keys: {slot_names}"
    raw = client.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, images=[b64], temperature=0.1)
    return {k: str(raw.get(k, "")).strip() for k in slot_names}


def transcreate_thumbnail_copy(
    source_slots: dict[str, str],
    source_lang: str,
    target_lang_code: str,
    target_cfg: LanguageConfig,
    template: ThumbnailTemplate,
    client: OllamaClient,
    glossary: Glossary | None = None,
) -> dict[str, str]:
    if target_lang_code == source_lang:
        return {k: str(source_slots.get(k, "")).strip() for k in template.slots}

    glossary_notes = ""
    if glossary and glossary.do_not_translate:
        glossary_notes = "Do NOT translate: " + ", ".join(glossary.do_not_translate)

    slot_specs = {
        k: {
            "source_text": source_slots.get(k, ""),
            "max_lines": style.max_lines,
            "max_chars_hint": style.max_chars_hint,
        }
        for k, style in template.slots.items()
        if source_slots.get(k, "").strip()
    }
    expected_keys = list(slot_specs.keys())

    system_prompt = (
        f"You are a viral YouTube thumbnail copywriter localizing from {source_lang} to {target_cfg.name}.\n"
        f"Style: {target_cfg.style_hint}\n"
        f"{glossary_notes}\n"
        "RULES:\n"
        "1. Transcreate punchy, high-CTR thumbnail text (short 2-5 word hooks, NOT long literal sentences).\n"
        "2. Respect each slot's `max_chars_hint` and `max_lines` (you may use \\n for a 2-line break).\n"
        "3. Preserve numbers, GPU/product names (e.g. RTX 4090), and brand terms.\n"
        f"4. Translate EVERY word into {target_cfg.name}; NEVER leave untranslated Chinese characters.\n"
        f"5. Output ONLY a JSON object containing these exact keys: {expected_keys}."
    ).strip()

    last_missing = expected_keys
    leaked_han: list[str] = []
    for attempt in range(3):
        prompt = json.dumps(slot_specs, ensure_ascii=False, indent=2)
        if attempt > 0:
            notes: list[str] = []
            if last_missing:
                notes.append(f"Missing keys: {last_missing}. Return ALL keys: {expected_keys}.")
            if leaked_han:
                notes.append(
                    f"Keys {leaked_han} still contain untranslated Chinese characters. "
                    f"Translate ALL characters into {target_cfg.name} with zero Chinese characters!"
                )
            prompt += "\n\n" + " ".join(notes)
        raw = client.chat_json(system_prompt=system_prompt, user_prompt=prompt, temperature=0.25)
        result = {k: str(raw.get(k, "")).strip() for k in expected_keys}
        missing = [k for k in expected_keys if not result[k]]
        leaked = (
            [k for k, v in result.items() if v and _HAN_RE.search(v)]
            if target_lang_code not in _CJK_LANGS
            else []
        )
        if not missing and not leaked:
            return result
        last_missing = missing
        leaked_han = leaked

    if not last_missing and leaked_han:
        return {
            k: (_HAN_RE.sub("", v).strip() or v) if k in leaked_han else v
            for k, v in result.items()
        }

    raise ValueError(
        f"Thumbnail copy transcreation failed for {target_lang_code}: missing={last_missing}, leaked_han={leaked_han}"
    )


def wrap_for_thumbnail(text: str, max_lines: int, lang_code: str) -> list[str]:
    text = text.strip()
    if not text:
        return [""]
    if "\n" in text:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) <= max_lines:
            return ["\n".join(lines)]

    single = " ".join(text.split()) if lang_code not in _CJK_LANGS else text.replace("\n", "")
    candidates = [single]
    if max_lines >= 2 and len(single) >= 4:
        if lang_code in _CJK_LANGS:
            mid = len(single) // 2
            best_idx = mid
            for offset in range(0, min(4, mid)):
                for idx in (mid - offset, mid + offset):
                    if 1 <= idx < len(single) and single[idx - 1] in "，。！？·、 ":
                        best_idx = idx
                        break
            candidates.append(single[:best_idx].strip() + "\n" + single[best_idx:].strip())
        else:
            words = single.split()
            if len(words) >= 2:
                best_split = 1
                best_diff = 10**9
                for i in range(1, len(words)):
                    l1 = " ".join(words[:i])
                    l2 = " ".join(words[i:])
                    diff = abs(len(l1) - len(l2))
                    if diff < best_diff:
                        best_diff = diff
                        best_split = i
                candidates.append(" ".join(words[:best_split]) + "\n" + " ".join(words[best_split:]))
    return candidates


def fit_text_to_box(
    text: str,
    font_path: Path,
    style: TextSlotStyle,
    lang_code: str,
) -> tuple[ImageFont.FreeTypeFont, str, tuple[int, int, int, int]]:
    dummy = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    pad_x, pad_y = (style.bg_pill_padding[0], style.bg_pill_padding[1]) if style.bg_pill_color else (0, 0)
    avail_w = max(20, style.width - 2 * pad_x)
    avail_h = max(20, style.height - 2 * pad_y)

    best_font: ImageFont.FreeTypeFont | None = None
    best_text = text
    best_bbox = (0, 0, 10, 10)
    best_size = -1

    for cand in wrap_for_thumbnail(text, style.max_lines, lang_code):
        lo, hi = style.min_font_size, style.max_font_size
        cand_best_size = -1
        cand_best_font: ImageFont.FreeTypeFont | None = None
        cand_best_bbox = (0, 0, 10, 10)

        while lo <= hi:
            mid = (lo + hi) // 2
            font = ImageFont.truetype(str(font_path), size=mid)
            bbox = dummy.multiline_textbbox(
                (0, 0),
                cand,
                font=font,
                spacing=style.line_spacing,
                stroke_width=style.stroke_width,
            )
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            if w <= avail_w and h <= avail_h:
                cand_best_size = mid
                cand_best_font = font
                cand_best_bbox = bbox
                lo = mid + 1
            else:
                hi = mid - 1

        if cand_best_size > best_size and cand_best_font is not None:
            best_size = cand_best_size
            best_font = cand_best_font
            best_text = cand
            best_bbox = cand_best_bbox

    if best_font is None:
        best_font = ImageFont.truetype(str(font_path), size=style.min_font_size)
        best_text = wrap_for_thumbnail(text, style.max_lines, lang_code)[-1]
        best_bbox = dummy.multiline_textbbox(
            (0, 0),
            best_text,
            font=best_font,
            spacing=style.line_spacing,
            stroke_width=style.stroke_width,
        )
    return best_font, best_text, best_bbox


def _apply_left_scrim(canvas: Image.Image, max_alpha: int) -> Image.Image:
    w, h = canvas.size
    scrim_w = int(w * 0.65)
    grad = Image.new("L", (w, 1), 0)
    for x in range(scrim_w):
        alpha = int(max_alpha * (1.0 - x / scrim_w) ** 1.3)
        grad.putpixel((x, 0), alpha)
    alpha_mask = grad.resize((w, h), Image.Resampling.NEAREST)
    black = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    black.putalpha(alpha_mask)
    return Image.alpha_composite(canvas, black)


def render_thumbnail(
    base_image: str | Path,
    slot_texts: dict[str, str],
    template: ThumbnailTemplate,
    lang_code: str,
    lang_cfg: LanguageConfig,
    out_png: str | Path,
    base_dir: Path = Path("."),
) -> Path:
    font_path = resolve_font_path(lang_cfg, base_dir=base_dir)
    img = Image.open(base_image).convert("RGBA")
    canvas = ImageOps.fit(img, (template.width, template.height), method=Image.Resampling.LANCZOS)

    if template.scrim_left_alpha > 0:
        canvas = _apply_left_scrim(canvas, template.scrim_left_alpha)

    for slot_name, style in template.slots.items():
        raw_text = str(slot_texts.get(slot_name, "")).strip()
        if not raw_text:
            continue
        if style.uppercase:
            raw_text = raw_text.upper()

        font, fitted_text, bbox = fit_text_to_box(raw_text, font_path, style, lang_code)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad_x, pad_y = (style.bg_pill_padding[0], style.bg_pill_padding[1]) if style.bg_pill_color else (0, 0)

        if style.align == "left":
            box_x = style.x + pad_x
        elif style.align == "center":
            box_x = style.x + (style.width - text_w) // 2
        else:
            box_x = style.x + style.width - text_w - pad_x

        if style.valign == "top":
            box_y = style.y + pad_y
        elif style.valign == "middle":
            box_y = style.y + (style.height - text_h) // 2
        else:
            box_y = style.y + style.height - text_h - pad_y

        draw_x = box_x - bbox[0]
        draw_y = box_y - bbox[1]

        if style.bg_pill_color:
            pill_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            pdraw = ImageDraw.Draw(pill_layer)
            pdraw.rounded_rectangle(
                [box_x - pad_x, box_y - pad_y, box_x + text_w + pad_x, box_y + text_h + pad_y],
                radius=style.bg_pill_radius,
                fill=tuple(style.bg_pill_color),
            )
            canvas = Image.alpha_composite(canvas, pill_layer)

        if style.shadow_color:
            sh_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            sdraw = ImageDraw.Draw(sh_layer)
            ox, oy = style.shadow_offset[0], style.shadow_offset[1]
            sdraw.multiline_text(
                (draw_x + ox, draw_y + oy),
                fitted_text,
                font=font,
                fill=tuple(style.shadow_color),
                spacing=style.line_spacing,
                align=style.align,
            )
            if style.shadow_blur > 0:
                sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(style.shadow_blur))
            canvas = Image.alpha_composite(canvas, sh_layer)

        draw = ImageDraw.Draw(canvas)
        draw.multiline_text(
            (draw_x, draw_y),
            fitted_text,
            font=font,
            fill=style.fill,
            spacing=style.line_spacing,
            align=style.align,
            stroke_width=style.stroke_width,
            stroke_fill=style.stroke_color if style.stroke_width > 0 else None,
        )

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)
    if out_path.stat().st_size > _MAX_YT_THUMB_BYTES:
        jpg_fallback = out_path.with_suffix(".jpg")
        canvas.convert("RGB").save(jpg_fallback, format="JPEG", quality=92, optimize=True)
    return out_path


def _save_youtube_thumbnail(img: Image.Image, out_png: str | Path) -> Path:
    fitted = ImageOps.fit(img.convert("RGB"), (1280, 720), method=Image.Resampling.LANCZOS)
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fitted.save(out_path, format="PNG", optimize=True)
    if out_path.stat().st_size > _MAX_YT_THUMB_BYTES:
        jpg_fallback = out_path.with_suffix(".jpg")
        fitted.save(jpg_fallback, format="JPEG", quality=92, optimize=True)
    return out_path


def edit_thumbnail_gemini(
    source_image: str | Path,
    source_lang: str,
    target_lang_code: str,
    target_cfg: LanguageConfig,
    out_png: str | Path,
    api_key: str,
    model: str = "gemini-3.1-flash-image-preview",
    image_size: str = "1K",
    target_copy_hint: dict[str, str] | None = None,
    glossary: Glossary | None = None,
    timeout_sec: float = 120.0,
    http_client: httpx.Client | None = None,
) -> Path:
    src_path = Path(source_image)
    if not src_path.exists():
        raise FileNotFoundError(f"Thumbnail source image not found: {src_path}")

    if target_lang_code == source_lang:
        with Image.open(src_path) as im:
            return _save_youtube_thumbnail(im, out_png)

    key = api_key.strip()
    if not key:
        raise ValueError("Google Gemini API Key 未配置，请在「⚙ 设置」中填写并保存 Gemini API Key。")

    suffix = src_path.suffix.lower()
    mime_type = "image/png" if suffix == ".png" else ("image/webp" if suffix == ".webp" else "image/jpeg")
    b64_img = base64.b64encode(src_path.read_bytes()).decode("ascii")

    rules: list[str] = [
        "Keep the exact background, people, faces, expressions, lighting, colors, composition, and graphic elements unchanged.",
        f"Replace ALL visible text in the image (from {source_lang}) with natural, punchy, high-CTR YouTube thumbnail text in {target_cfg.name} ({target_lang_code}).",
        "Match the original text placement, hierarchy, font weight, colors, outlines, and shadows.",
    ]
    if target_lang_code not in _CJK_LANGS:
        rules.append(f"Translate EVERY word into {target_cfg.name}; NEVER leave ANY untranslated Chinese characters in the image.")
    if target_lang_code in {"ja", "ko", "zh"}:
        rules.append(f"Ensure all {target_cfg.name} characters are crisp, legible, and accurately spelled.")
    if glossary and glossary.do_not_translate:
        rules.append("Do NOT translate these terms: " + ", ".join(glossary.do_not_translate) + ".")
    if target_copy_hint:
        hint_str = json.dumps(target_copy_hint, ensure_ascii=False)
        rules.append(f"Use this localized copy/context as reference: {hint_str}")

    prompt = "Edit this YouTube thumbnail image:\n- " + "\n- ".join(rules)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": b64_img}},
                ],
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {
                "aspectRatio": "16:9",
                "imageSize": image_size,
            },
        },
    }

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=15.0))
    try:
        resp = client.post(
            url,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=payload,
        )
    finally:
        if own_client:
            client.close()

    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini 图像生成失败 ({resp.status_code}): {resp.text[:500]}")

    body = resp.json()
    candidates = body.get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []

    non_thought_b64: list[str] = []
    any_b64: list[str] = []
    text_notes: list[str] = []
    for part in parts:
        if "text" in part and part["text"]:
            text_notes.append(str(part["text"]))
        inline = part.get("inlineData") or part.get("inline_data")
        if isinstance(inline, dict) and inline.get("data"):
            b64_out = str(inline["data"])
            any_b64.append(b64_out)
            if not part.get("thought"):
                non_thought_b64.append(b64_out)

    chosen = non_thought_b64[-1] if non_thought_b64 else (any_b64[-1] if any_b64 else "")
    if not chosen:
        finish = candidates[0].get("finishReason") if candidates else "NO_CANDIDATES"
        raise ValueError(f"Gemini 未返回图像数据 (finishReason={finish}): {' '.join(text_notes)[:300]}")

    img_bytes = base64.b64decode(chosen)
    with Image.open(io.BytesIO(img_bytes)) as out_im:
        return _save_youtube_thumbnail(out_im, out_png)
