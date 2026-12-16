from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from yt_autodub.config import LanguageConfig

_DEFAULT_QWEN_LANGS = [
    "chinese",
    "english",
    "japanese",
    "korean",
    "spanish",
    "german",
    "french",
    "italian",
    "portuguese",
    "russian",
]


def detect_qwen_tts_languages(voice_rtx_root: str | Path, qwen_model_dir: str | Path | None = None) -> list[str]:
    cfg_path = (Path(qwen_model_dir) / "config.json") if qwen_model_dir else (Path(voice_rtx_root) / "models" / "config.json")
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            lang_map = data.get("talker_config", {}).get("codec_language_id", {})
            if isinstance(lang_map, dict) and lang_map:
                return sorted(str(k).lower() for k in lang_map.keys())
        except Exception:
            pass
    return list(_DEFAULT_QWEN_LANGS)


def list_available_voices(voice_rtx_root: str | Path, voices_dir_override: str | Path | None = None) -> list[str]:
    voices_dir = Path(voices_dir_override) if voices_dir_override else (Path(voice_rtx_root) / "voices")
    if not voices_dir.exists():
        return ["ruina"]
    found = sorted(p.stem for p in voices_dir.glob("*.wav"))
    return found or ["ruina"]


TTS_LANGUAGE_CATALOG: dict[str, dict[str, Any]] = {
    # --- Qwen3-TTS 10 native languages (also supported by OmniVoice) ---
    "zh": {
        "code": "zh", "name": "Chinese", "label_zh": "中文", "voice_rtx_lang": "Chinese",
        "omni_code": "zh", "youtube_code": "zh-Hans", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "cmn", "subtitle_max_chars": 18,
        "thumb_font": "fonts/NotoSansSC-Black.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\NotoSansSC-VF.ttf"],
        "style_hint": "自然口语化中文旁白，节奏紧凑，保留专业术语",
    },
    "en": {
        "code": "en", "name": "English", "label_zh": "英语", "voice_rtx_lang": "English",
        "omni_code": "en", "youtube_code": "en", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "eng", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\impact.ttf", r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Conversational, punchy YouTube narration; concise phrasing to fit time slots",
    },
    "ja": {
        "code": "ja", "name": "Japanese", "label_zh": "日语", "voice_rtx_lang": "Japanese",
        "omni_code": "ja", "youtube_code": "ja", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "jpn", "subtitle_max_chars": 18,
        "thumb_font": "fonts/NotoSansJP-Black.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\YuGothB.ttc"],
        "style_hint": "自然でテンポの良い話し言葉。漢字を優先して使い、不自然な直訳を避ける",
    },
    "ko": {
        "code": "ko", "name": "Korean", "label_zh": "韩语", "voice_rtx_lang": "Korean",
        "omni_code": "ko", "youtube_code": "ko", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "kor", "subtitle_max_chars": 20,
        "thumb_font": "fonts/NotoSansKR-Black.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\malgunbd.ttf"],
        "style_hint": "자연스러운 구어체 유튜브 내레이션, 간결하고 리듬감 있게 번역",
    },
    "es": {
        "code": "es", "name": "Spanish", "label_zh": "西班牙语", "voice_rtx_lang": "Spanish",
        "omni_code": "es", "youtube_code": "es", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "spa", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\impact.ttf"],
        "style_hint": "Español neutro y natural para YouTube, ritmo ágil y directo",
    },
    "de": {
        "code": "de", "name": "German", "label_zh": "德语", "voice_rtx_lang": "German",
        "omni_code": "de", "youtube_code": "de", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "deu", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Natürliches, prägnantes Deutsch für YouTube-Erzählungen",
    },
    "fr": {
        "code": "fr", "name": "French", "label_zh": "法语", "voice_rtx_lang": "French",
        "omni_code": "fr", "youtube_code": "fr", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "fra", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Français naturel et rythmé pour YouTube, concis et fluide",
    },
    "it": {
        "code": "it", "name": "Italian", "label_zh": "意大利语", "voice_rtx_lang": "Italian",
        "omni_code": "it", "youtube_code": "it", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "ita", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Italiano naturale e scorrevole adatto a video YouTube",
    },
    "pt": {
        "code": "pt", "name": "Portuguese", "label_zh": "葡萄牙语", "voice_rtx_lang": "Portuguese",
        "omni_code": "pt", "youtube_code": "pt", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "por", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Português natural e direto para narração no YouTube",
    },
    "ru": {
        "code": "ru", "name": "Russian", "label_zh": "俄语", "voice_rtx_lang": "Russian",
        "omni_code": "ru", "youtube_code": "ru", "supported_engines": ["qwen", "omnivoice"],
        "default_engine": "qwen", "aligner_lang": "rus", "subtitle_max_chars": 40,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Живая разговорная речь для YouTube, лаконично и естественно",
    },
    # --- OmniVoice-only popular languages ---
    "th": {
        "code": "th", "name": "Thai", "label_zh": "泰语", "voice_rtx_lang": "Thai",
        "omni_code": "th", "youtube_code": "th", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "tha", "subtitle_max_chars": 38,
        "thumb_font": "fonts/NotoSansThai-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\tahomabd.ttf"],
        "style_hint": "ภาษาพูดที่เป็นธรรมชาติ กระชับ เหมาะกับวิดีโอ YouTube",
    },
    "vi": {
        "code": "vi", "name": "Vietnamese", "label_zh": "越南语", "voice_rtx_lang": "Vietnamese",
        "omni_code": "vi", "youtube_code": "vi", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "vie", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Tiếng Việt tự nhiên, súc tích, phù hợp lời bình YouTube",
    },
    "id": {
        "code": "id", "name": "Indonesian", "label_zh": "印尼语", "voice_rtx_lang": "Indonesian",
        "omni_code": "id", "youtube_code": "id", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "ind", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Bahasa Indonesia yang santai, natural, dan ringkas untuk YouTube",
    },
    "ar": {
        "code": "ar", "name": "Arabic", "label_zh": "阿拉伯语", "voice_rtx_lang": "Arabic",
        "omni_code": "ar", "youtube_code": "ar", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "ara", "subtitle_max_chars": 40,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "أسلوب سرد عربي طبيعي وسلس ومختصر لمقاطع يوتيوب",
    },
    "hi": {
        "code": "hi", "name": "Hindi", "label_zh": "印地语", "voice_rtx_lang": "Hindi",
        "omni_code": "hi", "youtube_code": "hi", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "hin", "subtitle_max_chars": 40,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "YouTube वीडियो के लिए सहज, संक्षिप्त और बोलचाल की हिंदी",
    },
    "tr": {
        "code": "tr", "name": "Turkish", "label_zh": "土耳其语", "voice_rtx_lang": "Turkish",
        "omni_code": "tr", "youtube_code": "tr", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "tur", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "YouTube anlatımı için akıcı, doğal ve öz Türkçe",
    },
    "nl": {
        "code": "nl", "name": "Dutch", "label_zh": "荷兰语", "voice_rtx_lang": "Dutch",
        "omni_code": "nl", "youtube_code": "nl", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "nld", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Natuurlijk en vlot Nederlands voor YouTube",
    },
    "pl": {
        "code": "pl", "name": "Polish", "label_zh": "波兰语", "voice_rtx_lang": "Polish",
        "omni_code": "pl", "youtube_code": "pl", "supported_engines": ["omnivoice"],
        "default_engine": "omnivoice", "aligner_lang": "pol", "subtitle_max_chars": 42,
        "thumb_font": "fonts/Montserrat-ExtraBold.ttf",
        "thumb_font_fallbacks": [r"C:\Windows\Fonts\arialbd.ttf"],
        "style_hint": "Naturalny, zwięzły język polski do narracji na YouTube",
    },
}


def build_language_config(
    code: str,
    tts_engine: str | None = None,
    voice: str = "ruina",
    tts_mode: str | None = None,
    style_hint: str | None = None,
) -> LanguageConfig:
    if code not in TTS_LANGUAGE_CATALOG:
        raise ValueError(f"Unsupported language code: {code}")
    preset = TTS_LANGUAGE_CATALOG[code]
    engine = tts_engine or preset["default_engine"]
    if engine not in preset["supported_engines"]:
        raise ValueError(
            f"Language '{code}' ({preset['label_zh']}) is NOT supported by '{engine}'. "
            f"Supported: {preset['supported_engines']}"
        )
    mode = tts_mode or ("icl" if engine == "omnivoice" or code == "zh" else "x")
    return LanguageConfig(
        name=preset["name"],
        voice_rtx_lang=preset["voice_rtx_lang"],
        youtube_code=preset["youtube_code"],
        tts_engine=engine,  # type: ignore[arg-type]
        voice=voice,
        tts_mode=mode,  # type: ignore[arg-type]
        max_line_sec=18,
        subtitle_max_chars=preset["subtitle_max_chars"],
        aligner_lang=preset["aligner_lang"],
        thumb_font=preset["thumb_font"],
        thumb_font_fallbacks=preset["thumb_font_fallbacks"],
        style_hint=style_hint if style_hint is not None else preset["style_hint"],
        pronunciation_map={"鴨川": "かもがわ"} if code == "ja" else {},
    )
