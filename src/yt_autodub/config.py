from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3.5:27b"
    fallback_model: str = "gemma4:26b"
    num_ctx: int = 8192
    temperature: float = 0.15
    think: bool = False
    timeout_sec: int = 300
    keep_alive_after_task: int = 0


class VoiceRTXConfig(BaseModel):
    root: str = r"D:\VoiceRTX"
    default_voice: str = "EP001"


class SrtConfig(BaseModel):
    chunk_size: int = 25
    context_window: int = 3


class PathsConfig(BaseModel):
    projects_dir: str = "projects"
    output_root: str = r"\\DXP4800-ABCINE\Publish"
    cache_root: str = r"D:\YTAutoDubCache"
    ollama_models_dir: str = r"D:\OllamaModels"
    torch_cache_dir: str = r"D:\YTAutoDubCache\torch"


class YouTubeConfig(BaseModel):
    client_secret_path: str = "config/youtube_client_secret.json"
    token_path: str = "config/youtube_token.json"
    tokens_dir: str = "config/youtube_tokens"
    default_category_id: str = "22"
    default_privacy: str = "private"


class LLMConfig(BaseModel):
    provider: Literal["ollama", "gemini", "openai_compatible"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3.5:27b"
    temperature: float = 0.15
    num_ctx: int = 8192
    think: bool = False
    timeout_sec: int = 300
    keep_alive_after_task: int = 0
    secrets_path: str = "config/llm_secrets.json"


class ThumbnailConfig(BaseModel):
    mode: Literal["auto", "gemini_edit", "template"] = "auto"
    gemini_image_model: str = "gemini-3.1-flash-image-preview"
    image_size: Literal["1K", "2K"] = "1K"


class ModelsConfig(BaseModel):
    models_root: str = r"D:\PublishDeckModels"
    voices_dir: str = ""
    separator_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


class Settings(BaseModel):
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    llm: LLMConfig | None = None
    voice_rtx: VoiceRTXConfig = Field(default_factory=VoiceRTXConfig)
    srt: SrtConfig = Field(default_factory=SrtConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    youtube: YouTubeConfig = Field(default_factory=YouTubeConfig)
    thumbnail: ThumbnailConfig = Field(default_factory=ThumbnailConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)

    def effective_llm(self) -> LLMConfig:
        if self.llm is not None:
            return self.llm
        return LLMConfig(
            provider="ollama",
            base_url=self.ollama.base_url,
            model=self.ollama.model,
            temperature=self.ollama.temperature,
            num_ctx=self.ollama.num_ctx,
            think=self.ollama.think,
            timeout_sec=self.ollama.timeout_sec,
            keep_alive_after_task=self.ollama.keep_alive_after_task,
        )


class LanguageConfig(BaseModel):
    name: str
    voice_rtx_lang: str
    youtube_code: str
    tts_engine: Literal["qwen", "omnivoice"] = "qwen"
    voice: str = "EP001"
    tts_mode: Literal["x", "icl"] = "x"
    default_speed: float = 1.0
    max_line_sec: int = 18
    subtitle_max_chars: int = 42
    word_segmenter: str | None = None
    aligner_lang: str = "eng"
    thumb_font: str = "fonts/Montserrat-ExtraBold.ttf"
    thumb_font_fallbacks: list[str] = Field(default_factory=list)
    style_hint: str = ""
    pronunciation_map: dict[str, str] = Field(default_factory=dict)


class LanguagesRegistry(BaseModel):
    languages: dict[str, LanguageConfig]


class Glossary(BaseModel):
    channel_tone: str = ""
    do_not_translate: list[str] = Field(default_factory=list)
    terms: dict[str, dict[str, str]] = Field(default_factory=dict)


def resolve_runtime_paths(settings: Settings) -> dict[str, Path]:
    models_root = Path(settings.models.models_root)
    vrtx = Path(settings.voice_rtx.root)

    qwen_py = models_root / "envs" / "qwen_env" / "Scripts" / "python.exe"
    if not qwen_py.exists():
        qwen_py = vrtx / "env" / "Scripts" / "python.exe"

    qwen_model = models_root / "qwen3_tts"
    if not (qwen_model / "config.json").exists():
        qwen_model = vrtx / "models"

    qwen_graph = models_root / "envs" / "graph"
    if not qwen_graph.exists():
        qwen_graph = vrtx / "graph"

    omni_py = models_root / "envs" / "omni_env" / "Scripts" / "python.exe"
    if not omni_py.exists():
        omni_py = vrtx / "omni_env" / "Scripts" / "python.exe"

    omni_model = models_root / "omnivoice"
    if not (omni_model / "config.json").exists():
        omni_model = vrtx / "omni"

    sep_py = models_root / "envs" / "sep_env" / "Scripts" / "python.exe"
    if not sep_py.exists():
        sep_py = Path(sys.executable)

    sep_model_dir = models_root / "separator"

    torch_home = models_root / "torch"
    if not torch_home.exists():
        torch_home = Path(settings.paths.cache_root) / "torch" if settings.paths.cache_root else Path(settings.paths.torch_cache_dir)

    if settings.models.voices_dir.strip():
        voices_dir = Path(settings.models.voices_dir.strip())
    elif (models_root / "voices").exists() and any((models_root / "voices").glob("*.wav")):
        voices_dir = models_root / "voices"
    elif (vrtx / "voices").exists():
        voices_dir = vrtx / "voices"
    else:
        voices_dir = models_root / "voices"

    return {
        "models_root": models_root,
        "qwen_python": qwen_py,
        "qwen_model_dir": qwen_model,
        "qwen_graph_dir": qwen_graph,
        "omni_python": omni_py,
        "omni_model_dir": omni_model,
        "sep_python": sep_py,
        "sep_model_dir": sep_model_dir,
        "torch_home": torch_home,
        "voices_dir": voices_dir,
    }


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    p = Path(path)
    if not p.exists() and p.name == "settings.yaml":
        ex = p.parent / "settings.example.yaml"
        if ex.exists():
            p = ex
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return Settings.model_validate(data)


def save_settings(settings: Settings, path: str | Path = "config/settings.yaml") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(settings.model_dump(), allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


_WIN_FORBIDDEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_segment(name: str) -> str:
    cleaned = _WIN_FORBIDDEN_RE.sub("_", name.strip()).strip(". ")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid channel/episode name: {name!r}")
    return cleaned


def resolve_episode_dir(output_root: str | Path, channel: str, episode: str) -> Path:
    root = Path(output_root).resolve()
    ch = sanitize_segment(channel)
    ep = sanitize_segment(episode)
    target = (root / ch / ep).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Resolved episode path escapes output_root")
    return target


def load_languages(path: str | Path = "config/languages.yaml") -> LanguagesRegistry:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return LanguagesRegistry.model_validate(data)


def save_languages(registry: LanguagesRegistry, path: str | Path = "config/languages.yaml") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(registry.model_dump(), allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def load_llm_api_key(provider: str, secrets_path: str | Path = "config/llm_secrets.json") -> str:
    p = Path(secrets_path)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get(provider):
                return str(data[provider]).strip()
        except Exception:
            pass
    if provider == "gemini":
        return os.environ.get("GEMINI_API_KEY", "").strip()
    if provider == "openai_compatible":
        return os.environ.get("OPENAI_API_KEY", "").strip()
    return ""


def save_llm_api_key(provider: str, api_key: str, secrets_path: str | Path = "config/llm_secrets.json") -> None:
    p = Path(secrets_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, str] = {}
    if p.exists():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = {str(k): str(v) for k, v in loaded.items()}
        except Exception:
            data = {}
    data[provider] = api_key.strip()
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_glossary(path: str | Path | None) -> Glossary | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Glossary file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return Glossary.model_validate(data)
