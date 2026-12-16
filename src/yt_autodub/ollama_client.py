from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from yt_autodub.config import LLMConfig, OllamaConfig, Settings, load_llm_api_key

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.DOTALL)
_GEMINI_DEFAULT_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def _extract_json_text(raw: str) -> str:
    cleaned = _THINK_RE.sub("", raw).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


class OllamaClient:
    """Unified LLM client supporting local Ollama, Google Gemini OpenAI API, and custom OpenAI-compatible APIs."""

    def __init__(self, config: OllamaConfig | LLMConfig, api_key: str | None = None) -> None:
        self.config = config
        self.provider = "ollama" if isinstance(config, OllamaConfig) else config.provider
        base_url = config.base_url.strip().rstrip("/")
        if self.provider == "gemini" and not base_url:
            base_url = _GEMINI_DEFAULT_URL
        self.base_url = base_url
        self.api_key = (api_key or "").strip()

        headers: dict[str, str] = {}
        if self.provider != "ollama" and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(config.timeout_sec, connect=10.0),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def list_models(self) -> list[str]:
        if self.provider != "ollama":
            return [self.config.model]
        resp = self._client.get("/api/tags")
        resp.raise_for_status()
        models = resp.json().get("models", [])
        return [m["name"] for m in models if "name" in m]

    def list_running(self) -> list[dict[str, Any]]:
        if self.provider != "ollama":
            return []
        resp = self._client.get("/api/ps")
        resp.raise_for_status()
        return resp.json().get("models", [])

    def unload(self, model: str | None = None) -> None:
        if self.provider != "ollama":
            return
        target = model or self.config.model
        resp = self._client.post(
            "/api/generate",
            json={"model": target, "prompt": "", "keep_alive": 0},
        )
        resp.raise_for_status()

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        retries: int = 2,
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        target_model = model or self.config.model
        temp = self.config.temperature if temperature is None else temperature

        if self.provider == "ollama":
            user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
            if images:
                user_msg["images"] = images
            payload: dict[str, Any] = {
                "model": target_model,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": temp,
                    "num_ctx": self.config.num_ctx if num_ctx is None else num_ctx,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    user_msg,
                ],
            }
            if not self.config.think:
                payload["think"] = False
            endpoint = "/api/chat"
        else:
            if self.provider == "gemini" and not self.api_key:
                raise ValueError("Google Gemini API Key 未配置，请在「⚙ 设置」中填写并保存。")
            if images:
                content: Any = [{"type": "text", "text": user_prompt}]
                for b64 in images:
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            else:
                content = user_prompt
            payload = {
                "model": target_model,
                "temperature": temp,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
            }
            endpoint = "/chat/completions"

        last_err: Exception | None = None
        for attempt in range(retries + 1):
            resp = self._client.post(endpoint, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"{self.provider} API 请求失败 ({resp.status_code}): {resp.text[:400]}"
                )
            body = resp.json()
            if self.provider == "ollama":
                raw_content = body.get("message", {}).get("content", "")
            else:
                raw_content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
            json_text = _extract_json_text(raw_content)
            try:
                parsed = json.loads(json_text)
                if isinstance(parsed, dict):
                    return parsed
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    payload["messages"].append({"role": "assistant", "content": raw_content})
                    payload["messages"].append(
                        {
                            "role": "user",
                            "content": f"Your previous output was not valid JSON ({exc}). Return ONLY a valid JSON object.",
                        }
                    )
        raise ValueError(f"Failed to parse JSON from {self.provider} after {retries + 1} attempts: {last_err}")

    def test_connection(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        res = self.chat_json(
            system_prompt='Return ONLY JSON: {"ok": true}',
            user_prompt="ping",
            temperature=0.0,
            retries=0,
        )
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {"ok": bool(res.get("ok", True)), "provider": self.provider, "model": self.config.model, "latency_ms": ms}


LLMClient = OllamaClient


def create_llm_client(settings: Settings) -> OllamaClient:
    llm_cfg = settings.effective_llm()
    api_key = load_llm_api_key(llm_cfg.provider, llm_cfg.secrets_path)
    return OllamaClient(llm_cfg, api_key=api_key)
