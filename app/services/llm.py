"""LLM 调用：Ollama /api/chat，支持流式、工具调用、关闭思考模式。"""
from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from app.config import settings
from app.logging_conf import get_logger

log = get_logger(__name__)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or settings.llm_model
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")

    # ---------- payload ----------
    def _payload(self, messages: list[dict], stream: bool, tools: list[dict] | None,
                 max_tokens: int | None) -> dict:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": settings.llm_temperature,
                "num_predict": max_tokens or settings.llm_max_tokens,
            },
        }
        if tools:
            payload["tools"] = tools
        if not settings.llm_think:
            payload["think"] = False
        return payload

    def _post(self, payload: dict) -> httpx.Response:
        with httpx.Client(timeout=settings.request_timeout) as client:
            r = client.post(f"{self.base_url}/api/chat", json=payload)
            if r.status_code == 400 and "think" in payload:
                # 旧模型不认 think 参数，去掉重试
                payload.pop("think")
                r = client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            return r

    # ---------- API ----------
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int | None = None) -> dict:
        """非流式。返回 {"content": str, "tool_calls": [...]}"""
        r = self._post(self._payload(messages, False, tools, max_tokens))
        msg = r.json().get("message", {})
        return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []}

    def stream(self, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]:
        """流式，逐段 yield 文本。"""
        with httpx.Client(timeout=settings.request_timeout) as client:
            with client.stream("POST", f"{self.base_url}/api/chat",
                               json=self._payload(messages, True, None, max_tokens)) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if data.get("error"):
                        raise LLMError(data["error"])
                    content = (data.get("message") or {}).get("content")
                    if content:
                        yield content
                    if data.get("done"):
                        break

    def ping(self) -> bool:
        try:
            with httpx.Client(timeout=5) as client:
                return client.get(f"{self.base_url}/api/tags").status_code == 200
        except Exception:
            return False
