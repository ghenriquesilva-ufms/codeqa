"""Thin LLM client for any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, LiteLLM, ...)."""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM:
    """Wraps chat completions with retries. Configure via LLM_BASE_URL / LLM_API_KEY / LLM_MODEL."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, retries: int = 3):
        from openai import OpenAI

        self.model, self.retries = model, retries
        self._client = OpenAI(base_url=base_url or None, api_key=api_key or "none", timeout=60)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0) -> Reply:
        kwargs: dict = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            kwargs["tools"] = tools
        for attempt in range(self.retries):
            try:
                msg = self._client.chat.completions.create(**kwargs).choices[0].message
                break
            except Exception as exc:  # retry only transient failures
                status = getattr(exc, "status_code", None)
                if attempt + 1 < self.retries and (status is None or status == 429 or status >= 500):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                log.error("LLM request failed: %s", exc)
                raise
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(tc.id, tc.function.name, args if isinstance(args, dict) else {}))
        return Reply(msg.content, calls)


def llm_from_env() -> LLM | None:
    """Return a client if LLM_MODEL is set; otherwise None (retrieval-only mode)."""
    model = os.environ.get("LLM_MODEL")
    if not model:
        return None
    return LLM(model, os.environ.get("LLM_BASE_URL"), os.environ.get("LLM_API_KEY"))
