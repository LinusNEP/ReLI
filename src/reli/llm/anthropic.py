"""Anthropic Claude via the Messages API.

Structured output uses a forced tool call whose ``input_schema`` is the turn schema; this works on
every Claude model and returns already-parsed JSON.
"""

from __future__ import annotations

import base64
import json

from ..config import LLMConfig
from .base import ChatMessage, LLMProvider


class AnthropicProvider(LLMProvider):
    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        import anthropic

        self._client = anthropic.Anthropic(
            api_key=cfg.api_key(), timeout=cfg.timeout_s, max_retries=0
        )

    def _complete(self, system: str, messages: list[ChatMessage], schema: dict | None) -> str:
        kwargs: dict = {
            "model": self.cfg.model,
            "system": system,
            "max_tokens": self.cfg.max_output_tokens,
            "messages": [self._message(m) for m in messages],
        }
        if self.cfg.request_options:
            kwargs["extra_body"] = dict(self.cfg.request_options)
        if schema is not None and self.cfg.structured_output != "prompt":
            kwargs["tools"] = [
                {
                    "name": "respond",
                    "description": "Send the structured reply for this turn.",
                    "input_schema": schema,
                }
            ]
            kwargs["tool_choice"] = {"type": "tool", "name": "respond"}
        resp = self._client.messages.create(**kwargs)
        for block in resp.content:
            if getattr(block, "type", "") == "tool_use":
                return json.dumps(block.input, ensure_ascii=False)
        return "".join(
            getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
        ).strip()

    @staticmethod
    def _message(m: ChatMessage) -> dict:
        if not m.images:
            return {"role": m.role, "content": m.content}
        content: list[dict] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(img).decode(),
                },
            }
            for img in m.images
        ]
        content.append({"type": "text", "text": m.content})
        return {"role": m.role, "content": content}
