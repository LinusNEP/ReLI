"""OpenAI and OpenAI-compatible chat-completions servers (Ollama, vLLM, llama.cpp, ...).

Unsupported features are downgraded at run time and the working combination is
remembered: ``json_schema`` -> ``json_object`` -> prompt-only JSON,
``max_completion_tokens`` vs ``max_tokens``, and no ``temperature``.
"""

from __future__ import annotations

import base64
import logging

from ..config import LLMConfig
from .base import ChatMessage, LLMProvider

log = logging.getLogger(__name__)

_TIERS = ("schema", "json", "prompt")


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        from openai import OpenAI

        self._client = OpenAI(
            api_key=cfg.api_key() or ("unused" if cfg.base_url else None),
            base_url=cfg.base_url or None,
            timeout=cfg.timeout_s,
            max_retries=0,  # retries are handled by LLMProvider.complete
        )
        mode = cfg.structured_output
        self._tier = "schema" if mode == "auto" else mode
        self._adaptive = mode == "auto"
        # Official endpoint uses max_completion_tokens; most compatible servers max_tokens.
        self._token_key = "max_completion_tokens" if not cfg.base_url else "max_tokens"
        self._send_temperature = cfg.temperature is not None

    def _complete(self, system: str, messages: list[ChatMessage], schema: dict | None) -> str:
        from openai import BadRequestError

        for _ in range(6):  # bounded number of capability downgrades
            kwargs = self._request(system, messages, schema)
            try:
                resp = self._client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                if self._downgrade(str(exc), schema is not None):
                    continue
                raise
            return (resp.choices[0].message.content or "").strip()
        raise RuntimeError("could not find request parameters accepted by the server")

    def _request(self, system: str, messages: list[ChatMessage], schema: dict | None) -> dict:
        kwargs: dict = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}]
            + [self._message(m) for m in messages],
            self._token_key: self.cfg.max_output_tokens,
        }
        if self._send_temperature:
            kwargs["temperature"] = self.cfg.temperature
        if self.cfg.request_options:
            kwargs["extra_body"] = dict(self.cfg.request_options)
        if schema is not None:
            if self._tier == "schema":
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "reli_turn", "strict": True, "schema": schema},
                }
            elif self._tier == "json":
                kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    @staticmethod
    def _message(m: ChatMessage) -> dict:
        if not m.images:
            return {"role": m.role, "content": m.content}
        parts: list[dict] = [{"type": "text", "text": m.content}]
        for img in m.images:
            url = "data:image/jpeg;base64," + base64.b64encode(img).decode()
            parts.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": m.role, "content": parts}

    def _downgrade(self, error: str, structured: bool) -> bool:
        """Adapt to a 400 error. Returns True if the request should be retried."""
        text = error.lower()
        if "temperature" in text and self._send_temperature:
            log.info("Server rejects 'temperature'; omitting it from now on.")
            self._send_temperature = False
            return True
        if "max_tokens" in text and self._token_key == "max_tokens":
            self._token_key = "max_completion_tokens"
            return True
        if "max_completion_tokens" in text and self._token_key == "max_completion_tokens":
            self._token_key = "max_tokens"
            return True
        about_format = any(
            k in text
            for k in (
                "response_format",
                "json_schema",
                "schema",
                "json_object",
                "structured",
                "json mode",
            )
        )
        if structured and about_format and self._adaptive and self._tier != "prompt":
            nxt = _TIERS[_TIERS.index(self._tier) + 1]
            log.info(
                "Structured output tier '%s' unsupported (%s); using '%s'.",
                self._tier,
                error[:200],
                nxt,
            )
            self._tier = nxt
            return True
        return False
