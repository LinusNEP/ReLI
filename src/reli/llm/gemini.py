"""Google Gemini via the ``google-genai`` SDK."""

from __future__ import annotations

from ..config import LLMConfig
from .base import ChatMessage, LLMProvider


class GeminiProvider(LLMProvider):
    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=cfg.api_key(),
            http_options=types.HttpOptions(timeout=int(cfg.timeout_s * 1000)),
        )

    def _complete(self, system: str, messages: list[ChatMessage], schema: dict | None) -> str:
        t = self._types
        config: dict = {
            "system_instruction": system,
            "max_output_tokens": self.cfg.max_output_tokens,
            **self.cfg.request_options,
        }
        if self.cfg.temperature is not None:
            config["temperature"] = self.cfg.temperature
        if schema is not None and self.cfg.structured_output != "prompt":
            config["response_mime_type"] = "application/json"
            if self.cfg.structured_output in ("auto", "schema"):
                config["response_json_schema"] = schema
        contents = []
        for m in messages:
            parts = [t.Part.from_bytes(data=img, mime_type="image/jpeg") for img in m.images]
            parts.append(t.Part.from_text(text=m.content))
            contents.append(
                t.Content(role="model" if m.role == "assistant" else "user", parts=parts)
            )
        resp = self._client.models.generate_content(
            model=self.cfg.model, contents=contents, config=t.GenerateContentConfig(**config)
        )
        return (resp.text or "").strip()
