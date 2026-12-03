import types

import pytest

from reli.config import LLMConfig
from reli.llm import ChatMessage, LLMError, LLMProvider, extract_json


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json('prefix {"a": {"b": 2}} suffix {"c": 3}') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


class Flaky(LLMProvider):
    def __init__(self, errors):
        super().__init__(LLMConfig(retries=2))
        self.errors = list(errors)

    def _complete(self, system, messages, schema):
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


class Status(Exception):
    def __init__(self, code):
        super().__init__(f"status {code}")
        self.status_code = code


def test_retries_transient_errors(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert Flaky([Status(429), Status(503)]).complete("s", []) == "ok"


def test_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(LLMError):
        Flaky([Status(401), Status(401)]).complete("s", [])


openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx")


def _bad_request(message: str):
    req = httpx.Request("POST", "http://test/v1/chat/completions")
    return openai.BadRequestError(message, response=httpx.Response(400, request=req), body=None)


def _response(text: str):
    msg = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def test_openai_adapts_to_server_capabilities():
    from reli.llm.openai_compat import OpenAICompatibleProvider

    provider = OpenAICompatibleProvider(
        LLMConfig(provider="openai_compatible", base_url="http://test/v1")
    )
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if "temperature" in kwargs:
            raise _bad_request("Unsupported parameter: 'temperature'")
        if kwargs.get("response_format", {}).get("type") == "json_schema":
            raise _bad_request("response_format json_schema is not supported")
        return _response('{"ok": true}')

    provider._client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    out = provider.complete(
        "sys", [ChatMessage("user", "hi", [b"\xff\xd8jpeg"])], {"type": "object"}
    )
    assert out == '{"ok": true}'
    assert calls[-1]["response_format"] == {"type": "json_object"}
    assert "temperature" not in calls[-1] and calls[-1]["max_tokens"] == 1024
    content = calls[-1]["messages"][1]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # The downgrade is remembered: the next call succeeds first time.
    n = len(calls)
    provider.complete("sys", [ChatMessage("user", "again")], {"type": "object"})
    assert len(calls) == n + 1


def test_openai_unrelated_bad_request_is_not_downgraded():
    from reli.llm.openai_compat import OpenAICompatibleProvider

    provider = OpenAICompatibleProvider(
        LLMConfig(provider="openai_compatible", base_url="http://test/v1", temperature=None)
    )

    def create(**kwargs):
        raise _bad_request("context length exceeded")

    provider._client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    with pytest.raises(LLMError):
        provider.complete("sys", [ChatMessage("user", "x")], {"type": "object"})
    assert provider._tier == "schema"


def test_anthropic_forced_tool_call():
    pytest.importorskip("anthropic")
    from reli.llm.anthropic import AnthropicProvider

    provider = AnthropicProvider(LLMConfig(provider="anthropic", api_key_env="NO_SUCH_KEY"))
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        block = types.SimpleNamespace(type="tool_use", input={"intent": "converse"})
        return types.SimpleNamespace(content=[block])

    provider._client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
    out = provider.complete("sys", [ChatMessage("user", "hi")], {"type": "object"})
    assert out == '{"intent": "converse"}'
    assert seen["tool_choice"] == {"type": "tool", "name": "respond"}
    assert "temperature" not in seen
