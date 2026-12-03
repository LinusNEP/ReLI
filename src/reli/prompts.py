"""Prompt templates (YAML, overridable from the configuration)."""

from __future__ import annotations

import re
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_REQUIRED = (
    "system",
    "language_fixed_rule",
    "language_auto_rule",
    "repair",
    "json_only",
    "consent_question",
    "translate_template",
    "describe_scene",
    "messages",
)


def render(text: str, /, **values: Any) -> str:
    """Fill ``{name}`` placeholders that have a value; leave other braces untouched."""
    return _PLACEHOLDER.sub(
        lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), text
    )


def placeholders(template: str) -> set[str]:
    return set(_PLACEHOLDER.findall(template))


class Prompts:
    def __init__(self, data: dict):
        missing = [k for k in _REQUIRED if k not in data]
        if missing:
            raise ValueError(f"prompt file lacks required entries: {missing}")
        self._data = data
        self.messages: dict[str, str] = dict(data["messages"])

    @classmethod
    def load(cls, path: str | Path | None = None) -> Prompts:
        if path is None:
            text = resources.files("reli.resources").joinpath("prompts.yaml").read_text("utf-8")
        else:
            text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        if path is not None:
            # A user file may override only some entries.
            default = yaml.safe_load(
                resources.files("reli.resources").joinpath("prompts.yaml").read_text("utf-8")
            )
            messages = {**default.get("messages", {}), **data.get("messages", {})}
            data = {**default, **data, "messages": messages}
        return cls(data)

    def __getitem__(self, key: str) -> str:
        return self._data[key]
