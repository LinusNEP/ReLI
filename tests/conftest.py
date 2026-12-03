from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from reli.agent import ReLIAgent
from reli.config import ReLIConfig
from reli.llm import ChatMessage, LLMProvider
from reli.perception.grounder import SimGrounder
from reli.robot.sim import SimRobot


class FakeProvider(LLMProvider):
    """Scripted model. ``script`` maps the last user message to a reply (dict -> JSON),
    or is a callable(system, messages, schema) -> str."""

    def __init__(self, script: dict | Callable | None = None, default: dict | None = None):
        self.cfg = ReLIConfig().llm
        self.script = script or {}
        self.default = default
        self.calls: list[tuple[str, list[ChatMessage], dict | None]] = []

    def _complete(self, system, messages, schema):
        self.calls.append((system, list(messages), schema))
        if callable(self.script):
            return self.script(system, messages, schema)
        last = messages[-1].content
        if last in self.script:
            reply = self.script[last]
        elif "Template:" in last:  # template translation: echo the template unchanged
            return last.split("Template:", 1)[1].strip()
        elif self.default is not None:
            reply = self.default
        else:
            raise AssertionError(f"unscripted prompt: {last[:200]}")
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


def turn(language="en", intent="execute", reply="ok", actions=()):
    return {"language": language, "intent": intent, "reply": reply, "actions": list(actions)}


@pytest.fixture
def cfg(tmp_path) -> ReLIConfig:
    c = ReLIConfig.model_validate(
        {
            "robot": {
                "sim": {
                    "realtime_factor": 0,
                    "objects": [
                        {"label": "chair", "x": 3.0, "y": 0.0, "radius": 0.3},
                        {"label": "red cup", "x": 0.0, "y": 2.0},
                    ],
                }
            },
            "perception": {"detector": "sim"},
            "destinations": {
                "kitchen": {"name": "Kitchen", "aliases": ["canteen"], "x": 2.0, "y": -1.0}
            },
            "safety": {"workspace": {"x_min": -10, "x_max": 10, "y_min": -10, "y_max": 10}},
            "logging": {"dir": str(tmp_path / "runs")},
        }
    )
    c.base_dir = tmp_path
    return c


@pytest.fixture
def make_agent(cfg):
    def factory(provider: FakeProvider, **overrides) -> tuple[ReLIAgent, list]:
        for path, value in overrides.items():
            section, key = path.split("__")
            setattr(getattr(cfg, section), key, value)
        robot = SimRobot(cfg.robot)
        events: list = []
        agent = ReLIAgent(cfg, robot, provider, SimGrounder(cfg, robot.pose), events.append)
        return agent, events

    return factory


def wait_idle(agent: ReLIAgent, timeout: float = 10.0) -> None:
    import time

    end = time.monotonic() + timeout
    while agent.executor.busy and time.monotonic() < end:
        time.sleep(0.01)
    time.sleep(0.05)  # let query threads and callbacks finish
