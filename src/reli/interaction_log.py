"""Append-only JSONL log of every turn and execution (for analysis and evaluation)."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class InteractionLog:
    def __init__(self, directory: Path | None):
        self.path: Path | None = None
        self._lock = threading.Lock()
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"interactions-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
            log.info("Logging interactions to %s", self.path)

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(record, ensure_ascii=False, default=_default)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "__dict__"):
        return vars(obj)
    return str(obj)
