"""Bounded, secret-redacted audit log with minimal retention (in-memory by default)."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

from .safety import redact_sensitive_text


@dataclass(frozen=True)
class AuditEvent:
    """Single redacted audit event recorded during assistant execution."""

    timestamp: float
    kind: str
    detail: str


class RedactedAuditLog:
    """Thread-safe ring buffer of redacted events; writes JSONL only when opted in."""

    def __init__(self, max_entries: int = 100, log_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._events: deque[AuditEvent] = deque(maxlen=max(1, int(max_entries)))
        self.log_path = log_path

    def record(self, kind: str, detail: str) -> AuditEvent:
        event = AuditEvent(
            timestamp=time.time(),
            kind=kind.strip() or "info",
            detail=redact_sensitive_text(detail),
        )
        with self._lock:
            self._events.append(event)
            if self.log_path is not None:
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(asdict(event)) + "\n")
                except OSError:
                    pass
        return event

    def snapshot(self) -> list[AuditEvent]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
