"""Dependency-light JSON logs, Prometheus metrics, and circuit-breaker state."""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

_REDACT_TERMS = ("key", "token", "secret", "password", "authorization", "confirm", "arm")


def _redact(value: Any, key: str = "") -> Any:
    lowered = key.lower()
    if any(term in lowered for term in _REDACT_TERMS):
        return "<redacted>"
    if isinstance(value, dict):
        return {str(k): _redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str) and len(value) > 2048:
        return value[:2048] + "..."
    return value


_LOGGING_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName", "processName",
    "process", "taskName", "message", "asctime",
}


def _labels_suffix(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    encoded = ",".join(f'{key}={json.dumps(value)}' for key, value in sorted(labels.items()))
    return "{" + encoded + "}"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime_now().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", None),
            "event": getattr(record, "event", None),
        }
        extras = {key: value for key, value in record.__dict__.items() if key not in _LOGGING_ATTRS}
        payload["data"] = _redact(extras)
        return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def datetime_now() -> "datetime":
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)


def get_logger(name: str = "crypto_bot") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def emit(logger: logging.Logger, event: str, **fields: Any) -> None:
    logger.info(event, extra={"event": event, **fields})


class MetricsRegistry:
    """Small Prometheus text exporter; counters/histograms never block."""

    def __init__(self) -> None:
        self._counters: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = {}
        self._gauges: dict[str, float] = {}
        self._lock = threading.Lock()

    def increment(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        if not math.isfinite(value):
            return
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self._histograms.setdefault(key, []).append(float(value))

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self._gauges[key] = float(value)

    def text(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (name, labels), value in sorted(self._counters.items()):
                lines.append(f"crypto_bot_{name}{_labels_suffix(dict(labels))} {value:g}")
            for (name, labels), values in sorted(self._histograms.items()):
                suffix = _labels_suffix(dict(labels))
                lines.append(f"crypto_bot_{name}_count{suffix} {len(values):d}")
                lines.append(f"crypto_bot_{name}_sum{suffix} {math.fsum(values):g}")
                lines.append(f"crypto_bot_{name}_bucket{suffix} +Inf {len(values):d}")
            for (name, labels), value in sorted(self._gauges.items()):
                lines.append(f"crypto_bot_{name}{_labels_suffix(dict(labels))} {value:g}")
        return "\n".join(lines) + "\n"


class CircuitBreaker:
    """Per-endpoint closed/open/half-open breaker with exponential backoff."""

    def __init__(self, *, failure_threshold: int = 5, base_delay_s: float = 1.0,
                 max_delay_s: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None
        self.state = "closed"

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None
        self.state = "closed"

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = self.clock()

    def allow(self) -> bool:
        if self.state != "open":
            return True
        assert self.opened_at is not None
        delay = min(self.max_delay_s, self.base_delay_s * (2 ** max(0, self.failures - self.failure_threshold)))
        if self.clock() - self.opened_at >= delay:
            self.state = "half_open"
            return True
        return False

    def health(self) -> dict[str, Any]:
        return {"state": self.state, "failures": self.failures, "opened_at": self.opened_at}
