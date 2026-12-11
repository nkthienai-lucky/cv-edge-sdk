"""Structured single-line JSON logger with rate-limiting and superset secret scrubbing."""

from __future__ import annotations

import base64
import binascii
import json
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, TextIO

from cv_edge_sdk.observability.errors import normalize_error_code

_URI_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^:/\s@]+):([^@/\s]+)@")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_BASIC_RE = re.compile(r"\bBasic\s+([A-Za-z0-9._~+/:=-]+)", re.IGNORECASE)
_KGAT_RE = re.compile(r"\bKGAT_[A-Za-z0-9_-]+\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[-_]?key|authorization|dsn|kaggle[-_]?key)\b"
    r"(\s*[:=]\s*)([^\s,;\"']+)"
)
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)^(?:.*[-_])?(?:password|passwd|secret|token|api[-_]?key|authorization|dsn|kaggle[-_]?key)$"
)


def _is_plausible_basic_token(token: str) -> bool:
    """Heuristic distinguishing Basic auth credentials from plain English words."""
    if ":" in token:
        return True
    if len(token) < 8:
        return False
    if any(ch in token for ch in "+/=_") or any(ch.isdigit() for ch in token):
        return True
    padded = token + "=" * ((4 - len(token) % 4) % 4)
    try:
        decoded = base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        return False
    return b":" in decoded


def _scrub_string(text: str) -> str:
    scrubbed = _URI_CRED_RE.sub(r"\1***:***@", text)
    scrubbed = _BEARER_RE.sub("Bearer [REDACTED]", scrubbed)

    def _replace_basic(match: re.Match[str]) -> str:
        tok = match.group(1)
        if _is_plausible_basic_token(tok):
            return "Basic [REDACTED]"
        return match.group(0)

    scrubbed = _BASIC_RE.sub(_replace_basic, scrubbed)
    scrubbed = _KGAT_RE.sub("[REDACTED]", scrubbed)
    scrubbed = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", scrubbed)
    return scrubbed


def scrub_secrets(value: Any) -> Any:
    """Recursively redact URIs, Bearer/Basic tokens, Kaggle tokens, and sensitive fields."""
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, bytes):
        return _scrub_string(value.decode("utf-8", errors="replace"))
    if isinstance(value, BaseException):
        return _scrub_string(str(value))
    if isinstance(value, Mapping):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.match(key_str):
                out[k] = "[REDACTED]"
            else:
                out[k] = scrub_secrets(v)
        return out
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(scrub_secrets(item) for item in value)
    if isinstance(value, set):
        return {scrub_secrets(item) for item in value}
    if isinstance(value, frozenset):
        return frozenset(scrub_secrets(item) for item in value)
    return value


class StructuredLogger:
    """Thread-safe JSON-line logger with per-(cam_id, error_code) rate limiting."""

    def __init__(
        self,
        service: str,
        edge_node_id: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        stream: TextIO | None = None,
        *,
        rate_limit_sec: float = 10.0,
    ) -> None:
        self.service = service
        self.edge_node_id = edge_node_id
        self._clock = clock
        self._stream = stream
        self.rate_limit_sec = float(rate_limit_sec)
        self._lock = threading.Lock()
        self._last_emitted: dict[tuple[str | None, str], float] = {}
        self._suppressed: dict[tuple[str | None, str], int] = {}

    def _emit(
        self,
        level: str,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> bool:
        code_str = normalize_error_code(error_code) if error_code is not None else None
        suppressed_count = 0

        with self._lock:
            if code_str is not None and self.rate_limit_sec > 0.0:
                now = float(self._clock())
                key = (cam_id, code_str)
                last = self._last_emitted.get(key)
                if last is not None and (now - last) < self.rate_limit_sec:
                    self._suppressed[key] = self._suppressed.get(key, 0) + 1
                    return False
                suppressed_count = self._suppressed.pop(key, 0)
                self._last_emitted[key] = now

            record: dict[str, Any] = {
                "ts_iso": datetime.now(UTC).isoformat(),
                "level": level,
                "service": self.service,
                "edge_node_id": self.edge_node_id,
                "cam_id": cam_id,
                "frame_id": frame_id,
                "trace_id": trace_id,
                "error_code": code_str,
                "msg": scrub_secrets(msg),
                "latency_ms": latency_ms,
                "suppressed_count": suppressed_count,
                "context": scrub_secrets(dict(context)) if context is not None else {},
            }
            target = self._stream if self._stream is not None else sys.stderr
            target.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            target.flush()
            return True

    def debug(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> bool:
        return self._emit(
            "DEBUG",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )

    def info(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> bool:
        return self._emit(
            "INFO",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )

    def warning(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> bool:
        return self._emit(
            "WARNING",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )

    def error(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> bool:
        return self._emit(
            "ERROR",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )

    def critical(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> bool:
        return self._emit(
            "CRITICAL",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )


def get_logger(
    service: str,
    edge_node_id: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    stream: TextIO | None = None,
    *,
    rate_limit_sec: float = 10.0,
) -> StructuredLogger:
    """Create a configured StructuredLogger instance."""
    return StructuredLogger(
        service=service,
        edge_node_id=edge_node_id,
        clock=clock,
        stream=stream,
        rate_limit_sec=rate_limit_sec,
    )
