"""Thread-safe latest-frame JPEG and metadata pub/sub hub."""

from __future__ import annotations

import base64
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any


class LiveFrameHub:
    """Condition-variable pub/sub storing latest frame JPEG and metadata payload."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq = 0
        self._subscribers = 0
        self._payload: dict[str, Any] | None = None
        self._jpeg_bytes: bytes | None = None
        self._jpeg_b64: str | None = None

    @property
    def subscriber_count(self) -> int:
        with self._cond:
            return self._subscribers

    @property
    def has_subscribers(self) -> bool:
        with self._cond:
            return self._subscribers > 0

    @contextmanager
    def subscribe(self) -> Iterator[None]:
        """Track an active MJPEG/live stream consumer while inside the context."""
        with self._cond:
            self._subscribers += 1
        try:
            yield
        finally:
            with self._cond:
                self._subscribers = max(0, self._subscribers - 1)

    def publish(
        self,
        payload: Mapping[str, Any],
        *,
        jpeg_bytes: bytes | None = None,
        jpeg_b64: str | None = None,
    ) -> int:
        """Publish a new frame snapshot without eager Base64 encoding."""
        raw_bytes: bytes | None = jpeg_bytes
        raw_b64: str | None = jpeg_b64
        if raw_bytes is None and raw_b64 is not None:
            raw_bytes = base64.b64decode(raw_b64)

        with self._cond:
            self._seq += 1
            self._payload = dict(payload)
            self._jpeg_bytes = raw_bytes
            self._jpeg_b64 = raw_b64
            self._cond.notify_all()
            return self._seq

    def snapshot(self, *, include_frame: bool = True) -> tuple[int, dict[str, Any] | None]:
        """Return (seq, payload_copy), lazily encoding `jpeg_b64` outside the lock."""
        with self._cond:
            if self._payload is None:
                return self._seq, None
            seq = self._seq
            out = dict(self._payload)
            if not include_frame:
                out.pop("jpeg_b64", None)
                return seq, out
            cached_b64 = self._jpeg_b64
            raw_bytes = self._jpeg_bytes

        if cached_b64 is None and raw_bytes is not None:
            cached_b64 = base64.b64encode(raw_bytes).decode("ascii")
            with self._cond:
                if self._seq == seq and self._jpeg_b64 is None:
                    self._jpeg_b64 = cached_b64
        if cached_b64 is not None:
            out["jpeg_b64"] = cached_b64
        return seq, out

    def wait_for_jpeg(self, last_seq: int, timeout_sec: float = 1.0) -> tuple[int, bytes | None]:
        """Block until a newer sequence arrives or timeout elapses, returning (seq, jpeg_bytes)."""
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait(timeout=max(0.0, float(timeout_sec)))
            if self._seq <= last_seq:
                return self._seq, None
            return self._seq, self._jpeg_bytes


class OverlayHub:
    """Thread-safe latest overlay metadata pub/sub avoiding JPEG encoding or deepcopy."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq = 0
        self._subscribers = 0
        self._payload: dict[str, Any] | None = None

    @property
    def subscriber_count(self) -> int:
        with self._cond:
            return self._subscribers

    @property
    def has_subscribers(self) -> bool:
        with self._cond:
            return self._subscribers > 0

    @contextmanager
    def subscribe(self) -> Iterator[None]:
        """Track an active overlay stream consumer while inside the context."""
        with self._cond:
            self._subscribers += 1
        try:
            yield
        finally:
            with self._cond:
                self._subscribers = max(0, self._subscribers - 1)

    def publish(self, payload: Mapping[str, Any]) -> int:
        """Publish an overlay metadata snapshot without copying frames or encoding JPEG."""
        snap = dict(payload)
        with self._cond:
            self._seq += 1
            self._payload = snap
            self._cond.notify_all()
            return self._seq

    def latest(self, *, after_seq: int = 0) -> tuple[int, dict[str, Any] | None]:
        """Return (seq, shallow_payload_copy) if seq > after_seq and payload is non-empty."""
        with self._cond:
            if self._payload is None or self._seq <= int(after_seq):
                return self._seq, None
            return self._seq, dict(self._payload)

    def wait_for_update(
        self, last_seq: int, timeout_sec: float = 1.0
    ) -> tuple[int, dict[str, Any] | None]:
        """Wait until overlay sequence advances past last_seq or timeout elapses."""
        with self._cond:
            if self._seq <= int(last_seq):
                self._cond.wait(timeout=max(0.0, float(timeout_sec)))
            if self._payload is None or self._seq <= int(last_seq):
                return self._seq, None
            return self._seq, dict(self._payload)
