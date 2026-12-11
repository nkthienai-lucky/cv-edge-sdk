"""Thread-safe latest-frame JPEG and metadata pub/sub hub."""

from __future__ import annotations

import base64
import threading
from collections.abc import Mapping
from typing import Any


class LiveFrameHub:
    """Condition-variable pub/sub storing latest frame JPEG and metadata payload."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq = 0
        self._payload: dict[str, Any] | None = None
        self._jpeg_bytes: bytes | None = None
        self._jpeg_b64: str | None = None

    def publish(
        self,
        payload: Mapping[str, Any],
        *,
        jpeg_bytes: bytes | None = None,
        jpeg_b64: str | None = None,
    ) -> int:
        """Publish a new frame snapshot and wake waiting MJPEG/WebSocket consumers."""
        raw_bytes: bytes | None = jpeg_bytes
        raw_b64: str | None = jpeg_b64
        if raw_bytes is None and raw_b64 is not None:
            raw_bytes = base64.b64decode(raw_b64)
        elif raw_b64 is None and raw_bytes is not None:
            raw_b64 = base64.b64encode(raw_bytes).decode("ascii")

        with self._cond:
            self._seq += 1
            self._payload = dict(payload)
            self._jpeg_bytes = raw_bytes
            self._jpeg_b64 = raw_b64
            self._cond.notify_all()
            return self._seq

    def snapshot(self, *, include_frame: bool = True) -> tuple[int, dict[str, Any] | None]:
        """Return (seq, payload_copy) optionally embedding `jpeg_b64`."""
        with self._cond:
            if self._payload is None:
                return self._seq, None
            out = dict(self._payload)
            if include_frame and self._jpeg_b64 is not None:
                out["jpeg_b64"] = self._jpeg_b64
            elif not include_frame:
                out.pop("jpeg_b64", None)
            return self._seq, out

    def wait_for_jpeg(self, last_seq: int, timeout_sec: float = 1.0) -> tuple[int, bytes | None]:
        """Block until a newer sequence arrives or timeout elapses, returning (seq, jpeg_bytes)."""
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait(timeout=max(0.0, float(timeout_sec)))
            if self._seq <= last_seq:
                return self._seq, None
            return self._seq, self._jpeg_bytes
