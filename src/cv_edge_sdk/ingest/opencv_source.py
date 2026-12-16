"""OpenCV VideoCapture source with optional resize and jittered live-stream reconnect."""

from __future__ import annotations

import math
import os
import random
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import cv2

from cv_edge_sdk.ingest._pipe_utils import describe_source_uri
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.observability.logging import StructuredLogger


def is_live_stream_uri(source_uri: str | Path) -> bool:
    """Return True if URI uses a network streaming scheme."""
    lowered = str(source_uri).strip().lower()
    return lowered.startswith(("rtsp://", "rtsps://", "http://", "https://"))


_CAPTURE_ENV_LOCK = threading.Lock()


def _merge_capture_threads(existing: str | None, threads: int) -> str:
    parts = [p for p in (existing or "").split("|") if p and not p.startswith("threads;")]
    parts.append(f"threads;{threads}")
    return "|".join(parts)


class OpenCvVideoSource:
    """VideoSourceProtocol implementation backed by cv2.VideoCapture."""

    def __init__(
        self,
        source_uri: str | Path,
        *,
        cam_id: str | None = None,
        target_size: tuple[int, int] | None = None,
        active_kind: str = "opencv",
        max_reconnects: int = 3,
        base_backoff_sec: float = 0.2,
        max_backoff_sec: float = 5.0,
        ffmpeg_threads: int = 1,
        logger: StructuredLogger | None = None,
        registry: ErrorRegistry | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._raw_uri = str(source_uri)
        self._safe_uri = describe_source_uri(self._raw_uri)
        self._cam_id = cam_id
        self._target_size = target_size
        self._active_kind = active_kind
        self._max_reconnects = max(0, int(max_reconnects))
        self._base_backoff_sec = max(0.0, float(base_backoff_sec))
        self._max_backoff_sec = max(self._base_backoff_sec, float(max_backoff_sec))
        self._ffmpeg_threads = max(0, int(ffmpeg_threads))
        self._logger = logger
        self._registry = registry
        self._sleep_fn = sleep_fn
        self._is_live = is_live_stream_uri(self._raw_uri)

        self._cap: Any = None
        self._width = 0
        self._height = 0
        self._fps = 30.0
        self._frame_idx = 0
        self._closed = False

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def active_kind(self) -> str:
        return self._active_kind

    def _open_capture(self) -> None:
        if self._ffmpeg_threads > 0:
            with _CAPTURE_ENV_LOCK:
                prev_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = _merge_capture_threads(
                    prev_opts, self._ffmpeg_threads
                )
                try:
                    cap = cv2.VideoCapture(self._raw_uri)
                finally:
                    if prev_opts is None:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                    else:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev_opts
        else:
            cap = cv2.VideoCapture(self._raw_uri)
        if not cap.isOpened():
            cap.release()
            raise AppError(
                "CV_INGEST_001",
                f"Failed to open video source: {self._safe_uri}",
                details={"source_uri": self._safe_uri},
                registry=self._registry,
            )
        if self._is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if raw_w <= 0 or raw_h <= 0:
            cap.release()
            raise AppError(
                "CV_INGEST_004",
                f"Invalid stream dimensions ({raw_w}x{raw_h}) for {self._safe_uri}",
                details={"source_uri": self._safe_uri, "width": raw_w, "height": raw_h},
                registry=self._registry,
            )
        self._fps = raw_fps if (math.isfinite(raw_fps) and 0.0 < raw_fps <= 1000.0) else 30.0
        if self._target_size is not None:
            tw, th = int(self._target_size[0]), int(self._target_size[1])
            if tw <= 0 and th <= 0:
                cap.release()
                raise ValueError(
                    f"Invalid target_size {self._target_size}; at least one dimension must be > 0"
                )
            if tw > 0 and th <= 0:
                th = max(2, int(round(raw_h * (tw / raw_w))) & ~1)
            elif th > 0 and tw <= 0:
                tw = max(2, int(round(raw_w * (th / raw_h))) & ~1)
            self._width, self._height = tw, th
        else:
            self._width, self._height = raw_w, raw_h
        self._cap = cap

    def open(self) -> None:
        self.close()
        self._closed = False
        self._frame_idx = 0
        self._open_capture()

    def _reconnect(self) -> bool:
        for attempt in range(self._max_reconnects):
            if self._closed:
                return False
            exp_delay = min(self._max_backoff_sec, self._base_backoff_sec * (2**attempt))
            delay = exp_delay * (0.5 + 0.5 * random.random())
            if self._logger is not None:
                self._logger.warning(
                    f"Reconnecting video source {self._safe_uri} (attempt {attempt + 1})",
                    cam_id=self._cam_id,
                    frame_id=self._frame_idx,
                    error_code="CV_INGEST_003",
                    context={"delay_sec": round(delay, 3)},
                )
            if delay > 0.0:
                self._sleep_fn(delay)
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            try:
                self._open_capture()
                return True
            except AppError:
                continue
        return False

    def read(self) -> VideoFrame | None:
        if self._closed or self._cap is None:
            return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self._is_live and self._reconnect():
                ok, frame = self._cap.read()
            if not ok or frame is None:
                if self._is_live and self._logger is not None:
                    self._logger.error(
                        f"Stream lost after reconnect budget: {self._safe_uri}",
                        cam_id=self._cam_id,
                        frame_id=self._frame_idx,
                        error_code="CV_INGEST_001",
                    )
                return None

        if self._target_size is not None and (
            frame.shape[1] != self._width or frame.shape[0] != self._height
        ):
            frame = cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_LINEAR)

        idx = self._frame_idx
        self._frame_idx += 1
        ts_ms = int(round((idx / self._fps) * 1000.0))
        return VideoFrame(frame_idx=idx, ts_ms=ts_ms, frame_bgr=frame, cam_id=self._cam_id)

    def __iter__(self) -> Iterator[VideoFrame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def close(self) -> None:
        self._closed = True
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
