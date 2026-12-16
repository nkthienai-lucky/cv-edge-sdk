"""Video source contracts and stream metadata probing."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

import cv2
import numpy as np

from cv_edge_sdk.ingest._pipe_utils import describe_source_uri
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """Single decoded video frame emitted by a VideoSourceProtocol."""

    frame_idx: int
    ts_ms: int
    frame_bgr: np.ndarray
    cam_id: str | None = None


@runtime_checkable
class VideoSourceProtocol(Protocol):
    """Unified media ingest contract for OpenCV, FFmpeg NVDEC, and consumer adapters."""

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def fps(self) -> float: ...

    @property
    def active_kind(self) -> str: ...

    def open(self) -> None: ...

    def read(self) -> VideoFrame | None: ...

    def __iter__(self) -> Iterator[VideoFrame]: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


def probe_video_stream(
    source_uri: str | Path,
    *,
    registry: ErrorRegistry | None = None,
) -> tuple[int, int, float]:
    """Probe (width, height, fps) of a file or stream URI with secret scrubbing."""
    raw_uri = str(source_uri)
    safe_uri = describe_source_uri(raw_uri)
    cap = cv2.VideoCapture(raw_uri)
    try:
        if not cap.isOpened():
            raise AppError(
                "CV_INGEST_001",
                f"Failed to open video source: {safe_uri}",
                details={"source_uri": safe_uri},
                registry=registry,
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if width <= 0 or height <= 0:
            raise AppError(
                "CV_INGEST_004",
                f"Invalid video dimensions ({width}x{height}) for {safe_uri}",
                details={"source_uri": safe_uri, "width": width, "height": height},
                registry=registry,
            )
        fps = raw_fps if (math.isfinite(raw_fps) and 0.0 < raw_fps <= 1000.0) else 30.0
        return width, height, fps
    finally:
        cap.release()


def probe_video_stream_batch(
    source_uris: Sequence[str | Path],
    *,
    max_workers: int = 8,
    registry: ErrorRegistry | None = None,
) -> list[tuple[int, int, float]]:
    """Concurrently probe ``(width, height, fps)`` for multiple stream URIs."""
    uris = list(source_uris)
    if not uris:
        return []
    workers = min(max(1, int(max_workers)), len(uris))
    if workers == 1:
        return [probe_video_stream(u, registry=registry) for u in uris]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda u: probe_video_stream(u, registry=registry), uris))
