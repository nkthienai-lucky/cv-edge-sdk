"""Taxonomy-agnostic tracking types and strict input validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


@dataclass(frozen=True, slots=True)
class RawDetection:
    """Single object detection fed into UnifiedTracker."""

    xyxy: tuple[float, float, float, float]
    conf: float
    class_id: int


@dataclass(frozen=True, slots=True)
class TrackOutput:
    """Active or coasting track emitted by UnifiedTracker."""

    track_id: int
    xyxy: tuple[float, float, float, float]
    conf: float
    class_id: int
    age_frames: int
    time_since_update: int
    hits: int
    foot_xy: tuple[float, float]
    is_occluded: bool


@dataclass(frozen=True, slots=True)
class ClosedTrackRecord:
    """Lifecycle summary emitted when a confirmed track expires or is flushed."""

    track_id: int
    class_id: int
    start_ts_ms: int
    end_ts_ms: int
    total_frames: int


def _is_strict_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_detections(
    detections: Sequence[RawDetection],
    *,
    degenerate_box_policy: Literal["skip", "raise"] = "skip",
    registry: ErrorRegistry | None = None,
) -> list[RawDetection]:
    """Validate detection inputs against bool, NaN/Inf, negative conf, and degenerate boxes."""
    cleaned: list[RawDetection] = []
    for idx, det in enumerate(detections):
        if len(det.xyxy) != 4:
            raise AppError(
                "CV_TRACK_001",
                f"Detection[{idx}] xyxy must have length 4",
                registry=registry,
            )
        if not all(_is_strict_number(v) for v in det.xyxy):
            raise AppError(
                "CV_TRACK_001",
                f"Detection[{idx}] xyxy contains non-numeric or bool value",
                registry=registry,
            )
        x1, y1, x2, y2 = (float(v) for v in det.xyxy)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise AppError(
                "CV_TRACK_001",
                f"Detection[{idx}] xyxy contains NaN/Inf",
                registry=registry,
            )
        if not _is_strict_number(det.conf):
            raise AppError(
                "CV_TRACK_001",
                f"Detection[{idx}] conf must be a finite number (not bool)",
                registry=registry,
            )
        conf = float(det.conf)
        if not math.isfinite(conf) or conf < 0.0:
            raise AppError(
                "CV_TRACK_001",
                f"Detection[{idx}] conf is invalid: {conf}",
                registry=registry,
            )
        if not isinstance(det.class_id, int) or isinstance(det.class_id, bool):
            raise AppError(
                "CV_TRACK_001",
                f"Detection[{idx}] class_id must be int (not bool)",
                registry=registry,
            )
        if x2 <= x1 or y2 <= y1:
            if degenerate_box_policy == "raise":
                raise AppError(
                    "CV_TRACK_001",
                    f"Detection[{idx}] has degenerate xyxy={(x1, y1, x2, y2)}",
                    registry=registry,
                )
            continue
        cleaned.append(RawDetection(xyxy=(x1, y1, x2, y2), conf=conf, class_id=int(det.class_id)))
    return cleaned
