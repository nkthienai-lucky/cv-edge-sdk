"""Sparse optical-flow Camera Motion Compensation (CMC) with pickle-free JSON cache."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class CMCConfig(BaseModel):
    """Configuration for SparseFlowCMC."""

    model_config = ConfigDict(extra="forbid")

    downscale: float = Field(default=0.5, gt=0.0, le=1.0)
    max_corners: int = Field(default=200, ge=10)
    quality_level: float = Field(default=0.01, gt=0.0, lt=1.0)
    min_distance: float = Field(default=12.0, gt=0.0)
    block_size: int = Field(default=3, ge=3)
    mask_margin_px: float = Field(default=4.0, ge=0.0)
    mask_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    ransac_reproj_threshold: float = Field(default=3.0, gt=0.0)
    min_features: int = Field(default=12, ge=4)
    min_inliers: int = Field(default=8, ge=3)
    min_scale: float = Field(default=0.85, gt=0.0, le=1.0)
    max_scale: float = Field(default=1.15, ge=1.0)
    max_translation_ratio: float = Field(default=0.25, gt=0.0)
    max_gap_ms: int = Field(default=500, ge=1)


def _identity_warp() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def _is_valid_frame(frame: Any) -> bool:
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        return False
    if frame.ndim == 2:
        return bool(frame.shape[0] > 0 and frame.shape[1] > 0)
    if frame.ndim == 3 and frame.shape[2] in (3, 4):
        return bool(frame.shape[0] > 0 and frame.shape[1] > 0)
    return False


def _to_gray(resized: np.ndarray, cv2_mod: Any) -> np.ndarray:
    if resized.ndim == 2:
        return resized
    if resized.shape[2] == 4:
        return np.asarray(cv2_mod.cvtColor(resized, cv2_mod.COLOR_BGRA2GRAY))
    return np.asarray(cv2_mod.cvtColor(resized, cv2_mod.COLOR_BGR2GRAY))


class SparseFlowCMC:
    """Lucas-Kanade + RANSAC partial-affine Camera Motion Compensation estimator."""

    def __init__(self, config: CMCConfig | None = None) -> None:
        self.config = config if config is not None else CMCConfig()
        self._prev_gray: np.ndarray | None = None
        self._prev_bg_mask: np.ndarray | None = None
        self._prev_shape: tuple[int, int] | None = None
        self._prev_frame_id: int | None = None
        self._prev_ts_ms: int | None = None
        self.last_fallback_reason: str | None = None

    def reset(self) -> None:
        """Reset temporal frame history."""
        self._prev_gray = None
        self._prev_bg_mask = None
        self._prev_shape = None
        self._prev_frame_id = None
        self._prev_ts_ms = None
        self.last_fallback_reason = None

    def estimate(
        self,
        frame_bgr: np.ndarray,
        mask_boxes: Sequence[tuple[float, float, float, float]] | None = None,
        *,
        frame_id: int | None = None,
        ts_ms: int | None = None,
    ) -> np.ndarray:
        """Estimate 2x3 affine matrix mapping previous frame points to current frame."""
        import cv2

        if not _is_valid_frame(frame_bgr):
            self.last_fallback_reason = "empty_frame"
            return _identity_warp()

        cfg = self.config
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        sw = max(8, int(round(w * cfg.downscale)))
        sh = max(8, int(round(h * cfg.downscale)))
        scale_x = sw / float(w)
        scale_y = sh / float(h)

        resized = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        gray = _to_gray(resized, cv2)

        curr_mask = np.full((sh, sw), 255, dtype=np.uint8)
        if mask_boxes:
            margin_x = cfg.mask_margin_px * scale_x
            margin_y = cfg.mask_margin_px * scale_y
            for x1, y1, x2, y2 in mask_boxes:
                mx1 = max(0, int(math.floor(x1 * scale_x - margin_x)))
                my1 = max(0, int(math.floor(y1 * scale_y - margin_y)))
                mx2 = min(sw, int(math.ceil(x2 * scale_x + margin_x)))
                my2 = min(sh, int(math.ceil(y2 * scale_y + margin_y)))
                if mx2 > mx1 and my2 > my1:
                    curr_mask[my1:my2, mx1:mx2] = 0

        if self._prev_gray is None or self._prev_bg_mask is None:
            self._prev_gray = gray
            self._prev_bg_mask = curr_mask
            self._prev_shape = (h, w)
            self._prev_frame_id = frame_id
            self._prev_ts_ms = ts_ms
            self.last_fallback_reason = "first_frame"
            return _identity_warp()

        if self._prev_shape is not None and self._prev_shape != (h, w):
            self._prev_gray = gray
            self._prev_bg_mask = curr_mask
            self._prev_shape = (h, w)
            self._prev_frame_id = frame_id
            self._prev_ts_ms = ts_ms
            self.last_fallback_reason = "resolution_changed"
            return _identity_warp()

        if (
            frame_id is not None
            and self._prev_frame_id is not None
            and frame_id <= self._prev_frame_id
        ) or (ts_ms is not None and self._prev_ts_ms is not None and ts_ms < self._prev_ts_ms):
            self._prev_gray = gray
            self._prev_bg_mask = curr_mask
            self._prev_shape = (h, w)
            self._prev_frame_id = frame_id
            self._prev_ts_ms = ts_ms
            self.last_fallback_reason = "non_monotonic_frame"
            return _identity_warp()

        if (
            ts_ms is not None
            and self._prev_ts_ms is not None
            and (ts_ms - self._prev_ts_ms) > cfg.max_gap_ms
        ):
            self._prev_gray = gray
            self._prev_bg_mask = curr_mask
            self._prev_shape = (h, w)
            self._prev_frame_id = frame_id
            self._prev_ts_ms = ts_ms
            self.last_fallback_reason = "gap_exceeded"
            return _identity_warp()

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=cfg.max_corners,
            qualityLevel=cfg.quality_level,
            minDistance=cfg.min_distance,
            mask=self._prev_bg_mask,
            blockSize=cfg.block_size,
        )
        if pts_prev is None or len(pts_prev) < cfg.min_features:
            self._prev_gray = gray
            self._prev_bg_mask = curr_mask
            self._prev_shape = (h, w)
            self._prev_frame_id = frame_id
            self._prev_ts_ms = ts_ms
            self.last_fallback_reason = "insufficient_features"
            return _identity_warp()

        flow_res: tuple[Any, Any, Any] = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, pts_prev, None
        )
        pts_curr, status, _ = flow_res
        if pts_curr is None or status is None:
            self._prev_gray = gray
            self._prev_bg_mask = curr_mask
            self._prev_shape = (h, w)
            self._prev_frame_id = frame_id
            self._prev_ts_ms = ts_ms
            self.last_fallback_reason = "flow_failed"
            return _identity_warp()

        p0_all = np.asarray(pts_prev, dtype=np.float64).reshape(-1, 2)
        p1_all = np.asarray(pts_curr, dtype=np.float64).reshape(-1, 2)
        st_all = np.asarray(status).reshape(-1)
        valid_p0: list[list[float]] = []
        valid_p1: list[list[float]] = []
        for idx in range(len(p0_all)):
            if int(st_all[idx]) != 1:
                continue
            x0, y0 = float(p0_all[idx, 0]), float(p0_all[idx, 1])
            x1, y1 = float(p1_all[idx, 0]), float(p1_all[idx, 1])
            if not (
                math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)
            ):
                continue
            rx = round(x1)
            ry = round(y1)
            if 0 <= rx < sw and 0 <= ry < sh and curr_mask[ry, rx] > 0:
                valid_p0.append([x0, y0])
                valid_p1.append([x1, y1])

        if len(valid_p0) < cfg.min_inliers:
            self._prev_gray = gray
            self._prev_bg_mask = curr_mask
            self._prev_shape = (h, w)
            self._prev_frame_id = frame_id
            self._prev_ts_ms = ts_ms
            self.last_fallback_reason = "insufficient_tracked_points"
            return _identity_warp()

        p0 = np.asarray(valid_p0, dtype=np.float64)
        p1 = np.asarray(valid_p1, dtype=np.float64)
        ransac_res: tuple[Any, Any] = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_reproj_threshold,
        )
        aff_scaled, inliers = ransac_res
        self._prev_gray = gray
        self._prev_bg_mask = curr_mask
        self._prev_shape = (h, w)
        self._prev_frame_id = frame_id
        self._prev_ts_ms = ts_ms

        if aff_scaled is None or inliers is None or int(np.sum(inliers)) < cfg.min_inliers:
            self.last_fallback_reason = "insufficient_inliers"
            return _identity_warp()

        aff = np.asarray(aff_scaled, dtype=np.float64).copy()
        aff[0, 2] /= scale_x
        aff[1, 2] /= scale_y

        det = abs(float(aff[0, 0] * aff[1, 1] - aff[0, 1] * aff[1, 0]))
        est_scale = math.sqrt(max(0.0, det))
        if not (cfg.min_scale <= est_scale <= cfg.max_scale):
            self.last_fallback_reason = "scale_out_of_bounds"
            return _identity_warp()

        max_tx = max(w, h) * cfg.max_translation_ratio
        if abs(float(aff[0, 2])) > max_tx or abs(float(aff[1, 2])) > max_tx:
            self.last_fallback_reason = "translation_out_of_bounds"
            return _identity_warp()

        self.last_fallback_reason = None
        return aff

    @staticmethod
    def save_warp_cache(path: Path | str, warps: Mapping[int, np.ndarray]) -> Path:
        """Persist integer-keyed 2x3 warps in pickle-free JSON format."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {str(int(k)): np.asarray(v, dtype=float).tolist() for k, v in warps.items()}
        out_path.write_text(
            json.dumps(serializable, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return out_path

    @staticmethod
    def load_warp_cache(path: Path | str) -> dict[int, np.ndarray]:
        """Load 2x3 warps from JSON cache."""
        src = Path(path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        out: dict[int, np.ndarray] = {}
        for k, mat in raw.items():
            arr = np.asarray(mat, dtype=np.float64)
            if arr.shape != (2, 3):
                raise ValueError(f"Invalid warp shape for frame {k}: {arr.shape}")
            out[int(k)] = arr
        return out
