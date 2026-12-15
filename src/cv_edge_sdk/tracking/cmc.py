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
    max_width: int = Field(default=480, ge=64)
    static_mad_thres: float = Field(default=0.35, ge=0.0)
    median_flow_skip_px: float = Field(default=0.20, ge=0.0)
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
        self._mask_slot_a: np.ndarray | None = None
        self._mask_slot_b: np.ndarray | None = None
        self._use_mask_b = False
        self._prev_shape: tuple[int, int] | None = None
        self._prev_frame_id: int | None = None
        self._prev_ts_ms: int | None = None
        self.last_fallback_reason: str | None = None

    def reset(self) -> None:
        """Reset temporal frame history."""
        self._prev_gray = None
        self._prev_bg_mask = None
        self._use_mask_b = False
        self._prev_shape = None
        self._prev_frame_id = None
        self._prev_ts_ms = None
        self.last_fallback_reason = None

    def _store_state(
        self,
        gray: np.ndarray,
        curr_mask: np.ndarray,
        shape: tuple[int, int],
        frame_id: int | None,
        ts_ms: int | None,
    ) -> None:
        self._prev_gray = gray
        self._prev_bg_mask = curr_mask
        self._use_mask_b = not self._use_mask_b
        self._prev_shape = shape
        self._prev_frame_id = frame_id
        self._prev_ts_ms = ts_ms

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
        sw = min(cfg.max_width, max(8, int(round(w * cfg.downscale))))
        sh = max(8, int(round(h * (sw / float(w)))))
        scale_x = sw / float(w)
        scale_y = sh / float(h)

        if sw == w and sh == h:
            gray = _to_gray(frame_bgr, cv2)
            if frame_bgr.ndim == 2:
                gray = gray.copy()
        else:
            resized = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            gray = _to_gray(resized, cv2)

        slot_attr = "_mask_slot_b" if self._use_mask_b else "_mask_slot_a"
        curr_mask = getattr(self, slot_attr)
        if curr_mask is None or curr_mask.shape != (sh, sw):
            curr_mask = np.full((sh, sw), 255, dtype=np.uint8)
            setattr(self, slot_attr, curr_mask)
        else:
            curr_mask.fill(255)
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
            self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
            self.last_fallback_reason = "first_frame"
            return _identity_warp()

        if self._prev_shape is not None and self._prev_shape != (h, w):
            self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
            self.last_fallback_reason = "resolution_changed"
            return _identity_warp()

        if (
            frame_id is not None
            and self._prev_frame_id is not None
            and frame_id <= self._prev_frame_id
        ) or (ts_ms is not None and self._prev_ts_ms is not None and ts_ms < self._prev_ts_ms):
            self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
            self.last_fallback_reason = "non_monotonic_frame"
            return _identity_warp()

        if (
            ts_ms is not None
            and self._prev_ts_ms is not None
            and (ts_ms - self._prev_ts_ms) > cfg.max_gap_ms
        ):
            self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
            self.last_fallback_reason = "gap_exceeded"
            return _identity_warp()

        if cfg.static_mad_thres > 0.0:
            mad = float(cv2.mean(cv2.absdiff(self._prev_gray[::2, ::2], gray[::2, ::2]))[0])
            if mad < cfg.static_mad_thres:
                # Keep _prev_gray pinned to reference frame so slow pans never drift unboundedly.
                self.last_fallback_reason = "static_mad_skip"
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
            self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
            self.last_fallback_reason = "insufficient_features"
            return _identity_warp()

        flow_res: tuple[Any, Any, Any] = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, pts_prev, None
        )
        pts_curr, status, _ = flow_res
        if pts_curr is None or status is None:
            self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
            self.last_fallback_reason = "flow_failed"
            return _identity_warp()

        p0_all = np.asarray(pts_prev, dtype=np.float64).reshape(-1, 2)
        p1_all = np.asarray(pts_curr, dtype=np.float64).reshape(-1, 2)
        st_all = np.asarray(status).reshape(-1)
        valid = (
            (st_all == 1)
            & np.isfinite(p0_all[:, 0])
            & np.isfinite(p0_all[:, 1])
            & np.isfinite(p1_all[:, 0])
            & np.isfinite(p1_all[:, 1])
        )
        p0_cand = p0_all[valid]
        p1_cand = p1_all[valid]
        rx = np.rint(p1_cand[:, 0]).astype(np.int64)
        ry = np.rint(p1_cand[:, 1]).astype(np.int64)
        in_bounds = (rx >= 0) & (rx < sw) & (ry >= 0) & (ry < sh)
        p0_inb = p0_cand[in_bounds]
        p1_inb = p1_cand[in_bounds]
        rx_inb = rx[in_bounds]
        ry_inb = ry[in_bounds]
        mask_ok = curr_mask[ry_inb, rx_inb] > 0
        p0 = np.ascontiguousarray(p0_inb[mask_ok], dtype=np.float64)
        p1 = np.ascontiguousarray(p1_inb[mask_ok], dtype=np.float64)

        if len(p0) < cfg.min_inliers:
            self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
            self.last_fallback_reason = "insufficient_tracked_points"
            return _identity_warp()

        if cfg.median_flow_skip_px > 0.0:
            disp = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
            if float(np.median(disp)) < cfg.median_flow_skip_px:
                self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)
                self.last_fallback_reason = "median_flow_static"
                return _identity_warp()

        ransac_res: tuple[Any, Any] = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_reproj_threshold,
        )
        aff_scaled, inliers = ransac_res
        self._store_state(gray, curr_mask, (h, w), frame_id, ts_ms)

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
