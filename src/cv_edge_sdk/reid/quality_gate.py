"""Lazy keyframe quality gate for Re-ID and LPR crop selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class LazyQualityGateConfig(BaseModel):
    """Taxonomy-agnostic configuration for LazyQualityGate."""

    model_config = ConfigDict(extra="forbid")

    min_area_by_class: dict[str, float] = Field(default_factory=dict)
    area_ref_by_class: dict[str, float] = Field(default_factory=dict)
    default_min_area: float = Field(default=900.0, ge=0.0)
    default_area_ref: float = Field(default=8000.0, gt=0.0)
    edge_margin_px: float = Field(default=8.0, ge=0.0)
    min_sharpness: float = Field(default=15.0, ge=0.0)
    max_overlap_iou: float = Field(default=0.60, ge=0.0, le=1.0)
    occlusion_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    viewpoint_shift_deg: float = Field(default=25.0, ge=0.0)
    aspect_shift_ratio: float = Field(default=0.30, ge=0.0)
    refresh_interval_frames: int = Field(default=12, ge=1)
    sharpness_max_side: int | None = Field(default=96, gt=1)
    exit_rois: list[tuple[str, list[tuple[float, float]]]] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class KeyframeCandidate:
    """Selected Re-ID keyframe candidate with quality score and part visibility."""

    track_id: int
    class_label: str
    frame_idx: int
    ts_ms: int
    xyxy: tuple[float, float, float, float]
    quality: float
    reason: str
    part_vis: tuple[float, float]
    roi_id: str | None = None


@dataclass(slots=True)
class _TrackGateState:
    last_frame_idx: int
    best_quality: float
    last_aspect: float


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _point_on_segment(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    eps: float = 1e-9,
) -> bool:
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > eps * max(1.0, abs(x2 - x1) + abs(y2 - y1)):
        return False
    dot = (px - x1) * (px - x2) + (py - y1) * (py - y2)
    return dot <= eps


def point_in_polygon(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check inclusive of polygon boundary."""
    if len(poly) < 3:
        return False
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[(i + 1) % n]
        if _point_on_segment(x, y, xi, yi, xj, yj):
            return True
        if (yi > y) != (yj > y):
            x_intersect = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x <= x_intersect:
                inside = not inside
    return inside


def _point_in_poly(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    return point_in_polygon(pt, poly)


def compute_pairwise_max_iou(boxes_xywh: np.ndarray) -> np.ndarray:
    """Compute max_{j != i} pairwise IoU for (N, 4) XYWH boxes."""
    n = boxes_xywh.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    x1 = boxes_xywh[:, 0]
    y1 = boxes_xywh[:, 1]
    w = np.maximum(boxes_xywh[:, 2], 0.0)
    h = np.maximum(boxes_xywh[:, 3], 0.0)
    x2 = x1 + w
    y2 = y1 + h
    areas = w * h

    inter_w = np.maximum(
        np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :]), 0.0
    )
    inter_h = np.maximum(
        np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :]), 0.0
    )
    inter = inter_w * inter_h
    union = areas[:, None] + areas[None, :] - inter
    iou_mat = np.zeros_like(union, dtype=np.float64)
    np.divide(inter, union, out=iou_mat, where=union > 1e-12)
    np.fill_diagonal(iou_mat, 0.0)
    return np.asarray(iou_mat.max(axis=1), dtype=np.float64)


def _estimate_part_vis(
    box: tuple[float, float, float, float],
    other_boxes: Sequence[tuple[float, float, float, float]],
) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    ymid = 0.5 * (y1 + y2)
    top_half = (x1, y1, x2, ymid)
    bot_half = (x1, ymid, x2, y2)
    top_area = max(1e-6, (x2 - x1) * (ymid - y1))
    bot_area = max(1e-6, (x2 - x1) * (y2 - ymid))

    max_top_occ = 0.0
    max_bot_occ = 0.0
    for ob in other_boxes:
        tx = max(0.0, min(top_half[2], ob[2]) - max(top_half[0], ob[0]))
        ty = max(0.0, min(top_half[3], ob[3]) - max(top_half[1], ob[1]))
        max_top_occ = max(max_top_occ, (tx * ty) / top_area)

        bx = max(0.0, min(bot_half[2], ob[2]) - max(bot_half[0], ob[0]))
        by = max(0.0, min(bot_half[3], ob[3]) - max(bot_half[1], ob[1]))
        max_bot_occ = max(max_bot_occ, (bx * by) / bot_area)

    return (max(0.0, min(1.0, 1.0 - max_top_occ)), max(0.0, min(1.0, 1.0 - max_bot_occ)))


def compute_crop_sharpness(
    frame_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    *,
    sharpness_ref: float | None = None,
    max_side: int | None = 96,
) -> float:
    """Lazily import cv2 and return raw or normalized Y-luma CV_16S Laplacian sharpness."""
    import math

    import cv2

    if frame_bgr.ndim < 2:
        raise ValueError(f"frame_bgr must have at least 2 dimensions, got {frame_bgr.ndim}")
    fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    x1 = max(0, min(fw, math.floor(box_xyxy[0])))
    y1 = max(0, min(fh, math.floor(box_xyxy[1])))
    x2 = max(0, min(fw, math.ceil(box_xyxy[2])))
    y2 = max(0, min(fh, math.ceil(box_xyxy[3])))
    cw = x2 - x1
    ch = y2 - y1
    if cw < 2 or ch < 2:
        return 0.0
    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if max_side is not None and max_side > 0:
        cur_max = max(cw, ch)
        if cur_max > max_side:
            scale = float(max_side) / float(cur_max)
            nw = max(2, int(round(cw * scale)))
            nh = max(2, int(round(ch * scale)))
            gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    if gray.dtype == np.uint8:
        ddepth = cv2.CV_16S
    elif gray.dtype == np.float32:
        ddepth = cv2.CV_32F
    else:
        gray = gray.astype(np.float64, copy=False)
        ddepth = cv2.CV_64F
    lap = cv2.Laplacian(gray, ddepth)
    _, stddev = cv2.meanStdDev(lap)
    s0 = float(stddev[0, 0])
    var = s0 * s0
    if not math.isfinite(var) or var <= 0.0:
        return 0.0
    if sharpness_ref is not None:
        return min(1.0, var / float(sharpness_ref))
    return var


def _crop_sharpness(
    frame_bgr: np.ndarray,
    box: tuple[float, float, float, float],
    *,
    max_side: int | None = 96,
) -> float:
    fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    x1 = max(0, min(fw, int(round(box[0]))))
    y1 = max(0, min(fh, int(round(box[1]))))
    x2 = max(0, min(fw, int(round(box[2]))))
    y2 = max(0, min(fh, int(round(box[3]))))
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return 0.0
    return compute_crop_sharpness(
        frame_bgr,
        (float(x1), float(y1), float(x2), float(y2)),
        max_side=max_side,
    )


class LazyQualityGate:
    """Selects high-quality Re-ID keyframes supporting 2-phase (P1) and 1-phase (P2) flows."""

    def __init__(self, config: LazyQualityGateConfig | None = None) -> None:
        self.config = config if config is not None else LazyQualityGateConfig()
        self._states: dict[int, _TrackGateState] = {}

    def reset(self) -> None:
        self._states.clear()

    def on_tracks_closed(self, track_ids: Sequence[int]) -> None:
        """Remove gate history for closed tracks (P1 2-phase cleanup)."""
        for tid in track_ids:
            self._states.pop(int(tid), None)

    def commit_keyframe(
        self,
        track_id: int,
        frame_idx: int,
        *,
        quality: float = 0.0,
        aspect: float = 1.0,
    ) -> None:
        """Commit an accepted keyframe after downstream embedding extraction succeeds."""
        prev = self._states.get(track_id)
        best_q = max(prev.best_quality, quality) if prev is not None else quality
        self._states[track_id] = _TrackGateState(
            last_frame_idx=frame_idx,
            best_quality=best_q,
            last_aspect=aspect,
        )

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        items: Sequence[tuple[int, str, tuple[float, float, float, float]]],
        *,
        frame_idx: int,
        ts_ms: int,
        extra_boxes: Sequence[tuple[float, float, float, float]] | None = None,
        sharpness_overrides: Mapping[int, float] | None = None,
    ) -> list[KeyframeCandidate]:
        """Evaluate track observations without mutating committed gate state (P1 phase 1)."""
        if not items:
            return []
        cfg = self.config
        fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        n_items = len(items)
        all_boxes_seq = [box for _, _, box in items]
        if extra_boxes:
            all_boxes_seq.extend(extra_boxes)
        all_boxes = np.asarray(all_boxes_seq, dtype=np.float64)
        item_boxes = all_boxes[:n_items]

        w_arr = np.maximum(0.0, item_boxes[:, 2] - item_boxes[:, 0])
        h_arr = np.maximum(0.0, item_boxes[:, 3] - item_boxes[:, 1])
        area_arr = w_arr * h_arr
        min_areas = np.array(
            [cfg.min_area_by_class.get(cls, cfg.default_min_area) for _, cls, _ in items],
            dtype=np.float64,
        )
        margin = float(cfg.edge_margin_px)
        geom_mask = (
            (area_arr >= min_areas)
            & (w_arr > 1.0)
            & (h_arr > 1.0)
            & (item_boxes[:, 0] >= margin)
            & (item_boxes[:, 1] >= margin)
            & (item_boxes[:, 2] <= (fw - margin))
            & (item_boxes[:, 3] <= (fh - margin))
        )
        active_indices = np.flatnonzero(geom_mask)
        if active_indices.size == 0:
            return []

        # Vectorized pairwise IoU against all boxes (excluding self)
        sub_boxes = item_boxes[active_indices]
        all_w = np.maximum(0.0, all_boxes[:, 2] - all_boxes[:, 0])
        all_h = np.maximum(0.0, all_boxes[:, 3] - all_boxes[:, 1])
        all_areas = all_w * all_h
        sub_areas = area_arr[active_indices]

        if all_boxes.shape[0] > 1:
            ix1 = np.maximum(sub_boxes[:, 0:1], all_boxes[None, :, 0])
            iy1 = np.maximum(sub_boxes[:, 1:2], all_boxes[None, :, 1])
            ix2 = np.minimum(sub_boxes[:, 2:3], all_boxes[None, :, 2])
            iy2 = np.minimum(sub_boxes[:, 3:4], all_boxes[None, :, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            union = sub_areas[:, None] + all_areas[None, :] - inter
            iou_mat = np.zeros_like(union, dtype=np.float64)
            np.divide(inter, union, out=iou_mat, where=union > 1e-9)
            iou_mat[np.arange(active_indices.size), active_indices] = 0.0
            max_ious = iou_mat.max(axis=1)

            # Vectorized upper/lower half occlusion against all boxes (excluding self)
            ymid = 0.5 * (sub_boxes[:, 1] + sub_boxes[:, 3])
            tx = np.maximum(
                0.0,
                np.minimum(sub_boxes[:, 2:3], all_boxes[None, :, 2])
                - np.maximum(sub_boxes[:, 0:1], all_boxes[None, :, 0]),
            )
            ty_top = np.maximum(
                0.0,
                np.minimum(ymid[:, None], all_boxes[None, :, 3])
                - np.maximum(sub_boxes[:, 1:2], all_boxes[None, :, 1]),
            )
            ty_bot = np.maximum(
                0.0,
                np.minimum(sub_boxes[:, 3:4], all_boxes[None, :, 3])
                - np.maximum(ymid[:, None], all_boxes[None, :, 1]),
            )
            top_area = np.maximum(1e-6, w_arr[active_indices] * (ymid - sub_boxes[:, 1]))
            bot_area = np.maximum(1e-6, w_arr[active_indices] * (sub_boxes[:, 3] - ymid))
            top_occ = (tx * ty_top) / top_area[:, None]
            bot_occ = (tx * ty_bot) / bot_area[:, None]
            row_ids = np.arange(active_indices.size)
            top_occ[row_ids, active_indices] = 0.0
            bot_occ[row_ids, active_indices] = 0.0
            part_vis_top = np.clip(1.0 - top_occ.max(axis=1), 0.0, 1.0)
            part_vis_bot = np.clip(1.0 - bot_occ.max(axis=1), 0.0, 1.0)
        else:
            max_ious = np.zeros(active_indices.size, dtype=np.float64)
            part_vis_top = np.ones(active_indices.size, dtype=np.float64)
            part_vis_bot = np.ones(active_indices.size, dtype=np.float64)

        candidates: list[KeyframeCandidate] = []
        for pos, idx in enumerate(active_indices.tolist()):
            max_iou = float(max_ious[pos])
            if max_iou > cfg.max_overlap_iou:
                continue

            part_vis = (float(part_vis_top[pos]), float(part_vis_bot[pos]))
            if max(part_vis) < cfg.occlusion_threshold:
                continue

            track_id, class_label, box = items[idx]
            area = float(area_arr[idx])
            w = float(w_arr[idx])
            h = float(h_arr[idx])
            x1, _, x2, y2 = box
            area_ref = cfg.area_ref_by_class.get(class_label, cfg.default_area_ref)
            area_score = min(1.0, area / max(1.0, area_ref))
            vis_score = 0.5 * (part_vis[0] + part_vis[1])
            occ_penalty = max(0.0, 1.0 - max_iou)
            aspect = w / max(1e-6, h)
            state = self._states.get(track_id)

            roi_id: str | None = None
            if cfg.exit_rois:
                foot = (0.5 * (x1 + x2), y2)
                for rid, poly in cfg.exit_rois:
                    if _point_in_poly(foot, poly):
                        roi_id = rid
                        break

            # Evaluate cheap triggers before paying crop + Laplacian cost.
            if state is not None and roi_id is None:
                aspect_triggered = (
                    abs(aspect - state.last_aspect) / max(1e-6, state.last_aspect)
                    >= cfg.aspect_shift_ratio
                )
                refresh_triggered = (
                    frame_idx - state.last_frame_idx
                ) >= cfg.refresh_interval_frames
                max_possible_quality = float(
                    0.35 * area_score + 0.30 * 1.0 + 0.25 * vis_score + 0.10 * occ_penalty
                )
                if (
                    not aspect_triggered
                    and not refresh_triggered
                    and max_possible_quality < state.best_quality + 0.08
                ):
                    continue

            sharpness = (
                float(sharpness_overrides[track_id])
                if sharpness_overrides is not None and track_id in sharpness_overrides
                else _crop_sharpness(frame_bgr, box, max_side=cfg.sharpness_max_side)
            )
            if sharpness < cfg.min_sharpness:
                continue

            sharp_score = min(1.0, sharpness / max(1.0, cfg.min_sharpness * 4.0))
            quality = float(
                0.35 * area_score + 0.30 * sharp_score + 0.25 * vis_score + 0.10 * occ_penalty
            )

            reason: str | None = None
            if state is None:
                reason = "initial"
            elif roi_id is not None:
                reason = "exit_roi"
            elif quality >= state.best_quality + 0.08:
                reason = "quality_improve"
            elif (
                abs(aspect - state.last_aspect) / max(1e-6, state.last_aspect)
                >= cfg.aspect_shift_ratio
            ):
                reason = "aspect_shift"
            elif (frame_idx - state.last_frame_idx) >= cfg.refresh_interval_frames:
                reason = "periodic_refresh"

            if reason is None:
                continue

            candidates.append(
                KeyframeCandidate(
                    track_id=track_id,
                    class_label=class_label,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    xyxy=box,
                    quality=quality,
                    reason=reason,
                    part_vis=part_vis,
                    roi_id=roi_id,
                )
            )
        return candidates

    def select(
        self,
        frame_bgr: np.ndarray,
        items: Sequence[tuple[int, str, tuple[float, float, float, float]]],
        *,
        frame_idx: int,
        ts_ms: int,
        auto_commit: bool = True,
        extra_boxes: Sequence[tuple[float, float, float, float]] | None = None,
        sharpness_overrides: Mapping[int, float] | None = None,
    ) -> list[KeyframeCandidate]:
        """Single-phase P2 helper evaluating and optionally auto-committing keyframes."""
        selected = self.evaluate(
            frame_bgr,
            items,
            frame_idx=frame_idx,
            ts_ms=ts_ms,
            extra_boxes=extra_boxes,
            sharpness_overrides=sharpness_overrides,
        )
        if auto_commit:
            for cand in selected:
                w = max(1e-6, cand.xyxy[2] - cand.xyxy[0])
                h = max(1e-6, cand.xyxy[3] - cand.xyxy[1])
                self.commit_keyframe(
                    cand.track_id,
                    cand.frame_idx,
                    quality=cand.quality,
                    aspect=w / h,
                )
        return selected
