"""Taxonomy-agnostic UnifiedTracker (Pure Python + auto/Rust backend)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.tracking.cbiou import (
    compute_biou_matrix,
    compute_iomin_matrix,
    compute_iou_matrix,
    linear_match,
)
from cv_edge_sdk.tracking.kalman_nsa import (
    KalmanConfig,
    KalmanState,
    initiate_kalman,
    predict_kalman,
    state_to_xyxy,
    update_kalman,
    warp_kalman_state,
)
from cv_edge_sdk.tracking.types import (
    ClosedTrackRecord,
    RawDetection,
    TrackOutput,
    validate_detections,
)


class UnifiedTrackerConfig(BaseModel):
    """Unified single-camera tracker config supporting P1 CMC and P2 Perspective profiles."""

    model_config = ConfigDict(extra="forbid")

    high_conf: float = Field(default=0.45, ge=0.0, le=1.0)
    conf_low: float = Field(default=0.15, ge=0.0, le=1.0)
    activation_thres: float = Field(default=0.45, ge=0.0, le=1.0)
    min_consecutive_frames: int = Field(default=2, ge=1)
    instant_confirm_conf: float = Field(default=0.75, ge=0.0, le=1.0)
    fast_confirm_conf: float = Field(default=0.70, ge=0.0, le=1.0)
    tentative_max_miss: int = Field(default=2, ge=0)
    tentative_iou_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    stage3_max_tsu: int = Field(default=12, ge=0)
    lost_track_buffer_frames: int = Field(default=30, ge=0)
    frame_rate: float = Field(default=25.0, gt=0.0)
    buffer_seconds: float | None = Field(default=None, ge=0.0)

    beta_1: float = Field(default=0.15, ge=0.0)
    b_base: float = Field(default=0.25, ge=0.0)
    min_biou_s1: float = Field(default=0.25, ge=0.0, le=1.0)
    min_biou_s2: float = Field(default=0.15, ge=0.0, le=1.0)
    min_biou_s3: float = Field(default=0.10, ge=0.0, le=1.0)
    occlusion_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)

    kalman: KalmanConfig = Field(default_factory=KalmanConfig)

    # Behavioral switches distinguishing P1 and P2 profiles
    allocate_id_on_confirm: bool = False
    enable_stage3_ext: bool = True
    enable_stage4_low: bool = True
    enable_class_voting: bool = True
    enable_dup_suppression: bool = True
    enable_spawn_guard: bool = True
    clip_to_frame: bool = True
    emit_coasting_on_predict_only: bool = True
    degenerate_box_policy: Literal["skip", "raise"] = "skip"

    # Perspective & OC-SORT / ORU
    perspective_enabled: bool = False
    y_horizon: float = 0.0
    y_near: float = 1080.0
    ocm_weight: float = Field(default=0.0, ge=0.0)
    lost_vel_damping: float = Field(default=0.85, ge=0.0, le=1.0)
    enable_oru: bool = False
    direction_gate_enabled: bool = False
    min_direction_speed_px: float = Field(default=2.0, ge=0.0)
    cos_thres: float = Field(default=-0.5, ge=-1.0, le=1.0)

    # Cross-class & guards (taxonomy-agnostic)
    cross_class_matching: bool = False
    cross_class_min_biou: float = Field(default=0.45, ge=0.0, le=1.0)
    class_compat_groups: dict[int, int] | None = None
    size_ratio_max: float | None = Field(default=None, gt=1.0)
    spawn_overlap_iou_max: float = Field(default=0.65, ge=0.0, le=1.0)
    dup_track_iou_thres: float = Field(default=0.70, ge=0.0, le=1.0)
    dup_track_nested_iou: float = Field(default=0.45, ge=0.0, le=1.0)
    dup_track_nested_iomin: float = Field(default=0.85, ge=0.0, le=1.0)

    @property
    def effective_lost_buffer(self) -> int:
        if self.buffer_seconds is not None:
            return max(0, int(round(self.buffer_seconds * self.frame_rate)))
        return self.lost_track_buffer_frames

    @classmethod
    def p1_cmc_preset(cls, **overrides: Any) -> UnifiedTrackerConfig:
        """Preset matching P1 (`edge-mtmc-tracker`) CMC + C-BIoU + NSA behavior."""
        defaults: dict[str, Any] = {
            "allocate_id_on_confirm": True,
            "enable_stage3_ext": False,
            "enable_stage4_low": False,
            "enable_class_voting": False,
            "enable_dup_suppression": False,
            "enable_spawn_guard": False,
            "clip_to_frame": False,
            "emit_coasting_on_predict_only": False,
            "perspective_enabled": False,
            "enable_oru": False,
            "direction_gate_enabled": False,
            "cross_class_matching": False,
            "ocm_weight": 0.0,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def p2_perspective_preset(cls, **overrides: Any) -> UnifiedTrackerConfig:
        """Preset matching P2 (`smart-traffic-vn`) Perspective + OC-SORT/ORU behavior."""
        defaults: dict[str, Any] = {
            "allocate_id_on_confirm": False,
            "enable_stage3_ext": True,
            "enable_stage4_low": True,
            "enable_class_voting": True,
            "enable_dup_suppression": True,
            "enable_spawn_guard": True,
            "clip_to_frame": True,
            "emit_coasting_on_predict_only": True,
            "perspective_enabled": True,
            "enable_oru": True,
            "direction_gate_enabled": True,
            "ocm_weight": 0.15,
            "cross_class_matching": True,
            "size_ratio_max": 3.0,
        }
        defaults.update(overrides)
        return cls(**defaults)


@dataclass(slots=True)
class _Tracklet:
    internal_id: int
    track_id: int | None
    state: KalmanState
    xyxy: tuple[float, float, float, float]
    conf: float
    class_id: int
    confirmed: bool
    hits: int
    age_frames: int
    time_since_update: int
    start_ts_ms: int
    last_ts_ms: int
    last_obs_xyxy: tuple[float, float, float, float]
    last_obs_frame: int
    class_votes: dict[int, float] = field(default_factory=dict)


def _perspective_scale(yc: float, cfg: UnifiedTrackerConfig) -> float:
    if not cfg.perspective_enabled:
        return 1.0
    denom = max(1.0, cfg.y_near - cfg.y_horizon)
    t = min(1.0, max(0.0, (yc - cfg.y_horizon) / denom))
    return 0.5 + 0.5 * t


def _clip_xyxy(
    xyxy: tuple[float, float, float, float],
    frame_wh: tuple[int, int] | None,
) -> tuple[float, float, float, float]:
    if frame_wh is None:
        return xyxy
    fw, fh = float(frame_wh[0]), float(frame_wh[1])
    x1 = min(fw, max(0.0, xyxy[0]))
    y1 = min(fh, max(0.0, xyxy[1]))
    x2 = min(fw, max(0.0, xyxy[2]))
    y2 = min(fh, max(0.0, xyxy[3]))
    if x2 <= x1:
        x2 = min(fw, x1 + 1e-3)
    if y2 <= y1:
        y2 = min(fh, y1 + 1e-3)
    return (x1, y1, x2, y2)


def _classes_compatible(
    cls_a: int,
    cls_b: int,
    cfg: UnifiedTrackerConfig,
) -> bool:
    if cls_a == cls_b:
        return True
    if not cfg.cross_class_matching:
        return False
    if cfg.class_compat_groups is None:
        return True
    ga = cfg.class_compat_groups.get(cls_a)
    gb = cfg.class_compat_groups.get(cls_b)
    return ga is not None and ga == gb


class PythonUnifiedTracker:
    """Deterministic pure-Python reference implementation of UnifiedTracker."""

    def __init__(
        self,
        config: UnifiedTrackerConfig | None = None,
        *,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self.config = config if config is not None else UnifiedTrackerConfig()
        self._registry = registry
        self._tracks: list[_Tracklet] = []
        self._closed: list[ClosedTrackRecord] = []
        self._next_track_id = 1
        self._next_internal_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._closed.clear()
        self._next_track_id = 1
        self._next_internal_id = 1

    def _allocate_id(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    def _next_internal(self) -> int:
        iid = self._next_internal_id
        self._next_internal_id += 1
        return iid

    def _apply_cmc_and_predict(
        self,
        affine_warp: np.ndarray | None,
        *,
        increment_tsu: bool,
    ) -> None:
        cfg = self.config
        if affine_warp is not None:
            for trk in self._tracks:
                mean_w, cov_w = warp_kalman_state(trk.state.mean, trk.state.cov, affine_warp)
                trk.state = KalmanState(mean=mean_w, cov=cov_w)
                trk.xyxy = state_to_xyxy(mean_w)

        for trk in self._tracks:
            trk.age_frames += 1
            if increment_tsu:
                trk.time_since_update += 1
            is_lost = trk.time_since_update > 1
            pred_cfg = cfg.kalman
            if is_lost and cfg.lost_vel_damping != cfg.kalman.coasting_velocity_damping:
                pred_cfg = cfg.kalman.model_copy(
                    update={"coasting_velocity_damping": cfg.lost_vel_damping}
                )
            trk.state = predict_kalman(trk.state, pred_cfg, is_lost=is_lost)
            trk.xyxy = state_to_xyxy(trk.state.mean)

    def _match_stage(
        self,
        trk_indices: list[int],
        det_indices: list[int],
        dets: list[RawDetection],
        base_beta: float,
        min_biou: float,
    ) -> list[tuple[int, int]]:
        if not trk_indices or not det_indices:
            return []
        cfg = self.config
        trk_boxes = [self._tracks[i].xyxy for i in trk_indices]
        det_boxes = [dets[j].xyxy for j in det_indices]

        if cfg.perspective_enabled:
            beta_a = [base_beta * _perspective_scale(0.5 * (b[1] + b[3]), cfg) for b in trk_boxes]
            beta_b = [base_beta * _perspective_scale(0.5 * (b[1] + b[3]), cfg) for b in det_boxes]
            biou = compute_biou_matrix(trk_boxes, det_boxes, beta_a=beta_a, beta_b=beta_b)
        else:
            biou = compute_biou_matrix(trk_boxes, det_boxes, beta=base_beta)

        n_t, n_d = len(trk_indices), len(det_indices)
        cost = np.full((n_t, n_d), 1e6, dtype=np.float64)

        for r, ti in enumerate(trk_indices):
            trk = self._tracks[ti]
            tx1, ty1, tx2, ty2 = trk.xyxy
            tw = max(1e-3, tx2 - tx1)
            th = max(1e-3, ty2 - ty1)
            t_area = tw * th
            vx = float(trk.state.mean[4])
            vy = float(trk.state.mean[5])
            speed = math.hypot(vx, vy)
            txc = 0.5 * (tx1 + tx2)
            tyc = 0.5 * (ty1 + ty2)

            for c, dj in enumerate(det_indices):
                det = dets[dj]
                if not _classes_compatible(trk.class_id, det.class_id, cfg):
                    continue
                req_biou = (
                    min_biou
                    if trk.class_id == det.class_id
                    else max(min_biou, cfg.cross_class_min_biou)
                )
                sim = float(biou[r, c])
                if sim < req_biou:
                    continue

                dx1, dy1, dx2, dy2 = det.xyxy
                d_area = max(1e-3, dx2 - dx1) * max(1e-3, dy2 - dy1)
                if cfg.size_ratio_max is not None:
                    ratio = max(t_area, d_area) / min(t_area, d_area)
                    if ratio > cfg.size_ratio_max:
                        continue

                dxc = 0.5 * (dx1 + dx2)
                dyc = 0.5 * (dy1 + dy2)
                disp_x = dxc - txc
                disp_y = dyc - tyc
                disp_norm = math.hypot(disp_x, disp_y)

                if (
                    cfg.direction_gate_enabled
                    and speed >= cfg.min_direction_speed_px
                    and disp_norm > 1e-6
                ):
                    cos_v = (vx * disp_x + vy * disp_y) / (speed * disp_norm)
                    if cos_v < cfg.cos_thres:
                        continue

                ocm_cost = 0.0
                if cfg.ocm_weight > 0.0 and speed > 1e-6 and disp_norm > 1e-6:
                    cos_v = (vx * disp_x + vy * disp_y) / (speed * disp_norm)
                    ocm_cost = cfg.ocm_weight * (1.0 - max(-1.0, min(1.0, cos_v)))

                cost[r, c] = (1.0 - sim) + ocm_cost

        pairs = linear_match(cost, max_cost=1.0 + 2.0 * cfg.ocm_weight)
        return [(trk_indices[r], det_indices[c]) for r, c in pairs]

    def _apply_match(
        self,
        trk_idx: int,
        det: RawDetection,
        frame_idx: int,
        ts_ms: int,
    ) -> None:
        cfg = self.config
        trk = self._tracks[trk_idx]

        # ORU: smooth coasted gap before measurement update
        if cfg.enable_oru and trk.time_since_update > 1:
            gap = frame_idx - trk.last_obs_frame
            if gap > 1:
                ox1, oy1, ox2, oy2 = trk.last_obs_xyxy
                dx1, dy1, dx2, dy2 = det.xyxy
                alpha = float(gap - 1) / float(gap)
                interp = (
                    ox1 + alpha * (dx1 - ox1),
                    oy1 + alpha * (dy1 - oy1),
                    ox2 + alpha * (dx2 - ox2),
                    oy2 + alpha * (dy2 - oy2),
                )
                trk.state = update_kalman(trk.state, interp, det.conf * 0.5, cfg.kalman)

        trk.state = update_kalman(trk.state, det.xyxy, det.conf, cfg.kalman)
        trk.xyxy = state_to_xyxy(trk.state.mean)
        trk.conf = det.conf
        trk.hits += 1
        trk.time_since_update = 0
        trk.last_ts_ms = ts_ms
        trk.last_obs_xyxy = det.xyxy
        trk.last_obs_frame = frame_idx

        if cfg.enable_class_voting:
            trk.class_votes[det.class_id] = trk.class_votes.get(det.class_id, 0.0) + det.conf
            best_cls = max(
                trk.class_votes.items(),
                key=lambda item: (item[1], -item[0]),
            )[0]
            trk.class_id = best_cls
        else:
            trk.class_id = det.class_id

        if not trk.confirmed and (
            trk.hits >= cfg.min_consecutive_frames or det.conf >= cfg.fast_confirm_conf
        ):
            trk.confirmed = True
            if trk.track_id is None:
                trk.track_id = self._allocate_id()

    def _suppress_duplicates(self) -> None:
        cfg = self.config
        if not cfg.enable_dup_suppression or len(self._tracks) < 2:
            return
        confirmed_indices = [i for i, t in enumerate(self._tracks) if t.confirmed]
        if len(confirmed_indices) < 2:
            return
        boxes = [self._tracks[i].xyxy for i in confirmed_indices]
        iou = compute_iou_matrix(boxes, boxes)
        iomin = compute_iomin_matrix(boxes, boxes)
        drop_set: set[int] = set()

        for a_pos in range(len(confirmed_indices)):
            ia = confirmed_indices[a_pos]
            if ia in drop_set:
                continue
            for b_pos in range(a_pos + 1, len(confirmed_indices)):
                ib = confirmed_indices[b_pos]
                if ib in drop_set:
                    continue
                ta = self._tracks[ia]
                tb = self._tracks[ib]
                if not _classes_compatible(ta.class_id, tb.class_id, cfg):
                    continue
                is_dup = (float(iou[a_pos, b_pos]) >= cfg.dup_track_iou_thres) or (
                    float(iou[a_pos, b_pos]) >= cfg.dup_track_nested_iou
                    and float(iomin[a_pos, b_pos]) >= cfg.dup_track_nested_iomin
                )
                if not is_dup:
                    continue
                # Keep older/higher-hits/lower-id track
                key_a = (ta.hits, -ta.time_since_update, -(ta.track_id or 0))
                key_b = (tb.hits, -tb.time_since_update, -(tb.track_id or 0))
                if key_a >= key_b:
                    drop_set.add(ib)
                else:
                    drop_set.add(ia)
                    break

        if drop_set:
            self._tracks = [t for idx, t in enumerate(self._tracks) if idx not in drop_set]

    def _prune_expired(self) -> None:
        cfg = self.config
        max_lost = cfg.effective_lost_buffer
        kept: list[_Tracklet] = []
        for trk in self._tracks:
            if not trk.confirmed and trk.time_since_update > cfg.tentative_max_miss:
                continue
            if trk.confirmed and trk.time_since_update > max_lost:
                if trk.track_id is not None:
                    self._closed.append(
                        ClosedTrackRecord(
                            track_id=trk.track_id,
                            class_id=trk.class_id,
                            start_ts_ms=trk.start_ts_ms,
                            end_ts_ms=trk.last_ts_ms,
                            total_frames=trk.age_frames,
                        )
                    )
                continue
            kept.append(trk)
        self._tracks = kept

    def _build_outputs(
        self,
        frame_wh: tuple[int, int] | None,
        *,
        include_coasting: bool,
    ) -> list[TrackOutput]:
        cfg = self.config
        active_confirmed = [
            t
            for t in self._tracks
            if t.confirmed
            and t.track_id is not None
            and (include_coasting or t.time_since_update == 0)
        ]
        if not active_confirmed:
            return []

        clipped_boxes = [
            _clip_xyxy(t.xyxy, frame_wh) if cfg.clip_to_frame else t.xyxy for t in active_confirmed
        ]
        iou_mat = compute_iou_matrix(clipped_boxes, clipped_boxes)

        outputs: list[TrackOutput] = []
        for idx, trk in enumerate(active_confirmed):
            box = clipped_boxes[idx]
            occluded = False
            for j in range(len(active_confirmed)):
                if j != idx and float(iou_mat[idx, j]) >= cfg.occlusion_iou_threshold:
                    occluded = True
                    break
            foot_xy = (0.5 * (box[0] + box[2]), box[3])
            outputs.append(
                TrackOutput(
                    track_id=int(trk.track_id or 0),
                    xyxy=box,
                    conf=trk.conf,
                    class_id=trk.class_id,
                    age_frames=trk.age_frames,
                    time_since_update=trk.time_since_update,
                    hits=trk.hits,
                    foot_xy=foot_xy,
                    is_occluded=occluded,
                )
            )
        outputs.sort(key=lambda o: o.track_id)
        return outputs

    def update(
        self,
        detections: Sequence[RawDetection],
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        affine_warp: np.ndarray | None = None,
    ) -> list[TrackOutput]:
        """Update tracker state with detections from current frame."""
        cfg = self.config
        dets = validate_detections(
            detections,
            degenerate_box_policy=cfg.degenerate_box_policy,
            registry=self._registry,
        )
        self._apply_cmc_and_predict(affine_warp, increment_tsu=True)

        high_indices = [i for i, d in enumerate(dets) if d.conf >= cfg.high_conf]
        low_indices = [i for i, d in enumerate(dets) if cfg.conf_low <= d.conf < cfg.high_conf]
        used_dets: set[int] = set()
        matched_trks: set[int] = set()

        # Process confirmed tracks in deterministic track_id order
        confirmed_active = sorted(
            [i for i, t in enumerate(self._tracks) if t.confirmed and t.time_since_update == 1],
            key=lambda i: self._tracks[i].track_id or 0,
        )
        confirmed_lost = sorted(
            [i for i, t in enumerate(self._tracks) if t.confirmed and t.time_since_update > 1],
            key=lambda i: self._tracks[i].track_id or 0,
        )

        # Stage 1: confirmed active vs high_conf (beta_1)
        for ti, dj in self._match_stage(
            confirmed_active, high_indices, dets, cfg.beta_1, cfg.min_biou_s1
        ):
            self._apply_match(ti, dets[dj], frame_idx, ts_ms)
            matched_trks.add(ti)
            used_dets.add(dj)

        # Stage 2: unmatched confirmed active + confirmed lost vs remaining high (b_base)
        rem_high = [j for j in high_indices if j not in used_dets]
        stage2_trks = [i for i in confirmed_active if i not in matched_trks] + confirmed_lost
        for ti, dj in self._match_stage(stage2_trks, rem_high, dets, cfg.b_base, cfg.min_biou_s2):
            self._apply_match(ti, dets[dj], frame_idx, ts_ms)
            matched_trks.add(ti)
            used_dets.add(dj)

        # Stage 3: extended buffer lost tracks vs remaining high (2 * b_base)
        if cfg.enable_stage3_ext:
            rem_high = [j for j in high_indices if j not in used_dets]
            stage3_trks = [
                i
                for i in confirmed_lost
                if i not in matched_trks and self._tracks[i].time_since_update <= cfg.stage3_max_tsu
            ]
            for ti, dj in self._match_stage(
                stage3_trks, rem_high, dets, 2.0 * cfg.b_base, cfg.min_biou_s3
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)

        # Stage 4: unmatched confirmed tracks vs low-confidence detections (beta_1)
        if cfg.enable_stage4_low and low_indices:
            stage4_trks = [i for i in (confirmed_active + confirmed_lost) if i not in matched_trks]
            for ti, dj in self._match_stage(
                stage4_trks, low_indices, dets, cfg.beta_1, cfg.min_biou_s1
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)

        # Tentative matching against remaining high detections
        rem_high = [j for j in high_indices if j not in used_dets]
        tentative_trks = sorted(
            [i for i, t in enumerate(self._tracks) if not t.confirmed],
            key=lambda i: self._tracks[i].internal_id,
        )
        for ti, dj in self._match_stage(
            tentative_trks, rem_high, dets, 0.0, cfg.tentative_iou_threshold
        ):
            self._apply_match(ti, dets[dj], frame_idx, ts_ms)
            matched_trks.add(ti)
            used_dets.add(dj)

        # Spawn new tracks from remaining detections above activation_thres
        active_boxes_for_guard = [
            t.xyxy for t in self._tracks if t.confirmed and t.time_since_update == 0
        ]
        for dj in high_indices:
            if dj in used_dets:
                continue
            det = dets[dj]
            if det.conf < cfg.activation_thres:
                continue
            if cfg.enable_spawn_guard and active_boxes_for_guard:
                iou_guard = compute_iou_matrix([det.xyxy], active_boxes_for_guard)
                if float(np.max(iou_guard)) >= cfg.spawn_overlap_iou_max:
                    continue

            confirmed = det.conf >= cfg.instant_confirm_conf or cfg.min_consecutive_frames <= 1
            tid = self._allocate_id() if (confirmed or not cfg.allocate_id_on_confirm) else None
            state = initiate_kalman(det.xyxy, cfg.kalman)
            self._tracks.append(
                _Tracklet(
                    internal_id=self._next_internal(),
                    track_id=tid,
                    state=state,
                    xyxy=det.xyxy,
                    conf=det.conf,
                    class_id=det.class_id,
                    confirmed=confirmed,
                    hits=1,
                    age_frames=1,
                    time_since_update=0,
                    start_ts_ms=ts_ms,
                    last_ts_ms=ts_ms,
                    last_obs_xyxy=det.xyxy,
                    last_obs_frame=frame_idx,
                    class_votes={det.class_id: det.conf},
                )
            )
            if confirmed:
                active_boxes_for_guard.append(det.xyxy)

        self._suppress_duplicates()
        self._prune_expired()
        return self._build_outputs(frame_wh, include_coasting=False)

    def predict_only(
        self,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        *,
        is_stride_skip: bool = False,
        affine_warp: np.ndarray | None = None,
    ) -> list[TrackOutput]:
        """Advance tracks without detections (stride skip does not advance time_since_update)."""
        _ = frame_idx, ts_ms
        self._apply_cmc_and_predict(affine_warp, increment_tsu=not is_stride_skip)
        if not is_stride_skip:
            self._prune_expired()
        return self._build_outputs(
            frame_wh, include_coasting=self.config.emit_coasting_on_predict_only
        )

    def pop_closed_tracks(self) -> list[ClosedTrackRecord]:
        """Return and clear closed track records accumulated so far."""
        out = list(self._closed)
        self._closed.clear()
        return out

    def flush_closed(self) -> list[ClosedTrackRecord]:
        """Close all active confirmed tracks at stream end and return all closed records."""
        for trk in self._tracks:
            if trk.confirmed and trk.track_id is not None:
                self._closed.append(
                    ClosedTrackRecord(
                        track_id=trk.track_id,
                        class_id=trk.class_id,
                        start_ts_ms=trk.start_ts_ms,
                        end_ts_ms=trk.last_ts_ms,
                        total_frames=trk.age_frames,
                    )
                )
        self._tracks.clear()
        return self.pop_closed_tracks()


def _load_rust_tracker_cls() -> Any | None:
    try:
        import cv_edge_sdk_rs

        return getattr(cv_edge_sdk_rs, "PyRustUnifiedTracker", None)
    except ImportError:
        return None


class UnifiedTracker:
    """UnifiedTracker wrapper transparently selecting Rust PyO3 or Python fallback."""

    def __init__(
        self,
        config: UnifiedTrackerConfig | None = None,
        *,
        backend: Literal["auto", "rust", "python"] = "auto",
        registry: ErrorRegistry | None = None,
    ) -> None:
        self.config = config if config is not None else UnifiedTrackerConfig()
        self._registry = registry
        rust_cls = None if backend == "python" else _load_rust_tracker_cls()
        if backend == "rust" and rust_cls is None:
            raise ImportError(
                "cv_edge_sdk_rs is not installed; build crates/cv-edge-sdk-rs wheel first"
            )

        if rust_cls is not None:
            self._backend_name = "rust"
            self._impl: Any = rust_cls(self.config.model_dump())
        else:
            self._backend_name = "python"
            self._impl = PythonUnifiedTracker(self.config, registry=registry)

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def reset(self) -> None:
        self._impl.reset()

    def update(
        self,
        detections: Sequence[RawDetection],
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        affine_warp: np.ndarray | None = None,
    ) -> list[TrackOutput]:
        if self._backend_name == "python":
            return list(
                self._impl.update(
                    detections,
                    frame_idx,
                    ts_ms,
                    frame_wh=frame_wh,
                    affine_warp=affine_warp,
                )
            )
        raw_dets = [(d.xyxy, d.conf, d.class_id) for d in detections]
        warp_list = (
            np.asarray(affine_warp, dtype=np.float64).tolist() if affine_warp is not None else None
        )
        try:
            rows = self._impl.update(raw_dets, frame_idx, ts_ms, frame_wh, warp_list)
        except ValueError as exc:
            raise AppError("CV_TRACK_001", str(exc), registry=self._registry) from exc
        return [
            TrackOutput(
                track_id=int(r[0]),
                xyxy=tuple(float(v) for v in r[1]),  # type: ignore[arg-type]
                conf=float(r[2]),
                class_id=int(r[3]),
                age_frames=int(r[4]),
                time_since_update=int(r[5]),
                hits=int(r[6]),
                foot_xy=(float(r[7][0]), float(r[7][1])),
                is_occluded=bool(r[8]),
            )
            for r in rows
        ]

    def predict_only(
        self,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        *,
        is_stride_skip: bool = False,
        affine_warp: np.ndarray | None = None,
    ) -> list[TrackOutput]:
        if self._backend_name == "python":
            try:
                return list(
                    self._impl.predict_only(
                        frame_idx,
                        ts_ms,
                        frame_wh=frame_wh,
                        is_stride_skip=is_stride_skip,
                        affine_warp=affine_warp,
                    )
                )
            except ValueError as exc:
                raise AppError("CV_TRACK_001", str(exc), registry=self._registry) from exc
        warp_list = (
            np.asarray(affine_warp, dtype=np.float64).tolist() if affine_warp is not None else None
        )
        try:
            rows = self._impl.predict_only(frame_idx, ts_ms, frame_wh, is_stride_skip, warp_list)
        except ValueError as exc:
            raise AppError("CV_TRACK_001", str(exc), registry=self._registry) from exc
        return [
            TrackOutput(
                track_id=int(r[0]),
                xyxy=tuple(float(v) for v in r[1]),  # type: ignore[arg-type]
                conf=float(r[2]),
                class_id=int(r[3]),
                age_frames=int(r[4]),
                time_since_update=int(r[5]),
                hits=int(r[6]),
                foot_xy=(float(r[7][0]), float(r[7][1])),
                is_occluded=bool(r[8]),
            )
            for r in rows
        ]

    def pop_closed_tracks(self) -> list[ClosedTrackRecord]:
        if self._backend_name == "python":
            return list(self._impl.pop_closed_tracks())
        rows = self._impl.pop_closed_tracks()
        return [
            ClosedTrackRecord(
                track_id=int(r[0]),
                class_id=int(r[1]),
                start_ts_ms=int(r[2]),
                end_ts_ms=int(r[3]),
                total_frames=int(r[4]),
            )
            for r in rows
        ]

    def flush_closed(self) -> list[ClosedTrackRecord]:
        if self._backend_name == "python":
            return list(self._impl.flush_closed())
        rows = self._impl.flush_closed()
        return [
            ClosedTrackRecord(
                track_id=int(r[0]),
                class_id=int(r[1]),
                start_ts_ms=int(r[2]),
                end_ts_ms=int(r[3]),
                total_frames=int(r[4]),
            )
            for r in rows
        ]
