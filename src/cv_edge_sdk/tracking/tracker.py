"""Taxonomy-agnostic UnifiedTracker (Pure Python + auto/Rust backend)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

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

if TYPE_CHECKING:
    from cv_edge_sdk_rs import RustMultiCamEngine as RustMultiCamEngine

_UNRESOLVED_RUST_ENGINE = object()
_rust_multicam_engine_cache: Any = _UNRESOLVED_RUST_ENGINE


def _load_rust_multicam_engine() -> Any:
    global _rust_multicam_engine_cache
    if _rust_multicam_engine_cache is _UNRESOLVED_RUST_ENGINE:
        try:
            from cv_edge_sdk_rs import RustMultiCamEngine as _RustMultiCamEngine
        except ImportError:  # pragma: no cover - optional compiled Rust extension
            _rust_multicam_engine_cache = None
        else:
            _rust_multicam_engine_cache = _RustMultiCamEngine
    return _rust_multicam_engine_cache


def __getattr__(name: str) -> Any:
    if name == "RustMultiCamEngine":
        return _load_rust_multicam_engine()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class UnifiedTrackerConfig(BaseModel):
    """Unified single-camera tracker config supporting P1 CMC and P2 Perspective profiles."""

    model_config = ConfigDict(extra="forbid")

    high_conf: float = Field(default=0.45, ge=0.0, le=1.0)
    conf_low: float = Field(default=0.15, ge=0.0, le=1.0)
    activation_thres: float = Field(default=0.45, ge=0.0, le=1.0)
    min_consecutive_frames: int = Field(default=2, ge=1)
    instant_confirm_conf: float | None = Field(default=0.75, ge=0.0, le=1.0)
    fast_confirm_conf: float | None = Field(default=0.70, ge=0.0, le=1.0)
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
    compute_occlusion: bool = True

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
    perspective_mode: Literal["pixel_center", "norm_foot"] = "pixel_center"
    y_horizon: float = 0.0
    y_near: float = 1080.0
    ocm_weight: float = Field(default=0.0, ge=0.0)
    lost_vel_damping: float = Field(default=0.85, ge=0.0, le=1.0)
    lost_pos_vel_damping_min_tsu: int | None = Field(default=None, ge=0)
    enable_oru: bool = False
    oru_mode: Literal["single_half_conf", "obs_anchor_interp"] = "single_half_conf"
    oru_require_lost: bool = False
    direction_gate_enabled: bool = False
    direction_mode: Literal["kf_center", "obs_anchor"] = "kf_center"
    min_direction_speed_px: float = Field(default=2.0, ge=0.0)
    cos_thres: float = Field(default=-0.5, ge=-1.0, le=1.0)

    # Cross-class & guards (taxonomy-agnostic)
    biou_expand_mode: Literal["full", "half"] = "full"
    stage_order_mode: Literal["m1_unified", "p2_per_class_deferred"] = "m1_unified"
    cross_class_matching: bool = False
    cross_class_min_biou: float = Field(default=0.45, ge=0.0, le=1.0)
    class_compat_groups: dict[int, int] | None = None
    size_ratio_max: float | None = Field(default=None, ge=1.0)
    size_ratio_mode: Literal["area", "wh"] = "area"
    require_positive_biou: bool = False
    cmc_after_predict: bool = False
    stage4_low_include_lost: bool = True
    min_biou_low: float | None = Field(default=None, ge=0.0, le=1.0)
    tentative_beta: float | None = Field(default=None, ge=0.0)
    stage4_tentative_low_biou: float | None = Field(default=None, ge=0.0, le=1.0)
    occlusion_strict_gt: bool = False
    closed_track_confirmed_stats: bool = False
    min_lost_buffer_frames: int = Field(default=0, ge=0)
    per_class_order: bool = False
    clip_predicted_boxes: bool = False
    match_high_uses_activation_floor: bool = False
    class_vote_decay: float = Field(default=1.0, gt=0.0, le=1.0)
    dedup_before_spawn: bool = False
    dedup_active_only: bool = False
    dedup_rank_mode: Literal["hits_tsu_id", "hits_age_conf"] = "hits_tsu_id"
    spawn_nested_guard: bool = False
    spawn_overlap_iou_max: float = Field(default=0.65, ge=0.0, le=1.0)
    dup_track_iou_thres: float = Field(default=0.70, ge=0.0, le=1.0)
    dup_track_nested_iou: float = Field(default=0.45, ge=0.0, le=1.0)
    dup_track_nested_iomin: float = Field(default=0.85, ge=0.0, le=1.0)

    @property
    def effective_lost_buffer(self) -> int:
        base = (
            int(round(self.buffer_seconds * self.frame_rate))
            if self.buffer_seconds is not None
            else self.lost_track_buffer_frames
        )
        return max(self.min_lost_buffer_frames, base)

    @classmethod
    def p1_cmc_preset(cls, **overrides: Any) -> UnifiedTrackerConfig:
        """Preset matching P1 (`edge-mtmc-tracker`) CMC + C-BIoU + NSA behavior."""
        defaults: dict[str, Any] = {
            "high_conf": 0.45,
            "conf_low": 0.15,
            "activation_thres": 0.50,
            "min_consecutive_frames": 2,
            "instant_confirm_conf": None,
            "fast_confirm_conf": None,
            "tentative_max_miss": 0,
            "tentative_iou_threshold": 0.20,
            "beta_1": 0.25,
            "b_base": 0.425,
            "min_biou_s1": 0.25,
            "min_biou_s2": 0.15,
            "min_biou_low": 0.10,
            "tentative_beta": 0.25,
            "occlusion_iou_threshold": 0.50,
            "kalman": KalmanConfig(
                nsa_mode="inv_conf_var",
                damp_pos_velocity=False,
                min_box_size=1.0,
                init_pos_uses_qp=True,
            ),
            "allocate_id_on_confirm": True,
            "enable_stage3_ext": False,
            "enable_stage4_low": True,
            "stage4_low_include_lost": False,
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
            "size_ratio_mode": "wh",
            "require_positive_biou": True,
            "cmc_after_predict": True,
            "occlusion_strict_gt": True,
            "closed_track_confirmed_stats": True,
            "min_lost_buffer_frames": 1,
            "per_class_order": True,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def p2_perspective_preset(cls, **overrides: Any) -> UnifiedTrackerConfig:
        """Preset matching P2 (`smart-traffic-vn`) Perspective + OC-SORT/ORU behavior."""
        defaults: dict[str, Any] = {
            "high_conf": 0.45,
            "conf_low": 0.16,
            "activation_thres": 0.55,
            "min_consecutive_frames": 3,
            "instant_confirm_conf": 0.90,
            "fast_confirm_conf": 0.60,
            "tentative_max_miss": 1,
            "stage3_max_tsu": 5,
            "lost_track_buffer_frames": 60,
            "frame_rate": 30.0,
            "beta_1": 0.15,
            "b_base": 0.35,
            "min_biou_s1": 0.20,
            "min_biou_s2": 0.15,
            "min_biou_s3": 0.20,
            "kalman": KalmanConfig(
                nsa_mode="inv_conf_var",
                nsa_alpha_min=0.15,
                nsa_alpha_max=4.0,
                coasting_velocity_damping=0.5,
                damp_pos_velocity=False,
                min_box_size=1.0,
                init_pos_uses_qp=True,
            ),
            "allocate_id_on_confirm": False,
            "enable_stage3_ext": True,
            "enable_stage4_low": True,
            "enable_class_voting": True,
            "enable_dup_suppression": True,
            "enable_spawn_guard": True,
            "clip_to_frame": True,
            "emit_coasting_on_predict_only": True,
            "perspective_enabled": True,
            "perspective_mode": "norm_foot",
            "y_horizon": 0.15,
            "y_near": 0.95,
            "ocm_weight": 0.18,
            "lost_vel_damping": 0.90,
            "lost_pos_vel_damping_min_tsu": 3,
            "enable_oru": True,
            "oru_mode": "obs_anchor_interp",
            "direction_gate_enabled": True,
            "direction_mode": "obs_anchor",
            "min_direction_speed_px": 2.0,
            "cos_thres": -0.5,
            "biou_expand_mode": "half",
            "stage_order_mode": "p2_per_class_deferred",
            "cross_class_matching": True,
            "cross_class_min_biou": 0.25,
            "size_ratio_max": 2.5,
            "stage4_tentative_low_biou": 0.35,
            "clip_predicted_boxes": True,
            "match_high_uses_activation_floor": True,
            "class_vote_decay": 0.90,
            "dedup_before_spawn": True,
            "dedup_active_only": True,
            "dedup_rank_mode": "hits_age_conf",
            "spawn_nested_guard": True,
            "spawn_overlap_iou_max": 0.45,
            "dup_track_iou_thres": 0.50,
            "dup_track_nested_iou": 0.35,
            "dup_track_nested_iomin": 0.85,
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
    last_obs_state: KalmanState
    last_obs_xy: tuple[float, float]
    obs_history: list[tuple[int, float, float]]
    obs_vel_xy: tuple[float, float] = (0.0, 0.0)
    class_votes: dict[int, float] = field(default_factory=dict)
    confirmed_frames: int = 0


def _perspective_scale(yc: float, cfg: UnifiedTrackerConfig) -> float:
    if not cfg.perspective_enabled:
        return 1.0
    denom = max(1.0, cfg.y_near - cfg.y_horizon)
    t = min(1.0, max(0.0, (yc - cfg.y_horizon) / denom))
    return 0.5 + 0.5 * t


def _perspective_beta_for_box(
    box: tuple[float, float, float, float],
    base_beta: float,
    frame_wh: tuple[int, int] | None,
    cfg: UnifiedTrackerConfig,
) -> float:
    if not cfg.perspective_enabled:
        return base_beta
    if cfg.perspective_mode == "norm_foot":
        if frame_wh is None or frame_wh[1] <= 0 or cfg.y_near <= cfg.y_horizon:
            return base_beta
        y_norm = min(1.0, max(0.0, box[3] / float(frame_wh[1])))
        raw = (y_norm - cfg.y_horizon) / (cfg.y_near - cfg.y_horizon)
        scale = min(1.25, max(0.25, raw))
        return base_beta * (0.8 + 0.4 * scale)
    return base_beta * _perspective_scale(0.5 * (box[1] + box[3]), cfg)


def _clip_xyxy(
    xyxy: tuple[float, float, float, float],
    frame_wh: tuple[int, int] | None,
    *,
    min_size: float = 1e-3,
) -> tuple[float, float, float, float]:
    if frame_wh is None:
        return xyxy
    fw, fh = float(frame_wh[0]), float(frame_wh[1])
    x1 = min(fw, max(0.0, xyxy[0]))
    y1 = min(fh, max(0.0, xyxy[1]))
    x2 = min(fw, max(0.0, xyxy[2]))
    y2 = min(fh, max(0.0, xyxy[3]))
    if x2 <= x1:
        x2 = min(fw, x1 + min_size)
        if x2 <= x1:
            x1 = max(0.0, fw - min_size)
    if y2 <= y1:
        y2 = min(fh, y1 + min_size)
        if y2 <= y1:
            y1 = max(0.0, fh - min_size)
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

    @property
    def alive_track_count(self) -> int:
        return sum(1 for trk in self._tracks if trk.confirmed)

    @property
    def pending_track_count(self) -> int:
        return sum(1 for trk in self._tracks if not trk.confirmed)

    def _warp_all(self, affine_warp: np.ndarray | None) -> None:
        if affine_warp is None:
            return
        min_box = self.config.kalman.min_box_size
        for trk in self._tracks:
            mean_w, cov_w = warp_kalman_state(
                trk.state.mean, trk.state.cov, affine_warp, min_box_size=min_box
            )
            trk.state = KalmanState(mean=mean_w, cov=cov_w)
            trk.xyxy = state_to_xyxy(mean_w, min_box_size=min_box)

    def _predict_all(
        self,
        *,
        increment_tsu: bool,
        frame_wh: tuple[int, int] | None = None,
    ) -> None:
        cfg = self.config
        min_box = cfg.kalman.min_box_size
        for trk in self._tracks:
            if (
                cfg.lost_pos_vel_damping_min_tsu is not None
                and trk.time_since_update >= cfg.lost_pos_vel_damping_min_tsu
            ):
                trk.state.mean[4] *= cfg.lost_vel_damping
                trk.state.mean[5] *= cfg.lost_vel_damping
            trk.age_frames += 1
            if increment_tsu:
                trk.time_since_update += 1
            is_lost = trk.time_since_update > 1
            pred_cfg = cfg.kalman
            if (
                cfg.lost_pos_vel_damping_min_tsu is None
                and is_lost
                and cfg.lost_vel_damping != cfg.kalman.coasting_velocity_damping
            ):
                pred_cfg = cfg.kalman.model_copy(
                    update={"coasting_velocity_damping": cfg.lost_vel_damping}
                )
            trk.state = predict_kalman(trk.state, pred_cfg, is_lost=is_lost)
            box = state_to_xyxy(trk.state.mean, min_box_size=min_box)
            if cfg.clip_predicted_boxes and frame_wh is not None:
                box = _clip_xyxy(box, frame_wh, min_size=min_box)
            trk.xyxy = box

    def _apply_cmc_and_predict(
        self,
        affine_warp: np.ndarray | None,
        *,
        increment_tsu: bool,
        frame_wh: tuple[int, int] | None = None,
    ) -> None:
        if self.config.cmc_after_predict:
            self._predict_all(increment_tsu=increment_tsu, frame_wh=frame_wh)
            self._warp_all(affine_warp)
        else:
            self._warp_all(affine_warp)
            self._predict_all(increment_tsu=increment_tsu, frame_wh=frame_wh)

    def _match_stage(
        self,
        trk_indices: list[int],
        det_indices: list[int],
        dets: list[RawDetection],
        base_beta: float,
        min_biou: float,
        *,
        frame_wh: tuple[int, int] | None = None,
        use_perspective: bool = True,
        use_direction_gate: bool = True,
    ) -> list[tuple[int, int]]:
        if not trk_indices or not det_indices:
            return []
        cfg = self.config
        trk_boxes = [self._tracks[i].xyxy for i in trk_indices]
        det_boxes = [dets[j].xyxy for j in det_indices]

        if cfg.perspective_enabled and use_perspective:
            beta_a = [_perspective_beta_for_box(b, base_beta, frame_wh, cfg) for b in trk_boxes]
            beta_b = [_perspective_beta_for_box(b, base_beta, frame_wh, cfg) for b in det_boxes]
            biou = compute_biou_matrix(
                trk_boxes,
                det_boxes,
                beta_a=beta_a,
                beta_b=beta_b,
                expand_mode=cfg.biou_expand_mode,
            )
        else:
            biou = compute_biou_matrix(
                trk_boxes,
                det_boxes,
                beta=base_beta,
                expand_mode=cfg.biou_expand_mode,
            )

        n_t, n_d = len(trk_indices), len(det_indices)
        cost = np.full((n_t, n_d), 1e6, dtype=np.float64)

        for r, ti in enumerate(trk_indices):
            trk = self._tracks[ti]
            tx1, ty1, tx2, ty2 = trk.xyxy
            tw = max(1e-3, tx2 - tx1)
            th = max(1e-3, ty2 - ty1)
            t_area = tw * th
            if cfg.direction_mode == "obs_anchor":
                ovx, ovy = trk.obs_vel_xy
                obs_speed = math.hypot(ovx, ovy)
                if obs_speed >= cfg.min_direction_speed_px:
                    vx, vy, speed = ovx, ovy, obs_speed
                else:
                    vx = float(trk.state.mean[4])
                    vy = float(trk.state.mean[5])
                    speed = math.hypot(vx, vy)
                txc, tyc = trk.last_obs_xy
                w_trk = max(1.0, float(trk.state.mean[2]))
            else:
                vx = float(trk.state.mean[4])
                vy = float(trk.state.mean[5])
                speed = math.hypot(vx, vy)
                txc = 0.5 * (tx1 + tx2)
                tyc = 0.5 * (ty1 + ty2)
                w_trk = tw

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
                if cfg.require_positive_biou and sim <= 0.0:
                    continue
                if sim < req_biou:
                    continue

                dx1, dy1, dx2, dy2 = det.xyxy
                if cfg.size_ratio_max is not None:
                    if cfg.size_ratio_mode == "wh":
                        tw_s = max(1e-6, tx2 - tx1)
                        th_s = max(1e-6, ty2 - ty1)
                        dw_s = max(1e-6, dx2 - dx1)
                        dh_s = max(1e-6, dy2 - dy1)
                        w_ratio = max(tw_s / dw_s, dw_s / tw_s)
                        h_ratio = max(th_s / dh_s, dh_s / th_s)
                        if w_ratio > cfg.size_ratio_max or h_ratio > cfg.size_ratio_max:
                            continue
                    else:
                        d_area = max(1e-3, dx2 - dx1) * max(1e-3, dy2 - dy1)
                        ratio = max(t_area, d_area) / min(t_area, d_area)
                        if ratio > cfg.size_ratio_max:
                            continue

                dxc = 0.5 * (dx1 + dx2)
                dyc = 0.5 * (dy1 + dy2)
                disp_x = dxc - txc
                disp_y = dyc - tyc
                disp_norm = math.hypot(disp_x, disp_y)

                if cfg.direction_mode == "obs_anchor":
                    ocm_cost = 0.0
                    if (
                        use_direction_gate
                        and trk.hits >= cfg.min_consecutive_frames
                        and speed >= cfg.min_direction_speed_px
                        and disp_norm > 0.25 * w_trk
                    ):
                        cos_v = (vx * disp_x + vy * disp_y) / (speed * disp_norm)
                        hard_cos = min(cfg.cos_thres, -0.75)
                        if (
                            cfg.direction_gate_enabled
                            and disp_norm > 0.60 * w_trk
                            and speed >= 4.0
                            and cos_v < hard_cos
                        ):
                            continue
                        if cfg.ocm_weight > 0.0 and disp_norm > 0.35 * w_trk and cos_v < 0.0:
                            ocm_cost = cfg.ocm_weight * (-cos_v)
                else:
                    if (
                        use_direction_gate
                        and cfg.direction_gate_enabled
                        and speed >= cfg.min_direction_speed_px
                        and disp_norm > 1e-6
                    ):
                        cos_v = (vx * disp_x + vy * disp_y) / (speed * disp_norm)
                        if cos_v < cfg.cos_thres:
                            continue

                    ocm_cost = 0.0
                    if (
                        use_direction_gate
                        and cfg.ocm_weight > 0.0
                        and speed > 1e-6
                        and disp_norm > 1e-6
                    ):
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
        *,
        count_hit: bool = True,
    ) -> None:
        cfg = self.config
        trk = self._tracks[trk_idx]
        conf_val = (
            min(1.0, max(0.0, det.conf)) if cfg.kalman.nsa_mode == "inv_conf_var" else det.conf
        )

        # ORU: smooth coasted gap before measurement update
        was_lost = trk.time_since_update > 1
        gap = frame_idx - trk.last_obs_frame
        if (
            cfg.enable_oru
            and cfg.oru_mode == "obs_anchor_interp"
            and gap >= 2
            and (not cfg.oru_require_lost or was_lost)
        ):
            ox1, oy1, ox2, oy2 = trk.last_obs_xyxy
            dx1, dy1, dx2, dy2 = det.xyxy
            x0, y0 = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
            w0, h0 = max(1.0, ox2 - ox1), max(1.0, oy2 - oy1)
            mx, my = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
            mw, mh = max(1.0, dx2 - dx1), max(1.0, dy2 - dy1)
            st_oru = KalmanState(
                mean=trk.last_obs_state.mean.copy(),
                cov=trk.last_obs_state.cov.copy(),
            )
            inv_gap = 1.0 / float(gap)
            for step_k in range(1, gap):
                frac = float(step_k) * inv_gap
                st_oru = predict_kalman(st_oru, cfg.kalman, is_lost=False)
                cx_k = x0 + frac * (mx - x0)
                cy_k = y0 + frac * (my - y0)
                w_k = w0 + frac * (mw - w0)
                h_k = h0 + frac * (mh - h0)
                virt_box = (
                    cx_k - 0.5 * w_k,
                    cy_k - 0.5 * h_k,
                    cx_k + 0.5 * w_k,
                    cy_k + 0.5 * h_k,
                )
                st_oru = update_kalman(st_oru, virt_box, conf_val, cfg.kalman)
            st_oru = predict_kalman(st_oru, cfg.kalman, is_lost=False)
            trk.state = update_kalman(st_oru, det.xyxy, conf_val, cfg.kalman)
        else:
            if cfg.enable_oru and was_lost and gap > 1:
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
            trk.state = update_kalman(trk.state, det.xyxy, conf_val, cfg.kalman)

        trk.xyxy = state_to_xyxy(trk.state.mean, min_box_size=cfg.kalman.min_box_size)
        trk.conf = conf_val
        if count_hit:
            trk.hits += 1
        trk.time_since_update = 0
        trk.last_obs_xyxy = det.xyxy
        trk.last_obs_frame = frame_idx
        trk.last_obs_state = KalmanState(
            mean=trk.state.mean.copy(),
            cov=trk.state.cov.copy(),
        )
        nx = 0.5 * (det.xyxy[0] + det.xyxy[2])
        ny = 0.5 * (det.xyxy[1] + det.xyxy[3])
        trk.last_obs_xy = (nx, ny)
        trk.obs_history.append((frame_idx, nx, ny))
        if len(trk.obs_history) > 3:
            del trk.obs_history[0]
        ref_f, ox, oy = trk.obs_history[0]
        dt = max(1, frame_idx - ref_f)
        trk.obs_vel_xy = ((nx - ox) / float(dt), (ny - oy) / float(dt))

        if cfg.enable_class_voting:
            if cfg.class_vote_decay < 1.0:
                for k in list(trk.class_votes):
                    trk.class_votes[k] *= cfg.class_vote_decay
            trk.class_votes[det.class_id] = trk.class_votes.get(det.class_id, 0.0) + conf_val
            if cfg.class_vote_decay < 1.0:
                best_cls = trk.class_id
                best_score = trk.class_votes.get(best_cls, 0.0)
                for cid, score in sorted(trk.class_votes.items()):
                    if score > best_score + 1e-12:
                        best_score = score
                        best_cls = cid
                trk.class_id = best_cls
            else:
                best_cls = max(
                    trk.class_votes.items(),
                    key=lambda item: (item[1], -item[0]),
                )[0]
                trk.class_id = best_cls
        else:
            trk.class_id = det.class_id

        fast_hit = cfg.fast_confirm_conf is not None and det.conf >= cfg.fast_confirm_conf
        if count_hit and not trk.confirmed and (trk.hits >= cfg.min_consecutive_frames or fast_hit):
            trk.confirmed = True
            if trk.track_id is None:
                trk.track_id = self._allocate_id()
            if cfg.closed_track_confirmed_stats:
                trk.start_ts_ms = ts_ms
                trk.last_ts_ms = ts_ms
                trk.confirmed_frames = 1
            else:
                trk.last_ts_ms = ts_ms
                trk.confirmed_frames += 1
        else:
            if trk.confirmed:
                trk.confirmed_frames += 1
            trk.last_ts_ms = (
                max(trk.last_ts_ms, ts_ms) if cfg.closed_track_confirmed_stats else ts_ms
            )

    def _suppress_duplicates(self, *, frame_wh: tuple[int, int] | None = None) -> None:
        cfg = self.config
        if not cfg.enable_dup_suppression or len(self._tracks) < 2:
            return
        confirmed_indices = [
            i
            for i, t in enumerate(self._tracks)
            if t.confirmed and (not cfg.dedup_active_only or t.time_since_update == 0)
        ]
        if len(confirmed_indices) < 2:
            return
        if cfg.dedup_rank_mode == "hits_age_conf":
            confirmed_indices.sort(
                key=lambda i: (
                    self._tracks[i].hits,
                    self._tracks[i].age_frames,
                    self._tracks[i].conf,
                ),
                reverse=True,
            )
            boxes = [
                _clip_xyxy(self._tracks[i].xyxy, frame_wh, min_size=cfg.kalman.min_box_size)
                if cfg.clip_predicted_boxes
                else self._tracks[i].xyxy
                for i in confirmed_indices
            ]
        else:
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
                if cfg.dedup_rank_mode == "hits_age_conf":
                    drop_set.add(ib)
                else:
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
                            total_frames=(
                                trk.confirmed_frames
                                if cfg.closed_track_confirmed_stats
                                else trk.age_frames
                            ),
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

        min_sz = cfg.kalman.min_box_size if cfg.clip_predicted_boxes else 1e-3
        clipped_boxes = [
            _clip_xyxy(t.xyxy, frame_wh, min_size=min_sz) if cfg.clip_to_frame else t.xyxy
            for t in active_confirmed
        ]
        iou_mat = (
            compute_iou_matrix(clipped_boxes, clipped_boxes) if cfg.compute_occlusion else None
        )

        outputs: list[TrackOutput] = []
        for idx, trk in enumerate(active_confirmed):
            box = clipped_boxes[idx]
            occluded = False
            if iou_mat is not None:
                for j in range(len(active_confirmed)):
                    if j != idx:
                        val = float(iou_mat[idx, j])
                        if (
                            val > cfg.occlusion_iou_threshold
                            if cfg.occlusion_strict_gt
                            else val >= cfg.occlusion_iou_threshold
                        ):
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
        if not (cfg.per_class_order and not cfg.cross_class_matching):
            outputs.sort(key=lambda o: o.track_id)
        return outputs

    def _spawn_tracklet(self, det: RawDetection, frame_idx: int, ts_ms: int) -> _Tracklet:
        cfg = self.config
        confirmed = (
            cfg.instant_confirm_conf is not None and det.conf >= cfg.instant_confirm_conf
        ) or cfg.min_consecutive_frames <= 1
        tid = self._allocate_id() if (confirmed or not cfg.allocate_id_on_confirm) else None
        state = initiate_kalman(det.xyxy, cfg.kalman)
        conf_val = (
            min(1.0, max(0.0, det.conf)) if cfg.kalman.nsa_mode == "inv_conf_var" else det.conf
        )
        obs_xy = (0.5 * (det.xyxy[0] + det.xyxy[2]), 0.5 * (det.xyxy[1] + det.xyxy[3]))
        return _Tracklet(
            internal_id=self._next_internal(),
            track_id=tid,
            state=state,
            xyxy=state_to_xyxy(state.mean, min_box_size=cfg.kalman.min_box_size),
            conf=conf_val,
            class_id=det.class_id,
            confirmed=confirmed,
            hits=1,
            age_frames=1,
            time_since_update=0,
            start_ts_ms=ts_ms,
            last_ts_ms=ts_ms,
            last_obs_xyxy=det.xyxy,
            last_obs_frame=frame_idx,
            last_obs_state=KalmanState(mean=state.mean.copy(), cov=state.cov.copy()),
            last_obs_xy=obs_xy,
            obs_history=[(frame_idx, obs_xy[0], obs_xy[1])],
            class_votes={det.class_id: conf_val},
            confirmed_frames=1 if confirmed else 0,
        )

    def _spawn_blocked_by_guard(
        self,
        det: RawDetection,
        guard_entries: list[tuple[tuple[float, float, float, float], int]],
    ) -> bool:
        cfg = self.config
        if not cfg.enable_spawn_guard or not guard_entries:
            return False
        boxes = [b for b, c in guard_entries if _classes_compatible(det.class_id, c, cfg)]
        if not boxes:
            return False
        iou_guard = compute_iou_matrix([det.xyxy], boxes)
        if float(np.max(iou_guard)) >= cfg.spawn_overlap_iou_max:
            return True
        if cfg.spawn_nested_guard:
            iomin_guard = compute_iomin_matrix([det.xyxy], boxes)
            for idx in range(len(boxes)):
                if float(iou_guard[0, idx]) >= 0.35 and float(iomin_guard[0, idx]) >= 0.80:
                    return True
        return False

    def _update_p2_per_class_deferred(
        self,
        dets: list[RawDetection],
        high_indices: list[int],
        low_indices: list[int],
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None,
    ) -> None:
        cfg = self.config
        cids = sorted({t.class_id for t in self._tracks} | {d.class_id for d in dets})
        matched_trks: set[int] = set()
        used_dets: set[int] = set()
        unmatched_confirmed_all: list[int] = []
        unmatched_high_dets_all: list[int] = []

        for cid in cids:
            cls_trks = [i for i, t in enumerate(self._tracks) if t.class_id == cid]
            cls_high = [j for j in high_indices if dets[j].class_id == cid]
            cls_low = [j for j in low_indices if dets[j].class_id == cid]

            confirmed_active = [
                i
                for i in cls_trks
                if self._tracks[i].confirmed and self._tracks[i].time_since_update == 1
            ]
            confirmed_lost = [
                i
                for i in cls_trks
                if self._tracks[i].confirmed and self._tracks[i].time_since_update > 1
            ]
            tentative_trks = [i for i in cls_trks if not self._tracks[i].confirmed]

            # Stage 1: tight high-conf matching on active confirmed tracks (flat beta_1)
            for ti, dj in self._match_stage(
                confirmed_active,
                cls_high,
                dets,
                cfg.beta_1,
                cfg.min_biou_s1,
                frame_wh=frame_wh,
                use_perspective=False,
                use_direction_gate=False,
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)

            # Stage 2: fast-motion & lost recovery (perspective b_base + direction gate)
            rem_high = [j for j in cls_high if j not in used_dets]
            s2_tracks = [i for i in confirmed_active if i not in matched_trks] + confirmed_lost
            for ti, dj in self._match_stage(
                s2_tracks,
                rem_high,
                dets,
                cfg.b_base,
                cfg.min_biou_s2,
                frame_wh=frame_wh,
                use_perspective=True,
                use_direction_gate=True,
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)

            # Stage 3a (tsu <= 2) & Stage 3a-ext (2 < tsu <= stage3_max_tsu) against low_dets
            rem_s2_trks = [i for i in s2_tracks if i not in matched_trks]
            s3_recent = [i for i in rem_s2_trks if self._tracks[i].time_since_update <= 2]
            s3_ext = [
                i
                for i in rem_s2_trks
                if 2 < self._tracks[i].time_since_update <= cfg.stage3_max_tsu
            ]
            still_lost = [
                i for i in rem_s2_trks if self._tracks[i].time_since_update > cfg.stage3_max_tsu
            ]

            if cfg.enable_stage4_low and s3_recent and cls_low:
                for ti, dj in self._match_stage(
                    s3_recent,
                    cls_low,
                    dets,
                    cfg.b_base,
                    cfg.min_biou_s3,
                    frame_wh=frame_wh,
                    use_perspective=True,
                    use_direction_gate=True,
                ):
                    self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                    matched_trks.add(ti)
                    used_dets.add(dj)

            rem_low = [j for j in cls_low if j not in used_dets]
            if cfg.enable_stage3_ext and cfg.enable_stage4_low and s3_ext and rem_low:
                for ti, dj in self._match_stage(
                    s3_ext,
                    rem_low,
                    dets,
                    cfg.b_base,
                    max(cfg.min_biou_s3, 0.25),
                    frame_wh=frame_wh,
                    use_perspective=True,
                    use_direction_gate=True,
                ):
                    self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                    matched_trks.add(ti)
                    used_dets.add(dj)

            unmatched_confirmed_all.extend(i for i in s3_recent if i not in matched_trks)
            unmatched_confirmed_all.extend(i for i in s3_ext if i not in matched_trks)
            unmatched_confirmed_all.extend(still_lost)

            # Stage 4: tentative vs remaining high detections (flat beta_1, min_biou_s1)
            rem_high = [j for j in cls_high if j not in used_dets]
            for ti, dj in self._match_stage(
                tentative_trks,
                rem_high,
                dets,
                cfg.beta_1,
                cfg.min_biou_s1,
                frame_wh=frame_wh,
                use_perspective=False,
                use_direction_gate=False,
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)

            # Stage 4b: remaining tentative vs remaining low detections (count_hit=False)
            rem_tent = [i for i in tentative_trks if i not in matched_trks]
            rem_low = [j for j in cls_low if j not in used_dets]
            if cfg.stage4_tentative_low_biou is not None and rem_tent and rem_low:
                for ti, dj in self._match_stage(
                    rem_tent,
                    rem_low,
                    dets,
                    cfg.beta_1,
                    max(cfg.min_biou_s3, cfg.stage4_tentative_low_biou),
                    frame_wh=frame_wh,
                    use_perspective=False,
                    use_direction_gate=False,
                ):
                    self._apply_match(ti, dets[dj], frame_idx, ts_ms, count_hit=False)
                    matched_trks.add(ti)
                    used_dets.add(dj)

            unmatched_high_dets_all.extend(j for j in cls_high if j not in used_dets)

        # Stage 3b: deferred cross-class compatible recovery
        if cfg.cross_class_matching and unmatched_confirmed_all and unmatched_high_dets_all:
            for ti, dj in self._match_stage(
                unmatched_confirmed_all,
                unmatched_high_dets_all,
                dets,
                cfg.b_base,
                max(cfg.min_biou_s2, cfg.cross_class_min_biou),
                frame_wh=frame_wh,
                use_perspective=True,
                use_direction_gate=True,
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)

        self._prune_expired()
        self._suppress_duplicates(frame_wh=frame_wh)

        guard_entries = [
            (
                _clip_xyxy(t.xyxy, frame_wh, min_size=cfg.kalman.min_box_size)
                if cfg.clip_predicted_boxes
                else t.xyxy,
                t.class_id,
            )
            for t in self._tracks
            if t.confirmed and t.time_since_update == 0
        ]
        for dj in unmatched_high_dets_all:
            if dj in used_dets:
                continue
            det = dets[dj]
            if det.conf < cfg.activation_thres:
                continue
            if self._spawn_blocked_by_guard(det, guard_entries):
                continue
            spawned = self._spawn_tracklet(det, frame_idx, ts_ms)
            self._tracks.append(spawned)
            guard_entries.append((det.xyxy, det.class_id))

    def _update_per_class(
        self,
        dets: list[RawDetection],
        high_indices: list[int],
        low_indices: list[int],
        frame_idx: int,
        ts_ms: int,
    ) -> None:
        cfg = self.config
        s4_min_biou = cfg.min_biou_low if cfg.min_biou_low is not None else cfg.min_biou_s1
        tent_beta = cfg.tentative_beta if cfg.tentative_beta is not None else 0.0
        cids = sorted({t.class_id for t in self._tracks} | {d.class_id for d in dets})
        ordered_tracks: list[_Tracklet] = []

        for cid in cids:
            cls_trks = [i for i, t in enumerate(self._tracks) if t.class_id == cid]
            cls_high = [j for j in high_indices if dets[j].class_id == cid]
            cls_low = [j for j in low_indices if dets[j].class_id == cid]

            confirmed_active = [
                i
                for i in cls_trks
                if self._tracks[i].confirmed and self._tracks[i].time_since_update == 1
            ]
            confirmed_lost = [
                i
                for i in cls_trks
                if self._tracks[i].confirmed and self._tracks[i].time_since_update > 1
            ]
            tentative_trks = [i for i in cls_trks if not self._tracks[i].confirmed]

            matched_trks: set[int] = set()
            used_dets: set[int] = set()
            matched_order: list[int] = []

            for ti, dj in self._match_stage(
                confirmed_active, cls_high, dets, cfg.beta_1, cfg.min_biou_s1
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)
                matched_order.append(ti)

            rem_high = [j for j in cls_high if j not in used_dets]
            stage2_trks = [i for i in confirmed_active if i not in matched_trks] + confirmed_lost
            for ti, dj in self._match_stage(
                stage2_trks, rem_high, dets, cfg.b_base, cfg.min_biou_s2
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)
                matched_order.append(ti)

            if cfg.enable_stage3_ext:
                rem_high = [j for j in cls_high if j not in used_dets]
                stage3_trks = [
                    i
                    for i in confirmed_lost
                    if i not in matched_trks
                    and self._tracks[i].time_since_update <= cfg.stage3_max_tsu
                ]
                for ti, dj in self._match_stage(
                    stage3_trks, rem_high, dets, 2.0 * cfg.b_base, cfg.min_biou_s3
                ):
                    self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                    matched_trks.add(ti)
                    used_dets.add(dj)
                    matched_order.append(ti)

            if cfg.enable_stage4_low and cls_low:
                stage4_pool = (
                    confirmed_active + confirmed_lost
                    if cfg.stage4_low_include_lost
                    else confirmed_active
                )
                stage4_trks = [i for i in stage4_pool if i not in matched_trks]
                for ti, dj in self._match_stage(
                    stage4_trks, cls_low, dets, cfg.beta_1, s4_min_biou
                ):
                    self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                    matched_trks.add(ti)
                    used_dets.add(dj)
                    matched_order.append(ti)

            rem_high = [j for j in cls_high if j not in used_dets]
            for ti, dj in self._match_stage(
                tentative_trks, rem_high, dets, tent_beta, cfg.tentative_iou_threshold
            ):
                self._apply_match(ti, dets[dj], frame_idx, ts_ms)
                matched_trks.add(ti)
                used_dets.add(dj)
                matched_order.append(ti)

            cls_surviving = [self._tracks[ti] for ti in matched_order]
            for ti in confirmed_active + confirmed_lost + tentative_trks:
                if ti not in matched_trks:
                    cls_surviving.append(self._tracks[ti])

            active_boxes_for_guard = [
                t.xyxy for t in cls_surviving if t.confirmed and t.time_since_update == 0
            ]
            for dj in cls_high:
                if dj in used_dets:
                    continue
                det = dets[dj]
                if det.conf < cfg.activation_thres:
                    continue
                if cfg.enable_spawn_guard and active_boxes_for_guard:
                    iou_guard = compute_iou_matrix([det.xyxy], active_boxes_for_guard)
                    if float(np.max(iou_guard)) >= cfg.spawn_overlap_iou_max:
                        continue
                spawned = self._spawn_tracklet(det, frame_idx, ts_ms)
                cls_surviving.append(spawned)
                if spawned.confirmed:
                    active_boxes_for_guard.append(det.xyxy)

            ordered_tracks.extend(cls_surviving)

        self._tracks = ordered_tracks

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
        self._apply_cmc_and_predict(affine_warp, increment_tsu=True, frame_wh=frame_wh)

        high_floor = (
            min(cfg.high_conf, cfg.activation_thres)
            if cfg.match_high_uses_activation_floor
            else cfg.high_conf
        )
        high_indices = [i for i, d in enumerate(dets) if d.conf >= high_floor]
        low_indices = [i for i, d in enumerate(dets) if cfg.conf_low <= d.conf < high_floor]

        if cfg.stage_order_mode == "p2_per_class_deferred":
            self._update_p2_per_class_deferred(
                dets, high_indices, low_indices, frame_idx, ts_ms, frame_wh
            )
            return self._build_outputs(frame_wh, include_coasting=False)

        if cfg.per_class_order and not cfg.cross_class_matching:
            self._update_per_class(dets, high_indices, low_indices, frame_idx, ts_ms)
            self._suppress_duplicates(frame_wh=frame_wh)
            self._prune_expired()
            return self._build_outputs(frame_wh, include_coasting=False)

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
            s4_min_biou = cfg.min_biou_low if cfg.min_biou_low is not None else cfg.min_biou_s1
            stage4_pool = (
                confirmed_active + confirmed_lost
                if cfg.stage4_low_include_lost
                else confirmed_active
            )
            stage4_trks = [i for i in stage4_pool if i not in matched_trks]
            for ti, dj in self._match_stage(
                stage4_trks, low_indices, dets, cfg.beta_1, s4_min_biou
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
        tent_beta = cfg.tentative_beta if cfg.tentative_beta is not None else 0.0
        for ti, dj in self._match_stage(
            tentative_trks, rem_high, dets, tent_beta, cfg.tentative_iou_threshold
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

            spawned = self._spawn_tracklet(det, frame_idx, ts_ms)
            self._tracks.append(spawned)
            if spawned.confirmed:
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
        self._apply_cmc_and_predict(
            affine_warp, increment_tsu=not is_stride_skip, frame_wh=frame_wh
        )
        if not is_stride_skip:
            self._prune_expired()
        include_coasting = (not is_stride_skip) and self.config.emit_coasting_on_predict_only
        return self._build_outputs(frame_wh, include_coasting=include_coasting)

    def pop_closed_tracks(self) -> list[ClosedTrackRecord]:
        """Return and clear closed track records accumulated so far."""
        out = list(self._closed)
        self._closed.clear()
        if self.config.closed_track_confirmed_stats:
            out.sort(key=lambda c: c.track_id)
        return out

    def flush_closed(self) -> list[ClosedTrackRecord]:
        """Close all active confirmed tracks at stream end and return all closed records."""
        cfg = self.config
        for trk in self._tracks:
            if trk.confirmed and trk.track_id is not None:
                self._closed.append(
                    ClosedTrackRecord(
                        track_id=trk.track_id,
                        class_id=trk.class_id,
                        start_ts_ms=trk.start_ts_ms,
                        end_ts_ms=trk.last_ts_ms,
                        total_frames=(
                            trk.confirmed_frames
                            if cfg.closed_track_confirmed_stats
                            else trk.age_frames
                        ),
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

    @property
    def alive_track_count(self) -> int:
        return int(self._impl.alive_track_count)

    @property
    def pending_track_count(self) -> int:
        return int(self._impl.pending_track_count)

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

    def update_arrays(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        affine_warp: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Update tracker directly from NumPy arrays, bypassing per-detection Python boxing."""
        b_raw = np.asarray(boxes, dtype=np.float32)
        if b_raw.ndim != 2 or b_raw.shape[1] != 4:
            raise AppError(
                "CV_TRACK_001",
                f"Expected boxes shape (N, 4), got {tuple(b_raw.shape)}",
                registry=self._registry,
            )
        s_raw = np.asarray(scores, dtype=np.float32)
        c_raw = np.asarray(class_ids, dtype=np.int64)
        if (
            s_raw.ndim != 1
            or c_raw.ndim != 1
            or len(s_raw) != len(b_raw)
            or len(c_raw) != len(b_raw)
        ):
            raise AppError(
                "CV_TRACK_001",
                f"Shape mismatch: {b_raw.shape} vs {s_raw.shape}/{c_raw.shape}",
                registry=self._registry,
            )
        b_arr = np.ascontiguousarray(b_raw, dtype=np.float32)
        s_arr = np.ascontiguousarray(s_raw, dtype=np.float32)
        c_arr = np.ascontiguousarray(c_raw, dtype=np.int64)
        if self._backend_name != "python" and hasattr(self._impl, "update_arrays"):
            warp_list = (
                np.asarray(affine_warp, dtype=np.float64).tolist()
                if affine_warp is not None
                else None
            )
            try:
                return tuple(
                    self._impl.update_arrays(
                        b_arr, s_arr, c_arr, frame_idx, ts_ms, frame_wh, warp_list
                    )
                )
            except ValueError as exc:
                raise AppError("CV_TRACK_001", str(exc), registry=self._registry) from exc

        dets = [
            RawDetection(
                xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                conf=float(s),
                class_id=int(c),
            )
            for b, s, c in zip(b_arr, s_arr, c_arr, strict=True)
        ]
        outs = self.update(dets, frame_idx, ts_ms, frame_wh=frame_wh, affine_warp=affine_warp)
        m = len(outs)
        return (
            np.asarray([o.track_id for o in outs], dtype=np.int64),
            np.asarray([o.xyxy for o in outs], dtype=np.float64).reshape((m, 4)),
            np.asarray([o.conf for o in outs], dtype=np.float64),
            np.asarray([o.class_id for o in outs], dtype=np.int64),
            np.asarray([o.age_frames for o in outs], dtype=np.uintp),
            np.asarray([o.time_since_update for o in outs], dtype=np.uintp),
            np.asarray([o.hits for o in outs], dtype=np.uintp),
            np.asarray([o.foot_xy for o in outs], dtype=np.float64).reshape((m, 2)),
            np.asarray([o.is_occluded for o in outs], dtype=bool),
        )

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
