"""8-state constant-velocity Kalman filter with NSA measurement scaling and CMC warp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class KalmanConfig(BaseModel):
    """Configuration for 8-state [xc, yc, w, h, vx, vy, vw, vh] Kalman filter."""

    model_config = ConfigDict(extra="forbid")

    sigma_p: float = Field(default=0.05, gt=0.0)
    sigma_s: float = Field(default=0.05, gt=0.0)
    sigma_qp: float = Field(default=0.05, ge=0.0)
    sigma_qs: float = Field(default=0.05, ge=0.0)
    sigma_qv: float = Field(default=0.00625, ge=0.0)
    sigma_qvs: float = Field(default=0.00625, ge=0.0)
    use_nsa_kalman: bool = True
    nsa_alpha_min: float = Field(default=0.05, gt=0.0)
    nsa_alpha_max: float = Field(default=1.0, gt=0.0)
    coasting_velocity_damping: float = Field(default=0.85, gt=0.0, le=1.0)
    nsa_mode: Literal["linear_std", "inv_conf_var"] = "linear_std"
    damp_pos_velocity: bool = True
    min_box_size: float = Field(default=1e-3, gt=0.0)
    init_pos_uses_qp: bool = False


@dataclass(slots=True)
class KalmanState:
    """Mutable 8-state mean and 8x8 covariance matrix."""

    mean: np.ndarray
    cov: np.ndarray


def _solve_4x4_cholesky(s_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve S @ X = rhs for symmetric positive definite 4x4 S (exact parity with Rust)."""
    l_mat = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(i + 1):
            acc = float(s_mat[i, j])
            for k in range(j):
                acc -= float(l_mat[i, k] * l_mat[j, k])
            if i == j:
                l_mat[i, j] = math.sqrt(max(1e-12, acc))
            else:
                l_mat[i, j] = acc / float(l_mat[j, j])

    cols = rhs.shape[1]
    y = np.zeros((4, cols), dtype=np.float64)
    for col in range(cols):
        for i in range(4):
            acc = float(rhs[i, col])
            for k in range(i):
                acc -= float(l_mat[i, k] * y[k, col])
            y[i, col] = acc / float(l_mat[i, i])

    x = np.zeros((4, cols), dtype=np.float64)
    for col in range(cols):
        for i in range(3, -1, -1):
            acc = float(y[i, col])
            for k in range(i + 1, 4):
                acc -= float(l_mat[k, i] * x[k, col])
            x[i, col] = acc / float(l_mat[i, i])
    return x


def _clamp_dimensions(mean: np.ndarray, min_box_size: float) -> np.ndarray:
    out = mean.astype(np.float64, copy=True)
    if min_box_size >= 1.0:
        for size_idx, vel_idx in ((2, 6), (3, 7)):
            if out[size_idx] <= min_box_size:
                out[size_idx] = min_box_size
                out[vel_idx] = max(0.0, float(out[vel_idx]))
    else:
        out[2] = max(min_box_size, float(out[2]))
        out[3] = max(min_box_size, float(out[3]))
    return out


def initiate_kalman(xyxy: tuple[float, float, float, float], cfg: KalmanConfig) -> KalmanState:
    """Initialize 8-state Kalman filter from an xyxy bounding box."""
    x1, y1, x2, y2 = xyxy
    w = max(cfg.min_box_size, x2 - x1)
    h = max(cfg.min_box_size, y2 - y1)
    xc = 0.5 * (x1 + x2)
    yc = 0.5 * (y1 + y2)
    mean = np.array([xc, yc, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    sp_init = cfg.sigma_qp if cfg.init_pos_uses_qp else cfg.sigma_p
    ss_init = cfg.sigma_qs if cfg.init_pos_uses_qp else cfg.sigma_s
    std = np.array(
        [
            2.0 * sp_init * w,
            2.0 * sp_init * h,
            2.0 * ss_init * w,
            2.0 * ss_init * h,
            10.0 * cfg.sigma_qv * w,
            10.0 * cfg.sigma_qv * h,
            10.0 * cfg.sigma_qvs * w,
            10.0 * cfg.sigma_qvs * h,
        ],
        dtype=np.float64,
    )
    cov = np.diag(std * std)
    return KalmanState(mean=mean, cov=cov)


def predict_kalman(
    state: KalmanState,
    cfg: KalmanConfig,
    *,
    is_lost: bool = False,
) -> KalmanState:
    """Advance state by 1 frame with optional coasting velocity damping."""
    mean = state.mean.copy()
    if is_lost:
        if cfg.damp_pos_velocity:
            mean[4:8] *= cfg.coasting_velocity_damping
        else:
            mean[6:8] *= cfg.coasting_velocity_damping

    ref_w = max(cfg.min_box_size, float(mean[2]))
    ref_h = max(cfg.min_box_size, float(mean[3]))

    f_mat = np.eye(8, dtype=np.float64)
    for i in range(4):
        f_mat[i, i + 4] = 1.0

    mean_new = _clamp_dimensions(f_mat @ mean, cfg.min_box_size)

    std_q = np.array(
        [
            cfg.sigma_qp * ref_w,
            cfg.sigma_qp * ref_h,
            cfg.sigma_qs * ref_w,
            cfg.sigma_qs * ref_h,
            cfg.sigma_qv * ref_w,
            cfg.sigma_qv * ref_h,
            cfg.sigma_qvs * ref_w,
            cfg.sigma_qvs * ref_h,
        ],
        dtype=np.float64,
    )
    cov_new = f_mat @ state.cov @ f_mat.T + np.diag(std_q * std_q)
    cov_new = 0.5 * (cov_new + cov_new.T)
    return KalmanState(mean=mean_new, cov=cov_new)


def update_kalman(
    state: KalmanState,
    xyxy: tuple[float, float, float, float],
    conf: float,
    cfg: KalmanConfig,
) -> KalmanState:
    """Apply Joseph-form Kalman measurement update with optional NSA scaling."""
    x1, y1, x2, y2 = xyxy
    z_min_wh = 0.0 if cfg.nsa_mode == "inv_conf_var" else 1e-3
    z = np.array(
        [0.5 * (x1 + x2), 0.5 * (y1 + y2), max(z_min_wh, x2 - x1), max(z_min_wh, y2 - y1)],
        dtype=np.float64,
    )

    ref_w = max(cfg.min_box_size, float(state.mean[2]))
    ref_h = max(cfg.min_box_size, float(state.mean[3]))

    if cfg.nsa_mode == "inv_conf_var":
        r_std = np.array(
            [
                cfg.sigma_p * ref_w,
                cfg.sigma_p * ref_h,
                cfg.sigma_s * ref_w,
                cfg.sigma_s * ref_h,
            ],
            dtype=np.float64,
        )
        r_diag = r_std * r_std
        if cfg.use_nsa_kalman:
            c = min(1.0, max(1e-3, float(conf)))
            alpha = min(cfg.nsa_alpha_max, max(cfg.nsa_alpha_min, (1.0 - c) / c))
            r_mat = np.diag(alpha * r_diag)
        else:
            r_mat = np.diag(r_diag)
    else:
        if cfg.use_nsa_kalman:
            alpha = min(cfg.nsa_alpha_max, max(cfg.nsa_alpha_min, 1.0 - float(conf)))
        else:
            alpha = 1.0
        r_std = np.array(
            [
                alpha * cfg.sigma_p * ref_w,
                alpha * cfg.sigma_p * ref_h,
                alpha * cfg.sigma_s * ref_w,
                alpha * cfg.sigma_s * ref_h,
            ],
            dtype=np.float64,
        )
        r_mat = np.diag(r_std * r_std)

    s_mat = state.cov[:4, :4] + r_mat
    p_04 = state.cov[:, :4]  # (8, 4)
    k_t = _solve_4x4_cholesky(s_mat, p_04.T)
    k_gain = k_t.T  # (8, 4)

    innov = z - state.mean[:4]
    mean_new = _clamp_dimensions(state.mean + k_gain @ innov, cfg.min_box_size)

    h_mat = np.zeros((4, 8), dtype=np.float64)
    h_mat[:4, :4] = np.eye(4, dtype=np.float64)
    i_kh = np.eye(8, dtype=np.float64) - k_gain @ h_mat
    cov_new = i_kh @ state.cov @ i_kh.T + k_gain @ r_mat @ k_gain.T
    cov_new = 0.5 * (cov_new + cov_new.T)
    return KalmanState(mean=mean_new, cov=cov_new)


def warp_kalman_state(
    mean: np.ndarray,
    cov: np.ndarray,
    affine_2x3: np.ndarray,
    *,
    min_box_size: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform Kalman mean and covariance under a 2x3 affine CMC matrix."""
    aff = np.asarray(affine_2x3, dtype=np.float64)
    if aff.shape != (2, 3):
        raise ValueError(f"Expected 2x3 affine matrix, got {aff.shape}")

    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if float(np.max(np.abs(aff - ident))) < 1e-7:
        return _clamp_dimensions(mean, min_box_size), 0.5 * (cov + cov.T)

    m_2x2 = aff[:, :2]
    trans = aff[:, 2]
    det = abs(float(m_2x2[0, 0] * m_2x2[1, 1] - m_2x2[0, 1] * m_2x2[1, 0]))
    scale = math.sqrt(max(1e-12, det))

    t_mat = np.zeros((8, 8), dtype=np.float64)
    t_mat[0:2, 0:2] = m_2x2
    t_mat[2, 2] = scale
    t_mat[3, 3] = scale
    t_mat[4:6, 4:6] = m_2x2
    t_mat[6, 6] = scale
    t_mat[7, 7] = scale

    mean_new = t_mat @ mean
    mean_new[0:2] += trans
    mean_new = _clamp_dimensions(mean_new, min_box_size)

    cov_new = t_mat @ cov @ t_mat.T
    cov_new = 0.5 * (cov_new + cov_new.T)
    return mean_new, cov_new


def state_to_xyxy(
    mean: np.ndarray,
    *,
    min_box_size: float = 1e-3,
) -> tuple[float, float, float, float]:
    """Convert Kalman [xc, yc, w, h, ...] vector to (x1, y1, x2, y2)."""
    xc, yc, w, h = (
        float(mean[0]),
        float(mean[1]),
        max(min_box_size, float(mean[2])),
        max(min_box_size, float(mean[3])),
    )
    hw = 0.5 * w
    hh = 0.5 * h
    return (xc - hw, yc - hh, xc + hw, yc + hh)
