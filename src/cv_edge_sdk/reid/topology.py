"""Camera ground-plane projection and spatio-temporal topology verification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


@dataclass(frozen=True, slots=True)
class CameraCalib:
    """Calibration metadata for projecting image footpoints onto ground z=ground_z0."""

    camera_id: str
    image_wh: tuple[int, int]
    extrinsic_matrix: np.ndarray | None = None
    homography_3x3: np.ndarray | None = None
    ground_z0: float = 0.0
    cam_origin_xyz: tuple[float, float, float] | None = None
    max_world_dist_m: float = 80.0
    max_meters_per_pixel: float | None = 0.35
    distance_2d: bool = False


@dataclass(frozen=True, slots=True)
class TransitionEdge:
    """Directed spatio-temporal transition bounds between two cameras."""

    src_cam: str
    dst_cam: str
    min_dt_ms: int
    max_dt_ms: int
    max_speed_mps: float = 35.0
    max_distance_m: float | None = None
    mu_ms: float | None = None
    sigma_ms: float | None = None


@dataclass(frozen=True, slots=True)
class ZoneTransitionEdge:
    """Zone-level transition rule between camera ROIs."""

    src_cam: str
    src_zone: str
    dst_cam: str
    dst_zone: str
    min_dt_ms: int
    max_dt_ms: int


@dataclass(frozen=True, slots=True)
class StCheckResult:
    """Outcome of a spatio-temporal topology check."""

    feasible: bool
    reason: str
    dt_ms: int
    world_dist_m: float | None = None
    implied_speed_mps: float | None = None


class CameraProjector:
    """Ground-plane projector supporting canonicalized H (~ -H) and Jacobian checks."""

    def __init__(self, calib: CameraCalib, *, registry: ErrorRegistry | None = None) -> None:
        self.calib = calib
        self._registry = registry
        if calib.homography_3x3 is None and calib.extrinsic_matrix is None:
            raise AppError(
                "CV_MTMC_004",
                f"Camera '{calib.camera_id}' requires homography_3x3 or extrinsic_matrix",
                registry=registry,
            )

        self._h: np.ndarray | None = None
        if calib.homography_3x3 is not None:
            h_raw = np.asarray(calib.homography_3x3, dtype=np.float64)
            if h_raw.shape != (3, 3) or not np.isfinite(h_raw).all():
                raise AppError(
                    "CV_MTMC_004",
                    f"Invalid 3x3 homography for camera '{calib.camera_id}'",
                    registry=registry,
                )
            # Canonicalize sign so H and -H produce identical results
            norm = float(np.linalg.norm(h_raw))
            if norm <= 1e-12:
                raise AppError(
                    "CV_MTMC_004",
                    f"Degenerate zero homography for camera '{calib.camera_id}'",
                    registry=registry,
                )
            h_norm = h_raw / norm
            # Pick first non-negligible element as sign anchor (preferring H[2,2])
            anchor = float(h_norm[2, 2])
            if abs(anchor) <= 1e-12:
                for val in h_norm.flat:
                    if abs(float(val)) > 1e-12:
                        anchor = float(val)
                        break
            if anchor < 0.0:
                h_norm = -h_norm
            self._h = h_norm

    def project_point(self, uv: tuple[float, float]) -> tuple[float, float] | None:
        """Project pixel (u, v) onto ground plane (X, Y), returning None if invalid/out of range."""
        u, v = float(uv[0]), float(uv[1])
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        if self._h is not None:
            p = self._h @ np.array([u, v, 1.0], dtype=np.float64)
            w_h = float(p[2])
            if not math.isfinite(w_h) or abs(w_h) <= 1e-9:
                return None
            xw = float(p[0] / w_h)
            yw = float(p[1] / w_h)
            if not (math.isfinite(xw) and math.isfinite(yw)):
                return None

            if self.calib.max_meters_per_pixel is not None:
                # Local Jacobian (meters/pixel) check
                j00 = float((self._h[0, 0] * w_h - p[0] * self._h[2, 0]) / (w_h * w_h))
                j01 = float((self._h[0, 1] * w_h - p[0] * self._h[2, 1]) / (w_h * w_h))
                j10 = float((self._h[1, 0] * w_h - p[1] * self._h[2, 0]) / (w_h * w_h))
                j11 = float((self._h[1, 1] * w_h - p[1] * self._h[2, 1]) / (w_h * w_h))
                mpp = max(math.hypot(j00, j10), math.hypot(j01, j11))
                if mpp > self.calib.max_meters_per_pixel:
                    return None

            if self.calib.extrinsic_matrix is not None:
                e_mat = np.asarray(self.calib.extrinsic_matrix, dtype=np.float64)
                x_fwd = float(
                    (e_mat[0, 0] * xw)
                    + (e_mat[0, 1] * yw)
                    + (e_mat[0, 2] * self.calib.ground_z0)
                    + e_mat[0, 3]
                )
                if not math.isfinite(x_fwd) or x_fwd <= 0.0:
                    return None
        else:
            mat = np.asarray(self.calib.extrinsic_matrix, dtype=np.float64)
            if mat.shape not in ((3, 4), (4, 4)):
                raise AppError(
                    "CV_MTMC_004",
                    f"Invalid extrinsic_matrix shape {mat.shape} for '{self.calib.camera_id}'",
                    registry=self._registry,
                )
            p_mat = mat[:3, :]
            # Solve pixel ray intersection with z = ground_z0:
            # s * [u, v, 1]^T = P * [X, Y, z0, 1]^T
            col_z = p_mat[:, 2] * self.calib.ground_z0 + p_mat[:, 3]
            h_eq = np.column_stack([p_mat[:, 0], p_mat[:, 1], col_z])
            if abs(float(np.linalg.det(h_eq))) <= 1e-12:
                return None
            h_inv = np.linalg.inv(h_eq)
            g = h_inv @ np.array([u, v, 1.0], dtype=np.float64)
            if abs(float(g[2])) <= 1e-9:
                return None
            xw = float(g[0] / g[2])
            yw = float(g[1] / g[2])

        if self.calib.cam_origin_xyz is not None:
            dx = xw - self.calib.cam_origin_xyz[0]
            dy = yw - self.calib.cam_origin_xyz[1]
            if self.calib.distance_2d:
                dist = math.hypot(dx, dy)
            else:
                dz = self.calib.ground_z0 - self.calib.cam_origin_xyz[2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if not math.isfinite(dist) or dist > self.calib.max_world_dist_m:
                return None
        elif math.hypot(xw, yw) > self.calib.max_world_dist_m:
            return None

        return (xw, yw)


class CameraTopology:
    """Multi-camera spatio-temporal feasibility checker with injectable class compatibility."""

    def __init__(
        self,
        edges: Sequence[TransitionEdge],
        *,
        class_compat_groups: Mapping[str, str] | None = None,
        d_max_by_class: Mapping[str, float] | None = None,
        default_d_max_m: float = 120.0,
    ) -> None:
        self._edges: dict[tuple[str, str], TransitionEdge] = {
            (e.src_cam, e.dst_cam): e for e in edges
        }
        self._class_compat_groups = dict(class_compat_groups) if class_compat_groups else None
        self._d_max_by_class = dict(d_max_by_class) if d_max_by_class else {}
        self._default_d_max_m = float(default_d_max_m)

    def classes_compatible(self, class_a: str, class_b: str) -> bool:
        if class_a == class_b:
            return True
        if self._class_compat_groups is None:
            return False
        ga = self._class_compat_groups.get(class_a)
        gb = self._class_compat_groups.get(class_b)
        return ga is not None and ga == gb

    def check_pair(
        self,
        src_cam: str,
        dst_cam: str,
        t_src_ms: int,
        t_dst_ms: int,
        *,
        class_src: str | None = None,
        class_dst: str | None = None,
        world_samples_src: Sequence[tuple[int, float, float]] | None = None,
        world_samples_dst: Sequence[tuple[int, float, float]] | None = None,
        max_dt_align_ms: int = 1000,
    ) -> StCheckResult:
        """Evaluate edge timing, optional class compatibility, and world-sample alignment."""
        dt_ms = int(t_dst_ms - t_src_ms)
        if (
            class_src is not None
            and class_dst is not None
            and not self.classes_compatible(class_src, class_dst)
        ):
            return StCheckResult(
                feasible=False,
                reason="class_incompatible",
                dt_ms=dt_ms,
            )

        edge = self._edges.get((src_cam, dst_cam))
        if edge is None:
            return StCheckResult(feasible=False, reason="no_edge", dt_ms=dt_ms)

        if dt_ms < edge.min_dt_ms or dt_ms > edge.max_dt_ms:
            return StCheckResult(feasible=False, reason="dt_out_of_bounds", dt_ms=dt_ms)

        world_dist: float | None = None
        implied_speed: float | None = None
        if world_samples_src and world_samples_dst:
            best_pair_dist: float | None = None
            best_dt_pair = max_dt_align_ms + 1
            for ta, xa, ya in world_samples_src:
                for tb, xb, yb in world_samples_dst:
                    gap = abs(int(tb) - int(ta))
                    if gap <= max_dt_align_ms and gap < best_dt_pair:
                        best_dt_pair = gap
                        best_pair_dist = math.hypot(xb - xa, yb - ya)

            if best_pair_dist is not None:
                world_dist = best_pair_dist
                d_max = edge.max_distance_m
                if d_max is None and class_src is not None:
                    d_max = self._d_max_by_class.get(class_src, self._default_d_max_m)
                if d_max is not None and world_dist > d_max:
                    return StCheckResult(
                        feasible=False,
                        reason="distance_exceeded",
                        dt_ms=dt_ms,
                        world_dist_m=world_dist,
                    )
                if dt_ms > 0:
                    implied_speed = world_dist / (float(dt_ms) / 1000.0)
                    if implied_speed > edge.max_speed_mps:
                        return StCheckResult(
                            feasible=False,
                            reason="speed_exceeded",
                            dt_ms=dt_ms,
                            world_dist_m=world_dist,
                            implied_speed_mps=implied_speed,
                        )

        return StCheckResult(
            feasible=True,
            reason="ok",
            dt_ms=dt_ms,
            world_dist_m=world_dist,
            implied_speed_mps=implied_speed,
        )
