"""Unit and parity tests for Wave 3 Stage 3 (Rust tracker/LSAP/analytics/FFI + SparseFlowCMC)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from cv_edge_sdk.tracking.cbiou import linear_match
from cv_edge_sdk.tracking.cmc import CMCConfig, SparseFlowCMC
from cv_edge_sdk.tracking.tracker import (
    RustMultiCamEngine,
    UnifiedTracker,
    UnifiedTrackerConfig,
)
from cv_edge_sdk.tracking.types import RawDetection


def _has_new_rust_apis() -> bool:
    try:
        import cv_edge_sdk_rs

        return hasattr(cv_edge_sdk_rs, "solve_lsap") and hasattr(
            RustMultiCamEngine, "step_batch_packed_arrays"
        )
    except Exception:
        return False


def test_unified_tracker_rust_python_parity_and_update_arrays() -> None:
    """Verify Rust TrackerScratch/Kalman/sweep-occlusion matches Python <= 1e-9 & update_arrays."""
    cfg = UnifiedTrackerConfig(
        instant_confirm_conf=0.6,
        min_consecutive_frames=1,
        enable_class_voting=True,
        enable_dup_suppression=True,
        compute_occlusion=True,
        occlusion_iou_threshold=0.2,
    )
    py_trk = UnifiedTracker(cfg, backend="python")
    rs_trk = UnifiedTracker(cfg, backend="auto")
    if rs_trk.backend_name != "rust":
        pytest.skip("cv_edge_sdk_rs not compiled")

    rs_arr_trk = UnifiedTracker(cfg, backend="rust")
    seq_frames = [
        [
            RawDetection(xyxy=(100.0, 200.0, 180.0, 290.0), conf=0.88, class_id=0),
            RawDetection(xyxy=(145.0, 205.0, 225.0, 295.0), conf=0.85, class_id=1),
            RawDetection(xyxy=(500.0, 400.0, 560.0, 470.0), conf=0.91, class_id=2),
        ],
        [
            RawDetection(xyxy=(108.0, 202.0, 188.0, 292.0), conf=0.86, class_id=0),
            RawDetection(xyxy=(152.0, 206.0, 232.0, 296.0), conf=0.83, class_id=1),
            RawDetection(xyxy=(506.0, 402.0, 566.0, 472.0), conf=0.90, class_id=2),
        ],
        [
            RawDetection(xyxy=(116.0, 204.0, 196.0, 294.0), conf=0.87, class_id=0),
            RawDetection(xyxy=(512.0, 404.0, 572.0, 474.0), conf=0.89, class_id=2),
        ],
    ]
    warp = np.array([[1.005, -0.002, 1.5], [0.002, 0.998, -0.8]], dtype=np.float64)

    for fi, dets in enumerate(seq_frames):
        ts_ms = fi * 40
        out_py = py_trk.update(dets, fi, ts_ms, frame_wh=(1280, 720), affine_warp=warp)
        out_rs = rs_trk.update(dets, fi, ts_ms, frame_wh=(1280, 720), affine_warp=warp)
        assert len(out_py) == len(out_rs)
        for p, r in zip(out_py, out_rs, strict=True):
            assert p.track_id == r.track_id
            assert p.class_id == r.class_id
            assert p.is_occluded == r.is_occluded
            for pv, rv in zip(p.xyxy, r.xyxy, strict=True):
                assert abs(pv - rv) <= 1e-9

        boxes_np = np.asarray([d.xyxy for d in dets], dtype=np.float32)
        scores_np = np.asarray([d.conf for d in dets], dtype=np.float32)
        cids_np = np.asarray([d.class_id for d in dets], dtype=np.int64)
        tids, xyxy, confs, cids, ages, tsus, hits, feet, occ = rs_arr_trk.update_arrays(
            boxes_np, scores_np, cids_np, fi, ts_ms, frame_wh=(1280, 720), affine_warp=warp
        )
        assert tids.tolist() == [r.track_id for r in out_rs]
        assert cids.tolist() == [r.class_id for r in out_rs]
        assert ages.tolist() == [r.age_frames for r in out_rs]
        assert tsus.tolist() == [r.time_since_update for r in out_rs]
        assert hits.tolist() == [r.hits for r in out_rs]
        assert occ.tolist() == [r.is_occluded for r in out_rs]
        assert confs.shape == (len(out_rs),)
        assert feet.shape == (len(out_rs), 2)
        # float32 box input introduces ~1e-6 float rounding relative to float64 dets
        assert np.allclose(xyxy, np.asarray([r.xyxy for r in out_rs]), atol=1e-4)


def test_solve_lsap_matches_scipy_and_rejects_invalid_inputs() -> None:
    """Verify linear_match & solve_lsap match SciPy, validate NaN/Inf, and reject F-order."""
    rng = np.random.default_rng(7)
    for shape in [(1, 1), (4, 3), (3, 7), (15, 12)]:
        cost = rng.uniform(0.0, 2.0, size=shape)
        got = linear_match(cost, max_cost=1.2)
        ri, ci = linear_sum_assignment(cost)
        expected = sorted(
            (int(r), int(c)) for r, c in zip(ri, ci, strict=True) if float(cost[r, c]) <= 1.2
        )
        assert got == expected

    if _has_new_rust_apis():
        import cv_edge_sdk_rs

        infeasible = np.array(
            [[1.0, 2.0, 3.0], [np.inf, np.inf, np.inf], [4.0, 5.0, 6.0]], dtype=np.float64
        )
        with pytest.raises(ValueError, match="infeasible"):
            cv_edge_sdk_rs.solve_lsap(infeasible)

        has_nan = np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="NaN"):
            cv_edge_sdk_rs.solve_lsap(has_nan)

        f_arr = np.asfortranarray([[100.0, 1.0, 100.0], [2.0, 100.0, 100.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="C-contiguous"):
            cv_edge_sdk_rs.solve_lsap(f_arr)

    from cv_edge_sdk.observability.errors import AppError

    trk = UnifiedTracker(UnifiedTrackerConfig(), backend="auto")
    with pytest.raises(AppError, match="Expected boxes shape"):
        trk.update_arrays(
            np.zeros((1, 8), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.zeros((1,), dtype=np.int64),
            0,
            0,
        )


def test_rust_multicam_step_batch_packed_arrays_parity() -> None:
    """Verify step_batch_packed_arrays matches step_batch_packed + exports world_x/y/usable."""
    if RustMultiCamEngine is None or not _has_new_rust_apis():
        pytest.skip("Wave 3 Rust FFI extension not built yet")

    spec = {
        "frame_wh": (1000, 1000),
        "detect_phase": 0,
        "tracker_config": {
            "min_consecutive_frames": 1,
            "instant_confirm_conf": 0.5,
        },
        "analytics_config": {
            "camera_id": "cam_test",
            "default_speed_limit_kmh": 40.0,
            "track_stale_sec": 2.0,
            "homography_matrix": [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0],
            "counting_lines": [
                {
                    "line_id": "line0",
                    "p1_norm": [0.0, 0.2],
                    "p2_norm": [1.0, 0.2],
                    "in_label": "in",
                    "out_label": "out",
                    "countable_classes": [0, 1],
                    "cooldown_sec": 1.0,
                    "min_step_px": 1.0,
                }
            ],
            "lane_zones": [
                {
                    "zone_id": "lane0",
                    "polygon_norm": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    "allowed_classes": [1],
                    "allowed_direction_world": [0.0, -1.0],
                    "speed_limit_kmh": 35.0,
                }
            ],
            "no_stop_zones": [],
            "violations": {
                "wrong_way_min_frames": 3,
                "wrong_lane_min_frames": 3,
                "wrong_lane_min_sec": 0.1,
                "overspeed_min_frames": 3,
            },
        },
    }
    eng_old = RustMultiCamEngine([spec])
    eng_new = RustMultiCamEngine([spec])

    for f in range(8):
        y2 = 160.0 + f * 22.0
        boxes = np.asarray([[480.0, y2 - 40.0, 520.0, y2, 0.9]], dtype=np.float32)
        cids = np.asarray([0], dtype=np.int64)
        res_old = eng_old.step_batch_packed(
            cam_indices=[0],
            frame_indices=[f],
            ts_ms_list=[1000 + f * 100],
            clip_times=[1.0 + f * 0.1],
            did_detect=[True],
            det_slot_for_cam=[0],
            detect_stride=1,
            analytics_on_detect_only=False,
            need_reid=False,
            build_overlay=True,
            det_boxes=boxes,
            det_classes=cids,
            det_offsets=[0, 1],
        )
        res_new = eng_new.step_batch_packed_arrays(
            cam_indices=[0],
            frame_indices=[f],
            ts_ms_list=[1000 + f * 100],
            clip_times=[1.0 + f * 0.1],
            did_detect=[True],
            det_slot_for_cam=[0],
            detect_stride=1,
            analytics_on_detect_only=False,
            need_reid=False,
            build_overlay=True,
            det_boxes=boxes,
            det_classes=cids,
            det_offsets=[0, 1],
        )
        n_old, ov_old, flows_old, viols_old, _ = res_old[0]
        n_new, ov_i64, ov_f32, ov_usable, ov_off, flows_new, viols_new, _ = res_new
        assert n_new[0] == n_old
        assert flows_new[0] == flows_old
        assert viols_new[0] == viols_old
        start, end = ov_off[0], ov_off[1]
        assert end - start == len(ov_old)
        if end > start:
            row_i64 = ov_i64[start]
            assert int(row_i64[0]) == ov_old[0][0]
            assert int(row_i64[1]) == ov_old[0][1]
            # World coordinates with h=0.1 scale -> ~ (50.0, 0.1 * y2)
            assert bool(ov_usable[start]) is True
            assert math.isclose(float(ov_f32[start, 2]), 50.0, abs_tol=0.1)
            assert math.isclose(float(ov_f32[start, 3]), 0.1 * y2, abs_tol=0.2)


def test_sparse_flow_cmc_vectorized_filter_and_2d_luma() -> None:
    """Verify SparseFlowCMC vectorized filtering & 2D luma handling without aliasing."""
    rng = np.random.default_rng(42)
    base = np.zeros((180, 320, 3), dtype=np.uint8)
    for _ in range(90):
        cx = int(rng.integers(20, 290))
        cy = int(rng.integers(20, 160))
        cv2.circle(base, (cx, cy), 4, (220, 210, 200), -1)

    m_shift = np.float64([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]])
    shifted = cv2.warpAffine(base, m_shift, (320, 180))

    cmc = SparseFlowCMC(CMCConfig(downscale=1.0, min_features=8, min_inliers=6))
    aff0 = cmc.estimate(base, frame_id=0, ts_ms=0)
    assert np.allclose(aff0, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    aff1 = cmc.estimate(shifted, frame_id=1, ts_ms=40)
    assert cmc.last_fallback_reason is None
    assert abs(float(aff1[0, 2]) - 6.0) < 0.75
    assert abs(float(aff1[1, 2]) - (-4.0)) < 0.75

    # Also accepts 2D luma array directly without mutable buffer aliasing.
    cmc.reset()
    assert cmc._prev_gray is None
    gray0 = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(shifted, cv2.COLOR_BGR2GRAY)
    buf = gray0.copy()
    cmc.estimate(buf, frame_id=0, ts_ms=0)
    buf.fill(0)
    aff_luma = cmc.estimate(gray1, frame_id=1, ts_ms=40)
    assert abs(float(aff_luma[0, 2]) - 6.0) < 0.75
