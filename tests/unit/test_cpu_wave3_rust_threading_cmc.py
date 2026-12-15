"""Unit tests for CPU Wave 3A (Stage 3): bounded Rust Rayon pool, tracker/speed opt, and CMC."""

from __future__ import annotations

import numpy as np
import pytest

from cv_edge_sdk.tracking.cmc import CMCConfig, SparseFlowCMC


def test_sparse_flow_cmc_mad_skip_median_skip_and_max_width() -> None:
    cmc = SparseFlowCMC(
        CMCConfig(
            downscale=1.0,
            max_width=480,
            static_mad_thres=0.35,
            median_flow_skip_px=0.20,
            min_features=8,
            min_inliers=5,
        )
    )
    rng = np.random.default_rng(42)
    bg = rng.integers(30, 220, size=(360, 960), dtype=np.uint8)
    w0 = cmc.estimate(bg, frame_id=0, ts_ms=0)
    assert cmc.last_fallback_reason == "first_frame"
    assert w0.shape == (2, 3)

    # Identical frame -> MAD static skip avoids GFTT + PyrLK + RANSAC
    w1 = cmc.estimate(bg, mask_boxes=[(10.0, 10.0, 80.0, 80.0)], frame_id=1, ts_ms=40)
    assert cmc.last_fallback_reason == "static_mad_skip"
    np.testing.assert_allclose(w1, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64))

    # Sub-threshold global brightness shift -> PyrLK finds zero motion -> median_flow_static skip
    bright = np.clip(bg.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    w2 = cmc.estimate(bright, frame_id=2, ts_ms=80)
    assert cmc.last_fallback_reason == "median_flow_static"
    np.testing.assert_allclose(w2, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64))

    # Pure single-axis horizontal pan (dx=4px) must NOT be false-skipped by Euclidean median flow
    pan = np.roll(bright, shift=4, axis=1)
    w3 = cmc.estimate(pan, frame_id=3, ts_ms=120)
    assert cmc.last_fallback_reason is None
    assert w3[0, 2] == pytest.approx(4.0, abs=0.75)


def test_rust_multicam_bounded_thread_pool_and_overlay_skip() -> None:
    rs = pytest.importorskip("cv_edge_sdk_rs")
    RustMultiCamEngine = getattr(rs, "RustMultiCamEngine", None)
    if RustMultiCamEngine is None:
        pytest.skip("RustMultiCamEngine not built")

    with pytest.raises(ValueError, match="num_threads must be >= 1"):
        RustMultiCamEngine([{"frame_wh": (640, 360)}], num_threads=0)

    specs = [{"frame_wh": (640, 360)} for _ in range(6)]
    eng = RustMultiCamEngine(specs, num_threads=2)
    boxes = np.array([[50.0, 50.0, 110.0, 110.0, 0.9]] * 6, dtype=np.float32)
    cids = np.array([1] * 6, dtype=np.int64)
    offsets = [0, 1, 2, 3, 4, 5, 6]

    n_trks, ov_i64, ov_f32, ov_usable, ov_off, _fl, _vi, reid_all = eng.step_batch_packed_arrays(
        cam_indices=list(range(6)),
        frame_indices=[0] * 6,
        ts_ms_list=[0] * 6,
        clip_times=[0.0] * 6,
        did_detect=[True] * 6,
        det_slot_for_cam=list(range(6)),
        detect_stride=1,
        analytics_on_detect_only=False,
        need_reid=False,
        build_overlay=True,
        det_boxes=boxes,
        det_classes=cids,
        det_offsets=offsets,
    )
    assert n_trks == [1] * 6
    assert ov_i64.shape[1] == 7 and ov_f32.shape[1] == 4
    assert len(ov_usable) == ov_i64.shape[0] and len(ov_off) == 7
    assert reid_all == [None] * 6
