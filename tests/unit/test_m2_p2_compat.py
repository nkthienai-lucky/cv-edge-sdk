"""TDD tests for M2a P2 compatibility modes across Python and Rust PyO3."""

from __future__ import annotations

import numpy as np
import pytest

from cv_edge_sdk.ingest import MotionGate, MotionGateConfig
from cv_edge_sdk.observability import DEFAULT_ERROR_REGISTRY, AppError, ErrorMeta
from cv_edge_sdk.reid import PythonVectorGallery, VectorGallery, part_aware_cosine_sim
from cv_edge_sdk.tracking import (
    PythonUnifiedTracker,
    RawDetection,
    UnifiedTracker,
    UnifiedTrackerConfig,
    compute_biou_matrix,
)

try:
    import cv_edge_sdk_rs  # noqa: F401

    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False


def test_app_error_code_is_readonly_property_and_subclassable() -> None:
    reg = DEFAULT_ERROR_REGISTRY.extend(
        {"CV_MODEL_002": ErrorMeta(severity="P0", retryable=True, http_status=None)}
    )
    err = AppError("CV_MODEL_002", "transient", registry=reg)
    assert err.code == "CV_MODEL_002"
    assert err.meta.retryable is True


def test_motion_gate_optional_gaussian_blur() -> None:
    cfg = MotionGateConfig(
        enabled=True,
        downscale_width=64,
        downscale_height=48,
        pixel_diff_threshold=15,
        min_changed_ratio=0.05,
        hold_frames=1,
        max_skip_frames=2,
        blur_ksize=5,
    )
    gate = MotionGate(cfg)
    bg = np.full((96, 128, 3), 40, dtype=np.uint8)
    moved = bg.copy()
    moved[10:70, 20:100] = 220

    assert gate.evaluate(bg).reason == "warmup"
    assert gate.evaluate(bg).reason == "hysteresis_hold"
    assert gate.evaluate(bg).reason == "static_skip"
    assert gate.evaluate(moved).reason == "motion"


def test_cbiou_half_expand_and_large_scale_overflow_guard() -> None:
    boxes_a = np.array([[0.0, 0.0, 20.0, 40.0]])
    boxes_b = np.array([[25.0, 0.0, 45.0, 40.0]])
    # Under half-expand with beta=0.4: dx = 2.0/4.0 -> [ -4..24 ] vs [ 21..49 ], overlap=3
    # Under full-expand with beta=0.4: dx = 8.0 -> [ -8..28 ] vs [ 17..53 ], overlap=11
    half = compute_biou_matrix(boxes_a, boxes_b, beta=0.4, expand_mode="half")
    full = compute_biou_matrix(boxes_a, boxes_b, beta=0.4, expand_mode="full")
    assert 0.0 < float(half[0, 0]) < float(full[0, 0])

    huge_a = np.array([[10.0, 20.0, 30.0, 40.0]]) * 1e155
    huge_b = np.array([[15.0, 22.0, 35.0, 45.0]]) * 1e155
    mat = compute_biou_matrix(huge_a, huge_b, beta=0.5, expand_mode="half")
    assert np.isfinite(mat).all()
    assert 0.0 <= float(mat[0, 0]) <= 1.0


def test_tri_part_256_128_128_cosine_sim_and_gallery_rust_parity() -> None:
    v_front = np.zeros(512, dtype=np.float32)
    v_front[:384] = 1.0
    v_front /= np.linalg.norm(v_front)
    q_occ = v_front.copy()
    q_occ[384:] = -0.3
    q_occ /= np.linalg.norm(q_occ)

    sim_tri = part_aware_cosine_sim(
        q_occ,
        v_front,
        part_vis_q=(1.0, 0.15),
        part_vis_p=(1.0, 0.90),
        part_layout="tri_part_256_128_128",
    )
    assert sim_tri > 0.85

    with pytest.raises(ValueError):
        part_aware_cosine_sim(q_occ, v_front, part_layout="invalid_layout")  # type: ignore[arg-type]

    if not _HAS_RUST:
        pytest.skip("cv_edge_sdk_rs wheel not installed")

    py_gal = PythonVectorGallery(dim=512, part_layout="tri_part_256_128_128")
    rs_gal = VectorGallery(dim=512, part_layout="tri_part_256_128_128", backend="rust")

    rng = np.random.default_rng(101)
    for i in range(40):
        e = rng.standard_normal(512).astype(np.float32)
        alt = rng.standard_normal(512).astype(np.float32) if i % 2 == 0 else None
        pv = (1.0, 0.20) if i % 5 == 0 else (0.20, 0.95) if i % 7 == 0 else (1.0, 0.95)
        ek = f"59Y1{1000 + i}" if i % 4 == 0 else None
        args = (f"u{i}", f"g{i // 2}", f"cam{i % 3}", "car", i * 100, i * 100 + 50, e)
        py_gal.upsert(*args, alt_emb=alt, part_vis=pv, exact_key=ek)
        rs_gal.upsert(*args, alt_emb=alt, part_vis=pv, exact_key=ek)

    q = rng.standard_normal(512).astype(np.float32)
    for pv_q in ((1.0, 0.15), (0.15, 1.0), (0.95, 0.95)):
        py_hits = py_gal.search(q, top_k=10, min_sim=-1.0, part_vis_q=pv_q)
        rs_hits = rs_gal.search(q, top_k=10, min_sim=-1.0, part_vis_q=pv_q)
        assert [h.uid for h in py_hits] == [h.uid for h in rs_hits]
        diff = max(abs(a.sim - b.sim) for a, b in zip(py_hits, rs_hits, strict=True))
        assert diff <= 1e-6


def test_p2_perspective_preset_braking_oru_tentative_low_and_rust_parity() -> None:
    if not _HAS_RUST:
        pytest.skip("cv_edge_sdk_rs wheel not installed")

    compat = {0: 0, 1: 1, 2: 1, 3: 1, 4: 0, 5: 2}

    # 1. Braking vs Stage 2 fast motion vs opposite-direction veto
    cfg_dir = UnifiedTrackerConfig.p2_perspective_preset(
        frame_rate=10.0,
        lost_track_buffer_frames=20,
        min_consecutive_frames=3,
        beta_1=0.15,
        b_base=0.50,
        min_biou_s2=0.10,
        direction_gate_enabled=True,
        min_direction_speed_px=2.0,
        cos_thres=-0.5,
        class_compat_groups=compat,
    )
    py_dir = PythonUnifiedTracker(cfg_dir)
    rs_dir = UnifiedTracker(cfg_dir, backend="rust")
    for f in range(4):
        x = 100.0 + f * 25.0
        dets = [RawDetection((x, 600.0, x + 40.0, 680.0), 0.85, 0)]
        po = py_dir.update(dets, f, f * 100, (1280, 720))
        ro = rs_dir.update(dets, f, f * 100, (1280, 720))
        assert [o.track_id for o in po] == [o.track_id for o in ro]
    tid = po[0].track_id

    for f, x in ((4, 189.0), (5, 227.0)):
        dets = [RawDetection((x, 600.0, x + 40.0, 680.0), 0.85, 0)]
        po = py_dir.update(dets, f, f * 100, (1280, 720))
        ro = rs_dir.update(dets, f, f * 100, (1280, 720))
        assert len(po) == len(ro) == 1
        assert po[0].track_id == ro[0].track_id == tid

    opp_dets = [RawDetection((197.0, 600.0, 237.0, 680.0), 0.85, 0)]
    assert py_dir.update(opp_dets, 6, 600, (1280, 720)) == []
    assert rs_dir.update(opp_dets, 6, 600, (1280, 720)) == []

    # 2. Tentative coast + Stage 4b tentative low-conf + 4-frame occlusion ORU + Stage 3a-ext
    cfg_oru = UnifiedTrackerConfig.p2_perspective_preset(
        instant_confirm_conf=0.80,
        class_compat_groups=compat,
    )
    py_oru = PythonUnifiedTracker(cfg_oru)
    rs_oru = UnifiedTracker(cfg_oru, backend="rust")
    ids_seen: set[int] = set()
    max_diff = 0.0
    for fi in range(19):
        ts = fi * 33
        if fi == 0:
            dets = [RawDetection((100.0, 300.0, 160.0, 390.0), 0.58, 0)]
        elif fi == 1:
            dets = []
        elif fi == 2:
            dets = [RawDetection((112.0, 302.0, 172.0, 392.0), 0.35, 0)]
        elif 3 <= fi <= 8:
            x = 100.0 + fi * 6.0
            y = 300.0 + fi * 1.0
            dets = [RawDetection((x, y, x + 60.0, y + 90.0), 0.70, 0)]
        elif 9 <= fi <= 12:
            dets = []
        else:
            x = 100.0 + fi * 6.0
            y = 300.0 + fi * 1.0
            conf = 0.38 if fi == 13 else 0.72
            dets = [RawDetection((x, y, x + 60.0, y + 90.0), conf, 0)]
        po = py_oru.update(dets, fi, ts, (1280, 720))
        ro = rs_oru.update(dets, fi, ts, (1280, 720))
        assert [o.track_id for o in po] == [o.track_id for o in ro]
        for a, b in zip(po, ro, strict=True):
            max_diff = max(max_diff, max(abs(u - v) for u, v in zip(a.xyxy, b.xyxy, strict=True)))
            ids_seen.add(a.track_id)
    assert len(ids_seen) == 1
    assert max_diff <= 1e-9

    # 3. Stride skip must NOT emit already-lost tracks (tsu > 0)
    assert py_oru.update([], 19, 19 * 33, (1280, 720)) == []
    assert rs_oru.update([], 19, 19 * 33, (1280, 720)) == []
    assert py_oru.predict_only(20, 20 * 33, (1280, 720), is_stride_skip=True) == []
    assert rs_oru.predict_only(20, 20 * 33, (1280, 720), is_stride_skip=True) == []
