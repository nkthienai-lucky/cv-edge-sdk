"""Unit and property tests for tracking and Re-ID primitives."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cv_edge_sdk.observability import AppError
from cv_edge_sdk.reid import (
    CameraCalib,
    CameraProjector,
    CameraTopology,
    LazyQualityGate,
    LazyQualityGateConfig,
    PythonVectorGallery,
    QdrantVectorGallery,
    TransitionEdge,
    WeightedQualityPooler,
    compute_crop_sharpness,
    compute_pairwise_max_iou,
    part_aware_cosine_sim,
    point_in_polygon,
)
from cv_edge_sdk.tracking import (
    CMCConfig,
    KalmanConfig,
    RawDetection,
    SparseFlowCMC,
    UnifiedTracker,
    UnifiedTrackerConfig,
    compute_biou_matrix,
    compute_iou_matrix,
    initiate_kalman,
    predict_kalman,
    update_kalman,
    warp_kalman_state,
)

_BOX_STRAT = st.tuples(
    st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=5.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=5.0, max_value=200.0, allow_nan=False, allow_infinity=False),
).map(lambda t: (t[0], t[1], t[0] + t[2], t[1] + t[3]))


@given(a=_BOX_STRAT, b=_BOX_STRAT, beta=st.floats(min_value=0.0, max_value=0.5))
@settings(max_examples=40)
def test_cbiou_and_iou_invariants(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    beta: float,
) -> None:
    iou = compute_iou_matrix([a], [b])
    iou_sym = compute_iou_matrix([b], [a])
    assert 0.0 <= float(iou[0, 0]) <= 1.0
    assert abs(float(iou[0, 0]) - float(iou_sym[0, 0])) <= 1e-12

    biou = compute_biou_matrix([a], [b], beta=beta)
    assert 0.0 <= float(biou[0, 0]) <= 1.0
    biou_vec = compute_biou_matrix([a], [b], beta_a=[beta], beta_b=[beta])
    assert abs(float(biou[0, 0]) - float(biou_vec[0, 0])) <= 1e-12


def test_kalman_spd_and_identity_warp() -> None:
    cfg = KalmanConfig()
    st0 = initiate_kalman((100.0, 120.0, 180.0, 240.0), cfg)
    st1 = predict_kalman(st0, cfg)
    st2 = update_kalman(st1, (104.0, 122.0, 184.0, 242.0), 0.9, cfg)

    assert np.allclose(st2.cov, st2.cov.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(st2.cov)
    assert float(np.min(eigvals)) > 0.0

    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    mw, cw = warp_kalman_state(st2.mean, st2.cov, ident)
    assert np.allclose(mw, st2.mean, atol=1e-12)
    assert np.allclose(cw, st2.cov, atol=1e-12)


def test_sparse_flow_cmc_recovers_shift_and_json_cache(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    img0 = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(180):
        cx = int(rng.integers(20, 300))
        cy = int(rng.integers(20, 220))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.circle(img0, (cx, cy), 4, color, -1)

    shift_x, shift_y = 8.0, -4.0
    m_shift = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
    img1 = cv2.warpAffine(img0, m_shift, (320, 240))

    cmc = SparseFlowCMC(CMCConfig(downscale=1.0, min_features=10, min_inliers=6))
    w0 = cmc.estimate(img0, frame_id=0, ts_ms=0)
    assert np.allclose(w0, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    w1 = cmc.estimate(img1, mask_boxes=[(120.0, 80.0, 200.0, 160.0)], frame_id=1, ts_ms=40)
    assert cmc.last_fallback_reason is None
    assert abs(float(w1[0, 2]) - shift_x) < 1.0
    assert abs(float(w1[1, 2]) - shift_y) < 1.0

    cache_path = SparseFlowCMC.save_warp_cache(tmp_path / "warps.json", {0: w0, 1: w1})
    loaded = SparseFlowCMC.load_warp_cache(cache_path)
    assert np.allclose(loaded[1], w1, atol=1e-9)


def test_unified_tracker_arbitrary_class_validation_and_stride_skip() -> None:
    cfg = UnifiedTrackerConfig.p2_perspective_preset(min_consecutive_frames=2)
    trk = UnifiedTracker(cfg, backend="python")

    with pytest.raises(AppError) as bool_exc:
        trk.update([RawDetection((10.0, 10.0, 50.0, 50.0), True, 1)], 0, 0)  # type: ignore[arg-type]
    assert bool_exc.value.code_str == "CV_TRACK_001"

    with pytest.raises(AppError) as nan_exc:
        trk.update([RawDetection((10.0, float("nan"), 50.0, 50.0), 0.9, 1)], 0, 0)
    assert nan_exc.value.code_str == "CV_TRACK_001"

    # Arbitrary high class_id (e.g., 77) works without fixed 6-class array
    out0 = trk.update([RawDetection((100.0, 100.0, 160.0, 180.0), 0.9, 77)], 0, 0, (1280, 720))
    assert len(out0) == 1
    assert out0[0].class_id == 77

    # Stride skip keeps time_since_update unchanged
    coasting = trk.predict_only(1, 40, (1280, 720), is_stride_skip=True)
    assert len(coasting) == 1
    assert coasting[0].time_since_update == 0

    closed = trk.flush_closed()
    assert len(closed) == 1
    assert closed[0].class_id == 77


def test_quality_gate_pooling_and_topology() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Add sharp checkerboard texture inside bbox (100, 100, 260, 260)
    for y in range(100, 260, 8):
        for x in range(100, 260, 8):
            if ((x + y) // 8) % 2 == 0:
                frame[y : y + 8, x : x + 8] = 240

    gate = LazyQualityGate(
        LazyQualityGateConfig(
            default_min_area=500.0,
            min_sharpness=5.0,
            exit_rois=[("exit_a", [(90.0, 240.0), (270.0, 240.0), (270.0, 290.0), (90.0, 290.0)])],
        )
    )
    # 2-phase P1: evaluate does not mutate state until commit_keyframe
    cands = gate.evaluate(
        frame, [(1, "vehicle", (100.0, 100.0, 260.0, 260.0))], frame_idx=0, ts_ms=0
    )
    assert len(cands) == 1
    assert cands[0].reason == "initial"
    assert cands[0].roi_id == "exit_a"

    cands_again = gate.evaluate(
        frame, [(1, "vehicle", (100.0, 100.0, 260.0, 260.0))], frame_idx=1, ts_ms=40
    )
    assert cands_again[0].reason == "initial"
    gate.commit_keyframe(1, 0, quality=cands[0].quality, aspect=1.0)
    gate.on_tracks_closed([1])

    pooler = WeightedQualityPooler(alt_cos_threshold=0.8)
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    pooled = pooler.pool(np.stack([e1, e2]), [0.9, 0.1])
    assert abs(float(np.linalg.norm(pooled)) - 1.0) < 1e-6

    pooler.add_observation(1, e1, 0.9, part_vis=(1.0, 1.0), attrs={"color": "red"})
    proto = pooler.add_observation(1, e2, 0.8, part_vis=(0.9, 0.2))
    assert proto.alt_emb is not None
    assert proto.sample_count == 2
    assert (
        abs(part_aware_cosine_sim(e1, e1, part_vis_q=(1.0, 0.2), part_vis_p=(1.0, 0.2)) - 1.0)
        < 1e-6
    )

    # CameraProjector H ~ -H invariance
    h_mat = np.array([[0.05, 0.0, -10.0], [0.0, 0.05, -5.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    p_pos = CameraProjector(CameraCalib("c1", (640, 480), homography_3x3=h_mat))
    p_neg = CameraProjector(CameraCalib("c1", (640, 480), homography_3x3=-h_mat))
    assert p_pos.project_point((300.0, 200.0)) == p_neg.project_point((300.0, 200.0))

    topo = CameraTopology(
        [TransitionEdge("c1", "c2", min_dt_ms=100, max_dt_ms=10000, max_speed_mps=30.0)],
        class_compat_groups={"car": "4w", "van": "4w", "bike": "2w"},
    )
    ok = topo.check_pair(
        "c1",
        "c2",
        1000,
        3000,
        class_src="car",
        class_dst="van",
        world_samples_src=[(2000, 0.0, 0.0)],
        world_samples_dst=[(2200, 10.0, 0.0)],
    )
    assert ok.feasible is True
    bad = topo.check_pair("c1", "c2", 1000, 3000, class_src="car", class_dst="bike")
    assert bad.feasible is False and bad.reason == "class_incompatible"


@given(
    vec=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=8,
    )
)
@settings(max_examples=30)
def test_vector_gallery_cosine_and_self_sim_property(vec: list[float]) -> None:
    arr = np.asarray(vec, dtype=np.float32)
    if float(np.linalg.norm(arr)) < 1e-4:
        arr[0] = 1.0
    gal = PythonVectorGallery(dim=8)
    gal.upsert("u1", "g1", "c1", "car", 0, 100, arr)
    hits = gal.search(arr, top_k=1, min_sim=-1.0)
    assert len(hits) == 1
    assert abs(hits[0].sim - 1.0) < 1e-5


def test_qdrant_vector_gallery_memory_smoke() -> None:
    qgal = QdrantVectorGallery(collection_name="test_m1_qdrant", dim=4, location=":memory:")
    qgal.upsert("u1", "g1", "c1", "car", 100, 200, [1.0, 0.0, 0.0, 0.0], exact_key="51A-12345")
    qgal.upsert("u2", "g2", "c2", "bus", 300, 400, [0.0, 1.0, 0.0, 0.0])

    assert len(qgal) == 2
    assert len(qgal.lookup_exact_key("51A-12345")) == 1
    hits = qgal.search([0.99, 0.01, 0.0, 0.0], top_k=2, allowed_classes=["car"])
    assert [h.uid for h in hits] == ["u1"]
    assert qgal.rebind_global_id("g1", "g1_merged") == 1
    assert qgal.evict_older_than(250) == 1
    assert qgal.delete_by_uids(["u2"]) == 1
    assert len(qgal) == 0


def test_cmc_edge_cases_and_kalman_inv_conf_var_modes() -> None:
    cmc = SparseFlowCMC(CMCConfig(downscale=1.0, min_features=8, min_inliers=5))
    # Invalid / empty / float32 frame
    w_empty = cmc.estimate(np.zeros((0, 10, 3), dtype=np.uint8), frame_id=0, ts_ms=0)
    assert np.allclose(w_empty, np.eye(2, 3))
    assert cmc.last_fallback_reason == "empty_frame"

    w_f32 = cmc.estimate(np.zeros((64, 64, 3), dtype=np.float32), frame_id=0, ts_ms=0)  # type: ignore[arg-type]
    assert np.allclose(w_f32, np.eye(2, 3))
    assert cmc.last_fallback_reason == "empty_frame"

    # Textured 2D grayscale & 4-channel BGRA frames work
    rng = np.random.default_rng(77)
    gray0 = np.zeros((160, 200), dtype=np.uint8)
    for _ in range(120):
        cv2.circle(
            gray0,
            (int(rng.integers(15, 185)), int(rng.integers(15, 145))),
            4,
            int(rng.integers(100, 255)),
            -1,
        )
    gray1 = cv2.warpAffine(
        gray0, np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float32), (200, 160)
    )
    cmc.estimate(gray0, frame_id=0, ts_ms=0)
    w_gray = cmc.estimate(gray1, frame_id=1, ts_ms=40)
    assert cmc.last_fallback_reason is None
    assert abs(float(w_gray[0, 2]) - 5.0) < 1.0

    bgra0 = cv2.cvtColor(gray0, cv2.COLOR_GRAY2BGRA)
    bgra1 = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGRA)
    cmc.reset()
    cmc.estimate(bgra0, frame_id=0, ts_ms=0)
    w_bgra = cmc.estimate(bgra1, frame_id=1, ts_ms=40)
    assert cmc.last_fallback_reason is None
    assert abs(float(w_bgra[1, 2]) + 3.0) < 1.0

    # Non-monotonic frame_id and decreasing ts_ms
    cmc.estimate(bgra1, frame_id=1, ts_ms=80)
    assert cmc.last_fallback_reason == "non_monotonic_frame"
    cmc.estimate(bgra1, frame_id=2, ts_ms=60)
    assert cmc.last_fallback_reason == "non_monotonic_frame"

    # Resolution change
    cmc.estimate(np.zeros((120, 160, 3), dtype=np.uint8), frame_id=3, ts_ms=100)
    assert cmc.last_fallback_reason == "resolution_changed"

    # Kalman inv_conf_var, damp_pos_velocity=False, min_box_size=1.0, init_pos_uses_qp=True
    k_cfg = KalmanConfig(
        sigma_p=0.05,
        sigma_qp=0.02,
        sigma_s=0.05,
        sigma_qs=0.02,
        nsa_mode="inv_conf_var",
        damp_pos_velocity=False,
        min_box_size=1.0,
        init_pos_uses_qp=True,
        coasting_velocity_damping=0.5,
    )
    st = initiate_kalman((10.0, 20.0, 10.2, 20.2), k_cfg)
    assert float(st.mean[2]) == 1.0 and float(st.mean[3]) == 1.0
    expected_var_x = (2.0 * k_cfg.sigma_qp * 1.0) ** 2
    assert np.isclose(float(st.cov[0, 0]), expected_var_x, rtol=1e-12)

    # Lost predict keeps vx/vy, damps vw/vh, and clamps size >= 1.0 with non-negative velocity
    st.mean[4] = 4.0
    st.mean[5] = -2.0
    st.mean[6] = -5.0
    st.mean[7] = -3.0
    st_lost = predict_kalman(st, k_cfg, is_lost=True)
    assert float(st_lost.mean[4]) == 4.0
    assert float(st_lost.mean[5]) == -2.0
    assert float(st_lost.mean[2]) == 1.0
    assert float(st_lost.mean[6]) == 0.0
    assert float(st_lost.mean[7]) == 0.0

    # Inv-conf NSA measurement update preserves SPD covariance
    st_upd = update_kalman(st_lost, (14.0, 18.0, 34.0, 48.0), 0.8, k_cfg)
    assert np.allclose(st_upd.cov, st_upd.cov.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(st_upd.cov))) > 0.0


def test_reid_helpers_pooling_modes_topology_and_gallery_clear() -> None:
    # point_in_polygon
    tri = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert point_in_polygon((5.0, 5.0), tri) is True
    assert point_in_polygon((15.0, 5.0), tri) is False
    assert point_in_polygon((0.0, 5.0), tri) is True  # boundary edge
    assert point_in_polygon((10.0, 10.0), tri) is True  # boundary vertex
    assert point_in_polygon((1.0, 1.0), [(0.0, 0.0), (2.0, 2.0)]) is False

    # compute_pairwise_max_iou
    assert compute_pairwise_max_iou(np.zeros((0, 4), dtype=np.float64)).shape == (0,)
    assert np.allclose(
        compute_pairwise_max_iou(np.array([[0.0, 0.0, 10.0, 10.0]])),
        np.array([0.0]),
    )
    ious = compute_pairwise_max_iou(
        np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [5.0, 0.0, 10.0, 10.0],
                [100.0, 100.0, 10.0, 10.0],
            ]
        )
    )
    assert np.allclose(ious, np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]), atol=1e-9)

    # compute_crop_sharpness
    tex = np.zeros((80, 80, 3), dtype=np.uint8)
    for y in range(10, 70, 4):
        for x in range(10, 70, 4):
            if ((x + y) // 4) % 2 == 0:
                tex[y : y + 4, x : x + 4] = 220
    raw_sharp = compute_crop_sharpness(tex, (10.0, 10.0, 70.0, 70.0))
    assert raw_sharp > 10.0
    norm_sharp = compute_crop_sharpness(
        tex, (10.0, 10.0, 70.0, 70.0), sharpness_ref=raw_sharp * 2.0
    )
    assert abs(norm_sharp - 0.5) < 1e-6
    assert compute_crop_sharpness(tex, (10.0, 10.0, 11.0, 11.0)) == 0.0
    assert compute_crop_sharpness(tex, (200.0, 200.0, 220.0, 220.0)) == 0.0
    with pytest.raises(ValueError):
        compute_crop_sharpness(np.zeros((16,), dtype=np.uint8), (0.0, 0.0, 4.0, 4.0))

    # WeightedQualityPooler.pool modes & validation
    e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    sm = WeightedQualityPooler.pool(
        [e0, e1, e2],
        [0.1, 0.9, 0.2],
        mode="softmax",
        gamma=4.0,
        expected_dim=4,
        max_samples=2,
    )
    assert abs(float(np.linalg.norm(sm)) - 1.0) < 1e-6
    assert float(sm[0]) == 0.0 and float(sm[1]) > float(sm[2])

    qw = WeightedQualityPooler.pool([e0, e1], [0.2, 0.8], mode="quality_weighted", expected_dim=4)
    assert abs(float(np.linalg.norm(qw)) - 1.0) < 1e-6

    um = WeightedQualityPooler.pool(
        np.stack([e0, e1, e2]),
        [0.1, 0.9, 0.2],
        mode="uniform_mean",
        max_samples=2,
        expected_dim=4,
    )
    assert float(um[0]) == 0.0 and np.isclose(float(um[1]), float(um[2]), atol=1e-6)

    for bad_embs, bad_quals in [
        ([], []),
        (np.array([[1.0, 0.0]], dtype=np.float32), [True]),
        (np.array([[float("nan"), 0.0]], dtype=np.float32), [1.0]),
        (np.array([[1.0, 0.0]], dtype=np.float32), [1.0]),  # wrong expected_dim=4
        (np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float32), [1.0, 1.0]),
    ]:
        with pytest.raises(AppError) as pool_exc:
            WeightedQualityPooler.pool(bad_embs, bad_quals, mode="uniform_mean", expected_dim=4)
        assert pool_exc.value.code_str == "CV_MTMC_001"

    # CameraProjector & CameraCalib extensions
    h_id = np.eye(3, dtype=np.float64)
    ext = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    proj = CameraProjector(
        CameraCalib(
            "c_ext",
            (640, 480),
            homography_3x3=h_id,
            extrinsic_matrix=ext,
            cam_origin_xyz=(0.0, 0.0, 100.0),
            max_world_dist_m=15.0,
            max_meters_per_pixel=None,
            distance_2d=True,
        )
    )
    assert proj.project_point((5.0, 3.0)) == (5.0, 3.0)
    assert proj.project_point((-1.0, 3.0)) is None  # x_fwd <= 0 rejected
    assert proj.project_point((float("nan"), 3.0)) is None

    topo = CameraTopology(
        [TransitionEdge("c1", "c2", min_dt_ms=100, max_dt_ms=5000, mu_ms=1200.0, sigma_ms=300.0)]
    )
    assert topo.check_pair("c1", "c2", 0, 1200).feasible is True

    # PythonVectorGallery & QdrantVectorGallery allowed_camera_ids + clear
    py_gal = PythonVectorGallery(dim=4)
    q_gal = QdrantVectorGallery(collection_name="test_cam_clear", dim=4, location=":memory:")
    for gal in (py_gal, q_gal):
        gal.upsert("u1", "g1", "c1", "car", 0, 100, [1.0, 0.0, 0.0, 0.0])
        gal.upsert("u2", "g2", "c2", "car", 0, 100, [0.99, 0.1, 0.0, 0.0])
        hits_c1 = gal.search([1.0, 0.0, 0.0, 0.0], top_k=5, allowed_camera_ids=["c1"], min_sim=0.0)
        assert [h.uid for h in hits_c1] == ["u1"]
        assert gal.search([1.0, 0.0, 0.0, 0.0], top_k=5, allowed_camera_ids=[], min_sim=0.0) == []
        gal.clear()
        assert len(gal) == 0
        assert gal.search([1.0, 0.0, 0.0, 0.0], top_k=5, min_sim=-1.0) == []


def test_p1_preset_size_ratio_max_one_python_rust_parity() -> None:
    cfg = UnifiedTrackerConfig.p1_cmc_preset(size_ratio_max=1.0)
    assert cfg.size_ratio_max == 1.0
    py_trk = UnifiedTracker(cfg, backend="python")
    rs_trk = UnifiedTracker(cfg, backend="rust")
    det_f0 = [RawDetection(xyxy=(10.0, 10.0, 50.0, 50.0), conf=0.9, class_id=2)]
    det_f1 = [RawDetection(xyxy=(12.0, 12.0, 62.0, 62.0), conf=0.9, class_id=2)]
    for fi, dets in ((0, det_f0), (1, det_f1)):
        py_res = py_trk.update(dets, frame_idx=fi, ts_ms=fi * 100)
        rs_res = rs_trk.update(dets, frame_idx=fi, ts_ms=fi * 100)
        assert len(py_res) == len(rs_res)
        for p, r in zip(py_res, rs_res, strict=True):
            assert p.track_id == r.track_id
            assert np.allclose(p.xyxy, r.xyxy, atol=1e-9)
