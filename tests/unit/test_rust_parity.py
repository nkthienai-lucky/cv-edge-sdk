"""Rust PyO3 (cv_edge_sdk_rs) vs Pure-Python parity tests."""

from __future__ import annotations

import numpy as np
import pytest

from cv_edge_sdk.observability import AppError
from cv_edge_sdk.reid import PythonVectorGallery, VectorGallery
from cv_edge_sdk.tracking import (
    PythonUnifiedTracker,
    RawDetection,
    UnifiedTracker,
    UnifiedTrackerConfig,
)

try:
    import cv_edge_sdk_rs  # noqa: F401

    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False

pytestmark = pytest.mark.skipif(not _HAS_RUST, reason="cv_edge_sdk_rs wheel not installed")


def _synthetic_detection_sequence() -> list[tuple[int, int, list[RawDetection]]]:
    seq: list[tuple[int, int, list[RawDetection]]] = []
    for f in range(35):
        ts = f * 40
        dets = [
            RawDetection(
                (100.0 + f * 6.0, 120.0 + f * 1.5, 160.0 + f * 6.0, 210.0 + f * 1.5), 0.90, 2
            ),
            RawDetection(
                (400.0 - f * 4.0, 220.0 + f * 2.0, 470.0 - f * 4.0, 300.0 + f * 2.0), 0.82, 12
            ),
        ]
        # Temporarily drop track 1 on frames 10..12 to test coasting + ORU re-association
        if 10 <= f <= 12:
            dets = [dets[1]]
        # Add low-confidence detection on frame 18
        if f == 18:
            dets.append(RawDetection((600.0, 300.0, 650.0, 360.0), 0.22, 99))
        seq.append((f, ts, dets))
    return seq


@pytest.mark.parametrize("preset_name", ["p1_cmc", "p2_perspective"])
def test_unified_tracker_rust_python_parity(preset_name: str) -> None:
    if preset_name == "p1_cmc":
        cfg = UnifiedTrackerConfig.p1_cmc_preset(lost_track_buffer_frames=8)
    else:
        cfg = UnifiedTrackerConfig.p2_perspective_preset(
            lost_track_buffer_frames=8,
            class_compat_groups={2: 1, 12: 1, 99: 2},
        )

    py_trk = PythonUnifiedTracker(cfg)
    rs_trk = UnifiedTracker(cfg, backend="rust")
    assert rs_trk.backend_name == "rust"

    max_abs_diff = 0.0
    warp = np.array([[1.0, 0.0, 0.8], [0.0, 1.0, -0.3]], dtype=np.float64)

    for f, ts, dets in _synthetic_detection_sequence():
        if preset_name == "p2_perspective" and f in (5, 15, 25):
            py_out = py_trk.predict_only(f, ts, (1280, 720), is_stride_skip=True, affine_warp=warp)
            rs_out = rs_trk.predict_only(f, ts, (1280, 720), is_stride_skip=True, affine_warp=warp)
        else:
            aff = warp if preset_name == "p1_cmc" else None
            py_out = py_trk.update(dets, f, ts, frame_wh=(1280, 720), affine_warp=aff)
            rs_out = rs_trk.update(dets, f, ts, frame_wh=(1280, 720), affine_warp=aff)

        assert [o.track_id for o in py_out] == [o.track_id for o in rs_out]
        assert [o.class_id for o in py_out] == [o.class_id for o in rs_out]
        for po, ro in zip(py_out, rs_out, strict=True):
            diff = max(abs(a - b) for a, b in zip(po.xyxy, ro.xyxy, strict=True))
            max_abs_diff = max(max_abs_diff, diff)
            assert po.hits == ro.hits
            assert po.time_since_update == ro.time_since_update
            assert po.is_occluded == ro.is_occluded

    assert max_abs_diff <= 1e-9
    assert py_trk.flush_closed() == rs_trk.flush_closed()


def test_vector_gallery_rust_python_parity_and_lru() -> None:
    rng = np.random.default_rng(2026)
    dim = 512
    py_gal = PythonVectorGallery(dim=dim, max_entries=60)
    rs_gal = VectorGallery(dim=dim, max_entries=60, backend="rust")
    assert rs_gal.backend_name == "rust"

    classes = ["car", "motorbike", "bus", "person"]
    for i in range(90):
        vec = rng.standard_normal(dim).astype(np.float32)
        alt = rng.standard_normal(dim).astype(np.float32) if i % 4 == 0 else None
        pv = (0.9, 0.25) if i % 5 == 0 else (1.0, 1.0)
        ek = f"KEY-{i // 3}" if i % 2 == 0 else None
        args = (f"u{i}", f"g{i // 2}", f"cam{i % 3}", classes[i % 4], i * 100, i * 100 + 50, vec)
        py_gal.upsert(*args, alt_emb=alt, part_vis=pv, exact_key=ek)
        rs_gal.upsert(*args, alt_emb=alt, part_vis=pv, exact_key=ek)

    assert len(py_gal) == len(rs_gal) == 60

    q = rng.standard_normal(dim).astype(np.float32)
    py_hits = py_gal.search(
        q,
        top_k=10,
        allowed_classes=["car", "bus"],
        exclude_camera_id="cam0",
        min_t_ms=3200,
        part_vis_q=(0.95, 0.3),
    )
    rs_hits = rs_gal.search(
        q,
        top_k=10,
        allowed_classes=["car", "bus"],
        exclude_camera_id="cam0",
        min_t_ms=3200,
        part_vis_q=(0.95, 0.3),
    )
    assert [h.uid for h in py_hits] == [h.uid for h in rs_hits]
    max_sim_diff = max(abs(a.sim - b.sim) for a, b in zip(py_hits, rs_hits, strict=True))
    assert max_sim_diff <= 1e-6

    py_class_hits = py_gal.search(
        q,
        top_k=5,
        class_label="car",
        exclude_uids=["u88", "u84"],
        min_t_ms=3000,
        max_t_ms=8000,
    )
    rs_class_hits = rs_gal.search(
        q,
        top_k=5,
        class_label="car",
        exclude_uids=["u88", "u84"],
        min_t_ms=3000,
        max_t_ms=8000,
    )
    assert [h.uid for h in py_class_hits] == [h.uid for h in rs_class_hits]
    assert "u88" not in [h.uid for h in rs_class_hits]

    py_ek = py_gal.lookup_exact_key("KEY-24", include_embeddings=True)
    rs_ek = rs_gal.lookup_exact_key("KEY-24", include_embeddings=True)
    assert [h.uid for h in py_ek] == [h.uid for h in rs_ek]
    for pe, re_hit in zip(py_ek, rs_ek, strict=True):
        assert pe.emb is not None and re_hit.emb is not None
        assert float(np.max(np.abs(pe.emb - re_hit.emb))) <= 1e-6

    assert py_gal.rebind_global_id("g20", "g_merged") == rs_gal.rebind_global_id("g20", "g_merged")
    assert py_gal.evict_older_than(4500) == rs_gal.evict_older_than(4500)
    assert py_gal.delete_by_uids(["u80", "u81"]) == rs_gal.delete_by_uids(["u80", "u81"])
    assert len(py_gal) == len(rs_gal)

    # allowed_camera_ids filtering and clear() parity
    py_cam_hits = py_gal.search(
        q,
        top_k=10,
        allowed_camera_ids=["cam1", "cam2"],
        min_sim=-1.0,
    )
    rs_cam_hits = rs_gal.search(
        q,
        top_k=10,
        allowed_camera_ids=["cam1", "cam2"],
        min_sim=-1.0,
    )
    assert [h.uid for h in py_cam_hits] == [h.uid for h in rs_cam_hits]
    assert all(h.camera_id in {"cam1", "cam2"} for h in rs_cam_hits)
    assert py_gal.search(q, top_k=5, allowed_camera_ids=[]) == []
    assert rs_gal.search(q, top_k=5, allowed_camera_ids=[]) == []

    py_gal.clear()
    rs_gal.clear()
    assert len(py_gal) == len(rs_gal) == 0
    assert py_gal.search(q, top_k=5, min_sim=-1.0) == []
    assert rs_gal.search(q, top_k=5, min_sim=-1.0) == []
    assert py_gal.lookup_exact_key("KEY-24") == []
    assert rs_gal.lookup_exact_key("KEY-24") == []


def test_rust_backends_strict_input_guards() -> None:
    rs_trk = UnifiedTracker(UnifiedTrackerConfig(), backend="rust")
    with pytest.raises(AppError) as trk_exc:
        rs_trk.update([RawDetection((0.0, 0.0, 10.0, 10.0), True, 0)], 0, 0)  # type: ignore[arg-type]
    assert trk_exc.value.code_str == "CV_TRACK_001"

    rs_gal = VectorGallery(dim=4, backend="rust")
    with pytest.raises(AppError) as gal_exc:
        rs_gal.upsert("u1", "g1", "c1", "car", 0, 10, [0.0, 0.0, 0.0, 0.0])
    assert gal_exc.value.code_str == "CV_MTMC_001"

    with pytest.raises(AppError) as bool_gal_exc:
        rs_gal.upsert("u1", "g1", "c1", "car", 0, 10, np.array([True, False, False, False]))
    assert bool_gal_exc.value.code_str == "CV_MTMC_001"

    with pytest.raises(AppError) as dim2_gal_exc:
        rs_gal.upsert("u1", "g1", "c1", "car", 0, 10, np.ones((1, 4), dtype=np.float32))
    assert dim2_gal_exc.value.code_str == "CV_MTMC_001"

    with pytest.raises(AppError) as type_gal_exc:
        rs_gal.upsert("u1", "g1", "c1", "car", 0, 10, "abcd")  # type: ignore[arg-type]
    assert type_gal_exc.value.code_str == "CV_MTMC_001"

    with pytest.raises(AppError) as warp_exc:
        rs_trk.predict_only(0, 0, affine_warp=np.eye(3, dtype=np.float64))
    assert warp_exc.value.code_str == "CV_TRACK_001"


def test_parity_class_voting_tie_allocate_on_confirm_and_exact_key_overwrite() -> None:
    # 1. Class voting tie-break & allocate_id_on_confirm=True tentative drop
    cfg = UnifiedTrackerConfig.p1_cmc_preset(
        allocate_id_on_confirm=True,
        enable_class_voting=True,
        cross_class_matching=True,
        cross_class_min_biou=0.2,
        min_consecutive_frames=2,
        instant_confirm_conf=0.95,
        fast_confirm_conf=0.95,
        tentative_max_miss=0,
    )
    py_trk = PythonUnifiedTracker(cfg)
    rs_trk = UnifiedTracker(cfg, backend="rust")

    # Frame 0: spawn tentative box that will disappear on frame 1 (must NOT burn track_id=1)
    # and a second box confirming on frame 1 with tied vote sums (0.6 on class 5, 0.6 on class 2).
    seq = [
        (
            0,
            0,
            [
                RawDetection((10.0, 10.0, 40.0, 40.0), 0.60, 1),
                RawDetection((200.0, 200.0, 260.0, 260.0), 0.60, 5),
            ],
        ),
        (1, 40, [RawDetection((202.0, 200.0, 262.0, 260.0), 0.60, 2)]),
    ]
    for f, ts, dets in seq:
        py_out = py_trk.update(dets, f, ts)
        rs_out = rs_trk.update(dets, f, ts)
        assert [(o.track_id, o.class_id) for o in py_out] == [
            (o.track_id, o.class_id) for o in rs_out
        ]
    # Track confirmed on frame 1 gets track_id=1 (not 2) and tie-breaks 0.6 vs 0.6 to class_id=2
    assert rs_out[0].track_id == 1
    assert rs_out[0].class_id == 2

    # 2. VectorGallery exact_key overwrite + LRU eviction index cleanup
    py_g = PythonVectorGallery(dim=4, max_entries=2)
    rs_g = VectorGallery(dim=4, max_entries=2, backend="rust")
    for g in (py_g, rs_g):
        g.upsert("u1", "g1", "c1", "car", 0, 10, [1.0, 0.0, 0.0, 0.0], exact_key="OLD-KEY")
        g.upsert("u1", "g1", "c1", "car", 0, 20, [1.0, 0.0, 0.0, 0.0], exact_key="NEW-KEY")
        assert g.lookup_exact_key("OLD-KEY") == []
        assert len(g.lookup_exact_key("NEW-KEY")) == 1
        g.upsert("u2", "g2", "c1", "car", 20, 30, [0.0, 1.0, 0.0, 0.0], exact_key="K2")
        g.upsert("u3", "g3", "c1", "car", 30, 40, [0.0, 0.0, 1.0, 0.0], exact_key="K3")
        assert g.lookup_exact_key("NEW-KEY") == []
        assert len(g.lookup_exact_key("K3")) == 1


def test_p1_cmc_preset_full_feature_rust_python_parity() -> None:
    cfg = UnifiedTrackerConfig.p1_cmc_preset(lost_track_buffer_frames=4, size_ratio_max=2.2)
    py_trk = PythonUnifiedTracker(cfg)
    rs_trk = UnifiedTracker(cfg, backend="rust")
    assert rs_trk.backend_name == "rust"

    warp = np.array([[0.998, -0.01, 1.2], [0.01, 0.998, -0.6]], dtype=np.float64)

    # Sequence covering:
    # - multi-class per_class_order (class 2 & class 5)
    # - tentative confirm (frames 0..1) and tentative drop (frame 0 only at (700, 700))
    # - overlapping same-class & cross-class occlusion (frame 2..3)
    # - Stage 4 low-conf match while active (frame 4, conf=0.25) vs lost (frame 6, conf=0.25)
    # - size-ratio rejection (frame 5 huge jump box for class 2)
    # - track expiration -> mid-stream pop_closed_tracks() (frames 6..12)
    frames: list[tuple[int, int, list[RawDetection]]] = [
        (
            0,
            0,
            [
                RawDetection((100.0, 100.0, 160.0, 160.0), 0.85, 2),
                RawDetection((110.0, 105.0, 170.0, 165.0), 0.80, 5),
                RawDetection((700.0, 400.0, 750.0, 450.0), 0.60, 2),
            ],
        ),
        (
            1,
            40,
            [
                RawDetection((104.0, 101.0, 164.0, 161.0), 0.88, 2),
                RawDetection((114.0, 106.0, 174.0, 166.0), 0.82, 5),
            ],
        ),
        (
            2,
            80,
            [
                RawDetection((108.0, 102.0, 168.0, 162.0), 0.90, 2),
                RawDetection((112.0, 104.0, 172.0, 164.0), 0.84, 5),
                RawDetection((300.0, 200.0, 360.0, 260.0), 0.86, 2),
            ],
        ),
        (
            3,
            120,
            [
                RawDetection((112.0, 103.0, 172.0, 163.0), 0.88, 2),
                RawDetection((304.0, 202.0, 364.0, 262.0), 0.86, 2),
            ],
        ),
        (
            4,
            160,
            [
                # Low-conf detection keeps active class 2 track alive via Stage 4
                RawDetection((116.0, 104.0, 176.0, 164.0), 0.25, 2),
                RawDetection((308.0, 204.0, 368.0, 264.0), 0.87, 2),
            ],
        ),
        (
            5,
            200,
            [
                # Huge size jump (3.5x width/height) rejected by size_ratio_max=2.2 (wh mode)
                RawDetection((60.0, 50.0, 270.0, 260.0), 0.90, 2),
                RawDetection((312.0, 206.0, 372.0, 266.0), 0.88, 2),
            ],
        ),
        (
            6,
            240,
            [
                # Low-conf det when track 1 is lost must NOT match (stage4_low_include_lost=False)
                RawDetection((120.0, 106.0, 180.0, 166.0), 0.25, 2),
                RawDetection((316.0, 208.0, 376.0, 268.0), 0.89, 2),
            ],
        ),
        (7, 280, [RawDetection((320.0, 210.0, 380.0, 270.0), 0.89, 2)]),
        (8, 320, [RawDetection((324.0, 212.0, 384.0, 272.0), 0.89, 2)]),
        (9, 360, [RawDetection((328.0, 214.0, 388.0, 274.0), 0.89, 2)]),
        (10, 400, [RawDetection((332.0, 216.0, 392.0, 276.0), 0.89, 2)]),
    ]

    max_abs_diff = 0.0
    popped_py = []
    popped_rs = []

    for f, ts, dets in frames:
        py_out = py_trk.update(dets, f, ts, frame_wh=(1280, 720), affine_warp=warp)
        rs_out = rs_trk.update(dets, f, ts, frame_wh=(1280, 720), affine_warp=warp)

        assert [o.track_id for o in py_out] == [o.track_id for o in rs_out]
        assert [o.class_id for o in py_out] == [o.class_id for o in rs_out]
        for po, ro in zip(py_out, rs_out, strict=True):
            diff = max(abs(a - b) for a, b in zip(po.xyxy, ro.xyxy, strict=True))
            max_abs_diff = max(max_abs_diff, diff)
            assert po.hits == ro.hits
            assert po.time_since_update == ro.time_since_update
            assert po.is_occluded == ro.is_occluded

        assert py_trk.alive_track_count == rs_trk.alive_track_count
        assert py_trk.pending_track_count == rs_trk.pending_track_count

        cp = py_trk.pop_closed_tracks()
        cr = rs_trk.pop_closed_tracks()
        assert cp == cr
        popped_py.extend(cp)
        popped_rs.extend(cr)

    assert len(popped_py) >= 1
    assert max_abs_diff <= 1e-9

    flushed_py = py_trk.flush_closed()
    flushed_rs = rs_trk.flush_closed()
    assert flushed_py == flushed_rs
    assert len(flushed_rs) >= 1
    assert all(rec.total_frames >= 1 for rec in flushed_rs)


def test_p1_preset_size_ratio_max_one_rust_parity() -> None:
    cfg = UnifiedTrackerConfig.p1_cmc_preset(size_ratio_max=1.0)
    py_trk = UnifiedTracker(cfg, backend="python")
    rs_trk = UnifiedTracker(cfg, backend="rust")
    det_f0 = [RawDetection(xyxy=(10.0, 10.0, 50.0, 50.0), conf=0.9, class_id=2)]
    det_f1 = [RawDetection(xyxy=(12.0, 12.0, 62.0, 62.0), conf=0.9, class_id=2)]
    for fi, dets in ((0, det_f0), (1, det_f1)):
        py_res = py_trk.update(dets, frame_idx=fi, ts_ms=fi * 100)
        rs_res = rs_trk.update(dets, frame_idx=fi, ts_ms=fi * 100)
        assert [p.track_id for p in py_res] == [r.track_id for r in rs_res]
        for p, r in zip(py_res, rs_res, strict=True):
            assert np.allclose(p.xyxy, r.xyxy, atol=1e-9)
