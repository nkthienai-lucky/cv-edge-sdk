"""Unit tests for Wave 4A pure-CPU optimizations: quality gate, gallery search_batch, SHM IPC."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import numpy as np
import pytest

from cv_edge_sdk import __version__
from cv_edge_sdk.reid.gallery import PythonVectorGallery
from cv_edge_sdk.reid.quality_gate import (
    LazyQualityGate,
    LazyQualityGateConfig,
    compute_crop_sharpness,
)
from cv_edge_sdk.runtime.shm_ipc import ShmLatestSlot


def test_version_bumped_to_0_5_0() -> None:
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 5, 0)


def test_compute_crop_sharpness_downscales_and_returns_finite_value() -> None:
    rng = np.random.default_rng(7)
    tex = rng.integers(0, 255, size=(400, 400, 3), dtype=np.uint8)
    s_default = compute_crop_sharpness(tex, (10.0, 10.0, 310.0, 310.0))
    s_full = compute_crop_sharpness(tex, (10.0, 10.0, 310.0, 310.0), max_side=None)
    assert s_default > 0.0
    assert s_full > 0.0
    assert np.isfinite(s_default)


def test_lazy_quality_gate_skips_sharpness_when_untriggered() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    gate = LazyQualityGate(
        LazyQualityGateConfig(
            default_min_area=100.0,
            min_sharpness=5.0,
            refresh_interval_frames=10,
            aspect_shift_ratio=0.5,
        )
    )
    items = [(1, "car", (40.0, 40.0, 140.0, 140.0))]

    # First frame always triggers ("initial") -> sharpness IS evaluated.
    with patch("cv_edge_sdk.reid.quality_gate._crop_sharpness", return_value=25.0) as m_sharp:
        cands = gate.select(frame, items, frame_idx=0, ts_ms=0)
        assert len(cands) == 1
        assert m_sharp.call_count == 1

    # Commit a very high best_quality so max_possible_quality < best_quality + 0.08 on frame 1.
    gate._states[1].best_quality = 0.99
    with patch("cv_edge_sdk.reid.quality_gate._crop_sharpness", return_value=25.0) as m_sharp:
        cands_skip = gate.evaluate(frame, items, frame_idx=1, ts_ms=33)
        assert cands_skip == []
        assert m_sharp.call_count == 0


def test_python_vector_gallery_search_batch_parity() -> None:
    rng = np.random.default_rng(42)
    gal = PythonVectorGallery(dim=32)
    for idx in range(25):
        emb = rng.normal(size=32).astype(np.float32)
        alt = rng.normal(size=32).astype(np.float32) if idx % 3 == 0 else None
        pv = (0.3, 0.9) if idx % 5 == 0 else (0.9, 0.95)
        gal.upsert(
            uid=f"cam{idx % 3}:{idx}",
            global_id=f"g{idx % 7}",
            camera_id=f"cam{idx % 3}",
            class_label="car" if idx % 2 == 0 else "truck",
            t_start_ms=idx * 100,
            t_end_ms=idx * 100 + 50,
            emb=emb,
            alt_emb=alt,
            part_vis=pv,
        )

    queries = rng.normal(size=(6, 32)).astype(np.float32)
    part_vis_q = [(0.9, 0.9), (0.25, 0.95), (0.85, 0.35), (0.9, 0.9), (0.5, 0.5), (0.95, 0.95)]

    batch_hits = gal.search_batch(
        queries,
        top_k=5,
        exclude_camera_id="cam1",
        min_sim=0.1,
        part_vis_q=part_vis_q,
    )
    assert len(batch_hits) == 6
    for i in range(6):
        single = gal.search(
            queries[i],
            top_k=5,
            exclude_camera_id="cam1",
            min_sim=0.1,
            part_vis_q=part_vis_q[i],
        )
        assert [(h.uid, round(h.sim, 5)) for h in batch_hits[i]] == [
            (h.uid, round(h.sim, 5)) for h in single
        ]


def test_shm_latest_slot_read_array_into_and_orjson_roundtrip() -> None:
    name = f"test_shm_w4_{uuid.uuid4().hex[:10]}"
    arr = np.arange(24, dtype=np.float32).reshape(4, 6)
    with ShmLatestSlot(name, slot_bytes=1024, create=True) as writer:
        reader = ShmLatestSlot(name, slot_bytes=1024, create=False)
        try:
            seq1 = writer.write_array(arr, ts_sec=12.5)
            out = np.empty_like(arr)
            res = reader.read_array_into(out, after_seq=0)
            assert res is not None
            r_seq, r_ts = res
            assert r_seq == seq1
            assert r_ts == pytest.approx(12.5)
            np.testing.assert_array_equal(out, arr)
            assert reader.read_array_into(out, after_seq=seq1) is None

            writer.write_json({"ok": True, "vals": [1, 2, 3]}, ts_sec=15.0)
            j_res = reader.read_json(after_seq=seq1)
            assert j_res is not None
            assert j_res[1] == {"ok": True, "vals": [1, 2, 3]}

            # Zero-sized contiguous buffer should succeed without memoryview.cast crash.
            empty = np.empty((0, 4), dtype=np.float32)
            seq_e = writer.write_array(empty, ts_sec=16.0)
            empty_out = np.empty((0, 4), dtype=np.float32)
            res_e = reader.read_array_into(empty_out, after_seq=seq_e - 1)
            assert res_e is not None and res_e[0] == seq_e

            # Object dtype must be rejected for memory safety.
            obj_arr = np.empty((2,), dtype=object)
            with pytest.raises(ValueError, match="object dtype"):
                reader.read_array_into(obj_arr)
        finally:
            reader.close()


def test_wave4_hardening_edges() -> None:
    from cv_edge_sdk.observability.errors import AppError
    from cv_edge_sdk.runtime import shm_ipc

    # float32 image does not crash CV_16S path.
    img_f32 = np.random.default_rng(1).uniform(0, 255, size=(64, 64)).astype(np.float32)
    assert compute_crop_sharpness(img_f32, (2.0, 2.0, 60.0, 60.0)) > 0.0

    # Mixed bool in sequence & empty part_vis_q raise AppError.
    gal = PythonVectorGallery(dim=4)
    with pytest.raises(AppError):
        gal.search_batch([[True, 1.0, 0.0, 0.0]])  # type: ignore[list-item]
    with pytest.raises(AppError):
        gal.search_batch(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), part_vis_q=[])

    # Mocked _orjson path + TypeError fallback in write_json/read_json.
    calls: list[str] = []

    class _FakeOrjson:
        @staticmethod
        def dumps(obj: object) -> bytes:
            calls.append("dumps")
            if "bad" in obj:  # type: ignore[operator]
                raise TypeError("unsupported key")
            return b'{"fast":true}'

        @staticmethod
        def loads(raw: bytes) -> object:
            calls.append("loads")
            return {"fast": raw == b'{"fast":true}'}

    name = f"test_shm_orjson_{uuid.uuid4().hex[:10]}"
    with (
        patch.object(shm_ipc, "_orjson", _FakeOrjson),
        ShmLatestSlot(name, slot_bytes=512, create=True) as slot,
    ):
        seq_f = slot.write_json({"ok": 1})
        out_f = slot.read_json(after_seq=seq_f - 1)
        assert out_f is not None and out_f[1] == {"fast": True}
        seq_fb = slot.write_json({"bad": 2})
        assert seq_fb > seq_f
        assert calls == ["dumps", "loads", "dumps"]
