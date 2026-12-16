"""Unit tests for Wave 4 Stage 4 Re-ID, SoA VectorGallery, SHM IPC, and SQLite WAL."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pytest

from cv_edge_sdk import __version__
from cv_edge_sdk.reid.gallery import VectorGallery
from cv_edge_sdk.reid.pooling import WeightedQualityPooler
from cv_edge_sdk.reid.quality_gate import LazyQualityGate, LazyQualityGateConfig
from cv_edge_sdk.runtime import OverlayHub, ShmLatestSlot, SQLiteWalConnection


def test_sdk_version_bumped_to_040() -> None:
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 4, 0)


def test_shm_latest_slot_bytes_array_json() -> None:
    name = f"cv_edge_test_{uuid.uuid4().hex[:12]}"
    with ShmLatestSlot(name, slot_bytes=4096, create=True) as writer:
        reader = ShmLatestSlot(name, slot_bytes=4096, create=False)
        try:
            assert writer.current_seq() == 0
            assert reader.read_bytes() is None

            seq1 = writer.write_json({"cam": "c1", "tracks": [1, 2]})
            assert seq1 == 1
            got1 = reader.read_json(after_seq=0)
            assert got1 is not None
            assert got1[0] == 1
            assert got1[1] == {"cam": "c1", "tracks": [1, 2]}
            assert reader.read_json(after_seq=1) is None

            arr = np.arange(24, dtype=np.float32).reshape(4, 6)
            seq2 = writer.write_array(arr)
            assert seq2 == 2
            got2 = reader.read_array(dtype=np.float32, shape=(4, 6), after_seq=1)
            assert got2 is not None
            assert got2[0] == 2
            np.testing.assert_allclose(got2[1], arr)
        finally:
            reader.close()


def test_overlay_hub_and_sqlite_wal_pragmas(tmp_path: Path) -> None:
    hub = OverlayHub()
    assert not hub.has_subscribers
    with hub.subscribe():
        assert hub.has_subscribers
        assert hub.latest() == (0, None)
        s1 = hub.publish({"cam0": [{"id": 7}]})
        assert s1 == 1
        seq, snap = hub.latest(after_seq=0)
        assert seq == 1
        assert snap == {"cam0": [{"id": 7}]}
        assert hub.latest(after_seq=1) == (1, None)

    db_file = tmp_path / "edge.db"
    with SQLiteWalConnection(db_file) as db:
        assert db.query_journal_mode() == "wal"
        row_temp = db.fetchone("PRAGMA temp_store")
        row_cache = db.fetchone("PRAGMA cache_size")
        assert row_temp is not None and int(row_temp[0]) == 2  # MEMORY
        assert row_cache is not None and int(row_cache[0]) == -16384
        ckpt = db.checkpoint("PASSIVE")
        assert len(ckpt) == 3

    with SQLiteWalConnection("file::memory:?cache=shared") as mem_db:
        mem_db.execute("CREATE TABLE t(id INTEGER PRIMARY KEY)")
        mem_db.execute("INSERT INTO t VALUES (1)")
        assert mem_db.fetchone("SELECT id FROM t") == (1,)


def test_python_vector_gallery_search_batch() -> None:
    rng = np.random.default_rng(123)
    dim = 64
    vecs = rng.normal(size=(8, dim)).astype(np.float32)

    g_py = VectorGallery(dim=dim, max_entries=6, backend="python")
    for idx in range(8):
        g_py.upsert(
            uid=f"u{idx}",
            global_id=f"g{idx // 2}",
            camera_id=f"cam{idx % 3}",
            class_label="car",
            t_start_ms=idx * 100,
            t_end_ms=idx * 100 + 50,
            emb=vecs[idx],
            alt_emb=vecs[(idx + 1) % 8] if idx % 2 == 0 else None,
            part_vis=(1.0, 1.0) if idx % 3 != 0 else (0.2, 1.0),
            exact_key=f"K{idx}" if idx % 4 == 0 else None,
        )

    assert len(g_py) == 6
    assert g_py.search_batch(np.zeros((0, dim), dtype=np.float32)) == []
    q_batch = np.stack([vecs[5], vecs[7]], axis=0)
    res_py = g_py.search_batch(q_batch, top_k=3, part_vis_q=[(1.0, 1.0), (0.3, 1.0)])
    assert len(res_py) == 2
    assert all(len(r) == 3 for r in res_py)


def test_vector_gallery_soa_batch_rebind_and_quantized() -> None:
    pytest.importorskip("cv_edge_sdk_rs")
    rng = np.random.default_rng(123)
    dim = 64
    vecs = rng.normal(size=(8, dim)).astype(np.float32)

    g_rust = VectorGallery(dim=dim, max_entries=6, backend="rust")
    g_py = VectorGallery(dim=dim, max_entries=6, backend="python")
    for idx in range(8):
        kwargs = {
            "uid": f"u{idx}",
            "global_id": f"g{idx // 2}",
            "camera_id": f"cam{idx % 3}",
            "class_label": "car",
            "t_start_ms": idx * 100,
            "t_end_ms": idx * 100 + 50,
            "emb": vecs[idx],
            "alt_emb": vecs[(idx + 1) % 8] if idx % 2 == 0 else None,
            "part_vis": (1.0, 1.0) if idx % 3 != 0 else (0.2, 1.0),
            "exact_key": f"K{idx}" if idx % 4 == 0 else None,
        }
        g_rust.upsert(**kwargs)
        g_py.upsert(**kwargs)

    assert len(g_rust) == 6
    assert len(g_py) == 6
    # Empty query batch fast return
    assert g_rust.search_batch(np.zeros((0, dim), dtype=np.float32)) == []
    assert g_py.search_batch(np.zeros((0, dim), dtype=np.float32)) == []

    q_batch = np.stack([vecs[5], vecs[7]], axis=0)
    assert g_rust.search(vecs[5], top_k=0) == []
    assert g_rust.search(vecs[5], top_k=-3) == []
    assert g_rust.search_batch(q_batch, top_k=0) == [[], []]
    assert g_rust.search_batch(q_batch, top_k=-1) == [[], []]
    pv_qs = [(1.0, 1.0), (0.3, 1.0)]
    res_rust = g_rust.search_batch(q_batch, top_k=3, part_vis_q=pv_qs)
    res_py = g_py.search_batch(q_batch, top_k=3, part_vis_q=pv_qs)
    assert len(res_rust) == 2
    for row_r, row_p in zip(res_rust, res_py, strict=True):
        assert [h.uid for h in row_r] == [h.uid for h in row_p]
        for hr, hp in zip(row_r, row_p, strict=True):
            assert abs(hr.sim - hp.sim) < 1e-4

    # Symmetric i8 quantized path accuracy check on unoccluded queries
    res_i8 = g_rust.search_batch(q_batch, top_k=1, approximate=True)
    assert res_i8[0][0].uid in {"u4", "u5"}
    assert res_i8[0][0].sim > 0.99
    assert res_i8[1][0].uid in {"u6", "u7"}
    assert res_i8[1][0].sim > 0.99

    # O(k) gid_index rebind + alt_emb swap-remove integrity
    assert g_rust.rebind_global_id("g3", "g_merged") == 2
    hits_rebound = g_rust.search(vecs[7], top_k=1)
    assert hits_rebound[0].global_id == "g_merged"
    assert g_rust.delete_by_uids(["u6"]) == 1
    assert g_rust.rebind_global_id("g_merged", "g_final") == 1


def test_weighted_pooler_linear_and_quality_gate_vectorized() -> None:
    rng = np.random.default_rng(7)
    embs = rng.normal(size=(5, 32)).astype(np.float32)
    embs[2] = 0.0  # verify zero-norm row stays finite & zeroed
    quals = np.array([0.8, 0.2, 0.9, 0.5, 0.4], dtype=np.float32)
    pooled = WeightedQualityPooler.pool(embs, quals, mode="linear")
    assert pooled.shape == (32,)
    assert abs(float(np.linalg.norm(pooled)) - 1.0) < 1e-5

    gate = LazyQualityGate(
        LazyQualityGateConfig(
            default_min_area=400.0,
            max_overlap_iou=0.45,
            min_sharpness=5.0,
            edge_margin_px=5.0,
        )
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    items = [
        (1, "car", (20.0, 20.0, 100.0, 100.0)),
        (2, "car", (22.0, 22.0, 102.0, 102.0)),  # overlaps strongly with 1
        (3, "car", (150.0, 40.0, 230.0, 140.0)),
        (4, "car", (1.0, 40.0, 60.0, 100.0)),  # fails edge margin
    ]
    cands = gate.evaluate(
        frame,
        items,
        frame_idx=1,
        ts_ms=100,
        sharpness_overrides={1: 20.0, 2: 20.0, 3: 30.0, 4: 40.0},
    )
    assert [c.track_id for c in cands] == [3]
