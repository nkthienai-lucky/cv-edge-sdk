"""Unit tests for cv-edge-sdk v0.2.1 zero-copy/SIMD/lazy-hub performance upgrades."""

from __future__ import annotations

import base64
import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cv_edge_sdk.inference import TrtMultiTensorRunner, sha256_file, write_sidecar_meta
from cv_edge_sdk.observability import AppError
from cv_edge_sdk.reid import VectorGallery
from cv_edge_sdk.runtime import LiveFrameHub


class _FakeTensor:
    def __init__(self, arr: np.ndarray, *, dtype: Any, device: str = "cuda:0") -> None:
        self.arr = np.asarray(arr)
        self.dtype = dtype
        self.device = device

    def to(self, *, dtype: Any | None = None, device: str | None = None) -> _FakeTensor:
        next_arr = self.arr
        if dtype == "f32":
            next_arr = next_arr.astype(np.float32)
        elif dtype == "f16":
            next_arr = next_arr.astype(np.float16)
        return _FakeTensor(
            next_arr,
            dtype=dtype if dtype is not None else self.dtype,
            device=device if device is not None else self.device,
        )

    def is_contiguous(self) -> bool:
        return bool(self.arr.flags["C_CONTIGUOUS"])

    def contiguous(self) -> _FakeTensor:
        return _FakeTensor(np.ascontiguousarray(self.arr), dtype=self.dtype)

    def data_ptr(self) -> int:
        return int(self.arr.ctypes.data)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self.arr.shape)

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.arr.astype(np.float32), dtype="f32")

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.arr


class _StreamAwareCudaNamespace:
    def __init__(self) -> None:
        self.created_streams = 0
        self.wait_stream_calls = 0

    def is_available(self) -> bool:
        return True

    def current_stream(self, _device: str) -> Any:
        class _CurStream:
            cuda_stream = 111

            def synchronize(self) -> None:
                return None

        return _CurStream()

    def Stream(self, device: str) -> Any:  # noqa: N802
        self.created_streams += 1
        parent = self

        class _DedicatedStream:
            cuda_stream = 98765

            def wait_stream(self, _other: Any) -> None:
                parent.wait_stream_calls += 1

            def synchronize(self) -> None:
                return None

        return _DedicatedStream()


class _StreamAwareTorch:
    float32 = "f32"
    float16 = "f16"
    int32 = "i32"
    int8 = "i8"
    bool = "bool"
    int64 = "i64"
    uint8 = "u8"
    bfloat16 = "bf16"

    def __init__(self) -> None:
        self.cuda = _StreamAwareCudaNamespace()
        self.empty_calls = 0

    def as_tensor(self, arr: np.ndarray, *, device: str) -> _FakeTensor:
        return _FakeTensor(np.array(arr, copy=True), dtype="f32")

    def empty(self, shape: tuple[int, ...], *, dtype: Any, device: str) -> _FakeTensor:
        self.empty_calls += 1
        return _FakeTensor(np.zeros(shape, dtype=np.float32), dtype=dtype)


class _FakeTrtContext:
    def __init__(self, expected_inputs: dict[str, np.ndarray]) -> None:
        self._expected_inputs = expected_inputs
        self._ptrs: dict[str, int] = {}

    def set_input_shape(self, _name: str, _shape: tuple[int, ...]) -> bool:
        return True

    def get_tensor_shape(self, _name: str) -> tuple[int, ...]:
        return (2, 3)

    def set_tensor_address(self, name: str, ptr: int) -> None:
        self._ptrs[name] = ptr

    def execute_async_v3(self, _stream_ptr: int) -> bool:
        a_view = self._expected_inputs["a"]
        b_view = self._expected_inputs["b"]
        for name, vals in (("sum", a_view + b_view), ("diff", a_view - b_view)):
            buf = (ctypes.c_float * vals.size).from_address(self._ptrs[name])
            np.ctypeslib.as_array(buf).reshape(vals.shape)[:] = vals
        return True


class _FakeTrtEngine:
    def __init__(self, expected_inputs: dict[str, np.ndarray]) -> None:
        self.num_io_tensors = 4
        self._expected_inputs = expected_inputs
        self._names = ("a", "b", "sum", "diff")

    def get_tensor_name(self, idx: int) -> str:
        return self._names[idx]

    def get_tensor_mode(self, name: str) -> str:
        return "IN" if name in ("a", "b") else "OUT"

    def get_tensor_dtype(self, _name: str) -> str:
        return "FLOAT"

    def create_execution_context(self) -> _FakeTrtContext:
        return _FakeTrtContext(self._expected_inputs)


class _FakeTrtMod:
    __version__ = "10.16.1.11"

    class DataType:
        FLOAT = "FLOAT"
        HALF = "HALF"
        INT32 = "INT32"
        INT8 = "INT8"
        BOOL = "BOOL"

    class TensorIOMode:
        INPUT = "IN"
        OUTPUT = "OUT"

    class Logger:
        WARNING = 2

        def __init__(self, _sev: int) -> None:
            pass

    def __init__(self, expected_inputs: dict[str, np.ndarray]) -> None:
        self._expected_inputs = expected_inputs

    def Runtime(self, _logger: Any) -> Any:
        expected = self._expected_inputs

        class _Rt:
            def deserialize_cuda_engine(self, _raw: bytes) -> _FakeTrtEngine:
                return _FakeTrtEngine(expected)

        return _Rt()


def test_live_frame_hub_lazy_b64_and_subscriber_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = LiveFrameHub()
    assert not hub.has_subscribers
    assert hub.subscriber_count == 0

    b64_calls = 0
    real_b64encode = base64.b64encode

    def _counting_b64encode(data: bytes) -> bytes:
        nonlocal b64_calls
        b64_calls += 1
        return real_b64encode(data)

    monkeypatch.setattr(base64, "b64encode", _counting_b64encode)

    seq = hub.publish({"frame_idx": 1}, jpeg_bytes=b"\xff\xd8dummy_jpeg")
    assert seq == 1
    assert b64_calls == 0

    _, meta_only = hub.snapshot(include_frame=False)
    assert meta_only == {"frame_idx": 1}
    assert b64_calls == 0

    _, with_frame = hub.snapshot(include_frame=True)
    assert with_frame is not None and "jpeg_b64" in with_frame
    assert b64_calls == 1
    _, with_frame_cached = hub.snapshot(include_frame=True)
    assert with_frame_cached == with_frame
    assert b64_calls == 1

    with hub.subscribe():
        assert hub.has_subscribers
        assert hub.subscriber_count == 1
        with hub.subscribe():
            assert hub.subscriber_count == 2
        assert hub.subscriber_count == 1
    assert not hub.has_subscribers
    assert hub.subscriber_count == 0

    with pytest.raises(RuntimeError, match="boom"), hub.subscribe():
        assert hub.subscriber_count == 1
        raise RuntimeError("boom")
    assert hub.subscriber_count == 0
    assert not hub.has_subscribers


def test_trt_multi_tensor_runner_dedicated_stream_pooled_bufs_and_gpu_tensors(
    tmp_path: Path,
) -> None:
    engine_path = tmp_path / "stream_test.engine"
    engine_path.write_bytes(b"TRT_BYTES")
    write_sidecar_meta(engine_path, {"engine_sha256": sha256_file(engine_path)})

    fake_torch = _StreamAwareTorch()
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([[0.5, 1.5, 2.5], [1.0, 2.0, 3.0]], dtype=np.float32)

    runner = TrtMultiTensorRunner(
        engine_path,
        strict_meta=True,
        trt_mod=_FakeTrtMod({"a": a, "b": b}),
        torch_mod=fake_torch,
    )
    assert fake_torch.cuda.created_streams == 1

    out1 = runner.infer({"a": a, "b": b}, check_finite=False)
    empty_after_first = fake_torch.empty_calls
    out2 = runner.infer({"a": a, "b": b})
    assert fake_torch.empty_calls == empty_after_first
    assert fake_torch.cuda.wait_stream_calls == 2
    assert np.allclose(out1["sum"], a + b)
    assert np.allclose(out2["diff"], a - b)

    gpu_out = runner.infer_gpu_tensors(
        {
            "a": _FakeTensor(a, dtype="f32", device="cpu"),
            "b": _FakeTensor(b.T.copy().T, dtype="f32", device="cuda:0"),
        }
    )
    assert set(gpu_out.keys()) == {"sum", "diff"}
    assert np.allclose(gpu_out["sum"].arr, a + b)
    assert np.allclose(gpu_out["diff"].arr, a - b)

    bad_a = a.copy()
    bad_a[0, 0] = np.nan
    with pytest.raises(AppError) as nan_exc:
        runner.infer({"a": bad_a, "b": b}, check_finite=True)
    assert nan_exc.value.code == "CV_MODEL_002"
    # check_finite=False skips finite scan while preserving non-empty ndarray guard
    _ = runner.infer({"a": bad_a, "b": b}, check_finite=False)
    with pytest.raises(AppError) as empty_exc:
        runner.infer({"a": np.zeros((0, 3), dtype=np.float32), "b": b}, check_finite=False)
    assert empty_exc.value.code == "CV_MODEL_002"

    runner.close()
    assert runner._stream is None
    assert not runner._output_buffers


def test_rust_gallery_zero_copy_avx2_and_topk_parity() -> None:
    py_gal = VectorGallery(dim=768, backend="python", max_entries=1000)
    rs_gal = VectorGallery(dim=768, backend="auto", max_entries=1000)
    if rs_gal.backend_name != "rust":
        pytest.skip("cv_edge_sdk_rs extension not installed in current env")

    rng = np.random.default_rng(42)
    for i in range(250):
        vec = rng.standard_normal(768).astype(np.float32)
        cls_lbl = "car" if i % 2 == 0 else "person"
        py_gal.upsert(f"u{i}", f"g{i}", "cam0", cls_lbl, i * 40, i * 40 + 40, vec)
        rs_gal.upsert(f"u{i}", f"g{i}", "cam0", cls_lbl, i * 40, i * 40 + 40, vec)

    q = rng.standard_normal(768).astype(np.float64)
    py_hits = py_gal.search(q, top_k=10, min_sim=-1.0)
    rs_hits = rs_gal.search(q, top_k=10, min_sim=-1.0)

    assert len(rs_hits) == 10
    assert [h.uid for h in rs_hits] == [h.uid for h in py_hits]
    max_diff = max(abs(r.sim - p.sim) for r, p in zip(rs_hits, py_hits, strict=True))
    assert max_diff < 1e-5

    assert rs_gal.search(q, top_k=0, min_sim=-1.0) == []
    assert len(rs_gal.search(q, top_k=500, min_sim=-1.0)) == len(rs_gal)

    # Strided 1-D numpy slice fallback + raw Rust concurrency (RwLock under py.detach)
    raw_rs = rs_gal._impl
    strided_base = rng.standard_normal(1536).astype(np.float32)
    strided_vec = strided_base[::2]
    assert not strided_vec.flags["C_CONTIGUOUS"]
    assert len(raw_rs.search(strided_vec, top_k=5, min_sim=-1.0)) == 5

    def _worker_search(idx: int) -> int:
        vec = rng.standard_normal(768).astype(np.float32)
        return len(raw_rs.search(vec, top_k=5, min_sim=-1.0)) + idx * 0

    def _worker_upsert(idx: int) -> None:
        vec = rng.standard_normal(768).astype(np.float32)
        raw_rs.upsert(f"conc_{idx}", f"g_conc_{idx}", "cam1", "person", 1000, 1040, vec)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = []
        for idx in range(60):
            futs.append(pool.submit(_worker_search, idx))
            futs.append(pool.submit(_worker_upsert, idx))
        for fut in futs:
            fut.result()
    assert len(rs_gal) == 310


def test_rust_multicam_engine_batch_packed_analytics_and_reset() -> None:
    from cv_edge_sdk.tracking.tracker import RustMultiCamEngine

    if RustMultiCamEngine is None:
        pytest.skip("cv_edge_sdk_rs extension not compiled with RustMultiCamEngine")

    cam_specs = []
    for c in range(2):
        cam_specs.append(
            {
                "frame_wh": (1000, 1000),
                "detect_phase": c % 2,
                "tracker_config": {
                    "min_consecutive_frames": 1,
                    "instant_confirm_conf": 0.5,
                    "compute_occlusion": False,
                    "oru_require_lost": True,
                },
                "analytics_config": {
                    "camera_id": f"cam_{c}",
                    "reference_width": 1000.0,
                    "reference_height": 1000.0,
                    "homography_matrix": [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0],
                    "default_speed_limit_kmh": 50.0,
                    "track_stale_sec": 2.0,
                    "counting_lines": [
                        {
                            "line_id": "line0",
                            "p1_norm": (0.0, 0.2),
                            "p2_norm": (1.0, 0.2),
                            "in_label": "in",
                            "out_label": "out",
                            "countable_classes": [0, 1],
                            "cooldown_sec": 2.0,
                            "min_step_px": 1.0,
                        }
                    ],
                    "lane_zones": [
                        {
                            "zone_id": "lane0",
                            "polygon_norm": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                            "allowed_classes": [1],
                            "allowed_direction_world": (0.0, -1.0),
                            "speed_limit_kmh": 40.0,
                        }
                    ],
                    "violations": {
                        "wrong_way_min_frames": 3,
                        "overspeed_min_frames": 3,
                        "wrong_lane_min_frames": 3,
                        "wrong_lane_min_sec": 0.2,
                    },
                },
            }
        )

    engine = RustMultiCamEngine(cam_specs)
    total_flows = 0
    seen_viols: set[str] = set()
    for f in range(10):
        y2 = 170.0 + f * 20.0
        boxes = np.array(
            [
                [480.0, y2 - 40.0, 520.0, y2, 0.90],
                [480.0, y2 - 40.0, 520.0, y2, 0.90],
            ],
            dtype=np.float32,
        )
        classes = np.array([0, 0], dtype=np.int64)
        res = engine.step_batch_packed(
            cam_indices=[0, 1],
            frame_indices=[f, f],
            ts_ms_list=[1000 + f * 100, 1000 + f * 100],
            clip_times=[(1000 + f * 100) / 1000.0] * 2,
            did_detect=[True, True],
            det_slot_for_cam=[0, 1],
            detect_stride=1,
            analytics_on_detect_only=False,
            need_reid=(f == 9),
            build_overlay=True,
            det_boxes=boxes,
            det_classes=classes,
            det_offsets=[0, 1, 2],
        )
        assert len(res) == 2
        for n_trks, ov_rows, flows, viols, reid_trks in res:
            assert n_trks == 1
            assert len(ov_rows) == 1
            total_flows += len(flows)
            for v in viols:
                seen_viols.add(v[1])
            if f == 9:
                assert reid_trks is not None and len(reid_trks) == 1
            else:
                assert reid_trks is None

    assert total_flows == 2
    assert {"WRONG_WAY", "WRONG_LANE", "OVERSPEED"}.issubset(seen_viols)
    totals = engine.flow_totals(0)
    assert totals["line0"]["in"][0] == 1
    engine.reset()
    assert engine.pop_all_closed_tracks() == []
    assert engine.flow_totals(0) == {"line0": {"in": {}, "out": {}}}

    with pytest.raises(ValueError, match=r"\(N, 5\)"):
        engine.step_batch_packed(
            cam_indices=[0],
            frame_indices=[0],
            ts_ms_list=[0],
            clip_times=[0.0],
            did_detect=[True],
            det_slot_for_cam=[0],
            detect_stride=1,
            analytics_on_detect_only=False,
            need_reid=False,
            build_overlay=False,
            det_boxes=np.zeros((0, 3), dtype=np.float32),
            det_classes=np.zeros((0,), dtype=np.int64),
            det_offsets=[0, 0],
        )
