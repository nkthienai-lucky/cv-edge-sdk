"""Unit tests for cv-edge-sdk v0.2.1 zero-copy/SIMD/lazy-hub performance upgrades."""

from __future__ import annotations

import base64
import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cv_edge_sdk.inference import TrtMultiTensorRunner, sha256_file, write_sidecar_meta
from cv_edge_sdk.reid import VectorGallery
from cv_edge_sdk.runtime import LiveFrameHub


class _FakeTensor:
    def __init__(self, arr: np.ndarray, *, dtype: Any) -> None:
        self.arr = np.asarray(arr)
        self.dtype = dtype

    def to(self, *, dtype: Any) -> _FakeTensor:
        return _FakeTensor(self.arr, dtype=dtype)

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
            "a": _FakeTensor(a, dtype="f32"),
            "b": _FakeTensor(b, dtype="f32"),
        }
    )
    assert set(gpu_out.keys()) == {"sum", "diff"}
    assert np.allclose(gpu_out["sum"].arr, a + b)
    assert np.allclose(gpu_out["diff"].arr, a - b)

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

    q = rng.standard_normal(768).astype(np.float32)
    py_hits = py_gal.search(q, top_k=10, min_sim=-1.0)
    rs_hits = rs_gal.search(q, top_k=10, min_sim=-1.0)

    assert len(rs_hits) == 10
    assert [h.uid for h in rs_hits] == [h.uid for h in py_hits]
    max_diff = max(abs(r.sim - p.sim) for r, p in zip(rs_hits, py_hits, strict=True))
    assert max_diff < 1e-5
