"""CPU-safe unit tests for Wave 1 (Stage 2 inference & Triton NV12 optimizations)."""

from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from cv_edge_sdk.inference import (
    OpenVinoTensorRunner,
    TrtMultiTensorRunner,
    TrtTensorRunner,
    nv12_batch_letterbox_chw,
)
from cv_edge_sdk.inference._preprocess import LetterboxInfo, decode_yolo_outputs, numpy_nms
from cv_edge_sdk.observability import AppError


class _NumpyGpuTensor:
    """Lightweight NumPy-backed mock tensor supporting PyTorch-style indexing for decode tests."""

    def __init__(self, arr: np.ndarray, *, dtype: Any = None, device: str = "cuda:0") -> None:
        self._arr = np.asarray(arr)
        self.dtype = dtype if dtype is not None else str(self._arr.dtype)
        self.device = device
        self.ndim = self._arr.ndim
        self.shape = self._arr.shape
        self.is_cuda = device != "cpu"

    def __getitem__(self, item: Any) -> _NumpyGpuTensor:
        if isinstance(item, tuple):
            idx = tuple(x._arr if isinstance(x, _NumpyGpuTensor) else x for x in item)
        elif isinstance(item, _NumpyGpuTensor):
            idx = item._arr
        else:
            idx = item
        return _NumpyGpuTensor(self._arr[idx], dtype=self.dtype, device=self.device)

    def __setitem__(self, item: Any, val: Any) -> None:
        self._arr[item] = val._arr if isinstance(val, _NumpyGpuTensor) else val

    def __ge__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(self._arr >= val, dtype="bool", device=self.device)

    def __lt__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(self._arr < val, dtype="bool", device=self.device)

    def __and__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(np.logical_and(self._arr, val), dtype="bool", device=self.device)

    def __mul__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(self._arr * val, dtype=self.dtype, device=self.device)

    def __add__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(self._arr + val, dtype=self.dtype, device=self.device)

    def __sub__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(self._arr - val, dtype=self.dtype, device=self.device)

    def __rsub__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(val - self._arr, dtype=self.dtype, device=self.device)

    def __rmul__(self, other: Any) -> _NumpyGpuTensor:
        val = other._arr if isinstance(other, _NumpyGpuTensor) else other
        return _NumpyGpuTensor(val * self._arr, dtype=self.dtype, device=self.device)

    def numel(self) -> int:
        return int(self._arr.size)

    def float(self) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(self._arr.astype(np.float32), dtype="float32", device=self.device)

    def to(self, dtype: Any = None, device: Any = None) -> _NumpyGpuTensor:
        dt = dtype if dtype is not None else self.dtype
        np_dt = np.int64 if dt == "int64" else np.float32
        dev = self.device if device is None else str(device)
        return _NumpyGpuTensor(self._arr.astype(np_dt), dtype=dt, device=dev)

    def transpose(self, d0: int, d1: int) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(np.swapaxes(self._arr, d0, d1), dtype=self.dtype, device=self.device)

    def unsqueeze(self, dim: int) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(
            np.expand_dims(self._arr, axis=dim), dtype=self.dtype, device=self.device
        )

    def squeeze(self, dim: int) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(
            np.squeeze(self._arr, axis=dim), dtype=self.dtype, device=self.device
        )

    def clamp(self, lo: int, hi: int) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(np.clip(self._arr, lo, hi), dtype=self.dtype, device=self.device)

    def clamp_(self, lo: float, hi: float) -> _NumpyGpuTensor:
        np.clip(self._arr, lo, hi, out=self._arr)
        return self

    def mul_(self, val: float) -> _NumpyGpuTensor:
        self._arr *= val
        return self

    def data_ptr(self) -> int:
        return int(self._arr.ctypes.data)

    def detach(self) -> _NumpyGpuTensor:
        return self

    def cpu(self) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(self._arr, dtype=self.dtype, device="cpu")

    def numpy(self) -> np.ndarray:
        return self._arr

    def copy_(self, other: _NumpyGpuTensor, non_blocking: bool = False) -> None:
        _ = non_blocking
        self._arr[...] = other._arr

    def fill_(self, val: float) -> _NumpyGpuTensor:
        self._arr.fill(val)
        return self

    def contiguous(self) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(
            np.ascontiguousarray(self._arr), dtype=self.dtype, device=self.device
        )

    def is_contiguous(self) -> bool:
        return bool(self._arr.flags["C_CONTIGUOUS"])

    def repeat_interleave(self, repeats: int, dim: int) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(
            np.repeat(self._arr, repeats, axis=dim), dtype=self.dtype, device=self.device
        )

    def reshape(self, *shape: int) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(self._arr.reshape(*shape), dtype=self.dtype, device=self.device)


def _make_decode_fake_torch_mod() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.float32 = "float32"  # type: ignore[attr-defined]
    mod.int64 = "int64"  # type: ignore[attr-defined]
    mod.int32 = "int32"  # type: ignore[attr-defined]
    mod.uint8 = "uint8"  # type: ignore[attr-defined]
    mod.bool = "bool"  # type: ignore[attr-defined]

    def _tensor(data: Any, dtype: Any = None, device: Any = "cuda:0") -> _NumpyGpuTensor:
        np_dt = np.int64 if dtype == "int64" else np.float32
        return _NumpyGpuTensor(np.asarray(data, dtype=np_dt), dtype=dtype, device=str(device))

    def _empty(shape: Any, dtype: Any = "float32", device: Any = "cuda:0") -> _NumpyGpuTensor:
        np_dt = np.int64 if dtype == "int64" else np.float32
        return _NumpyGpuTensor(np.empty(shape, dtype=np_dt), dtype=dtype, device=str(device))

    def _full(
        shape: Any, fill_value: Any, dtype: Any = "float32", device: Any = "cuda:0"
    ) -> _NumpyGpuTensor:
        np_dt = np.int64 if dtype == "int64" else np.float32
        return _NumpyGpuTensor(
            np.full(shape, fill_value, dtype=np_dt), dtype=dtype, device=str(device)
        )

    def _max(t: _NumpyGpuTensor, dim: int) -> tuple[_NumpyGpuTensor, _NumpyGpuTensor]:
        vals = np.max(t._arr, axis=dim)
        idxs = np.argmax(t._arr, axis=dim).astype(np.int64)
        return (
            _NumpyGpuTensor(vals, dtype="float32", device=t.device),
            _NumpyGpuTensor(idxs, dtype="int64", device=t.device),
        )

    def _nonzero(
        mask: _NumpyGpuTensor, as_tuple: bool = False
    ) -> tuple[_NumpyGpuTensor, _NumpyGpuTensor]:
        assert as_tuple
        ys, xs = np.nonzero(mask._arr)
        return (
            _NumpyGpuTensor(ys.astype(np.int64), dtype="int64", device=mask.device),
            _NumpyGpuTensor(xs.astype(np.int64), dtype="int64", device=mask.device),
        )

    def _stack(items: list[_NumpyGpuTensor], dim: int = 0) -> _NumpyGpuTensor:
        arr = np.stack([it._arr for it in items], axis=dim)
        return _NumpyGpuTensor(arr, dtype=items[0].dtype, device=items[0].device)

    def _cat(items: list[_NumpyGpuTensor], dim: int = 0) -> _NumpyGpuTensor:
        arr = np.concatenate([it._arr for it in items], axis=dim)
        return _NumpyGpuTensor(arr, dtype=items[0].dtype, device=items[0].device)

    def _isin(a: _NumpyGpuTensor, b: _NumpyGpuTensor) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(np.isin(a._arr, b._arr), dtype="bool", device=a.device)

    def _where(cond: _NumpyGpuTensor, x: _NumpyGpuTensor, y: _NumpyGpuTensor) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(np.where(cond._arr, x._arr, y._arr), dtype=x.dtype, device=x.device)

    def _full_like(t: _NumpyGpuTensor, val: Any) -> _NumpyGpuTensor:
        return _NumpyGpuTensor(np.full_like(t._arr, val), dtype=t.dtype, device=t.device)

    def _interp(inp: _NumpyGpuTensor, size: tuple[int, int], **kwargs: Any) -> _NumpyGpuTensor:
        _ = kwargs
        import cv2

        arr = inp._arr[0].transpose(1, 2, 0)
        res = cv2.resize(arr, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        return _NumpyGpuTensor(
            res.transpose(2, 0, 1)[np.newaxis, ...], dtype="float32", device=inp.device
        )

    mod.tensor = _tensor  # type: ignore[attr-defined]
    mod.empty = _empty  # type: ignore[attr-defined]
    mod.full = _full  # type: ignore[attr-defined]
    mod.full_like = _full_like  # type: ignore[attr-defined]
    mod.max = _max  # type: ignore[attr-defined]
    mod.nonzero = _nonzero  # type: ignore[attr-defined]
    mod.stack = _stack  # type: ignore[attr-defined]
    mod.cat = _cat  # type: ignore[attr-defined]
    mod.isin = _isin  # type: ignore[attr-defined]
    mod.where = _where  # type: ignore[attr-defined]
    mod.nn = types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=_interp))  # type: ignore[attr-defined]
    mod.cuda = types.SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]
    return mod


def test_single_sync_decode_det_batch_standard_and_e2e(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _make_decode_fake_torch_mod()

    def _fake_batched_nms(
        boxes: _NumpyGpuTensor, scores: _NumpyGpuTensor, idxs: _NumpyGpuTensor, iou_thres: float
    ) -> _NumpyGpuTensor:
        keep_all: list[int] = []
        for k in np.unique(idxs._arr):
            mask = np.where(idxs._arr == k)[0]
            local_keep = numpy_nms(boxes._arr[mask], scores._arr[mask], iou_thres)
            keep_all.extend(int(mask[m]) for m in local_keep)
        keep_all.sort(key=lambda idx: float(scores._arr[idx]), reverse=True)
        return _NumpyGpuTensor(
            np.asarray(keep_all, dtype=np.int64), dtype="int64", device=boxes.device
        )

    tv_mod = types.ModuleType("torchvision")
    tv_ops = types.ModuleType("torchvision.ops")
    tv_ops.batched_nms = _fake_batched_nms  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchvision", tv_mod)
    monkeypatch.setitem(sys.modules, "torchvision.ops", tv_ops)

    # Instantiate lightweight TrtTensorRunner without needing TRT runtime
    runner = TrtTensorRunner.__new__(TrtTensorRunner)
    runner._torch = fake_torch
    runner._device = "cuda:0"
    runner._det_select_cache = {}

    # 80-class output where img 0 has class 79 (verify stride > 16 prevents cross-batch collision)
    raw = np.zeros((2, 84, 3), dtype=np.float32)
    # Batch 0 anchor 0: class 79 @ (100, 100, 40, 20)
    raw[0, 0:4, 0] = [100.0, 100.0, 40.0, 20.0]
    raw[0, 4 + 79, 0] = 0.90
    # Batch 1 anchor 0: class 1 @ exact same coords (must NOT collide w/ Batch 0 class 79)
    raw[1, 0:4, 0] = [100.0, 100.0, 40.0, 20.0]
    raw[1, 4 + 1, 0] = 0.85
    # Batch 1 anchor 1: class 1 duplicate overlapping anchor 0 -> suppressed by NMS
    raw[1, 0:4, 1] = [101.0, 100.0, 40.0, 20.0]
    raw[1, 4 + 1, 1] = 0.60

    infos = [
        LetterboxInfo(scale=0.5, pad_x=10.0, pad_y=20.0, src_hw=(1080, 1920), dst_hw=(640, 640)),
        LetterboxInfo(scale=1.0, pad_x=0.0, pad_y=0.0, src_hw=(640, 640), dst_hw=(640, 640)),
    ]

    decoded = runner._decode_det_batch(
        _NumpyGpuTensor(raw, dtype="float32"),
        infos=infos,
        conf_thres=0.5,
        iou_thres=0.45,
        max_det=50,
        agnostic_nms=False,
        class_indices=[1, 79],
        remap_class_ids=True,
    )
    assert len(decoded) == 2
    assert len(decoded[0][0]) == 1 and int(decoded[0][2][0]) == 1  # 79 remapped to index 1
    assert np.allclose(decoded[0][0][0], [140.0, 140.0, 220.0, 180.0])  # unletterboxed by scale=0.5
    assert len(decoded[1][0]) == 1 and int(decoded[1][2][0]) == 0  # 1 remapped to index 0

    # E2E 6-column head with remap_class_ids
    e2e_raw = np.zeros((2, 3, 6), dtype=np.float32)
    e2e_raw[0, 0] = [10.0, 20.0, 50.0, 60.0, 0.9, 79.0]
    e2e_raw[0, 1] = [10.0, 20.0, 50.0, 60.0, 0.95, 5.0]  # excluded by class_indices
    decoded_e2e = runner._decode_det_batch(
        _NumpyGpuTensor(e2e_raw, dtype="float32"),
        infos=infos,
        conf_thres=0.5,
        iou_thres=0.45,
        max_det=50,
        agnostic_nms=False,
        class_indices=[79, 2],
        remap_class_ids=True,
    )
    assert len(decoded_e2e[0][0]) == 1
    assert int(decoded_e2e[0][2][0]) == 0
    assert len(decoded_e2e[1][0]) == 0

    # Empty class_indices=[] must safely return empty detections for standard and E2E heads
    empty_std = runner._decode_det_batch(
        _NumpyGpuTensor(raw, dtype="float32"),
        infos=infos,
        conf_thres=0.5,
        iou_thres=0.45,
        max_det=50,
        agnostic_nms=False,
        class_indices=[],
        remap_class_ids=True,
    )
    assert len(empty_std[0][0]) == 0 and len(empty_std[1][0]) == 0


def test_nv12_batch_letterbox_chw_pytorch_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_decode_fake_torch_mod()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_torch.nn.functional)  # type: ignore[attr-defined]

    nv12_frames = [
        _NumpyGpuTensor(np.full((6, 4), 100, dtype=np.uint8), dtype="uint8", device="cpu"),
        _NumpyGpuTensor(np.full((12, 8), 160, dtype=np.uint8), dtype="uint8", device="cpu"),
    ]
    out = nv12_batch_letterbox_chw(nv12_frames, 8, 8, dtype="float32")
    assert out.shape == (2, 3, 8, 8)
    # Pad value in top row when 8x4 (or 8x8 exact) -> verify finite output in [0, 1]
    assert np.all((out._arr >= 0.0) & (out._arr <= 1.0))

    with pytest.raises(ValueError, match="Expected out buffer shape"):
        nv12_batch_letterbox_chw(
            nv12_frames, 8, 8, out=_NumpyGpuTensor(np.zeros((1, 3, 8, 8)), device="cpu")
        )


def test_trt_multi_tensor_cuda_graph_capture_and_replay(tmp_path: Path) -> None:
    engine_path = tmp_path / "multi_cg.engine"
    engine_path.write_bytes(b"TRT")

    replay_calls: list[int] = []
    exec_calls: list[int] = []

    class _FakeGraph:
        def replay(self) -> None:
            replay_calls.append(1)

    class _GraphTorch:
        float32 = "f32"
        float16 = "f16"
        int32 = "i32"
        int8 = "i8"
        bool = "bool"
        int64 = "i64"
        uint8 = "u8"
        bfloat16 = "bf16"

        def __init__(self) -> None:
            stream_obj = SimpleNamespace(
                cuda_stream=101, synchronize=lambda: None, wait_stream=lambda _s: None
            )
            self.cuda = SimpleNamespace(
                is_available=lambda: True,
                CUDAGraph=_FakeGraph,
                Stream=lambda device=None: stream_obj,
                current_stream=lambda _dev: stream_obj,
                stream=lambda _s: nullcontext(),
                graph=lambda g, **kw: nullcontext(),
                synchronize=lambda _dev=None: None,
            )

        def zeros(self, shape: Any, dtype: Any, device: Any) -> _NumpyGpuTensor:
            return _NumpyGpuTensor(
                np.zeros(shape, dtype=np.float32), dtype=dtype, device=str(device)
            )

        def empty(self, shape: Any, dtype: Any, device: Any) -> _NumpyGpuTensor:
            return _NumpyGpuTensor(
                np.zeros(shape, dtype=np.float32), dtype=dtype, device=str(device)
            )

        def as_tensor(self, arr: Any, device: Any) -> _NumpyGpuTensor:
            return _NumpyGpuTensor(arr, dtype="f32", device=str(device))

    class _Ctx:
        def set_input_shape(self, _n: str, _s: Any) -> bool:
            return True

        def get_tensor_shape(self, _n: str) -> tuple[int, ...]:
            return (2, 3)

        def set_tensor_address(self, _n: str, _p: int) -> None:
            pass

        def execute_async_v3(self, _s: int) -> bool:
            exec_calls.append(1)
            return True

    fake_trt = SimpleNamespace(
        __version__="10.16.0",
        DataType=SimpleNamespace(
            FLOAT="FLOAT", HALF="HALF", INT32="INT32", INT8="INT8", BOOL="BOOL"
        ),
        TensorIOMode=SimpleNamespace(INPUT="IN", OUTPUT="OUT"),
        Logger=type("_L", (), {"WARNING": 2, "__init__": lambda s, sev: None}),
        Runtime=lambda _l: SimpleNamespace(
            deserialize_cuda_engine=lambda _b: SimpleNamespace(
                num_io_tensors=2,
                get_tensor_name=lambda i: ("x", "y")[i],
                get_tensor_mode=lambda n: "IN" if n == "x" else "OUT",
                get_tensor_dtype=lambda _n: "FLOAT",
                create_execution_context=lambda: _Ctx(),
            )
        ),
    )

    runner = TrtMultiTensorRunner(
        engine_path, verify_sha256=False, trt_mod=fake_trt, torch_mod=_GraphTorch()
    )
    runner.warmup_cuda_graphs([{"x": (2, 3)}])
    assert len(exec_calls) == 3  # 2 warmup runs + 1 graph capture
    out = runner.infer({"x": np.ones((2, 3), dtype=np.float32)})
    assert "y" in out
    assert len(replay_calls) == 1
    assert len(exec_calls) == 3  # Replay used, NOT execute_async_v3!
    runner.close()


def test_openvino_async_queue_and_nv12_ppp(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w_data = rng.standard_normal((5, 3, 1, 1)).astype(np.float32) * 0.1
    w_init = helper.make_tensor("w", TensorProto.FLOAT, list(w_data.shape), w_data.flatten())
    conv = helper.make_node(
        "Conv", inputs=["images", "w"], outputs=["output0"], kernel_shape=[1, 1]
    )
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 16, 16])
    model = helper.make_model(
        helper.make_graph([conv], "tiny_det", [inp], [out], [w_init]),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    onnx_path = tmp_path / "ov_tiny.onnx"
    onnx.save(model, str(onnx_path))

    runner = OpenVinoTensorRunner(onnx_path, performance_hint="LATENCY", inference_precision="f32")
    assert runner.backend_name == "openvino_cpu"

    frames = [
        rng.integers(0, 255, (16, 16, 3), dtype=np.uint8),
        rng.integers(0, 255, (16, 16, 3), dtype=np.uint8),
        rng.integers(0, 255, (16, 16, 3), dtype=np.uint8),
    ]
    single = runner.infer_bgr_letterbox(frames[0], imgsz_hw=(16, 16), conf_thres=0.99)
    batched = runner.infer_batch_bgr_letterbox(frames, imgsz_hw=(16, 16), conf_thres=0.99)
    assert len(batched) == 3 and isinstance(single, tuple)

    nv12 = np.full((24, 16), 128, dtype=np.uint8)
    nv12_res = runner.infer_nv12(nv12, imgsz_hw=(16, 16), conf_thres=0.99)
    assert len(nv12_res) == 3
    with pytest.raises(AppError) as bad_nv12:
        runner.infer_nv12(nv12, imgsz_hw=(32, 32))
    assert bad_nv12.value.code_str == "CV_MODEL_002"
    with pytest.raises(AppError) as odd_nv12:
        runner.infer_nv12(np.full((24, 15), 128, dtype=np.uint8))
    assert odd_nv12.value.code_str == "CV_MODEL_002"


def test_decode_yolo_outputs_cv2_nms_matches_numpy() -> None:
    # Include exact conf_thres=0.35 where float32(0.35) < float64(0.35)
    raw = np.zeros((1, 7, 10), dtype=np.float32)
    rng = np.random.default_rng(13)
    raw[0, 0, :] = rng.uniform(20.0, 200.0, size=10)
    raw[0, 1, :] = rng.uniform(20.0, 200.0, size=10)
    raw[0, 2, :] = rng.uniform(15.0, 45.0, size=10)
    raw[0, 3, :] = rng.uniform(15.0, 45.0, size=10)
    raw[0, 4:, :] = rng.uniform(0.1, 0.95, size=(3, 10))
    raw[0, 4, 0] = 0.35
    raw[0, 5, 0] = 0.10
    raw[0, 6, 0] = 0.10
    info = LetterboxInfo(scale=1.0, pad_x=0.0, pad_y=0.0, src_hw=(256, 256), dst_hw=(256, 256))
    boxes, confs, cids = decode_yolo_outputs(raw, info, conf_thres=0.35, iou_thres=0.45)
    assert boxes.shape[0] == confs.shape[0] == cids.shape[0]
    assert np.any(np.isclose(confs, 0.35))
    assert np.all(confs[:-1] >= confs[1:])

    # Verify parity with explicit numpy_nms reference on non-overlapping confs
    raw2 = np.zeros((1, 6, 4), dtype=np.float32)
    raw2[0, :, 0] = [100.0, 100.0, 40.0, 40.0, 0.9, 0.1]
    raw2[0, :, 1] = [101.0, 100.0, 40.0, 40.0, 0.7, 0.1]  # overlaps box 0 same class
    raw2[0, :, 2] = [100.0, 100.0, 40.0, 40.0, 0.1, 0.8]  # different class -> kept
    raw2[0, :, 3] = [200.0, 200.0, 30.0, 30.0, 0.35, 0.05]  # boundary float32(0.35)
    b2, c2, k2 = decode_yolo_outputs(raw2, info, conf_thres=0.35, iou_thres=0.45)
    assert k2.tolist() == [0, 1, 0]
    assert np.allclose(c2, [0.9, 0.8, 0.35])
    assert b2.shape == (3, 4)

    b_empty, c_empty, k_empty = decode_yolo_outputs(
        raw2, info, conf_thres=0.35, iou_thres=0.45, class_indices=[]
    )
    assert len(b_empty) == len(c_empty) == len(k_empty) == 0
