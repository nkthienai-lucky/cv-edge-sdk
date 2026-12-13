"""Contract and parity tests for inference runners, sidecar meta, budget, and export."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from cv_edge_sdk.export import evaluate_precision_gate, export_openvino_ir
from cv_edge_sdk.inference import (
    OpenVinoTensorRunner,
    TensorRunner,
    TrtTensorRunner,
    check_param_budget,
    count_onnx_params,
    create_tensor_runner,
    normalize_tensor_shape,
    read_sidecar_meta,
    write_sidecar_meta,
)
from cv_edge_sdk.observability import DEFAULT_ERROR_REGISTRY, AppError, ErrorMeta


def _make_conv_relu_onnx(path: Path, *, channels: int = 3, hw: int = 16) -> Path:
    rng = np.random.default_rng(42)
    w_data = rng.standard_normal((4, channels, 3, 3)).astype(np.float32) * 0.1
    b_data = rng.standard_normal((4,)).astype(np.float32) * 0.05

    w_init = helper.make_tensor("conv_w", TensorProto.FLOAT, list(w_data.shape), w_data.flatten())
    b_init = helper.make_tensor("conv_b", TensorProto.FLOAT, list(b_data.shape), b_data.flatten())

    conv = helper.make_node(
        "Conv",
        inputs=["images", "conv_w", "conv_b"],
        outputs=["conv_out"],
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
    )
    relu = helper.make_node("Relu", inputs=["conv_out"], outputs=["output0"])
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, channels, hw, hw])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4, hw, hw])
    graph = helper.make_graph([conv, relu], "tiny_conv_relu", [inp], [out], [w_init, b_init])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _make_yolo_stub_onnx(path: Path, *, hw: int = 64, num_classes: int = 4) -> Path:
    """Create a deterministic ReduceMean->Reshape->Add ONNX model outputting (1, 4+C, 16)."""
    bias = np.zeros((4 + num_classes, 16), dtype=np.float32)
    bias[:, 0] = np.array([32.0, 32.0, 20.0, 16.0, 0.05, 0.92, 0.10, 0.02], dtype=np.float32)
    bias[:, 1] = np.array([16.0, 16.0, 10.0, 10.0, 0.01, 0.03, 0.85, 0.04], dtype=np.float32)

    bias_init = helper.make_tensor(
        "det_bias", TensorProto.FLOAT, [1, 4 + num_classes, 16], bias.flatten()
    )
    zero_scale = helper.make_tensor("zero_scale", TensorProto.FLOAT, [1], [0.0])
    shape_const = helper.make_tensor("out_shape", TensorProto.INT64, [3], [1, 1, 1])

    mean_node = helper.make_node(
        "ReduceMean",
        inputs=["images"],
        outputs=["reduced"],
        axes=[1, 2, 3],
        keepdims=False,
    )
    reshape_node = helper.make_node(
        "Reshape", inputs=["reduced", "out_shape"], outputs=["scalar3d"]
    )
    mul_node = helper.make_node("Mul", inputs=["scalar3d", "zero_scale"], outputs=["zeroed"])
    add_node = helper.make_node("Add", inputs=["zeroed", "det_bias"], outputs=["output0"])

    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, hw, hw])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + num_classes, 16])
    graph = helper.make_graph(
        [mean_node, reshape_node, mul_node, add_node],
        "yolo_stub",
        [inp],
        [out],
        [bias_init, zero_scale, shape_const],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def test_onnx_vs_openvino_parity_and_ir_export(tmp_path: Path) -> None:
    onnx_path = _make_conv_relu_onnx(tmp_path / "tiny.onnx", channels=3, hw=16)
    expected_params = 4 * 3 * 3 * 3 + 4
    assert count_onnx_params(onnx_path) == expected_params

    ov_xml = export_openvino_ir(onnx_path, tmp_path / "ov" / "tiny.xml", imgsz_hw=(16, 16))
    assert ov_xml.is_file()
    assert ov_xml.with_suffix(".bin").is_file()

    meta = read_sidecar_meta(ov_xml)
    assert meta["schema_version"] == 1
    assert meta["param_count"] == expected_params
    assert meta["imgsz_hw"] == [16, 16]
    assert meta["output_names"] == ["output0"]

    ort_runner = create_tensor_runner(onnx_path, "onnx_cpu")
    # Pin fp32: OpenVINO's CPU plugin defaults to bf16 inference on CPUs with AVX512-BF16/AMX
    # (some GitHub runners), which costs ~3 significant digits and breaks fp32 parity.
    ov_runner = create_tensor_runner(
        ov_xml, "openvino_cpu", cache_dir=tmp_path / "ov_cache", ov_inference_precision="f32"
    )
    assert isinstance(ort_runner, TensorRunner)
    assert isinstance(ov_runner, TensorRunner)
    assert ort_runner.backend_name == "onnx_cpu"
    assert ov_runner.backend_name == "openvino_cpu"
    assert isinstance(ov_runner, OpenVinoTensorRunner)
    assert ov_runner.inference_precision == "f32"

    rng = np.random.default_rng(7)
    batch = rng.random((1, 3, 16, 16), dtype=np.float32)
    ort_out = ort_runner.infer(batch)
    ov_out = ov_runner.infer(batch)
    assert ort_out.shape == ov_out.shape == (1, 4, 16, 16)
    assert float(np.max(np.abs(ort_out - ov_out))) < 1e-4


def test_openvino_prepostprocessor_and_onnx_letterbox_parity(tmp_path: Path) -> None:
    onnx_path = _make_yolo_stub_onnx(tmp_path / "yolo_stub.onnx", hw=64, num_classes=4)
    ort_runner = create_tensor_runner(onnx_path, "onnx_cpu")
    ov_runner = create_tensor_runner(
        onnx_path, "openvino_cpu", cache_dir=tmp_path / "ov_cache_2", ov_inference_precision="f32"
    )

    frame_bgr = np.full((64, 128, 3), 120, dtype=np.uint8)
    b1, c1, k1 = ort_runner.infer_bgr_letterbox(  # type: ignore[attr-defined]
        frame_bgr, imgsz_hw=(64, 64), conf_thres=0.5, class_indices=(1, 2)
    )
    b2, c2, k2 = ov_runner.infer_bgr_letterbox(  # type: ignore[attr-defined]
        frame_bgr, imgsz_hw=(64, 64), conf_thres=0.5, class_indices=(1, 2)
    )
    assert isinstance(ov_runner, OpenVinoTensorRunner)
    assert ov_runner.inference_precision == "f32"
    ppp_compiled = ov_runner._ppp_requests[(64, 64)].get_compiled_model()
    assert str(ppp_compiled.get_property("INFERENCE_PRECISION_HINT").get_type_name()) == "f32"
    assert k1.tolist() == [1, 2]
    assert k2.tolist() == [1, 2]
    assert np.allclose(b1, b2, atol=1e-4)
    assert np.allclose(c1, c2, atol=1e-5)

    # Test remap_class_ids=True maps local selected index -> 0, 1
    _, _, k_remap = ov_runner.infer_bgr_letterbox(  # type: ignore[attr-defined]
        frame_bgr, imgsz_hw=(64, 64), conf_thres=0.5, class_indices=(1, 2), remap_class_ids=True
    )
    assert k_remap.tolist() == [0, 1]


def test_budget_and_sidecar_compat_and_errors(tmp_path: Path) -> None:
    onnx_path = _make_conv_relu_onnx(tmp_path / "budget.onnx")
    params = count_onnx_params(onnx_path)
    p2_reg = DEFAULT_ERROR_REGISTRY.extend({"CV_MODEL_005": ErrorMeta("P0", False, None)})

    with pytest.raises(AppError) as exc_info:
        create_tensor_runner(onnx_path, "onnx_cpu", param_cap=params - 1, registry=p2_reg)
    assert exc_info.value.code_str == "CV_MODEL_005"
    assert exc_info.value.meta.severity == "P0"

    check_param_budget(params, onnx_path, param_cap=params, max_onnx_mb=10.0)

    with pytest.raises(AppError) as missing_exc:
        count_onnx_params(tmp_path / "missing.onnx")
    assert missing_exc.value.code_str == "CV_MODEL_001"

    with pytest.raises(AppError) as cuda_req_exc:
        create_tensor_runner(onnx_path, "onnx_cpu", require_cuda=True)
    assert cuda_req_exc.value.code_str == "CV_MODEL_002"

    legacy_engine = tmp_path / "legacy.engine"
    legacy_engine.write_bytes(b"stub")
    Path(f"{legacy_engine}.meta.json").write_text(
        json.dumps(
            {
                "precision": "fp16",
                "tensorrt_version": "10.16.0",
                "output_name": "output0",
                "input_shape": [1, 3, 640, 640],
            }
        ),
        encoding="utf-8",
    )
    norm = read_sidecar_meta(legacy_engine)
    assert norm["trt_version"] == "10.16.0"
    assert norm["output_names"] == ["output0"]
    assert norm["input_shapes"]["opt"] == [1, 3, 640, 640]
    assert normalize_tensor_shape([1, -1, "batch", True, 64]) == (1, None, None, None, 64)


def test_evaluate_precision_gate_pass_fail_and_non_finite() -> None:
    ok = evaluate_precision_gate("yolo11n", 0.780, 0.772, max_drop=0.015)
    assert ok.passed is True
    assert ok.recommended_backend == "trt_int8"
    assert ok.error_code is None
    assert math.isclose(ok.metrics[0].drop, 0.008, abs_tol=1e-9)

    fail = evaluate_precision_gate("yolo11n", 0.780, 0.750, max_drop=0.015)
    assert fail.passed is False
    assert fail.recommended_backend == "trt_fp16"
    assert fail.error_code == "CV_MODEL_004"

    nan_fail = evaluate_precision_gate("yolo11n", 0.780, float("nan"), max_drop=0.015)
    assert nan_fail.passed is False
    assert nan_fail.recommended_backend == "trt_fp16"
    assert nan_fail.error_code == "CV_MODEL_004"


class _FakeCudaOOMError(RuntimeError):
    pass


class _FakeTensor:
    def __init__(self, arr: np.ndarray, *, device: str = "cpu", dtype: str = "float32") -> None:
        self._arr = np.asarray(arr)
        self.shape = tuple(self._arr.shape)
        self.device = device
        self.dtype = dtype

    def is_contiguous(self) -> bool:
        return self._arr.flags["C_CONTIGUOUS"]

    def contiguous(self) -> _FakeTensor:
        return _FakeTensor(np.ascontiguousarray(self._arr), device=self.device, dtype=self.dtype)

    def pin_memory(self) -> _FakeTensor:
        return self

    def to(
        self, *, device: Any = None, dtype: Any = None, non_blocking: bool = False
    ) -> _FakeTensor:
        _ = non_blocking
        return _FakeTensor(
            self._arr.copy(),
            device=self.device if device is None else str(device),
            dtype=self.dtype if dtype is None else str(dtype),
        )

    def data_ptr(self) -> int:
        return 0x1000

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return _FakeTensor(self._arr.astype(np.float32), device=self.device, dtype="float32")

    def cpu(self) -> _FakeTensor:
        return _FakeTensor(self._arr, device="cpu", dtype=self.dtype)

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_fake_torch(
    *,
    oom_calls: list[int] | None = None,
    stream_calls: list[int] | None = None,
) -> Any:
    current_stream_obj = SimpleNamespace(
        cuda_stream=42,
        wait_stream=lambda _s: None,
        synchronize=lambda: None,
    )

    def _make_stream(*, device: Any = None) -> Any:
        _ = device
        if stream_calls is not None:
            stream_calls.append(1)
        return SimpleNamespace(
            cuda_stream=99,
            wait_stream=lambda _s: None,
            synchronize=lambda: None,
        )

    def _empty_cache() -> None:
        if oom_calls is not None:
            oom_calls.append(1)

    cuda_ns = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda _dev: (12, 0),
        OutOfMemoryError=_FakeCudaOOMError,
        empty_cache=_empty_cache,
        current_stream=lambda _dev: current_stream_obj,
        Stream=_make_stream,
        stream=lambda _s: nullcontext(),
    )
    return SimpleNamespace(
        float32="float32",
        float16="float16",
        int32="int32",
        int8="int8",
        bool="bool",
        device=lambda d: str(d),
        cuda=cuda_ns,
        from_numpy=lambda arr: _FakeTensor(arr, device="cpu", dtype="float32"),
        empty=lambda shape, dtype="float32", device="cuda:0": _FakeTensor(
            np.full(shape, 7.0, dtype=np.float32), device=str(device), dtype=str(dtype)
        ),
        zeros=lambda shape, dtype="float32", device="cuda:0": _FakeTensor(
            np.zeros(shape, dtype=np.float32), device=str(device), dtype=str(dtype)
        ),
    )


def _make_fake_trt(
    *,
    has_io_attrs: bool = True,
    load_exc: Exception | None = None,
    exec_exc: Exception | None = None,
) -> Any:
    data_type = SimpleNamespace(
        FLOAT="float32",
        HALF="float16",
        INT32="int32",
        INT8="int8",
        BOOL="bool",
    )
    io_mode = SimpleNamespace(INPUT="INPUT", OUTPUT="OUTPUT")

    class _FakeContext:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            self.calls.append(("set_input_shape", (name, shape)))
            return True

        def set_tensor_address(self, name: str, ptr: int) -> None:
            self.calls.append(("set_tensor_address", (name, ptr)))

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            _ = name
            return (1, 4)

        def execute_async_v3(self, *, stream_handle: int) -> bool:
            self.calls.append(("execute_async_v3", stream_handle))
            if exec_exc is not None:
                raise exec_exc
            return True

    class _FakeEngine:
        def __init__(self) -> None:
            self.context = _FakeContext()
            if has_io_attrs:
                self.num_io_tensors = 2

        def create_execution_context(self) -> _FakeContext:
            return self.context

        def get_tensor_name(self, idx: int) -> str:
            return ("images", "output0")[idx]

        def get_tensor_mode(self, name: str) -> str:
            return io_mode.INPUT if name == "images" else io_mode.OUTPUT

        def get_tensor_dtype(self, name: str) -> str:
            _ = name
            return data_type.FLOAT

    if has_io_attrs:
        _FakeEngine.get_tensor_shape = lambda _self, name: (
            (1, 3, 8, 8) if name == "images" else (1, 4)
        )  # type: ignore[attr-defined]

    class _FakeRuntime:
        def __init__(self, _logger: Any) -> None:
            pass

        def deserialize_cuda_engine(self, _plan: bytes) -> _FakeEngine:
            if load_exc is not None:
                raise load_exc
            return _FakeEngine()

    return SimpleNamespace(
        __version__="10.16.0",
        DataType=data_type,
        TensorIOMode=io_mode,
        Runtime=_FakeRuntime,
    )


def test_trt_runner_di_sm_stream_meta_fallback_and_oom(tmp_path: Path) -> None:
    engine_path = tmp_path / "model.engine"
    engine_path.write_bytes(b"fake-plan")
    write_sidecar_meta(
        engine_path,
        {
            "schema_version": 1,
            "trt_version": "10.16.0",
            "sm_capability": "12.0",
            "input_name": "images",
            "output_names": ["output0"],
            "input_shapes": {"opt": [1, 3, 8, 8]},
        },
    )

    # 1. Dotted sm_capability + use_current_stream=True + inference flow
    stream_calls: list[int] = []
    fake_torch = _make_fake_torch(stream_calls=stream_calls)
    fake_trt = _make_fake_trt(has_io_attrs=True)
    runner = TrtTensorRunner(
        engine_path,
        strict_meta=True,
        verify_sha256=False,
        use_current_stream=True,
        trt_mod=fake_trt,
        torch_mod=fake_torch,
        trt_logger=object(),
    )
    assert stream_calls == []
    dev_t = runner.to_device_tensor(np.ones((1, 3, 8, 8), dtype=np.float32))
    out_map = runner.infer_gpu_tensors(dev_t)
    assert np.allclose(runner.to_numpy(out_map["output0"]), np.full((1, 4), 7.0, dtype=np.float32))
    host_out = runner.infer(np.ones((1, 3, 8, 8), dtype=np.float32))
    assert host_out.shape == (1, 4)
    assert host_out.dtype == np.float32

    # 2. Sidecar fallback I/O discovery when engine omits num_io_tensors / get_tensor_shape
    fallback_runner = TrtTensorRunner(
        engine_path,
        verify_sha256=False,
        trt_mod=_make_fake_trt(has_io_attrs=False),
        torch_mod=fake_torch,
        trt_logger=object(),
    )
    assert fallback_runner.input_name == "images"
    assert fallback_runner.output_names == ("output0",)
    assert fallback_runner.input_shape == (1, 3, 8, 8)
    assert fallback_runner.output_shape == ()

    # 3. Mismatched SM raises CV_MODEL_001
    bad_sm_engine = tmp_path / "bad_sm.engine"
    bad_sm_engine.write_bytes(b"fake-plan")
    write_sidecar_meta(
        bad_sm_engine,
        {"trt_version": "10.16.0", "sm_capability": "8.9"},
    )
    with pytest.raises(AppError) as sm_exc:
        TrtTensorRunner(
            bad_sm_engine,
            strict_meta=True,
            verify_sha256=False,
            trt_mod=fake_trt,
            torch_mod=fake_torch,
            trt_logger=object(),
        )
    assert sm_exc.value.code_str == "CV_MODEL_001"

    # 4. CUDA OOM during deserialize -> empty_cache() + CV_MODEL_003
    oom_calls_load: list[int] = []
    with pytest.raises(AppError) as load_oom_exc:
        TrtTensorRunner(
            engine_path,
            verify_sha256=False,
            trt_mod=_make_fake_trt(load_exc=_FakeCudaOOMError("CUDA OOM")),
            torch_mod=_make_fake_torch(oom_calls=oom_calls_load),
            trt_logger=object(),
        )
    assert load_oom_exc.value.code_str == "CV_MODEL_003"
    assert len(oom_calls_load) == 1

    # 5. CUDA OOM during infer_gpu_tensors via message -> empty_cache() + CV_MODEL_003
    oom_calls_exec: list[int] = []
    exec_oom_runner = TrtTensorRunner(
        engine_path,
        verify_sha256=False,
        use_current_stream=True,
        trt_mod=_make_fake_trt(exec_exc=RuntimeError("cudaErrorMemoryAllocation: out of memory")),
        torch_mod=_make_fake_torch(oom_calls=oom_calls_exec),
        trt_logger=object(),
    )
    with pytest.raises(AppError) as exec_oom_exc:
        exec_oom_runner.infer_gpu_tensors(
            exec_oom_runner.to_device_tensor(np.zeros((1, 3, 8, 8), dtype=np.float32))
        )
    assert exec_oom_exc.value.code_str == "CV_MODEL_003"
    assert len(oom_calls_exec) == 1
