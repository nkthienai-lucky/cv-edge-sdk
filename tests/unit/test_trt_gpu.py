"""Optional GPU tests for TensorRT builder and TrtTensorRunner (auto-skipped on CPU CI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from cv_edge_sdk.export import build_trt_engine
from cv_edge_sdk.inference import (
    TrtMultiTensorRunner,
    TrtTensorRunner,
    create_multi_tensor_runner,
    create_tensor_runner,
)
from cv_edge_sdk.observability import AppError


def _make_gpu_test_onnx(path: Path) -> Path:
    rng = np.random.default_rng(9)
    w_data = rng.standard_normal((4, 3, 3, 3)).astype(np.float32) * 0.1
    w_init = helper.make_tensor("w", TensorProto.FLOAT, list(w_data.shape), w_data.flatten())
    conv = helper.make_node(
        "Conv", inputs=["images", "w"], outputs=["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
    )
    relu = helper.make_node("Relu", inputs=["c"], outputs=["output0"])
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4, 16, 16])
    graph = helper.make_graph([conv, relu], "gpu_conv_relu", [inp], [out], [w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.save(model, str(path))
    return path


@pytest.mark.gpu
def test_trt_fp16_build_and_runner_parity(tmp_path: Path) -> None:
    onnx_path = _make_gpu_test_onnx(tmp_path / "gpu_tiny.onnx")
    engine_path = tmp_path / "gpu_tiny.engine"
    try:
        build_trt_engine(onnx_path, engine_path, precision="fp16", imgsz_hw=(16, 16))
        trt_runner = create_tensor_runner(engine_path, "trt_fp16", strict_meta=True)
    except (ImportError, AppError) as exc:
        pytest.skip(f"GPU/TensorRT unavailable in current environment: {exc}")

    assert isinstance(trt_runner, TrtTensorRunner)
    trt_runner.warmup(iters=2)

    batch = np.random.default_rng(11).random((1, 3, 16, 16), dtype=np.float32)
    ort_out = create_tensor_runner(onnx_path, "onnx_cpu").infer(batch)
    trt_out = trt_runner.infer(batch)
    assert trt_out.shape == ort_out.shape
    assert float(np.max(np.abs(trt_out - ort_out))) < 5e-3

    gpu_in = trt_runner.to_device_tensor(batch)
    gpu_outs = trt_runner.infer_gpu_tensors(gpu_in)
    assert trt_runner.output_name in gpu_outs
    assert (
        float(np.max(np.abs(trt_runner.to_numpy(gpu_outs[trt_runner.output_name]) - trt_out)))
        < 1e-6
    )


@pytest.mark.gpu
def test_trt_multi_tensor_runner_gpu_parity(tmp_path: Path) -> None:
    a_info = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
    b_info = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3])
    s_info = helper.make_tensor_value_info("sum", TensorProto.FLOAT, [2, 3])
    d_info = helper.make_tensor_value_info("diff", TensorProto.FLOAT, [2, 3])
    n1 = helper.make_node("Add", ["a", "b"], ["sum"])
    n2 = helper.make_node("Sub", ["a", "b"], ["diff"])
    graph = helper.make_graph([n1, n2], "two_io", [a_info, b_info], [s_info, d_info])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx_path = tmp_path / "two_io_gpu.onnx"
    engine_path = tmp_path / "two_io_gpu.engine"
    onnx.save(model, str(onnx_path))

    try:
        build_trt_engine(onnx_path, engine_path, precision="fp16", imgsz_hw=None)
        trt_multi = create_multi_tensor_runner(engine_path, "trt_fp16", strict_meta=True)
    except (ImportError, AppError) as exc:
        pytest.skip(f"GPU/TensorRT unavailable in current environment: {exc}")

    assert isinstance(trt_multi, TrtMultiTensorRunner)
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]], dtype=np.float32)
    ort_out = create_multi_tensor_runner(onnx_path, "onnx_cpu").infer({"a": a, "b": b})
    trt_out = trt_multi.infer({"a": a, "b": b})
    assert np.allclose(trt_out["sum"], ort_out["sum"], atol=1e-2)
    assert np.allclose(trt_out["diff"], ort_out["diff"], atol=1e-2)
    trt_multi.close()
