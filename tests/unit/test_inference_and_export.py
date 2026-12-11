"""Contract and parity tests for inference runners, sidecar meta, budget, and export."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from cv_edge_sdk.export import evaluate_precision_gate, export_openvino_ir
from cv_edge_sdk.inference import (
    OpenVinoTensorRunner,
    TensorRunner,
    check_param_budget,
    count_onnx_params,
    create_tensor_runner,
    normalize_tensor_shape,
    read_sidecar_meta,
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
