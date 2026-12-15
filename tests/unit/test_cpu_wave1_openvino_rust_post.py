"""Unit tests for CPU Wave 1 (Stage 2): OpenVINO THROUGHPUT/PPP, NNCF INT8, and Rust YOLO NMS."""

from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from cv_edge_sdk.export import export_openvino_int8_nncf
from cv_edge_sdk.inference import (
    create_tensor_runner,
    decode_yolo_batch_packed,
    letterbox_bgr_into,
    postprocess_boxes_packed,
)
from cv_edge_sdk.inference._preprocess import decode_yolo_outputs, letterbox_bgr
from cv_edge_sdk.inference.openvino import OpenVinoTensorRunner
from cv_edge_sdk.inference.runner import read_sidecar_meta
from cv_edge_sdk.observability.errors import AppError


def _make_tiny_yolo_onnx(path: Path, *, in_h: int = 64, in_w: int = 64) -> None:
    """Create tiny valid ONNX model mapping (1,3,H,W) -> (1,6,3) raw detections."""
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, in_h, in_w])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 3])
    mean_node = helper.make_node("ReduceMean", ["images"], ["m"], axes=[2, 3], keepdims=1)
    flat_node = helper.make_node("Flatten", ["m"], ["f"], axis=1)
    w_arr = np.zeros((3, 18), dtype=np.float32)
    w_arr[0, 0] = 32.0
    b_arr = np.array(
        [
            30.0,
            32.0,
            50.0,
            30.0,
            32.0,
            50.0,
            20.0,
            20.0,
            10.0,
            20.0,
            20.0,
            10.0,
            0.9,
            0.2,
            0.1,
            0.1,
            0.85,
            0.1,
        ],
        dtype=np.float32,
    )
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [3, 18], w_arr.flatten().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [18], b_arr.tolist())
    mm_node = helper.make_node("Gemm", ["f", "W", "B"], ["flat_out"])
    sh_init = helper.make_tensor("S", TensorProto.INT64, [3], [1, 6, 3])
    rs_node = helper.make_node("Reshape", ["flat_out", "S"], ["output0"])
    graph = helper.make_graph(
        [mean_node, flat_node, mm_node, rs_node],
        "tiny_yolo",
        [x],
        [y],
        initializer=[w_init, b_init, sh_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, str(path))


def test_letterbox_bgr_into_matches_letterbox_bgr() -> None:
    img = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
    ref_pad, ref_info = letterbox_bgr(img, (96, 128))
    canvas = np.empty((96, 128, 3), dtype=np.uint8)
    got_info = letterbox_bgr_into(img, canvas, (96, 128))
    assert got_info == ref_info
    np.testing.assert_array_equal(canvas, ref_pad)


def test_openvino_throughput_lazy_compile_and_batch_nv12_u8(tmp_path: Path) -> None:
    onnx_path = tmp_path / "tiny_yolo.onnx"
    _make_tiny_yolo_onnx(onnx_path, in_h=64, in_w=64)

    runner = create_tensor_runner(
        onnx_path,
        "openvino_cpu",
        ov_performance_hint="THROUGHPUT",
        ov_num_streams=2,
        ov_num_threads=4,
        ov_enable_hyper_threading=False,
        ov_lazy_base_compile=True,
    )
    assert isinstance(runner, OpenVinoTensorRunner)
    assert runner._compiled is None  # lazy_base_compile skipped redundant FP32 compile

    frames = [np.full((80, 100, 3), 64, dtype=np.uint8) for _ in range(4)]
    batch_res = runner.infer_batch_bgr_letterbox(frames, imgsz_hw=(64, 64), conf_thres=0.5)
    assert len(batch_res) == 4
    assert len(batch_res[0][0]) == 2
    boxes, cids, offsets = runner.infer_batch_bgr_letterbox_packed(
        frames, imgsz_hw=(64, 64), conf_thres=0.5
    )
    assert offsets == [0, 2, 4, 6, 8]
    assert boxes.shape == (8, 5)
    assert cids.shape == (8,)

    nv12_frames = [np.full(((64 * 3) // 2, 64), 128, dtype=np.uint8) for _ in range(3)]
    nv12_b, nv12_c, nv12_off = runner.infer_batch_nv12_packed(
        nv12_frames, imgsz_hw=(64, 64), conf_thres=0.5
    )
    assert len(nv12_off) == 4
    assert nv12_b.shape[1] == 5 and nv12_c.ndim == 1

    # Lazy base compile triggers seamlessly when calling raw infer()
    raw = runner.infer(np.zeros((1, 3, 64, 64), dtype=np.float32), check_finite=False)
    assert raw.shape == (1, 6, 3)

    # Fused u8 NHWC -> mean/std normalized NCHW batch
    out_u8 = runner.infer_batch_u8_nhwc(frames[:3], imgsz_hw=(64, 64))
    assert out_u8.shape[0] == 3


def test_rust_yolo_decode_and_rules_parity() -> None:
    pytest.importorskip("cv_edge_sdk_rs")
    raw = np.zeros((2, 7, 4), dtype=np.float32)
    # Frame 0: overlapping car/truck & rider-on-motorbike
    raw[0, :4, 0] = [50, 50, 40, 40]
    raw[0, 4 + 1, 0] = 0.90  # car (cls 1)
    raw[0, :4, 1] = [51, 51, 40, 40]
    raw[0, 4 + 2, 1] = 0.70  # bus (cls 2) overlapping cross-group
    raw[0, :4, 2] = [150, 150, 30, 40]
    raw[0, 4 + 0, 2] = 0.85  # motorbike (cls 0)
    raw[0, :4, 3] = [150, 140, 18, 28]
    raw[0, 4 + 2, 3] = 0.60  # child atop motorbike

    _, info0 = letterbox_bgr(np.zeros((200, 200, 3), dtype=np.uint8), (200, 200))
    b_ref, cf_ref, cd_ref = decode_yolo_outputs(raw[0], info0, conf_thres=0.25, iou_thres=0.45)

    boxes_p, cids_p, offsets_p = decode_yolo_batch_packed(
        raw, [info0, info0], conf_thres=0.25, iou_thres=0.45
    )
    assert offsets_p == [0, len(b_ref), len(b_ref)]
    np.testing.assert_allclose(boxes_p[:, :4], b_ref, atol=1e-4)
    np.testing.assert_allclose(boxes_p[:, 4], cf_ref, atol=1e-4)
    assert cids_p.tolist() == cd_ref.tolist()

    # Cross-group & carrier/child suppression rules
    rules: dict[str, Any] = {
        "same_class_iou_thres": 0.45,
        "compat_group": [1, 2],
        "cross_group_iou_thres": 0.70,
        "carrier_cids": [0],
        "child_cid": 2,
        "carrier_min_conf": 0.25,
    }
    b_sup, c_sup, off_sup = decode_yolo_batch_packed(
        raw[:1], [info0], conf_thres=0.25, iou_thres=0.45, rules=rules
    )
    assert off_sup == [0, 2]
    assert sorted(c_sup.tolist()) == [0, 1]

    pb, pc = postprocess_boxes_packed(
        boxes_p[:, :4],
        boxes_p[:, 4],
        cids_p,
        200,
        200,
        rules=rules,
    )
    assert pb.shape == (2, 5)
    assert sorted(pc.tolist()) == [0, 1]


def test_python_fallback_decode_and_nv12_shape_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv_edge_sdk.inference._preprocess as prep_mod

    monkeypatch.setattr(prep_mod, "_load_rust_yolo_post", lambda: None)
    raw = np.zeros((1, 7, 4), dtype=np.float32)
    raw[0, :4, 0] = [50, 50, 40, 40]
    raw[0, 5, 0] = 0.90
    raw[0, :4, 1] = [51, 51, 40, 40]
    raw[0, 6, 1] = 0.70
    _, info0 = letterbox_bgr(np.zeros((200, 200, 3), dtype=np.uint8), (200, 200))
    rules: dict[str, Any] = {
        "same_class_iou_thres": 0.45,
        "compat_group": [1, 2],
        "cross_group_iou_thres": 0.70,
    }
    b_py, c_py, off_py = decode_yolo_batch_packed(
        raw, [info0], conf_thres=0.25, iou_thres=0.45, rules=rules
    )
    assert off_py == [0, 1]
    assert c_py.tolist() == [1]
    pb_py, pc_py = postprocess_boxes_packed(b_py[:, :4], b_py[:, 4], c_py, 200, 200, rules=rules)
    assert pb_py.shape == (1, 5)
    assert pc_py.tolist() == [1]

    onnx_path = tmp_path / "tiny_nv12_guard.onnx"
    _make_tiny_yolo_onnx(onnx_path, in_h=64, in_w=64)
    runner = create_tensor_runner(onnx_path, "openvino_cpu", ov_lazy_base_compile=True)
    assert isinstance(runner, OpenVinoTensorRunner)
    good_nv12 = np.full((96, 64), 128, dtype=np.uint8)
    bad_nv12 = np.full((96, 64, 3), 128, dtype=np.uint8)
    with pytest.raises(AppError, match="Expected NV12 shape"):
        runner.infer_batch_nv12_packed([good_nv12, bad_nv12], imgsz_hw=(64, 64))
    # Subsequent call succeeds cleanly because async requests were drained on AppError
    b_ok, _, off_ok = runner.infer_batch_nv12_packed([good_nv12], imgsz_hw=(64, 64))
    assert off_ok[0] == 0 and b_ok.shape[1] == 5


def test_export_openvino_int8_nncf_missing_and_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx_path = tmp_path / "tiny.onnx"
    _make_tiny_yolo_onnx(onnx_path)
    out_xml = tmp_path / "tiny_int8.xml"
    calib = [np.zeros((1, 3, 64, 64), dtype=np.float32)]

    real_import = builtins.__import__

    def _no_nncf(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "nncf" or name.startswith("nncf."):
            raise ImportError("No module named 'nncf'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_nncf)
    with pytest.raises(AppError, match="nncf is required"):
        export_openvino_int8_nncf(onnx_path, calib, out_xml)

    monkeypatch.undo()
    fake_nncf = types.SimpleNamespace(
        Dataset=lambda items, fn: list(map(fn, items)),
        QuantizationPreset=types.SimpleNamespace(MIXED="MIXED", PERFORMANCE="PERFORMANCE"),
        quantize=lambda ov_model, dataset, **kw: ov_model,
    )
    monkeypatch.setitem(sys.modules, "nncf", fake_nncf)
    res_xml = export_openvino_int8_nncf(onnx_path, calib, out_xml)
    assert res_xml.is_file()
    meta = read_sidecar_meta(res_xml)
    assert meta["precision"] == "int8"
