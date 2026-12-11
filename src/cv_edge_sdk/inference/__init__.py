"""Unified inference runners, sidecar metadata, and parameter budget checks."""

from cv_edge_sdk.inference.budget import check_param_budget, count_onnx_params
from cv_edge_sdk.inference.onnx import OnnxTensorRunner
from cv_edge_sdk.inference.openvino import OpenVinoTensorRunner
from cv_edge_sdk.inference.runner import (
    BackendName,
    TensorRunner,
    create_tensor_runner,
    normalize_tensor_shape,
    read_sidecar_meta,
    sha256_file,
    sidecar_meta_path,
    write_sidecar_meta,
)
from cv_edge_sdk.inference.trt import EngineMeta, TrtTensorRunner

__all__ = [
    "BackendName",
    "EngineMeta",
    "OnnxTensorRunner",
    "OpenVinoTensorRunner",
    "TensorRunner",
    "TrtTensorRunner",
    "check_param_budget",
    "count_onnx_params",
    "create_tensor_runner",
    "normalize_tensor_shape",
    "read_sidecar_meta",
    "sha256_file",
    "sidecar_meta_path",
    "write_sidecar_meta",
]
