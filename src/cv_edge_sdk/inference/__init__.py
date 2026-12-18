"""Unified inference runners, sidecar metadata, and parameter budget checks."""

from cv_edge_sdk.inference._preprocess import (
    decode_yolo_batch_packed,
    letterbox_bgr_into,
    postprocess_boxes_packed,
)
from cv_edge_sdk.inference.budget import check_param_budget, count_onnx_params
from cv_edge_sdk.inference.multi_tensor import (
    MultiBackendName,
    MultiTensorRunner,
    OnnxMultiTensorRunner,
    TrtMultiTensorRunner,
    create_multi_tensor_runner,
    verify_sidecar_sha256,
)
from cv_edge_sdk.inference.nv12_triton import (
    is_triton_nv12_available,
    nv12_batch_letterbox_chw,
    nv12_batch_to_rgb_scaled,
    nv12_full_to_limited,
    nv12_resize_gpu,
    nv12_roi_crop_norm_gpu,
    nv12_to_rgb_chw,
    nv12_unify_range,
)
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
    "MultiBackendName",
    "MultiTensorRunner",
    "OnnxMultiTensorRunner",
    "OnnxTensorRunner",
    "OpenVinoTensorRunner",
    "TensorRunner",
    "TrtMultiTensorRunner",
    "TrtTensorRunner",
    "check_param_budget",
    "count_onnx_params",
    "create_multi_tensor_runner",
    "create_tensor_runner",
    "decode_yolo_batch_packed",
    "is_triton_nv12_available",
    "letterbox_bgr_into",
    "normalize_tensor_shape",
    "nv12_batch_letterbox_chw",
    "nv12_batch_to_rgb_scaled",
    "nv12_full_to_limited",
    "nv12_resize_gpu",
    "nv12_roi_crop_norm_gpu",
    "nv12_to_rgb_chw",
    "nv12_unify_range",
    "postprocess_boxes_packed",
    "read_sidecar_meta",
    "sha256_file",
    "sidecar_meta_path",
    "verify_sidecar_sha256",
    "write_sidecar_meta",
]
