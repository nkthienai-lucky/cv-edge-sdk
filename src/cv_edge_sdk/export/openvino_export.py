"""OpenVINO IR (.xml + .bin) exporter emitting canonical v1 sidecar .meta.json."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from cv_edge_sdk.inference.budget import count_onnx_params
from cv_edge_sdk.inference.runner import (
    build_sidecar_meta,
    normalize_tensor_shape,
    read_sidecar_meta,
    sha256_file,
    write_sidecar_meta,
)
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


def export_openvino_ir(
    onnx_path: Path | str,
    xml_path: Path | str,
    *,
    input_shape: Sequence[int] | None = None,
    compress_to_fp16: bool = False,
    imgsz_hw: tuple[int, int] | None = None,
    registry: ErrorRegistry | None = None,
) -> Path:
    """Convert an ONNX model to OpenVINO IR (.xml + .bin) and write `.meta.json`."""
    src_onnx = Path(onnx_path)
    dst_xml = Path(xml_path)
    if not src_onnx.is_file():
        raise AppError(
            "CV_MODEL_001",
            f"ONNX source not found: {src_onnx}",
            details={"onnx_path": str(src_onnx)},
            registry=registry,
        )

    param_count = count_onnx_params(src_onnx, registry=registry)
    onnx_sha = sha256_file(src_onnx)

    import openvino as ov

    ov_model = (
        ov.convert_model(str(src_onnx), input=list(input_shape))
        if input_shape is not None
        else ov.convert_model(str(src_onnx))
    )
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(dst_xml), compress_to_fp16=compress_to_fp16)

    inp = ov_model.inputs[0]
    input_name = str(inp.any_name)
    norm_shape = normalize_tensor_shape(inp.partial_shape)
    output_names = [str(o.any_name) for o in ov_model.outputs]
    inferred_hw = (
        imgsz_hw
        if imgsz_hw is not None
        else (
            (norm_shape[2], norm_shape[3])
            if len(norm_shape) == 4 and norm_shape[2] is not None and norm_shape[3] is not None
            else None
        )
    )
    meta = build_sidecar_meta(
        precision="fp16" if compress_to_fp16 else "fp32",
        onnx_sha256=onnx_sha,
        param_count=param_count,
        imgsz_hw=inferred_hw,
        input_name=input_name,
        output_names=output_names,
        input_shapes={"min": norm_shape, "opt": norm_shape, "max": norm_shape},
    )
    write_sidecar_meta(dst_xml, meta)
    return dst_xml


def export_openvino_int8_nncf(
    model_path: Path | str,
    calib_samples: Sequence[np.ndarray],
    xml_path: Path | str,
    *,
    input_shape: Sequence[int] | None = None,
    preset: str = "MIXED",
    subset_size: int = 300,
    fast_bias_correction: bool = True,
    imgsz_hw: tuple[int, int] | None = None,
    registry: ErrorRegistry | None = None,
) -> Path:
    """Quantize an ONNX or OpenVINO IR model to INT8 using NNCF PTQ and emit sidecar meta."""
    src_path = Path(model_path)
    dst_xml = Path(xml_path)
    if not src_path.is_file():
        raise AppError(
            "CV_MODEL_001",
            f"Source model not found: {src_path}",
            details={"model_path": str(src_path)},
            registry=registry,
        )
    if not calib_samples:
        raise AppError(
            "CV_MODEL_001",
            "calib_samples must be non-empty for NNCF INT8 PTQ",
            registry=registry,
        )
    try:
        import nncf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise AppError(
            "CV_MODEL_001",
            f"nncf is required for INT8 PTQ export: {exc}",
            registry=registry,
        ) from exc

    import openvino as ov

    core = ov.Core()
    if src_path.suffix.lower() == ".onnx":
        ov_model = (
            ov.convert_model(str(src_path), input=list(input_shape))
            if input_shape is not None
            else ov.convert_model(str(src_path))
        )
        onnx_sha = sha256_file(src_path)
        param_count = count_onnx_params(src_path, registry=registry)
    else:
        ov_model = core.read_model(str(src_path))
        src_meta = read_sidecar_meta(src_path)
        onnx_sha = str(src_meta.get("onnx_sha256") or sha256_file(src_path))
        raw_params = src_meta.get("param_count")
        param_count = int(raw_params) if isinstance(raw_params, int) else 0

    inp = ov_model.inputs[0]
    input_name = str(inp.any_name)
    norm_shape = normalize_tensor_shape(inp.partial_shape)
    output_names = [str(o.any_name) for o in ov_model.outputs]

    dataset = nncf.Dataset(list(calib_samples), lambda item: {input_name: item})
    preset_enum = getattr(
        nncf.QuantizationPreset, str(preset).upper(), nncf.QuantizationPreset.MIXED
    )
    q_model = nncf.quantize(
        ov_model,
        dataset,
        preset=preset_enum,
        subset_size=min(len(calib_samples), max(1, int(subset_size))),
        fast_bias_correction=bool(fast_bias_correction),
    )

    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(q_model, str(dst_xml), compress_to_fp16=False)

    inferred_hw = (
        imgsz_hw
        if imgsz_hw is not None
        else (
            (norm_shape[2], norm_shape[3])
            if len(norm_shape) == 4 and norm_shape[2] is not None and norm_shape[3] is not None
            else None
        )
    )
    meta = build_sidecar_meta(
        precision="int8",
        onnx_sha256=onnx_sha,
        param_count=param_count,
        imgsz_hw=inferred_hw,
        input_name=input_name,
        output_names=output_names,
        input_shapes={"min": norm_shape, "opt": norm_shape, "max": norm_shape},
    )
    write_sidecar_meta(dst_xml, meta)
    return dst_xml
