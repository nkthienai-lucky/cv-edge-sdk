"""TensorRT engine builder with pure-INT8 sm_120 guard and sidecar .meta.json emission."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cv_edge_sdk.inference.budget import count_onnx_params
from cv_edge_sdk.inference.runner import (
    build_sidecar_meta,
    normalize_tensor_shape,
    sha256_file,
    write_sidecar_meta,
)
from cv_edge_sdk.inference.trt import get_trt_logger
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


def build_trt_engine(
    onnx_path: Path | str,
    engine_path: Path | str,
    *,
    precision: Literal["fp32", "fp16", "int8"] = "fp16",
    min_shape: Sequence[int] | None = None,
    opt_shape: Sequence[int] | None = None,
    max_shape: Sequence[int] | None = None,
    calib_batches: Sequence[np.ndarray] | None = None,
    calib_cache_path: Path | str | None = None,
    imgsz_hw: tuple[int, int] | None = None,
    workspace_mb: int = 2048,
    registry: ErrorRegistry | None = None,
) -> Path:
    """Build a TensorRT plan engine from ONNX and emit canonical v1 `.meta.json`."""
    src_onnx = Path(onnx_path)
    dst_engine = Path(engine_path)
    if not src_onnx.is_file():
        raise AppError(
            "CV_MODEL_001",
            f"ONNX source not found: {src_onnx}",
            details={"onnx_path": str(src_onnx)},
            registry=registry,
        )

    import tensorrt as trt
    import torch

    if not torch.cuda.is_available():
        raise AppError(
            "CV_MODEL_002",
            "CUDA device unavailable for build_trt_engine",
            registry=registry,
        )

    param_count = count_onnx_params(src_onnx, registry=registry)
    onnx_sha = sha256_file(src_onnx)
    logger = get_trt_logger()

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(src_onnx)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise AppError(
            "CV_MODEL_002",
            f"TensorRT ONNX parse failed: {errors}",
            details={"onnx_path": str(src_onnx)},
            registry=registry,
        )

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * 1024 * 1024)

    inp = network.get_input(0)
    input_name = str(inp.name)
    raw_dims = normalize_tensor_shape(inp.shape)
    resolved_opt = (
        tuple(int(d) for d in opt_shape)
        if opt_shape is not None
        else tuple(d if d is not None else 1 for d in raw_dims)
    )
    resolved_min = tuple(int(d) for d in min_shape) if min_shape is not None else resolved_opt
    resolved_max = tuple(int(d) for d in max_shape) if max_shape is not None else resolved_opt

    if any(d < 0 for d in inp.shape) or any(
        x is not None for x in (min_shape, opt_shape, max_shape)
    ):
        profile = builder.create_optimization_profile()
        profile.set_shape(input_name, resolved_min, resolved_opt, resolved_max)
        config.add_optimization_profile(profile)

    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        # Guard against MyelinCheckException on TRT 10.16 Blackwell sm_120:
        # never enable FP16 simultaneously when building pure INT8.
        config.set_flag(trt.BuilderFlag.INT8)
        if calib_batches is None and calib_cache_path is None:
            raise AppError(
                "CV_MODEL_002",
                "INT8 calibration requires calib_batches or calib_cache_path",
                registry=registry,
            )

        batches = [np.ascontiguousarray(b, dtype=np.float32) for b in (calib_batches or ())]
        cache_file = Path(calib_cache_path) if calib_cache_path is not None else None

        class _ArrayCalibrator(trt.IInt8EntropyCalibrator2):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self._index = 0
                self._device_buf: Any = None
                self._batch_size = int(batches[0].shape[0]) if batches else 1

            def get_batch_size(self) -> int:
                return self._batch_size

            def get_batch(self, names: Sequence[str]) -> list[int] | None:
                if self._index >= len(batches):
                    return None
                arr = batches[self._index]
                self._index += 1
                self._device_buf = torch.from_numpy(arr).to(device="cuda")
                return [int(self._device_buf.data_ptr())]

            def read_calibration_cache(self) -> bytes | None:
                if cache_file is not None and cache_file.is_file():
                    return cache_file.read_bytes()
                return None

            def write_calibration_cache(self, cache: bytes) -> None:
                if cache_file is not None:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_bytes(bytes(cache))

        config.int8_calibrator = _ArrayCalibrator()

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise AppError(
            "CV_MODEL_002",
            f"TensorRT build_serialized_network returned None for {src_onnx}",
            registry=registry,
        )

    dst_engine.parent.mkdir(parents=True, exist_ok=True)
    dst_engine.write_bytes(bytes(serialized))
    engine_sha = sha256_file(dst_engine)

    cap = torch.cuda.get_device_capability(0)
    sm_cap = f"sm_{cap[0]}{cap[1]}"
    output_names = [str(network.get_output(i).name) for i in range(network.num_outputs)]
    inferred_hw = (
        imgsz_hw
        if imgsz_hw is not None
        else ((resolved_opt[2], resolved_opt[3]) if len(resolved_opt) == 4 else None)
    )
    meta = build_sidecar_meta(
        precision=precision,
        trt_version=str(trt.__version__),
        sm_capability=sm_cap,
        onnx_sha256=onnx_sha,
        engine_sha256=engine_sha,
        param_count=param_count,
        imgsz_hw=inferred_hw,
        input_name=input_name,
        output_names=output_names,
        input_shapes={"min": resolved_min, "opt": resolved_opt, "max": resolved_max},
    )
    write_sidecar_meta(dst_engine, meta)
    return dst_engine
