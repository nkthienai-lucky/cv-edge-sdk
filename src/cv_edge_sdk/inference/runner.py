"""TensorRunner Protocol, sidecar .meta.json schema normalization, and runner factory."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry

if TYPE_CHECKING:
    from cv_edge_sdk.inference.openvino import OvInferencePrecision, OvPerformanceHint

BackendName = Literal["onnx_cpu", "onnx_cuda", "openvino_cpu", "trt_fp16", "trt_int8"]

SIDECAR_SCHEMA_VERSION = 1


@runtime_checkable
class TensorRunner(Protocol):
    """Unified inference backend contract."""

    @property
    def backend_name(self) -> str: ...

    @property
    def input_name(self) -> str: ...

    @property
    def output_name(self) -> str: ...

    @property
    def output_names(self) -> tuple[str, ...]: ...

    @property
    def input_shape(self) -> tuple[int | None, ...]: ...

    @property
    def output_shape(self) -> tuple[int | None, ...]: ...

    @property
    def param_count(self) -> int | None: ...

    @property
    def imgsz_hw(self) -> tuple[int, int] | None: ...

    def infer(self, batch: np.ndarray) -> np.ndarray: ...


def normalize_tensor_shape(dims: Sequence[Any]) -> tuple[int | None, ...]:
    """Normalize dynamic/symbolic ONNX/OV/TRT dimensions into int | None."""
    out: list[int | None] = []
    for dim in dims:
        if isinstance(dim, bool):
            out.append(None)
        elif isinstance(dim, int):
            out.append(dim if dim > 0 else None)
        elif getattr(dim, "is_static", False) and hasattr(dim, "get_length"):
            val = int(dim.get_length())
            out.append(val if val > 0 else None)
        else:
            try:
                val = int(dim)
                out.append(val if val > 0 else None)
            except (TypeError, ValueError):
                out.append(None)
    return tuple(out)


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_meta_path(model_path: Path | str) -> Path:
    """Return canonical `<model_path>.meta.json` sidecar path."""
    path = Path(model_path)
    return Path(f"{path}.meta.json")


def build_sidecar_meta(
    *,
    precision: str,
    trt_version: str | None = None,
    sm_capability: str | None = None,
    onnx_sha256: str | None = None,
    engine_sha256: str | None = None,
    param_count: int | None = None,
    imgsz_hw: tuple[int, int] | None = None,
    input_name: str = "images",
    output_names: Sequence[str] = ("output0",),
    input_shapes: Mapping[str, Sequence[int | None]] | None = None,
    created_at_iso: str | None = None,
) -> dict[str, Any]:
    """Construct canonical v1 sidecar metadata payload."""
    return {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "precision": precision,
        "trt_version": trt_version,
        "sm_capability": sm_capability,
        "onnx_sha256": onnx_sha256,
        "engine_sha256": engine_sha256,
        "param_count": param_count,
        "imgsz_hw": list(imgsz_hw) if imgsz_hw is not None else None,
        "input_name": input_name,
        "output_names": list(output_names),
        "input_shapes": (
            {k: list(v) for k, v in input_shapes.items()} if input_shapes is not None else None
        ),
        "created_at_iso": created_at_iso or datetime.now(UTC).isoformat(),
    }


def write_sidecar_meta(model_path: Path | str, meta: Mapping[str, Any]) -> Path:
    """Write sidecar `.meta.json` next to model artifact."""
    meta_path = sidecar_meta_path(model_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(dict(meta), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta_path


def _normalize_sidecar_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    data = dict(raw)
    data.setdefault("schema_version", SIDECAR_SCHEMA_VERSION)
    if "trt_version" not in data and "tensorrt_version" in data:
        data["trt_version"] = data["tensorrt_version"]
    if "output_names" not in data:
        if "output_name" in data and data["output_name"] is not None:
            data["output_names"] = [str(data["output_name"])]
        else:
            data["output_names"] = []
    if "input_shapes" not in data and "input_shape" in data and data["input_shape"] is not None:
        shape = list(data["input_shape"])
        data["input_shapes"] = {"min": shape, "opt": shape, "max": shape}
    data.setdefault("precision", None)
    data.setdefault("trt_version", None)
    data.setdefault("sm_capability", None)
    data.setdefault("onnx_sha256", None)
    data.setdefault("engine_sha256", None)
    data.setdefault("param_count", None)
    data.setdefault("imgsz_hw", None)
    data.setdefault("input_name", "images")
    data.setdefault("input_shapes", None)
    data.setdefault("created_at_iso", None)
    return data


def read_sidecar_meta(model_path: Path | str) -> dict[str, Any]:
    """Read and normalize sidecar `.meta.json`, returning empty dict if absent."""
    path = Path(model_path)
    candidates = [sidecar_meta_path(path), path.with_suffix(".meta.json")]
    for candidate in candidates:
        if candidate.is_file():
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected JSON object in {candidate}")
            return _normalize_sidecar_dict(loaded)
    return {}


def create_tensor_runner(
    model_path: Path | str,
    backend: BackendName,
    *,
    param_cap: int | None = None,
    max_onnx_mb: float | None = None,
    device: str = "cuda:0",
    require_cuda: bool = False,
    cache_dir: Path | str | None = None,
    ov_inference_precision: OvInferencePrecision | None = None,
    ov_performance_hint: OvPerformanceHint | None = None,
    ov_num_streams: int | str | None = None,
    ov_num_threads: int | None = None,
    ov_enable_hyper_threading: bool | None = None,
    ov_lazy_base_compile: bool = False,
    verify_sha256: bool = True,
    strict_meta: bool = False,
    registry: ErrorRegistry | None = None,
) -> TensorRunner:
    """Instantiate a concrete TensorRunner for the requested backend."""
    if backend == "onnx_cpu":
        from cv_edge_sdk.inference.onnx import OnnxTensorRunner

        return OnnxTensorRunner(
            model_path,
            use_cuda=False,
            require_cuda=require_cuda,
            param_cap=param_cap,
            max_onnx_mb=max_onnx_mb,
            registry=registry,
        )
    if backend == "onnx_cuda":
        from cv_edge_sdk.inference.onnx import OnnxTensorRunner

        return OnnxTensorRunner(
            model_path,
            use_cuda=True,
            require_cuda=require_cuda,
            param_cap=param_cap,
            max_onnx_mb=max_onnx_mb,
            registry=registry,
        )
    if backend == "openvino_cpu":
        from cv_edge_sdk.inference.openvino import OpenVinoTensorRunner

        return OpenVinoTensorRunner(
            model_path,
            cache_dir=cache_dir,
            param_cap=param_cap,
            max_onnx_mb=max_onnx_mb,
            inference_precision=ov_inference_precision,
            performance_hint=ov_performance_hint,
            num_streams=ov_num_streams,
            num_threads=ov_num_threads,
            enable_hyper_threading=ov_enable_hyper_threading,
            lazy_base_compile=ov_lazy_base_compile,
            registry=registry,
        )
    if backend in ("trt_fp16", "trt_int8"):
        from cv_edge_sdk.inference.trt import TrtTensorRunner

        return TrtTensorRunner(
            model_path,
            backend_name=backend,
            device=device,
            param_cap=param_cap,
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
            registry=registry,
        )

    raise AppError(
        "CV_MODEL_001",
        f"Unsupported inference backend: '{backend}'",
        details={"backend": backend},
        registry=registry,
    )
