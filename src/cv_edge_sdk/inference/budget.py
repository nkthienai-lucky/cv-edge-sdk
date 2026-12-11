"""ONNX parameter counting and model budget enforcement."""

from __future__ import annotations

import math
from pathlib import Path

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


def count_onnx_params(
    onnx_path: Path | str,
    *,
    registry: ErrorRegistry | None = None,
) -> int:
    """Count total initializer elements in an ONNX graph without loading external weights."""
    path = Path(onnx_path)
    if not path.is_file():
        raise AppError(
            "CV_MODEL_001",
            f"ONNX model not found: {path}",
            details={"onnx_path": str(path)},
            registry=registry,
        )

    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
        total = 0
        for initializer in model.graph.initializer:
            dims = [int(d) for d in initializer.dims]
            total += math.prod(dims) if dims else 1
        return int(total)
    except AppError:
        raise
    except Exception as exc:
        raise AppError(
            "CV_MODEL_001",
            f"Failed to inspect ONNX parameters for {path}: {exc}",
            details={"onnx_path": str(path)},
            registry=registry,
        ) from exc


def check_param_budget(
    param_count: int,
    onnx_path: Path | str | None = None,
    *,
    param_cap: int | None = None,
    max_onnx_mb: float | None = None,
    registry: ErrorRegistry | None = None,
) -> None:
    """Enforce optional parameter-count and ONNX file-size budgets."""
    if param_cap is not None and param_count > param_cap:
        raise AppError(
            "CV_MODEL_005",
            f"Model parameter count {param_count} exceeds param_cap={param_cap}",
            details={"param_count": param_count, "param_cap": param_cap},
            registry=registry,
        )

    if max_onnx_mb is not None and onnx_path is not None:
        path = Path(onnx_path)
        if path.is_file():
            size_mb = path.stat().st_size / (1024.0 * 1024.0)
            if size_mb > max_onnx_mb:
                raise AppError(
                    "CV_MODEL_005",
                    f"ONNX size {size_mb:.2f} MB exceeds max_onnx_mb={max_onnx_mb:.2f}",
                    details={"size_mb": size_mb, "max_onnx_mb": max_onnx_mb},
                    registry=registry,
                )
