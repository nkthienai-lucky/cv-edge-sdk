"""Buffered IoU (C-BIoU), IoU, IoMin geometry helpers and linear assignment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

_UNRESOLVED = object()
_rust_solve_lsap_cache: Any = _UNRESOLVED


def _get_rust_solve_lsap() -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None:
    """Lazily import optional Rust LSAP solver only when linear_match is called."""
    global _rust_solve_lsap_cache
    if _rust_solve_lsap_cache is _UNRESOLVED:
        try:
            from cv_edge_sdk_rs import solve_lsap as _rust_solve_lsap
        except ImportError:  # pragma: no cover - optional compiled Rust extension
            _rust_solve_lsap_cache = None
        else:
            _rust_solve_lsap_cache = _rust_solve_lsap
    return _rust_solve_lsap_cache  # type: ignore[no-any-return]


_LARGE_SIDE_THRESHOLD = 1e150


def _to_boxes_array(boxes: Sequence[tuple[float, float, float, float]] | np.ndarray) -> np.ndarray:
    if isinstance(boxes, np.ndarray):
        arr = np.asarray(boxes, dtype=np.float64)
        if arr.size == 0:
            return np.zeros((0, 4), dtype=np.float64)
        return arr.reshape((-1, 4))
    if not boxes:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(boxes, dtype=np.float64).reshape((-1, 4))


def _expand_boxes(
    boxes: np.ndarray,
    betas: np.ndarray,
    *,
    expand_mode: Literal["full", "half"] = "full",
) -> np.ndarray:
    w = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    h = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    factor = 0.5 if expand_mode == "half" else 1.0
    dx = factor * betas * w
    dy = factor * betas * h
    return np.stack(
        [boxes[:, 0] - dx, boxes[:, 1] - dy, boxes[:, 2] + dx, boxes[:, 3] + dy], axis=1
    )


def compute_biou_matrix(
    boxes_a: Sequence[tuple[float, float, float, float]] | np.ndarray,
    boxes_b: Sequence[tuple[float, float, float, float]] | np.ndarray,
    beta: float = 0.0,
    *,
    beta_a: Sequence[float] | np.ndarray | None = None,
    beta_b: Sequence[float] | np.ndarray | None = None,
    expand_mode: Literal["full", "half"] = "full",
) -> np.ndarray:
    """Compute pairwise Buffered IoU (C-BIoU) matrix with scalar or per-box buffers."""
    a = _to_boxes_array(boxes_a)
    b = _to_boxes_array(boxes_b)
    n_a, n_b = a.shape[0], b.shape[0]
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float64)

    ba = (
        np.asarray(beta_a, dtype=np.float64).reshape((n_a,))
        if beta_a is not None
        else np.full((n_a,), float(beta), dtype=np.float64)
    )
    bb = (
        np.asarray(beta_b, dtype=np.float64).reshape((n_b,))
        if beta_b is not None
        else np.full((n_b,), float(beta), dtype=np.float64)
    )

    # Guard against float64 area overflow on extreme coordinate scales (>1e150)
    max_abs = max(
        float(np.max(np.abs(a))) if n_a > 0 else 0.0,
        float(np.max(np.abs(b))) if n_b > 0 else 0.0,
    )
    if max_abs > _LARGE_SIDE_THRESHOLD:
        scale = max_abs / 1e6
        a = a / scale
        b = b / scale

    ea = _expand_boxes(a, ba, expand_mode=expand_mode)
    eb = _expand_boxes(b, bb, expand_mode=expand_mode)

    xx1 = np.maximum(ea[:, None, 0], eb[None, :, 0])
    yy1 = np.maximum(ea[:, None, 1], eb[None, :, 1])
    xx2 = np.minimum(ea[:, None, 2], eb[None, :, 2])
    yy2 = np.minimum(ea[:, None, 3], eb[None, :, 3])

    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, ea[:, 2] - ea[:, 0]) * np.maximum(0.0, ea[:, 3] - ea[:, 1])
    area_b = np.maximum(0.0, eb[:, 2] - eb[:, 0]) * np.maximum(0.0, eb[:, 3] - eb[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    out = np.zeros_like(inter, dtype=np.float64)
    np.divide(inter, union, out=out, where=union > 1e-12)
    return out


def compute_iou_matrix(
    boxes_a: Sequence[tuple[float, float, float, float]] | np.ndarray,
    boxes_b: Sequence[tuple[float, float, float, float]] | np.ndarray,
) -> np.ndarray:
    """Compute standard pairwise IoU matrix."""
    return compute_biou_matrix(boxes_a, boxes_b, beta=0.0)


def compute_iomin_matrix(
    boxes_a: Sequence[tuple[float, float, float, float]] | np.ndarray,
    boxes_b: Sequence[tuple[float, float, float, float]] | np.ndarray,
) -> np.ndarray:
    """Compute intersection / min(area_a, area_b) matrix for nested-box checks."""
    a = _to_boxes_array(boxes_a)
    b = _to_boxes_array(boxes_b)
    n_a, n_b = a.shape[0], b.shape[0]
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float64)

    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    denom = np.minimum(area_a[:, None], area_b[None, :])
    out = np.zeros_like(inter, dtype=np.float64)
    np.divide(inter, denom, out=out, where=denom > 1e-12)
    return out


def linear_match(cost_matrix: np.ndarray, max_cost: float = 1.0) -> list[tuple[int, int]]:
    """Solve linear sum assignment and retain pairs with cost <= max_cost."""
    cost = np.ascontiguousarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] == 0 or cost.shape[1] == 0:
        return []
    rust_solve_lsap = _get_rust_solve_lsap()
    if rust_solve_lsap is not None:
        row_ind, col_ind = rust_solve_lsap(cost)
    else:
        row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[tuple[int, int]] = []
    for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if float(cost[r, c]) <= max_cost:
            matches.append((r, c))
    matches.sort(key=lambda pair: pair[0])
    return matches
