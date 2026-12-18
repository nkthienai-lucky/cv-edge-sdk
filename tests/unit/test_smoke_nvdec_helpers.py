"""CPU-only checks: eval/smoke_nvdec.py imports without the GPU stack; helpers work."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "eval" / "smoke_nvdec.py"


def _load() -> object:
    spec = importlib.util.spec_from_file_location("smoke_nvdec_under_test", _PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def test_smoke_script_imports_without_gpu_stack() -> None:
    mod = _load()
    assert callable(mod.main)  # type: ignore[attr-defined]


def test_mean_abs_diff_and_summary() -> None:
    mod = _load()
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.full((4, 4, 3), 200, dtype=np.uint8)
    assert mod.mean_abs_diff(a, b) == pytest.approx(200.0)  # type: ignore[attr-defined]
    assert mod.mean_abs_diff(b, a) == pytest.approx(200.0)  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        mod.mean_abs_diff(a, b[:2])  # type: ignore[attr-defined]
    assert mod.percentile_summary([]) == {"mean": 0.0, "max": 0.0}  # type: ignore[attr-defined]
    assert mod.percentile_summary([1.0, 3.0]) == {"mean": 2.0, "max": 3.0}  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("pix_fmt", "color_range", "expected"),
    [
        ("yuvj420p", "pc", "full"),
        ("yuvj420p", "", "full"),
        ("yuv420p", "pc", "full"),
        ("yuv420p", "tv", "limited"),
        ("yuv420p", "", "limited"),
        ("", "", "unknown"),
    ],
)
def test_classify_range(pix_fmt: str, color_range: str, expected: str) -> None:
    mod = _load()
    assert mod.classify_range(pix_fmt, color_range) == expected  # type: ignore[attr-defined]
