"""Quantization precision gate evaluation (CV_MODEL_004)."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict


class PrecisionGateMetric(BaseModel):
    """Single-metric comparison between FP32 reference and quantized candidate."""

    model_config = ConfigDict(extra="forbid")

    name: str
    fp32_value: float
    candidate_value: float
    drop: float
    max_allowed_drop: float
    passed: bool


class PrecisionGateReport(BaseModel):
    """Decision report determining whether quantized candidate passes or falls back."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    candidate_backend: str
    fallback_backend: str
    recommended_backend: str
    passed: bool
    error_code: str | None = None
    metrics: list[PrecisionGateMetric]


def evaluate_precision_gate(
    model_name: str,
    fp32_score: float,
    candidate_score: float,
    *,
    metric_name: str = "primary",
    max_drop: float = 0.015,
    candidate_backend: str = "trt_int8",
    fallback_backend: str = "trt_fp16",
) -> PrecisionGateReport:
    """Evaluate quantized candidate accuracy drop against FP32 baseline."""
    finite_inputs = (
        math.isfinite(fp32_score) and math.isfinite(candidate_score) and math.isfinite(max_drop)
    )
    if not finite_inputs:
        metric = PrecisionGateMetric(
            name=metric_name,
            fp32_value=fp32_score,
            candidate_value=candidate_score,
            drop=float("inf"),
            max_allowed_drop=max_drop,
            passed=False,
        )
        return PrecisionGateReport(
            model_name=model_name,
            candidate_backend=candidate_backend,
            fallback_backend=fallback_backend,
            recommended_backend=fallback_backend,
            passed=False,
            error_code="CV_MODEL_004",
            metrics=[metric],
        )

    drop = float(fp32_score - candidate_score)
    passed = drop <= max_drop
    metric = PrecisionGateMetric(
        name=metric_name,
        fp32_value=float(fp32_score),
        candidate_value=float(candidate_score),
        drop=drop,
        max_allowed_drop=float(max_drop),
        passed=passed,
    )
    return PrecisionGateReport(
        model_name=model_name,
        candidate_backend=candidate_backend,
        fallback_backend=fallback_backend,
        recommended_backend=candidate_backend if passed else fallback_backend,
        passed=passed,
        error_code=None if passed else "CV_MODEL_004",
        metrics=[metric],
    )
