"""Prometheus text exposition escaping and metrics builder helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Literal

PromMetricType = Literal["gauge", "counter"]

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def escape_prom_label(value: str) -> str:
    """Escape a Prometheus label value according to the text exposition format."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_value(value: int | float) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    val = float(value)
    if math.isnan(val):
        return "NaN"
    if math.isinf(val):
        return "+Inf" if val > 0 else "-Inf"
    return f"{val:.4f}"


def _format_labels(labels: Mapping[str, str] | None) -> str:
    if not labels:
        return ""
    parts: list[str] = []
    for k, v in labels.items():
        if not _LABEL_NAME_RE.match(k):
            raise ValueError(f"Invalid Prometheus label name: {k!r}")
        parts.append(f'{k}="{escape_prom_label(str(v))}"')
    return "{" + ",".join(parts) + "}"


def format_prom_metric(
    name: str,
    metric_type: PromMetricType,
    value: int | float,
    *,
    labels: Mapping[str, str] | None = None,
    include_type_header: bool = True,
) -> list[str]:
    """Format a single Prometheus gauge or counter sample (optionally with # TYPE)."""
    if not _METRIC_NAME_RE.match(name):
        raise ValueError(f"Invalid Prometheus metric name: {name!r}")
    if metric_type not in ("gauge", "counter"):
        raise ValueError(f"Unsupported metric_type: {metric_type!r}")
    lines: list[str] = []
    if include_type_header:
        lines.append(f"# TYPE {name} {metric_type}")
    lines.append(f"{name}{_format_labels(labels)} {_format_value(value)}")
    return lines


class PrometheusMetricsBuilder:
    """Thread-local Prometheus text exposition accumulator with deduplicated # TYPE headers."""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._seen_types: dict[str, PromMetricType] = {}

    def _add(
        self,
        name: str,
        metric_type: PromMetricType,
        value: int | float,
        *,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        prev = self._seen_types.get(name)
        if prev is not None and prev != metric_type:
            raise ValueError(
                f"Metric '{name}' already registered as '{prev}', cannot re-add as '{metric_type}'"
            )
        include_header = prev is None
        self._seen_types[name] = metric_type
        self._lines.extend(
            format_prom_metric(
                name,
                metric_type,
                value,
                labels=labels,
                include_type_header=include_header,
            )
        )

    def add_gauge(
        self,
        name: str,
        value: int | float,
        *,
        labels: Mapping[str, str] | None = None,
    ) -> PrometheusMetricsBuilder:
        """Append a gauge sample."""
        self._add(name, "gauge", value, labels=labels)
        return self

    def add_counter(
        self,
        name: str,
        value: int | float,
        *,
        labels: Mapping[str, str] | None = None,
    ) -> PrometheusMetricsBuilder:
        """Append a counter sample."""
        self._add(name, "counter", value, labels=labels)
        return self

    def render(self) -> str:
        """Render full Prometheus text exposition payload."""
        if not self._lines:
            return ""
        return "\n".join(self._lines) + "\n"
