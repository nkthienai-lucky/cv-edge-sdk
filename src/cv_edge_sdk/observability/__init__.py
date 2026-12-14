"""Observability primitives: extensible error registry and scrubbed JSON logging."""

from cv_edge_sdk.observability.errors import (
    CORE_ERROR_META,
    DEFAULT_ERROR_REGISTRY,
    AppError,
    ErrorMeta,
    ErrorRegistry,
    Severity,
)
from cv_edge_sdk.observability.logging import (
    StructuredLogger,
    get_logger,
    scrub_secrets,
)
from cv_edge_sdk.observability.prometheus import (
    PrometheusMetricsBuilder,
    PromMetricType,
    escape_prom_label,
    format_prom_metric,
)

__all__ = [
    "AppError",
    "CORE_ERROR_META",
    "DEFAULT_ERROR_REGISTRY",
    "ErrorMeta",
    "ErrorRegistry",
    "PromMetricType",
    "PrometheusMetricsBuilder",
    "Severity",
    "StructuredLogger",
    "escape_prom_label",
    "format_prom_metric",
    "get_logger",
    "scrub_secrets",
]
