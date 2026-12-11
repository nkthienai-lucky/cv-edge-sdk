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

__all__ = [
    "AppError",
    "CORE_ERROR_META",
    "DEFAULT_ERROR_REGISTRY",
    "ErrorMeta",
    "ErrorRegistry",
    "Severity",
    "StructuredLogger",
    "get_logger",
    "scrub_secrets",
]
