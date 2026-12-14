"""Extensible CV error registry and structured AppError exception."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

Severity = Literal["P0", "P1", "P2", "P3"]

_CODE_PATTERN = re.compile(r"^CV_[A-Z0-9]+_[0-9]{3}$")


def normalize_error_code(code: str) -> str:
    """Convert string or Enum-backed StrEnum error codes to canonical string form."""
    if isinstance(code, Enum):
        return str(code.value)
    return str(code)


@dataclass(frozen=True, slots=True)
class ErrorMeta:
    """Operational metadata associated with an error code."""

    severity: Severity
    retryable: bool
    http_status: int | None = None


class ErrorRegistry:
    """Immutable-per-instance registry mapping CV_* codes to ErrorMeta."""

    def __init__(self, entries: Mapping[str, ErrorMeta]) -> None:
        validated: dict[str, ErrorMeta] = {}
        for raw_code, meta in entries.items():
            code = normalize_error_code(raw_code)
            if not _CODE_PATTERN.match(code):
                raise ValueError(
                    f"Invalid error code '{code}'; expected pattern ^CV_[A-Z0-9]+_[0-9]{{3}}$"
                )
            validated[code] = meta
        self._entries = validated

    def get(self, code: str) -> ErrorMeta | None:
        """Return ErrorMeta if registered, otherwise None."""
        return self._entries.get(normalize_error_code(code))

    def require(self, code: str) -> ErrorMeta:
        """Return ErrorMeta for a registered code or raise KeyError."""
        normalized = normalize_error_code(code)
        if normalized not in self._entries:
            raise KeyError(f"Unregistered error code: '{normalized}'")
        return self._entries[normalized]

    def extend(self, overrides: Mapping[str, ErrorMeta]) -> ErrorRegistry:
        """Return a new ErrorRegistry merging overrides without mutating self."""
        merged: dict[str, ErrorMeta] = dict(self._entries)
        for raw_code, meta in overrides.items():
            merged[normalize_error_code(raw_code)] = meta
        return ErrorRegistry(merged)

    def meta_of(self, exc: AppError) -> ErrorMeta:
        """Look up metadata for an AppError inside this registry."""
        return self.require(exc.code_str)

    def codes(self) -> frozenset[str]:
        """Return all registered error code strings."""
        return frozenset(self._entries.keys())

    def __contains__(self, code: object) -> bool:
        if not isinstance(code, str):
            return False
        return normalize_error_code(code) in self._entries


CORE_ERROR_META: dict[str, ErrorMeta] = {
    "CV_INGEST_001": ErrorMeta(severity="P1", retryable=True, http_status=503),
    "CV_INGEST_002": ErrorMeta(severity="P2", retryable=True, http_status=None),
    "CV_INGEST_003": ErrorMeta(severity="P1", retryable=True, http_status=503),
    "CV_INGEST_004": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_MODEL_001": ErrorMeta(severity="P0", retryable=False, http_status=None),
    "CV_MODEL_002": ErrorMeta(severity="P0", retryable=False, http_status=None),
    "CV_MODEL_003": ErrorMeta(severity="P0", retryable=True, http_status=None),
    "CV_MODEL_004": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_MODEL_005": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_TRACK_001": ErrorMeta(severity="P2", retryable=False, http_status=None),
    "CV_MTMC_001": ErrorMeta(severity="P2", retryable=False, http_status=None),
    "CV_MTMC_002": ErrorMeta(severity="P1", retryable=True, http_status=503),
    "CV_MTMC_004": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_REID_001": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_API_001": ErrorMeta(severity="P2", retryable=True, http_status=503),
    "CV_VRAM_001": ErrorMeta(severity="P1", retryable=True, http_status=503),
    "CV_VRAM_002": ErrorMeta(severity="P0", retryable=True, http_status=503),
}

DEFAULT_ERROR_REGISTRY = ErrorRegistry(CORE_ERROR_META)


class AppError(Exception):
    """Structured exception preserving original code object and registry lookup."""

    def __init__(
        self,
        code: str,
        message: str,
        details: Mapping[str, Any] | None = None,
        *,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._code = code
        self.message = message
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        self._registry = registry
        super().__init__(f"[{self.code_str}] {message}")

    @property
    def code(self) -> str:
        """Return original error code object."""
        return self._code

    @property
    def code_str(self) -> str:
        """Canonical string representation of the error code."""
        return normalize_error_code(self._code)

    @property
    def meta(self) -> ErrorMeta:
        """Resolve ErrorMeta using the bound registry or DEFAULT_ERROR_REGISTRY."""
        reg = self._registry if self._registry is not None else DEFAULT_ERROR_REGISTRY
        return reg.require(self.code_str)

    def meta_in(self, registry: ErrorRegistry) -> ErrorMeta:
        """Resolve ErrorMeta for this exception against an explicit app registry."""
        return registry.require(self.code_str)
