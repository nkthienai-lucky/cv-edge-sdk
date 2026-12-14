"""GPU VRAM probing contracts with thread-safe lazy pynvml import."""

from __future__ import annotations

import threading
from typing import Protocol, runtime_checkable

_NVML_INIT_LOCK = threading.Lock()
_NVML_INITIALIZED = False


def _validate_int_range(value: object, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be int >= {min_value}, got {value!r}")
    return value


@runtime_checkable
class GpuMemoryProbe(Protocol):
    """Device-wide GPU memory probe contract."""

    def used_vram_mb(self) -> int: ...

    def total_vram_mb(self) -> int: ...


class StaticGpuProbe:
    """Deterministic CPU/test probe reporting configurable static VRAM usage."""

    def __init__(self, *, total_mb: int = 8151, used_mb: int = 0) -> None:
        self._lock = threading.Lock()
        self._total_mb = _validate_int_range(total_mb, "total_mb", min_value=1)
        self._used_mb = _validate_int_range(used_mb, "used_mb", min_value=0)

    def set_used_mb(self, used_mb: int) -> None:
        validated = _validate_int_range(used_mb, "used_mb", min_value=0)
        with self._lock:
            self._used_mb = validated

    def used_vram_mb(self) -> int:
        with self._lock:
            return self._used_mb

    def total_vram_mb(self) -> int:
        with self._lock:
            return self._total_mb


class NvmlGpuProbe:
    """NVML-backed physical GPU probe with thread-safe lazy pynvml import and fallback."""

    def __init__(self, device_index: int = 0, *, fallback_total_mb: int = 8151) -> None:
        self._device_index = _validate_int_range(device_index, "device_index", min_value=0)
        self._fallback_total_mb = _validate_int_range(
            fallback_total_mb, "fallback_total_mb", min_value=1
        )

    def _get_mem_info(self) -> tuple[int, int] | None:
        global _NVML_INITIALIZED
        try:
            import pynvml

            with _NVML_INIT_LOCK:
                if not _NVML_INITIALIZED:
                    pynvml.nvmlInit()
                    _NVML_INITIALIZED = True
            handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mib = 1024 * 1024
            return int(info.used // mib), int(info.total // mib)
        except Exception:
            return None

    def used_vram_mb(self) -> int:
        info = self._get_mem_info()
        return info[0] if info is not None else 0

    def total_vram_mb(self) -> int:
        info = self._get_mem_info()
        return info[1] if info is not None else self._fallback_total_mb
