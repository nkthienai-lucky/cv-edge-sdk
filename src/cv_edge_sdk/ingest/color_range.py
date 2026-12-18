"""YUV colour-range (limited vs full) selection for NV12 sources decoded by NVDEC.

NVDEC hands back raw NV12 samples with no range metadata (``StreamMetadata`` has none, and the
PyNvVideoCodec demuxer's ``ColorRange()`` returns ``UDEF`` even for files tagged ``tv``/``pc``;
verified on PyNvVideoCodec 3.0.0). The range is therefore taken from the caller or probed with
``ffprobe``. Pure Python: no torch, importable on CPU-only machines.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from cv_edge_sdk.ingest._pipe_utils import describe_source_uri
from cv_edge_sdk.observability.logging import StructuredLogger

ColorRangeSetting = Literal["limited", "full", "auto"]
ColorRangeSpec = ColorRangeSetting | Mapping[str, ColorRangeSetting]

_VALID = ("limited", "full", "auto")
_PROBE_TIMEOUT_SEC = 10.0


def classify_color_range(pix_fmt: str, color_range: str) -> Literal["full", "limited"] | None:
    """Map ffprobe ``pix_fmt`` / ``color_range`` to ``full`` / ``limited``; ``None`` if unknown.

    Full range when the stream is tagged ``pc`` or uses a ``yuvj*`` pixel format. A known
    ``pix_fmt`` with no range tag is limited (ffmpeg's own default for ``yuv420p``).
    """
    pix_fmt = pix_fmt.strip().lower()
    color_range = color_range.strip().lower()
    if color_range == "pc" or pix_fmt.startswith("yuvj"):
        return "full"
    if color_range == "tv" or pix_fmt:
        return "limited"
    return None


def probe_color_range(
    path: str, *, ffprobe_bin: str = "ffprobe"
) -> Literal["full", "limited"] | None:
    """Probe a local file with ``ffprobe``; ``None`` if ffprobe is missing, fails or is unsure."""
    if shutil.which(ffprobe_bin) is None:
        return None
    if path.startswith("-"):
        path = "./" + path  # never let a file name be parsed as an ffprobe option
    try:
        out = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=pix_fmt,color_range",
                "-of",
                "default=noprint_wrappers=1",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    fields = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    return classify_color_range(fields.get("pix_fmt", ""), fields.get("color_range", ""))


def normalize_color_range_spec(spec: ColorRangeSpec, cam_ids: list[str]) -> list[ColorRangeSetting]:
    """Expand a global setting or a per-camera mapping into one setting per camera."""
    if isinstance(spec, str):
        if spec not in _VALID:
            raise ValueError(f"color_range must be one of {_VALID}, got {spec!r}")
        return [spec] * len(cam_ids)
    unknown = set(spec) - set(cam_ids)
    if unknown:
        raise ValueError(f"color_range mapping has unknown camera ids: {sorted(unknown)}")
    out: list[ColorRangeSetting] = []
    for cid in cam_ids:
        value = spec.get(cid, "limited")
        if value not in _VALID:
            raise ValueError(f"color_range[{cid!r}] must be one of {_VALID}, got {value!r}")
        out.append(value)
    return out


def resolve_full_range(
    setting: ColorRangeSetting,
    uri: str,
    *,
    cam_id: str,
    logger: StructuredLogger | None,
) -> bool:
    """Return True when ``cam_id`` must be decoded as full range.

    ``limited`` / ``full`` are taken as given. ``auto`` probes local files with ``ffprobe`` and
    falls back to limited with a ``CV_INGEST_004`` warning when the range cannot be determined.
    Network URIs are never probed: they would be visible in the process list and a dead host
    would stall start-up.
    """
    if setting == "limited":
        return False
    if setting == "full":
        return True
    safe_uri = describe_source_uri(uri)
    if "://" in uri and not uri.lower().startswith("file://"):
        reason = "network source is not probed"
        found = None
    else:
        found = probe_color_range(
            uri[len("file://") :] if uri.lower().startswith("file://") else uri
        )
        reason = "ffprobe unavailable or range unknown"
    if found is None:
        if logger is not None:
            logger.warning(
                "nvdec_color_range_unknown_using_limited",
                cam_id=cam_id,
                error_code="CV_INGEST_004",
                context={"source": safe_uri, "reason": reason},
            )
        return False
    return found == "full"


_Y_FULL_TO_LIMITED = np.clip(np.arange(256) * (219.0 / 255.0) + 16.5, 0, 255).astype(np.uint8)
_C_FULL_TO_LIMITED = np.clip((np.arange(256) - 128.0) * (224.0 / 255.0) + 128.5, 0, 255).astype(
    np.uint8
)


def nv12_full_to_limited_np(nv12: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a limited-range copy of a full-range ``(H*3//2, W)`` uint8 NV12 array.

    Y -> 16 + Y*219/255 and U/V -> 128 + (U/V-128)*224/255, so limited-range-only consumers
    (``cv2.COLOR_YUV2BGR_NV12``) render full-range sources correctly. Two 256-entry lookup
    tables (``cv2.LUT``), not float maths: much cheaper per frame.
    """
    import cv2

    h = (int(nv12.shape[0]) * 2) // 3
    out = np.empty_like(nv12)
    out[:h] = cv2.LUT(np.ascontiguousarray(nv12[:h]), _Y_FULL_TO_LIMITED)
    out[h:] = cv2.LUT(np.ascontiguousarray(nv12[h:]), _C_FULL_TO_LIMITED)
    return out
