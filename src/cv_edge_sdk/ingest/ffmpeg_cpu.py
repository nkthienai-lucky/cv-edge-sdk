"""Pure-CPU FFmpeg single and stacked-multi-camera sources with NV12 zero-copy luma views."""

from __future__ import annotations

import math
import os
import random
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

import cv2
import numpy as np

from cv_edge_sdk.ingest._pipe_utils import (
    cleanup_subprocess,
    decoder_exit_error,
    describe_source_uri,
    drain_stderr,
    format_stderr_tail,
    read_exact_into,
)
from cv_edge_sdk.ingest.opencv_source import is_live_stream_uri
from cv_edge_sdk.ingest.protocol import VideoFrame, probe_video_stream, probe_video_stream_batch
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.observability.logging import StructuredLogger

HwAccelKind = Literal["none", "auto", "vaapi", "qsv"]
ActiveHwAccelKind = Literal["none", "vaapi", "qsv"]
_VALID_HWACCEL = frozenset({"none", "auto", "vaapi", "qsv"})


def _validate_hwaccel(hwaccel: str) -> HwAccelKind:
    if hwaccel not in _VALID_HWACCEL:
        raise ValueError(
            f"Unsupported hwaccel {hwaccel!r}; expected one of {sorted(_VALID_HWACCEL)}"
        )
    return hwaccel  # type: ignore[return-value]


def probe_hw_decoders(
    *,
    ffmpeg_bin: str = "ffmpeg",
    vaapi_device: str = "/dev/dri/renderD128",
) -> dict[str, bool]:
    """Probe available hardware video acceleration methods safely without throwing."""
    out = {"vaapi": False, "qsv": False, "cuda": False, "rkmpp": False}
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        methods = {
            ln.strip().lower()
            for ln in proc.stdout.splitlines()
            if ln.strip() and not ln.strip().lower().startswith("hardware acceleration")
        }
    except (OSError, subprocess.SubprocessError):
        return out

    has_dri_rw = (
        bool(vaapi_device)
        and Path(vaapi_device).exists()
        and os.access(vaapi_device, os.R_OK | os.W_OK)
    )
    out["vaapi"] = ("vaapi" in methods) and has_dri_rw
    out["qsv"] = ("qsv" in methods) and has_dri_rw
    out["cuda"] = ("cuda" in methods) and (
        Path("/dev/nvidiactl").exists() or Path("/dev/dxg").exists()
    )
    out["rkmpp"] = ("rkmpp" in methods) and Path("/dev/mpp_service").exists()
    return out


def _resolve_hw_candidates(
    requested: HwAccelKind,
    *,
    ffmpeg_bin: str,
    vaapi_device: str,
) -> list[ActiveHwAccelKind]:
    if requested == "none":
        return ["none"]
    if requested == "vaapi":
        return ["vaapi", "none"]
    if requested == "qsv":
        return ["qsv", "none"]
    probed = probe_hw_decoders(ffmpeg_bin=ffmpeg_bin, vaapi_device=vaapi_device)
    cands: list[ActiveHwAccelKind] = []
    if probed["qsv"]:
        cands.append("qsv")
    if probed["vaapi"]:
        cands.append("vaapi")
    cands.append("none")
    return cands


def _resolve_even_size(
    src_w: int,
    src_h: int,
    target_size: tuple[int, int] | None,
    *,
    force_even: bool,
) -> tuple[int, int]:
    if target_size is not None:
        out_w, out_h = int(target_size[0]), int(target_size[1])
        if out_w <= 0 and out_h <= 0:
            raise ValueError(
                f"Invalid target_size {target_size}; at least one dimension must be > 0"
            )
        if out_w > 0 and out_h <= 0:
            out_h = max(2, int(round(src_h * (out_w / src_w))) & ~1)
        elif out_h > 0 and out_w <= 0:
            out_w = max(2, int(round(src_w * (out_h / src_h))) & ~1)
    else:
        out_w, out_h = src_w, src_h
    if force_even:
        out_w = max(2, out_w & ~1)
        out_h = max(2, out_h & ~1)
    return out_w, out_h


class FFmpegCpuSource:
    """Single-camera pure-CPU FFmpeg pipe reader with 2-slot ``readinto()`` ring buffer."""

    def __init__(
        self,
        source_uri: str | Path,
        *,
        cam_id: str | None = None,
        target_size: tuple[int, int] | None = None,
        ffmpeg_bin: str = "ffmpeg",
        threads: int = 1,
        output_pix_fmt: Literal["nv12", "bgr24"] = "nv12",
        sws_flags: str = "fast_bilinear",
        skip_frame_noref: bool = False,
        hwaccel: HwAccelKind = "none",
        vaapi_device: str = "/dev/dri/renderD128",
        decode_fps: float | None = None,
        rtsp_transport: str = "tcp",
        rtsp_timeout_us: int = 5_000_000,
        max_reconnects: int = 3,
        base_backoff_sec: float = 0.2,
        max_backoff_sec: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        logger: StructuredLogger | None = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._raw_uri = str(source_uri)
        self._safe_uri = describe_source_uri(self._raw_uri)
        self._cam_id = cam_id
        self._target_size = target_size
        self._ffmpeg_bin = ffmpeg_bin
        self._threads = max(1, int(threads))
        self._output_pix_fmt: Literal["nv12", "bgr24"] = output_pix_fmt
        self._sws_flags = str(sws_flags)
        self._skip_frame_noref = bool(skip_frame_noref)
        self._hwaccel: HwAccelKind = _validate_hwaccel(hwaccel)
        self._vaapi_device = str(vaapi_device)
        self._decode_fps = (
            float(decode_fps)
            if decode_fps is not None and math.isfinite(float(decode_fps)) and float(decode_fps) > 0
            else None
        )
        self._eff_decode_fps: float | None = self._decode_fps
        self._resolved_hwaccel: ActiveHwAccelKind = "none"
        self._rtsp_transport = str(rtsp_transport)
        self._rtsp_timeout_us = int(rtsp_timeout_us)
        self._is_live = is_live_stream_uri(self._raw_uri)
        self._max_reconnects = max(0, int(max_reconnects))
        self._base_backoff_sec = max(0.0, float(base_backoff_sec))
        self._max_backoff_sec = max(self._base_backoff_sec, float(max_backoff_sec))
        self._sleep_fn = sleep_fn
        self._logger = logger
        self._registry = registry

        self._width = 0
        self._height = 0
        self._needs_scale = False
        self._fps = 30.0
        self._active_kind = "unopened"
        self._frame_idx = 0
        self._frame_bytes = 0
        self._ring: tuple[bytearray, bytearray] = (bytearray(), bytearray())
        self._slot = 0
        self._primed_slot: int | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=32)
        self._stderr_thread: threading.Thread | None = None
        self._closed = False

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def active_kind(self) -> str:
        return self._active_kind

    @property
    def active_hwaccel(self) -> ActiveHwAccelKind:
        return self._resolved_hwaccel

    @property
    def stderr_tail(self) -> list[str]:
        return list(self._stderr_lines)

    def _build_cmd(
        self, out_w: int, out_h: int, *, hwaccel: ActiveHwAccelKind | None = None
    ) -> list[str]:
        eff_hw = self._resolved_hwaccel if hwaccel is None else hwaccel
        cmd = [
            self._ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(self._threads),
        ]
        if eff_hw == "vaapi":
            cmd.extend(
                [
                    "-hwaccel",
                    "vaapi",
                    "-hwaccel_device",
                    self._vaapi_device,
                    "-hwaccel_output_format",
                    "vaapi",
                ]
            )
        elif eff_hw == "qsv":
            if self._vaapi_device:
                cmd.extend(["-qsv_device", self._vaapi_device])
            cmd.extend(["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"])
        if self._skip_frame_noref:
            cmd.extend(["-skip_frame", "noref"])
        if self._is_live and self._raw_uri.lower().startswith(("rtsp://", "rtsps://")):
            cmd.extend(
                [
                    "-rtsp_transport",
                    self._rtsp_transport,
                    "-timeout",
                    str(self._rtsp_timeout_us),
                ]
            )
        cmd.extend(["-i", self._raw_uri])

        vf_parts: list[str] = []
        if eff_hw == "vaapi":
            if self._needs_scale:
                vf_parts.append(f"scale_vaapi=w={out_w}:h={out_h}:format=nv12")
            vf_parts.extend(["hwdownload", "format=nv12"])
            if self._eff_decode_fps is not None:
                vf_parts.append(f"fps={self._eff_decode_fps:g}")
            if self._output_pix_fmt != "nv12":
                vf_parts.append(f"format={self._output_pix_fmt}")
        elif eff_hw == "qsv":
            if self._needs_scale:
                vf_parts.append(f"scale_qsv=w={out_w}:h={out_h}:format=nv12")
            vf_parts.extend(["hwdownload", "format=nv12"])
            if self._eff_decode_fps is not None:
                vf_parts.append(f"fps={self._eff_decode_fps:g}")
            if self._output_pix_fmt != "nv12":
                vf_parts.append(f"format={self._output_pix_fmt}")
        else:
            if self._needs_scale:
                vf_parts.append(f"scale={out_w}:{out_h}:flags={self._sws_flags}")
            if self._eff_decode_fps is not None:
                vf_parts.append(f"fps={self._eff_decode_fps:g}")
            if vf_parts:
                vf_parts.append(f"format={self._output_pix_fmt}")

        if vf_parts:
            cmd.extend(["-vf", ",".join(vf_parts)])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", self._output_pix_fmt, "pipe:1"])
        return cmd

    def _cleanup_proc(self) -> None:
        cleanup_subprocess(self._proc, self._stderr_thread)
        self._proc = None
        self._stderr_thread = None

    def _launch_proc(self) -> None:
        pipe_buf = max(65536, self._frame_bytes * 2)
        proc = subprocess.Popen(
            self._build_cmd(self._width, self._height),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=pipe_buf,
        )
        self._proc = proc
        self._stderr_thread = threading.Thread(
            target=drain_stderr,
            args=(proc.stderr, self._stderr_lines, (self._raw_uri,)),
            daemon=True,
            name="cv-edge-sdk-ffmpeg-cpu-stderr",
        )
        self._stderr_thread.start()

    def _read_next_slot(self) -> int | None:
        if self._primed_slot is not None:
            slot = self._primed_slot
            self._primed_slot = None
            return slot
        proc = self._proc
        if proc is None:
            return None
        slot = self._slot
        buf = self._ring[slot]
        try:
            got_frame = read_exact_into(proc.stdout, buf, self._frame_bytes)
        except (OSError, ValueError):
            if not self._closed_now():
                raise
            got_frame = False
        if got_frame:
            self._slot ^= 1
            return slot
        error: AppError | None = None
        if self._is_live:
            if not self._closed and self._reconnect_stream(slot):
                self._slot ^= 1
                return slot
        elif not self._closed:
            error = decoder_exit_error(
                proc,
                self._stderr_thread,
                self._stderr_lines,
                label="FFmpeg CPU",
                details={"source_uri": self._safe_uri},
                registry=self._registry,
            )
        self._cleanup_proc()
        if error is not None and not self._closed_now():
            raise error
        return None

    def _reconnect_stream(self, target_slot: int) -> bool:
        buf = self._ring[target_slot]
        for attempt in range(self._max_reconnects):
            if self._closed:
                return False
            exp_delay = min(self._max_backoff_sec, self._base_backoff_sec * (2**attempt))
            delay = exp_delay * (0.5 + 0.5 * random.random())
            if self._logger is not None:
                self._logger.warning(
                    f"Reconnecting FFmpeg CPU {self._safe_uri} (attempt {attempt + 1})",
                    cam_id=self._cam_id,
                    frame_id=self._frame_idx,
                    error_code="CV_INGEST_003",
                    context={"delay_sec": round(delay, 3), "hwaccel": self._resolved_hwaccel},
                )
            if delay > 0.0:
                self._sleep_fn(delay)
            self._cleanup_proc()
            try:
                self._launch_proc()
                if self._proc is not None and read_exact_into(
                    self._proc.stdout, buf, self._frame_bytes
                ):
                    return True
                self._cleanup_proc()
            except OSError:
                self._cleanup_proc()
        if self._resolved_hwaccel != "none" and not self._closed:
            prev_hw = self._resolved_hwaccel
            self._resolved_hwaccel = "none"
            self._active_kind = "ffmpeg_cpu"
            if self._logger is not None:
                self._logger.warning(
                    f"FFmpeg {prev_hw} reconnect failed; falling back to CPU",
                    cam_id=self._cam_id,
                    frame_id=self._frame_idx,
                )
            self._cleanup_proc()
            try:
                self._launch_proc()
                if self._proc is not None and read_exact_into(
                    self._proc.stdout, buf, self._frame_bytes
                ):
                    return True
            except OSError:
                pass
        self._cleanup_proc()
        return False

    def open(self) -> None:
        """Probe stream, allocate 2-slot ring buffers, launch FFmpeg, and prime first frame."""
        self.close()
        self._closed = False
        self._active_kind = "unopened"
        self._resolved_hwaccel = "none"
        self._frame_idx = 0
        self._slot = 0
        self._primed_slot = None
        self._stderr_lines.clear()

        src_w, src_h, fps = probe_video_stream(self._raw_uri, registry=self._registry)
        out_w, out_h = _resolve_even_size(
            src_w, src_h, self._target_size, force_even=(self._output_pix_fmt == "nv12")
        )
        self._width = out_w
        self._height = out_h
        self._needs_scale = (out_w, out_h) != (src_w, src_h)
        if self._decode_fps is not None and self._decode_fps < fps:
            self._eff_decode_fps = self._decode_fps
            self._fps = self._decode_fps
        else:
            self._eff_decode_fps = None
            self._fps = fps
        self._frame_bytes = (
            (out_w * out_h * 3) // 2 if self._output_pix_fmt == "nv12" else out_w * out_h * 3
        )
        self._ring = (bytearray(self._frame_bytes), bytearray(self._frame_bytes))

        candidates = _resolve_hw_candidates(
            self._hwaccel, ffmpeg_bin=self._ffmpeg_bin, vaapi_device=self._vaapi_device
        )
        last_rc: int | None = None
        last_os_exc: OSError | None = None
        try:
            for hw in candidates:
                self._resolved_hwaccel = hw
                self._stderr_lines.clear()
                last_os_exc = None
                try:
                    self._launch_proc()
                except OSError as exc:
                    self._cleanup_proc()
                    last_os_exc = exc
                    if hw != "none":
                        continue
                    raise AppError(
                        "CV_INGEST_002",
                        f"Failed to launch FFmpeg CPU ({self._ffmpeg_bin}): {exc}",
                        details={"source_uri": self._safe_uri},
                        registry=self._registry,
                    ) from exc
                if self._proc is not None and read_exact_into(
                    self._proc.stdout, self._ring[0], self._frame_bytes
                ):
                    self._primed_slot = 0
                    self._slot = 1
                    self._active_kind = f"ffmpeg_{hw}" if hw != "none" else "ffmpeg_cpu"
                    return
                proc_ref = self._proc
                self._cleanup_proc()
                last_rc = proc_ref.returncode if proc_ref is not None else None
                if hw != "none" and self._logger is not None:
                    self._logger.warning(
                        f"FFmpeg {hw} decode failed; falling back cleanly to CPU",
                        cam_id=self._cam_id,
                        context={
                            "exit_code": last_rc,
                            "stderr": format_stderr_tail(self._stderr_lines),
                        },
                    )
            if last_os_exc is not None:
                raise AppError(
                    "CV_INGEST_002",
                    f"Failed to launch FFmpeg CPU ({self._ffmpeg_bin}): {last_os_exc}",
                    details={"source_uri": self._safe_uri},
                    registry=self._registry,
                ) from last_os_exc
            tail = format_stderr_tail(self._stderr_lines)
            raise AppError(
                "CV_INGEST_002",
                f"FFmpeg CPU produced no frames (exit={last_rc}): {tail}",
                details={"source_uri": self._safe_uri},
                registry=self._registry,
            )
        except AppError:
            self._cleanup_proc()
            raise
        except Exception:
            self._cleanup_proc()
            raise

    def read_nv12_bytes(self, *, copy: bool = False) -> tuple[int, np.ndarray] | None:
        """Read next raw NV12 ``(H*3//2, W)`` array when ``output_pix_fmt='nv12'``.

        When ``copy=False`` (default), returns a zero-copy view into the 2-slot ring
        buffer that remains valid only until the ``N+2``th read (or EOF/reconnect).
        """
        if self._output_pix_fmt != "nv12":
            raise ValueError("read_nv12_bytes requires output_pix_fmt='nv12'")
        if self._closed:
            return None
        slot = self._read_next_slot()
        if slot is None:
            return None
        total_h = (self._height * 3) // 2
        arr = np.frombuffer(self._ring[slot], dtype=np.uint8).reshape((total_h, self._width))
        idx = self._frame_idx
        self._frame_idx += 1
        return idx, (arr.copy() if copy else arr)

    def read_luma_y(self, *, copy: bool = False) -> tuple[int, np.ndarray] | None:
        """Read 2D Y-luma plane ``(H, W)`` when ``output_pix_fmt='nv12'`` (2-slot lifetime)."""
        res = self.read_nv12_bytes(copy=copy)
        if res is None:
            return None
        idx, nv12 = res
        return idx, nv12[: self._height, :]

    def read(self) -> VideoFrame | None:
        """Read next decoded frame as a BGR ``VideoFrame``."""
        if self._closed:
            return None
        slot = self._read_next_slot()
        if slot is None:
            return None
        buf = self._ring[slot]
        if self._output_pix_fmt == "nv12":
            total_h = (self._height * 3) // 2
            nv12 = np.frombuffer(buf, dtype=np.uint8).reshape((total_h, self._width))
            arr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        else:
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((self._height, self._width, 3)).copy()
        idx = self._frame_idx
        self._frame_idx += 1
        ts_ms = int(round((idx / self._fps) * 1000.0))
        return VideoFrame(frame_idx=idx, ts_ms=ts_ms, frame_bgr=arr, cam_id=self._cam_id)

    def __iter__(self) -> Iterator[VideoFrame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def _closed_now(self) -> bool:
        """Re-read ``_closed``: ``close()`` may run on another thread while we wait on FFmpeg."""
        return self._closed

    def close(self) -> None:
        self._closed = True
        self._primed_slot = None
        self._resolved_hwaccel = "none"
        self._active_kind = "unopened"
        self._cleanup_proc()

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class SharedCpuBatchFrame:
    """View over one stacked tick from ``SharedCpuFFmpegMultiSource`` (2-slot ring lifetime).

    Zero-copy helpers (``luma_planes``, ``extract_bgr(..., copy=False)``) alias the
    source's 2-slot ``readinto()`` ring buffer until the ``N+2``th ``read_tick()`` call.
    """

    frame_idx: int
    ts_ms: int
    raw_view: np.ndarray
    width: int
    height: int
    num_cams: int
    pix_fmt: Literal["nv12", "bgr24"]

    def _validate_indices(self, indices: Sequence[int] | None) -> list[int]:
        if indices is None:
            return list(range(self.num_cams))
        sel = [int(i) for i in indices]
        for cam_k in sel:
            if cam_k < 0 or cam_k >= self.num_cams:
                raise IndexError(f"Camera index {cam_k} out of range [0, {self.num_cams})")
        return sel

    def luma_planes(self) -> list[np.ndarray]:
        """Return 2D ``(H, W)`` uint8 luma views (valid until ``N+2``th ``read_tick()``)."""
        h = self.height
        if self.pix_fmt == "nv12":
            return [self.raw_view[k * h : (k + 1) * h, :] for k in range(self.num_cams)]
        return [
            cv2.cvtColor(self.raw_view[k * h : (k + 1) * h, :, :], cv2.COLOR_BGR2GRAY)
            for k in range(self.num_cams)
        ]

    def extract_nv12(
        self,
        indices: Sequence[int] | None = None,
        *,
        out_buffers: Sequence[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """Extract contiguous ``(H*3//2, W)`` NV12 frames for selected camera indices."""
        if self.pix_fmt != "nv12":
            raise ValueError("extract_nv12 requires output_pix_fmt='nv12'")
        sel = self._validate_indices(indices)
        h = self.height
        w = self.width
        uv_h = h // 2
        y_total_rows = self.num_cams * h
        out: list[np.ndarray] = []
        for out_pos, cam_k in enumerate(sel):
            if out_buffers is not None:
                dst = out_buffers[out_pos]
            else:
                dst = np.empty((h + uv_h, w), dtype=np.uint8)
            np.copyto(dst[:h, :], self.raw_view[cam_k * h : (cam_k + 1) * h, :])
            np.copyto(
                dst[h:, :],
                self.raw_view[y_total_rows + cam_k * uv_h : y_total_rows + (cam_k + 1) * uv_h, :],
            )
            out.append(dst)
        return out

    def extract_bgr(
        self,
        indices: Sequence[int] | None = None,
        *,
        out_buffers: Sequence[np.ndarray] | None = None,
        copy: bool = True,
    ) -> list[np.ndarray]:
        """Lazily extract BGR ``(H, W, 3)`` frames only for selected camera indices."""
        sel = self._validate_indices(indices)
        h = self.height
        w = self.width
        if self.pix_fmt == "bgr24":
            out_bgr: list[np.ndarray] = []
            for out_pos, cam_k in enumerate(sel):
                view = self.raw_view[cam_k * h : (cam_k + 1) * h, :, :]
                if out_buffers is not None:
                    np.copyto(out_buffers[out_pos], view)
                    out_bgr.append(out_buffers[out_pos])
                else:
                    out_bgr.append(view.copy() if copy else view)
            return out_bgr

        uv_h = h // 2
        uv_w = w // 2
        y_total_rows = self.num_cams * h
        out: list[np.ndarray] = []
        for out_pos, cam_k in enumerate(sel):
            y_k = self.raw_view[cam_k * h : (cam_k + 1) * h, :]
            uv_k = self.raw_view[
                y_total_rows + cam_k * uv_h : y_total_rows + (cam_k + 1) * uv_h, :
            ].reshape((uv_h, uv_w, 2))
            if out_buffers is not None:
                cv2.cvtColorTwoPlane(y_k, uv_k, cv2.COLOR_YUV2BGR_NV12, dst=out_buffers[out_pos])
                out.append(out_buffers[out_pos])
            else:
                out.append(cv2.cvtColorTwoPlane(y_k, uv_k, cv2.COLOR_YUV2BGR_NV12))
        return out


class SharedCpuFFmpegMultiSource:
    """Single FFmpeg CPU subprocess decoding ``N`` URIs via ``vstack`` with lazy NV12/BGR."""

    def __init__(
        self,
        source_uris: Sequence[str | Path],
        *,
        target_size: tuple[int, int] | None = None,
        ffmpeg_bin: str = "ffmpeg",
        threads_per_input: int = 1,
        output_pix_fmt: Literal["nv12", "bgr24"] = "nv12",
        sws_flags: str = "fast_bilinear",
        skip_frame_noref: bool = False,
        hwaccel: HwAccelKind = "none",
        vaapi_device: str = "/dev/dri/renderD128",
        decode_fps: float | None = None,
        rtsp_transport: str = "tcp",
        rtsp_timeout_us: int = 5_000_000,
        max_reconnects: int = 3,
        base_backoff_sec: float = 0.2,
        max_backoff_sec: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        logger: StructuredLogger | None = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        if not source_uris:
            raise ValueError("SharedCpuFFmpegMultiSource requires at least one source_uri")
        self._uris = [str(u) for u in source_uris]
        self._safe_uris = [describe_source_uri(u) for u in self._uris]
        self._has_live = any(is_live_stream_uri(u) for u in self._uris)
        self._num_cams = len(self._uris)
        self._target_size = target_size
        self._ffmpeg_bin = ffmpeg_bin
        self._threads_per_input = max(1, int(threads_per_input))
        self._output_pix_fmt: Literal["nv12", "bgr24"] = output_pix_fmt
        self._sws_flags = str(sws_flags)
        self._skip_frame_noref = bool(skip_frame_noref)
        self._hwaccel: HwAccelKind = _validate_hwaccel(hwaccel)
        self._vaapi_device = str(vaapi_device)
        self._decode_fps = (
            float(decode_fps)
            if decode_fps is not None and math.isfinite(float(decode_fps)) and float(decode_fps) > 0
            else None
        )
        self._eff_decode_fps: float | None = self._decode_fps
        self._resolved_hwaccel: ActiveHwAccelKind = "none"
        self._src_sizes: list[tuple[int, int]] = []
        self._rtsp_transport = str(rtsp_transport)
        self._rtsp_timeout_us = int(rtsp_timeout_us)
        self._max_reconnects = max(0, int(max_reconnects))
        self._base_backoff_sec = max(0.0, float(base_backoff_sec))
        self._max_backoff_sec = max(self._base_backoff_sec, float(max_backoff_sec))
        self._sleep_fn = sleep_fn
        self._logger = logger
        self._registry = registry

        self._width = 0
        self._height = 0
        self._needs_scale = False
        self._fps = 30.0
        self._active_kind = "unopened"
        self._frame_idx = 0
        self._frame_bytes = 0
        self._ring: tuple[bytearray, bytearray] = (bytearray(), bytearray())
        self._slot = 0
        self._primed_slot: int | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        self._closed = False

    @property
    def num_cams(self) -> int:
        return self._num_cams

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def output_pix_fmt(self) -> Literal["nv12", "bgr24"]:
        return self._output_pix_fmt

    @property
    def active_kind(self) -> str:
        return self._active_kind

    @property
    def active_hwaccel(self) -> ActiveHwAccelKind:
        return self._resolved_hwaccel

    def _build_cmd(self, w: int, h: int, *, hwaccel: ActiveHwAccelKind | None = None) -> list[str]:
        eff_hw = self._resolved_hwaccel if hwaccel is None else hwaccel
        cmd = [self._ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
        if eff_hw == "vaapi":
            cmd.extend(
                ["-init_hw_device", f"vaapi=va:{self._vaapi_device}", "-filter_hw_device", "va"]
            )
        elif eff_hw == "qsv":
            if self._vaapi_device:
                cmd.extend(
                    [
                        "-init_hw_device",
                        f"vaapi=va:{self._vaapi_device}",
                        "-init_hw_device",
                        "qsv=qs@va",
                        "-filter_hw_device",
                        "qs",
                    ]
                )
            else:
                cmd.extend(["-init_hw_device", "qsv=qs:hw", "-filter_hw_device", "qs"])

        for uri in self._uris:
            cmd.extend(["-threads", str(self._threads_per_input)])
            if eff_hw == "vaapi":
                cmd.extend(
                    [
                        "-hwaccel",
                        "vaapi",
                        "-hwaccel_device",
                        "va",
                        "-hwaccel_output_format",
                        "vaapi",
                    ]
                )
            elif eff_hw == "qsv":
                cmd.extend(
                    ["-hwaccel", "qsv", "-hwaccel_device", "qs", "-hwaccel_output_format", "qsv"]
                )
            if self._skip_frame_noref:
                cmd.extend(["-skip_frame", "noref"])
            if is_live_stream_uri(uri) and uri.lower().startswith(("rtsp://", "rtsps://")):
                cmd.extend(
                    [
                        "-rtsp_transport",
                        self._rtsp_transport,
                        "-timeout",
                        str(self._rtsp_timeout_us),
                    ]
                )
            cmd.extend(["-i", uri])

        def _per_stream_ops(idx: int) -> list[str]:
            src_sz = self._src_sizes[idx] if idx < len(self._src_sizes) else None
            need_scale = src_sz is None or src_sz != (w, h)
            ops: list[str] = []
            if eff_hw == "vaapi":
                if need_scale:
                    ops.append(f"scale_vaapi=w={w}:h={h}:format=nv12")
                ops.extend(["hwdownload", "format=nv12"])
                if self._eff_decode_fps is not None:
                    ops.append(f"fps={self._eff_decode_fps:g}")
                if self._output_pix_fmt != "nv12":
                    ops.append(f"format={self._output_pix_fmt}")
            elif eff_hw == "qsv":
                if need_scale:
                    ops.append(f"scale_qsv=w={w}:h={h}:format=nv12")
                ops.extend(["hwdownload", "format=nv12"])
                if self._eff_decode_fps is not None:
                    ops.append(f"fps={self._eff_decode_fps:g}")
                if self._output_pix_fmt != "nv12":
                    ops.append(f"format={self._output_pix_fmt}")
            else:
                if need_scale:
                    ops.append(f"scale={w}:{h}:flags={self._sws_flags}")
                if self._eff_decode_fps is not None:
                    ops.append(f"fps={self._eff_decode_fps:g}")
                if ops or self._num_cams > 1:
                    ops.append(f"format={self._output_pix_fmt}")
            return ops

        if self._num_cams == 1:
            ops0 = _per_stream_ops(0)
            if ops0:
                cmd.extend(["-vf", ",".join(ops0)])
        else:
            scales = [f"[{i}:v]{','.join(_per_stream_ops(i))}[v{i}]" for i in range(self._num_cams)]
            inputs = "".join(f"[v{i}]" for i in range(self._num_cams))
            fg = (
                f"{';'.join(scales)};"
                f"{inputs}vstack=inputs={self._num_cams},format={self._output_pix_fmt}[vout]"
            )
            cmd.extend(["-filter_complex", fg, "-map", "[vout]"])

        cmd.extend(["-f", "rawvideo", "-pix_fmt", self._output_pix_fmt, "pipe:1"])
        return cmd

    def _cleanup_proc(self) -> None:
        cleanup_subprocess(self._proc, self._stderr_thread)
        self._proc = None
        self._stderr_thread = None

    def _launch_proc(self, w: int, h: int) -> None:
        pipe_buf = max(65536, self._frame_bytes * 2)
        proc = subprocess.Popen(
            self._build_cmd(w, h),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=pipe_buf,
        )
        self._proc = proc
        self._stderr_thread = threading.Thread(
            target=drain_stderr,
            args=(proc.stderr, self._stderr_lines, self._uris),
            daemon=True,
            name="cv-edge-sdk-ffmpeg-multi-cpu-stderr",
        )
        self._stderr_thread.start()

    def _reconnect_stream(self, target_slot: int) -> bool:
        buf = self._ring[target_slot]
        for attempt in range(self._max_reconnects):
            if self._closed:
                return False
            exp_delay = min(self._max_backoff_sec, self._base_backoff_sec * (2**attempt))
            delay = exp_delay * (0.5 + 0.5 * random.random())
            if self._logger is not None:
                self._logger.warning(
                    f"Reconnecting SharedCpuFFmpegMultiSource "
                    f"({self._num_cams} cams, attempt {attempt + 1})",
                    frame_id=self._frame_idx,
                    error_code="CV_INGEST_003",
                    context={"delay_sec": round(delay, 3), "hwaccel": self._resolved_hwaccel},
                )
            if delay > 0.0:
                self._sleep_fn(delay)
            self._cleanup_proc()
            try:
                self._launch_proc(self._width, self._height)
                if self._proc is not None and read_exact_into(
                    self._proc.stdout, buf, self._frame_bytes
                ):
                    return True
                self._cleanup_proc()
            except OSError:
                self._cleanup_proc()
        if self._resolved_hwaccel != "none" and not self._closed:
            prev_hw = self._resolved_hwaccel
            self._resolved_hwaccel = "none"
            self._active_kind = "ffmpeg_cpu"
            if self._logger is not None:
                self._logger.warning(
                    f"SharedCpuFFmpegMultiSource {prev_hw} reconnect failed; falling back to CPU",
                    frame_id=self._frame_idx,
                )
            self._cleanup_proc()
            try:
                self._launch_proc(self._width, self._height)
                if self._proc is not None and read_exact_into(
                    self._proc.stdout, buf, self._frame_bytes
                ):
                    return True
            except OSError:
                pass
        self._cleanup_proc()
        return False

    def open(self) -> None:
        """Probe all streams concurrently, launch stacked FFmpeg CPU pipe, and prime tick 0."""
        self.close()
        self._closed = False
        self._resolved_hwaccel = "none"
        self._active_kind = "unopened"
        self._frame_idx = 0
        self._slot = 0
        self._primed_slot = None
        self._stderr_lines.clear()

        probed = probe_video_stream_batch(self._uris, registry=self._registry)
        self._src_sizes = [(int(pw), int(ph)) for pw, ph, _ in probed]
        src_w, src_h, raw_fps = probed[0]
        w, h = _resolve_even_size(
            src_w, src_h, self._target_size, force_even=(self._output_pix_fmt == "nv12")
        )
        self._width = w
        self._height = h
        self._needs_scale = any(sz != (w, h) for sz in self._src_sizes)
        base_fps = raw_fps if (math.isfinite(raw_fps) and 0.0 < raw_fps <= 1000.0) else 30.0
        if self._decode_fps is not None and self._decode_fps < base_fps:
            self._eff_decode_fps = self._decode_fps
            self._fps = self._decode_fps
        else:
            self._eff_decode_fps = None
            self._fps = base_fps
        self._active_kind = "unopened"
        stacked_h = h * self._num_cams
        self._frame_bytes = (
            (w * stacked_h * 3) // 2 if self._output_pix_fmt == "nv12" else w * stacked_h * 3
        )
        self._ring = (bytearray(self._frame_bytes), bytearray(self._frame_bytes))

        candidates = _resolve_hw_candidates(
            self._hwaccel, ffmpeg_bin=self._ffmpeg_bin, vaapi_device=self._vaapi_device
        )
        last_rc: int | None = None
        last_os_exc: OSError | None = None
        try:
            for hw in candidates:
                self._resolved_hwaccel = hw
                self._stderr_lines.clear()
                last_os_exc = None
                try:
                    self._launch_proc(w, h)
                except OSError as exc:
                    self._cleanup_proc()
                    last_os_exc = exc
                    if hw != "none":
                        continue
                    raise AppError(
                        "CV_INGEST_002",
                        f"Failed to launch SharedCpuFFmpegMultiSource: {exc}",
                        details={"num_cams": self._num_cams},
                        registry=self._registry,
                    ) from exc
                if self._proc is not None and read_exact_into(
                    self._proc.stdout, self._ring[0], self._frame_bytes
                ):
                    self._primed_slot = 0
                    self._slot = 1
                    self._active_kind = f"ffmpeg_{hw}" if hw != "none" else "ffmpeg_cpu"
                    return
                proc_ref = self._proc
                self._cleanup_proc()
                last_rc = proc_ref.returncode if proc_ref is not None else None
                if hw != "none" and self._logger is not None:
                    self._logger.warning(
                        f"SharedCpuFFmpegMultiSource {hw} failed; falling back cleanly to CPU",
                        context={
                            "exit_code": last_rc,
                            "stderr": format_stderr_tail(self._stderr_lines),
                        },
                    )
            if last_os_exc is not None:
                raise AppError(
                    "CV_INGEST_002",
                    f"Failed to launch SharedCpuFFmpegMultiSource: {last_os_exc}",
                    details={"num_cams": self._num_cams},
                    registry=self._registry,
                ) from last_os_exc
            tail = format_stderr_tail(self._stderr_lines)
            raise AppError(
                "CV_INGEST_002",
                f"SharedCpuFFmpegMultiSource produced no frames (exit={last_rc}): {tail}",
                details={"num_cams": self._num_cams},
                registry=self._registry,
            )
        except AppError:
            self._cleanup_proc()
            raise
        except Exception:
            self._cleanup_proc()
            raise

    def read_tick(self) -> SharedCpuBatchFrame | None:
        """Read next stacked frame across all ``N`` cameras into 2-slot ring buffer.

        Zero-copy views on the returned ``SharedCpuBatchFrame`` remain valid until
        the ``N+2``th call to ``read_tick()``.
        """
        if self._closed:
            return None
        if self._primed_slot is not None:
            slot = self._primed_slot
            self._primed_slot = None
        else:
            proc = self._proc
            if proc is None:
                return None
            slot = self._slot
            try:
                got_frame = read_exact_into(proc.stdout, self._ring[slot], self._frame_bytes)
            except (OSError, ValueError):
                if not self._closed_now():
                    raise
                got_frame = False
            if got_frame or (self._has_live and not self._closed and self._reconnect_stream(slot)):
                self._slot ^= 1
            else:
                error: AppError | None = None
                if not self._has_live and not self._closed:
                    error = decoder_exit_error(
                        proc,
                        self._stderr_thread,
                        self._stderr_lines,
                        label="SharedCpuFFmpegMultiSource",
                        details={"num_cams": self._num_cams},
                        registry=self._registry,
                    )
                self._cleanup_proc()
                if error is not None and not self._closed_now():
                    raise error
                return None

        stacked_h = self._height * self._num_cams
        if self._output_pix_fmt == "nv12":
            raw_view = np.frombuffer(self._ring[slot], dtype=np.uint8).reshape(
                ((stacked_h * 3) // 2, self._width)
            )
        else:
            raw_view = np.frombuffer(self._ring[slot], dtype=np.uint8).reshape(
                (stacked_h, self._width, 3)
            )
        idx = self._frame_idx
        self._frame_idx += 1
        ts_ms = int(round((idx / self._fps) * 1000.0))
        return SharedCpuBatchFrame(
            frame_idx=idx,
            ts_ms=ts_ms,
            raw_view=raw_view,
            width=self._width,
            height=self._height,
            num_cams=self._num_cams,
            pix_fmt=self._output_pix_fmt,
        )

    def read_batch_bgr(self) -> list[np.ndarray] | None:
        """Convenience wrapper returning BGR frames for all ``N`` cameras."""
        tick = self.read_tick()
        return None if tick is None else tick.extract_bgr(copy=True)

    def read_batch_nv12(self) -> list[np.ndarray] | None:
        """Convenience wrapper returning contiguous NV12 frames for all ``N`` cameras."""
        tick = self.read_tick()
        return None if tick is None else tick.extract_nv12()

    def _closed_now(self) -> bool:
        """Re-read ``_closed``: ``close()`` may run on another thread while we wait on FFmpeg."""
        return self._closed

    def close(self) -> None:
        self._closed = True
        self._primed_slot = None
        self._resolved_hwaccel = "none"
        self._active_kind = "unopened"
        self._cleanup_proc()

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
