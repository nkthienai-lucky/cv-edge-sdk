"""FFmpeg NVDEC video source with bounded stderr drain, readinto() ring, and CPU fallback."""

from __future__ import annotations

import random
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

import cv2
import numpy as np

from cv_edge_sdk.ingest._pipe_utils import (
    decoder_exit_error,
    describe_source_uri,
    drain_stderr,
    format_stderr_tail,
)
from cv_edge_sdk.ingest.color_range import (
    ColorRangeSetting,
    normalize_color_range_spec,
    nv12_full_to_limited_np,
    resolve_full_range,
)
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource, is_live_stream_uri
from cv_edge_sdk.ingest.protocol import VideoFrame, probe_video_stream
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.observability.logging import StructuredLogger


class FFmpegNvdecSource:
    """Hardware-accelerated FFmpeg NVDEC reader with transparent CPU OpenCV fallback."""

    def __init__(
        self,
        source_uri: str | Path,
        *,
        cam_id: str | None = None,
        target_size: tuple[int, int] | None = None,
        ffmpeg_bin: str = "ffmpeg",
        rtsp_timeout_us: int = 5_000_000,
        allow_cpu_fallback: bool = True,
        cuda_scale: bool = False,
        output_pix_fmt: Literal["bgr24", "nv12"] = "bgr24",
        color_range: ColorRangeSetting = "limited",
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
        self._rtsp_timeout_us = int(rtsp_timeout_us)
        self._allow_cpu_fallback = allow_cpu_fallback
        self._cuda_scale = bool(cuda_scale)
        self._output_pix_fmt: Literal["bgr24", "nv12"] = output_pix_fmt
        self._color_range_setting: ColorRangeSetting = normalize_color_range_spec(
            color_range, ["-"]
        )[0]
        self._nv12_full_range = False
        self._is_live = is_live_stream_uri(self._raw_uri)
        self._max_reconnects = max(0, int(max_reconnects))
        self._base_backoff_sec = max(0.0, float(base_backoff_sec))
        self._max_backoff_sec = max(self._base_backoff_sec, float(max_backoff_sec))
        self._sleep_fn = sleep_fn
        self._logger = logger
        self._registry = registry

        self._width = 0
        self._height = 0
        self._fps = 30.0
        self._active_kind = "unopened"
        self._frame_idx = 0
        self._frame_bytes = 0
        self._read_buf = bytearray()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=32)
        self._stderr_thread: threading.Thread | None = None
        self._first_frame: VideoFrame | None = None
        self._first_nv12: np.ndarray | None = None
        self._fallback: OpenCvVideoSource | None = None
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
    def full_range(self) -> bool:
        """True if the raw NV12 from ``read_nv12_bytes`` is full range (needs ``full_range=True``).

        Only meaningful for ``output_pix_fmt="nv12"`` decoded by FFmpeg NVDEC: FFmpeg passes a
        ``yuvj420p`` source through as full-range NV12. ``bgr24`` output and the OpenCV
        fallback are already converted/limited, so this is False there. ``read()`` frames are
        always correct BGR either way.
        """
        return bool(self._nv12_full_range and self._active_kind == "ffmpeg_nvdec")

    @property
    def stderr_tail(self) -> list[str]:
        return list(self._stderr_lines)

    def _build_cmd(self, out_w: int, out_h: int) -> list[str]:
        cmd = [
            self._ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "cuda",
        ]
        if self._cuda_scale:
            cmd.extend(["-hwaccel_output_format", "cuda"])
        if self._is_live and self._raw_uri.lower().startswith(("rtsp://", "rtsps://")):
            cmd.extend(["-rtsp_transport", "tcp", "-timeout", str(self._rtsp_timeout_us)])
        cmd.extend(["-i", self._raw_uri])
        if self._cuda_scale:
            vf_parts: list[str] = []
            if self._target_size is not None:
                vf_parts.append(f"scale_cuda=w={out_w}:h={out_h}:format=nv12")
            vf_parts.append("hwdownload")
            vf_parts.append("format=nv12")
            if self._output_pix_fmt == "bgr24":
                vf_parts.append("format=bgr24")
            cmd.extend(["-vf", ",".join(vf_parts)])
        elif self._target_size is not None:
            cmd.extend(["-vf", f"scale={out_w}:{out_h}"])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", self._output_pix_fmt, "pipe:1"])
        return cmd

    def _read_exact_into_buf(self) -> bool:
        if self._proc is None or self._proc.stdout is None or self._frame_bytes <= 0:
            return False
        stdout = self._proc.stdout
        if len(self._read_buf) != self._frame_bytes:
            self._read_buf = bytearray(self._frame_bytes)
        readinto = getattr(stdout, "readinto", None)
        if callable(readinto):
            mv = memoryview(self._read_buf)
            offset = 0
            while offset < self._frame_bytes:
                n = readinto(mv[offset:])
                if n is None:
                    continue
                if not n:
                    return False
                offset += int(n)
            return True

        chunks: list[bytes] = []
        remaining = self._frame_bytes
        while remaining > 0:
            chunk = stdout.read(remaining)
            if not chunk:
                return False
            chunks.append(chunk)
            remaining -= len(chunk)
        self._read_buf[:] = b"".join(chunks)
        return True

    def _read_next_into_buf(self) -> bool:
        """Fill ``_read_buf``; on end of stream raise if a non-live FFmpeg child failed."""
        proc = self._proc
        try:
            if self._read_exact_into_buf():
                return True
        except (OSError, ValueError):
            if not self._closed_now():
                raise
        if proc is None or self._is_live or self._closed:
            return False
        error = decoder_exit_error(
            proc,
            self._stderr_thread,
            self._stderr_lines,
            label="FFmpeg NVDEC",
            details={"source_uri": self._safe_uri},
            registry=self._registry,
        )
        self._cleanup_proc()
        if error is not None and not self._closed_now():
            raise error
        return False

    def read_nv12_bytes(self) -> tuple[int, np.ndarray] | None:
        """Read next raw NV12 ``(H*3//2, W)`` frame array when ``output_pix_fmt='nv12'``."""
        if self._output_pix_fmt != "nv12":
            raise ValueError("read_nv12_bytes requires output_pix_fmt='nv12'")
        if self._closed:
            return None
        if self._first_nv12 is not None:
            nv12 = self._first_nv12
            self._first_nv12 = None
            idx = self._frame_idx
            self._frame_idx += 1
            return idx, nv12
        if self._fallback is not None:
            vf = self._fallback.read()
            if vf is None:
                return None
            bgr = vf.frame_bgr
            h_f, w_f = bgr.shape[:2]
            if h_f % 2 or w_f % 2:
                h_e, w_e = h_f & ~1, w_f & ~1
                bgr = bgr[:h_e, :w_e]
            else:
                h_e, w_e = h_f, w_f
            i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
            y_plane = i420[:h_e, :]
            uv_h = h_e // 2
            u_plane = i420[h_e : h_e + uv_h // 2, :].reshape(uv_h, w_e // 2)
            v_plane = i420[h_e + uv_h // 2 :, :].reshape(uv_h, w_e // 2)
            uv_plane = np.empty((uv_h, w_e), dtype=np.uint8)
            uv_plane[:, 0::2] = u_plane
            uv_plane[:, 1::2] = v_plane
            nv12 = np.vstack([y_plane, uv_plane])
            self._frame_idx = vf.frame_idx + 1
            return vf.frame_idx, nv12
        if not self._read_next_into_buf() and not (
            self._is_live and not self._closed and self._reconnect_stream()
        ):
            return None
        total_h = (self._height * 3) // 2
        nv12 = np.frombuffer(self._read_buf, dtype=np.uint8).reshape((total_h, self._width)).copy()
        idx = self._frame_idx
        self._frame_idx += 1
        return idx, nv12

    def _limited_nv12(self, nv12: np.ndarray) -> np.ndarray:
        """OpenCV's NV12 conversion is limited-range only; remap full-range NV12 first."""
        return nv12_full_to_limited_np(nv12) if self._nv12_full_range else nv12

    def _frame_from_read_buf(self) -> VideoFrame:
        """Convert the current ``_read_buf`` contents into a VideoFrame."""
        if self._output_pix_fmt == "nv12":
            total_h = (self._height * 3) // 2
            nv12 = np.frombuffer(self._read_buf, dtype=np.uint8).reshape((total_h, self._width))
            arr = cv2.cvtColor(self._limited_nv12(nv12), cv2.COLOR_YUV2BGR_NV12)
        else:
            arr = (
                np.frombuffer(self._read_buf, dtype=np.uint8)
                .reshape((self._height, self._width, 3))
                .copy()
            )
        idx = self._frame_idx
        self._frame_idx += 1
        ts_ms = int(round((idx / self._fps) * 1000.0))
        return VideoFrame(frame_idx=idx, ts_ms=ts_ms, frame_bgr=arr, cam_id=self._cam_id)

    def _read_raw_frame(self) -> VideoFrame | None:
        if not self._read_exact_into_buf():
            return None
        return self._frame_from_read_buf()

    def _cleanup_proc(self) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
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
            name="cv-edge-sdk-ffmpeg-stderr",
        )
        self._stderr_thread.start()

    def _reconnect_stream(self) -> bool:
        """Attempt bounded exponential backoff reconnect and fill ``_read_buf``."""
        for attempt in range(self._max_reconnects):
            if self._closed:
                return False
            exp_delay = min(self._max_backoff_sec, self._base_backoff_sec * (2**attempt))
            delay = exp_delay * (0.5 + 0.5 * random.random())
            if self._logger is not None:
                self._logger.warning(
                    f"Reconnecting FFmpeg NVDEC {self._safe_uri} (attempt {attempt + 1})",
                    cam_id=self._cam_id,
                    frame_id=self._frame_idx,
                    error_code="CV_INGEST_003",
                    context={"delay_sec": round(delay, 3)},
                )
            if delay > 0.0:
                self._sleep_fn(delay)
            self._cleanup_proc()
            try:
                self._launch_proc()
                if self._read_exact_into_buf():
                    return True
                self._cleanup_proc()
            except OSError:
                self._cleanup_proc()
        return False

    def _reconnect_nvdec(self) -> VideoFrame | None:
        if self._reconnect_stream():
            return self._frame_from_read_buf()
        return None

    def open(self) -> None:
        self.close()
        self._closed = False
        self._frame_idx = 0
        self._stderr_lines.clear()

        src_w, src_h, fps = probe_video_stream(self._raw_uri, registry=self._registry)
        if self._target_size is not None:
            out_w, out_h = int(self._target_size[0]), int(self._target_size[1])
            if out_w <= 0 and out_h <= 0:
                raise ValueError(
                    f"Invalid target_size {self._target_size}; at least one dimension must be > 0"
                )
            if out_w > 0 and out_h <= 0:
                out_h = max(2, int(round(src_h * (out_w / src_w))) & ~1)
            elif out_h > 0 and out_w <= 0:
                out_w = max(2, int(round(src_w * (out_h / src_h))) & ~1)
        else:
            out_w, out_h = src_w, src_h
        if self._output_pix_fmt == "nv12":
            out_w = max(2, out_w & ~1)
            out_h = max(2, out_h & ~1)

        self._nv12_full_range = self._output_pix_fmt == "nv12" and resolve_full_range(
            self._color_range_setting,
            self._raw_uri,
            cam_id=self._cam_id or "-",
            logger=self._logger,
        )
        self._width = out_w
        self._height = out_h
        self._fps = fps
        self._frame_bytes = (
            (out_w * out_h * 3) // 2 if self._output_pix_fmt == "nv12" else out_w * out_h * 3
        )
        self._read_buf = bytearray(self._frame_bytes)

        nvdec_err: str | None = None
        try:
            self._launch_proc()
            if self._output_pix_fmt == "nv12":
                if self._read_exact_into_buf():
                    total_h = (self._height * 3) // 2
                    self._first_nv12 = (
                        np.frombuffer(self._read_buf, dtype=np.uint8)
                        .reshape((total_h, self._width))
                        .copy()
                    )
                    self._active_kind = "ffmpeg_nvdec"
                    return
            else:
                first = self._read_raw_frame()
                if first is not None:
                    self._first_frame = first
                    self._active_kind = "ffmpeg_nvdec"
                    return
            rc = self._proc.poll() if self._proc is not None else None
            self._cleanup_proc()
            tail = format_stderr_tail(self._stderr_lines)
            nvdec_err = f"FFmpeg NVDEC produced no frames (exit={rc}): {tail}"
        except OSError as exc:
            self._cleanup_proc()
            nvdec_err = f"Failed to launch FFmpeg NVDEC ({self._ffmpeg_bin}): {exc}"
        if not self._allow_cpu_fallback:
            raise AppError(
                "CV_INGEST_002",
                nvdec_err or f"FFmpeg NVDEC failed for {self._safe_uri}",
                details={"source_uri": self._safe_uri},
                registry=self._registry,
            )

        if self._logger is not None:
            self._logger.warning(
                f"FFmpeg NVDEC failed for {self._safe_uri}; falling back to OpenCV CPU",
                cam_id=self._cam_id,
                frame_id=0,
                error_code="CV_INGEST_002",
                context={"reason": nvdec_err},
            )

        fallback = OpenCvVideoSource(
            self._raw_uri,
            cam_id=self._cam_id,
            target_size=(out_w, out_h) if self._target_size is not None else None,
            active_kind="opencv_fallback",
            logger=self._logger,
            registry=self._registry,
        )
        fallback.open()
        self._fallback = fallback
        self._width = fallback.width
        self._height = fallback.height
        self._fps = fallback.fps
        self._active_kind = "opencv_fallback"

    def read(self) -> VideoFrame | None:
        if self._closed:
            return None
        if self._first_nv12 is not None:
            nv12 = self._first_nv12
            self._first_nv12 = None
            arr = cv2.cvtColor(self._limited_nv12(nv12), cv2.COLOR_YUV2BGR_NV12)
            idx = self._frame_idx
            self._frame_idx += 1
            ts_ms = int(round((idx / self._fps) * 1000.0))
            return VideoFrame(frame_idx=idx, ts_ms=ts_ms, frame_bgr=arr, cam_id=self._cam_id)
        if self._first_frame is not None:
            first_frame = self._first_frame
            self._first_frame = None
            return first_frame
        if self._fallback is not None:
            return self._fallback.read()
        frame = self._frame_from_read_buf() if self._read_next_into_buf() else None
        if frame is None and self._is_live and not self._closed:
            frame = self._reconnect_nvdec()
            if frame is None and self._allow_cpu_fallback and not self._closed:
                self._cleanup_proc()
                try:
                    fallback = OpenCvVideoSource(
                        self._raw_uri,
                        cam_id=self._cam_id,
                        target_size=(self._width, self._height)
                        if self._target_size is not None
                        else None,
                        active_kind="opencv_fallback",
                        logger=self._logger,
                        registry=self._registry,
                    )
                    fallback.open()
                    self._fallback = fallback
                    self._active_kind = "opencv_fallback"
                    return fallback.read()
                except AppError:
                    return None
        return frame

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
        self._first_frame = None
        self._first_nv12 = None
        self._cleanup_proc()
        if self._fallback is not None:
            self._fallback.close()
            self._fallback = None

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
