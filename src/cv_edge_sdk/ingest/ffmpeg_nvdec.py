"""FFmpeg NVDEC video source with bounded stderr drain and CV_INGEST_002 CPU fallback."""

from __future__ import annotations

import subprocess
import threading
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np

from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource, is_live_stream_uri
from cv_edge_sdk.ingest.protocol import VideoFrame, probe_video_stream
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.observability.logging import StructuredLogger, scrub_secrets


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
        logger: StructuredLogger | None = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._raw_uri = str(source_uri)
        self._safe_uri = str(scrub_secrets(self._raw_uri))
        self._cam_id = cam_id
        self._target_size = target_size
        self._ffmpeg_bin = ffmpeg_bin
        self._rtsp_timeout_us = int(rtsp_timeout_us)
        self._allow_cpu_fallback = allow_cpu_fallback
        self._logger = logger
        self._registry = registry

        self._width = 0
        self._height = 0
        self._fps = 30.0
        self._active_kind = "unopened"
        self._frame_idx = 0
        self._frame_bytes = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=32)
        self._stderr_thread: threading.Thread | None = None
        self._first_frame: VideoFrame | None = None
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
        if is_live_stream_uri(self._raw_uri) and self._raw_uri.lower().startswith(
            ("rtsp://", "rtsps://")
        ):
            cmd.extend(["-rtsp_transport", "tcp", "-timeout", str(self._rtsp_timeout_us)])
        cmd.extend(["-i", self._raw_uri])
        if self._target_size is not None:
            cmd.extend(["-vf", f"scale={out_w}:{out_h}"])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])
        return cmd

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        pipe = proc.stderr
        if pipe is None:
            return
        try:
            for raw_line in iter(pipe.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                self._stderr_lines.append(str(scrub_secrets(text)))
        except ValueError:
            pass

    def _read_raw_frame(self) -> VideoFrame | None:
        if self._proc is None or self._proc.stdout is None:
            return None
        chunks: list[bytes] = []
        remaining = self._frame_bytes
        while remaining > 0:
            chunk = self._proc.stdout.read(remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((self._height, self._width, 3)).copy()
        idx = self._frame_idx
        self._frame_idx += 1
        ts_ms = int(round((idx / self._fps) * 1000.0))
        return VideoFrame(frame_idx=idx, ts_ms=ts_ms, frame_bgr=arr, cam_id=self._cam_id)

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

    def open(self) -> None:
        self.close()
        self._closed = False
        self._frame_idx = 0
        self._stderr_lines.clear()

        src_w, src_h, fps = probe_video_stream(self._raw_uri, registry=self._registry)
        if self._target_size is not None:
            out_w, out_h = int(self._target_size[0]), int(self._target_size[1])
        else:
            out_w, out_h = src_w, src_h

        self._width = out_w
        self._height = out_h
        self._fps = fps
        self._frame_bytes = out_w * out_h * 3

        nvdec_err: str | None = None
        try:
            proc = subprocess.Popen(
                self._build_cmd(out_w, out_h),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._proc = proc
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                daemon=True,
                name="cv-edge-sdk-ffmpeg-stderr",
            )
            self._stderr_thread.start()

            first = self._read_raw_frame()
            if first is not None:
                self._first_frame = first
                self._active_kind = "ffmpeg_nvdec"
                return
            rc = proc.poll()
            self._cleanup_proc()
            tail = "; ".join(self._stderr_lines)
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
            target_size=self._target_size,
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
        if self._first_frame is not None:
            frame = self._first_frame
            self._first_frame = None
            return frame
        if self._fallback is not None:
            return self._fallback.read()
        return self._read_raw_frame()

    def __iter__(self) -> Iterator[VideoFrame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def close(self) -> None:
        self._closed = True
        self._first_frame = None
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
