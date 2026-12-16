"""A mid-stream FFmpeg crash must surface as CV_INGEST_002, not as a clean end of stream."""

from __future__ import annotations

import io
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from cv_edge_sdk.ingest import (
    FFmpegCpuSource,
    FFmpegNvdecSource,
    OpenCvVideoSource,
    SharedCpuFFmpegMultiSource,
    probe_video_stream,
)
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.observability.logging import StructuredLogger

_W, _H = 16, 8
_NV12_BYTES = _W * _H * 3 // 2


def _stub_ffmpeg(tmp_path: Path, *, frame_bytes: int, ending: str) -> str:
    """Write an executable that emits 3 frames on stdout and then runs ``ending``."""
    script = tmp_path / "ffmpeg-stub"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, sys, time\n"
        f"os.write(1, bytes({frame_bytes}) * 3)\n"
        "sys.stderr.write('rtsp://admin:hunter2@10.0.0.9/ch1: Invalid data found\\n')\n"
        "sys.stderr.flush()\n"
        f"{ending}\n"
    )
    script.chmod(0o755)
    return str(script)


def _single(ffmpeg_bin: str, uri: str = "clip.mp4", **kw: Any) -> FFmpegCpuSource:
    src = FFmpegCpuSource(uri, ffmpeg_bin=ffmpeg_bin, **kw)
    with patch("cv_edge_sdk.ingest.ffmpeg_cpu.probe_video_stream", return_value=(_W, _H, 30.0)):
        src.open()
    return src


def _multi(
    ffmpeg_bin: str, uris: tuple[str, str] = ("a.mp4", "b.mp4"), **kw: Any
) -> SharedCpuFFmpegMultiSource:
    src = SharedCpuFFmpegMultiSource(uris, ffmpeg_bin=ffmpeg_bin, **kw)
    with patch(
        "cv_edge_sdk.ingest.ffmpeg_cpu.probe_video_stream_batch",
        return_value=[(_W, _H, 30.0)] * 2,
    ):
        src.open()
    return src


def _nvdec(ffmpeg_bin: str, pix_fmt: Any) -> FFmpegNvdecSource:
    src = FFmpegNvdecSource(
        "clip.mp4", ffmpeg_bin=ffmpeg_bin, output_pix_fmt=pix_fmt, allow_cpu_fallback=False
    )
    with patch("cv_edge_sdk.ingest.ffmpeg_nvdec.probe_video_stream", return_value=(_W, _H, 30.0)):
        src.open()
    return src


# (id, frame bytes, open the source, read one item)
_Case = tuple[int, Callable[[str], Any], Callable[[Any], Any]]
_CASES: dict[str, _Case] = {
    "cpu-read": (_NV12_BYTES, _single, lambda s: s.read()),
    "cpu-read_nv12_bytes": (_NV12_BYTES, _single, lambda s: s.read_nv12_bytes()),
    "cpu-read_luma_y": (_NV12_BYTES, _single, lambda s: s.read_luma_y()),
    "multi-read_tick": (_NV12_BYTES * 2, _multi, lambda s: s.read_tick()),
    "multi-read_batch_bgr": (_NV12_BYTES * 2, _multi, lambda s: s.read_batch_bgr()),
    "multi-read_batch_nv12": (_NV12_BYTES * 2, _multi, lambda s: s.read_batch_nv12()),
    "nvdec-read-bgr24": (_W * _H * 3, lambda b: _nvdec(b, "bgr24"), lambda s: s.read()),
    "nvdec-read-nv12": (_NV12_BYTES, lambda b: _nvdec(b, "nv12"), lambda s: s.read()),
    "nvdec-read_nv12_bytes": (
        _NV12_BYTES,
        lambda b: _nvdec(b, "nv12"),
        lambda s: s.read_nv12_bytes(),
    ),
}


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize(
    ("ending", "exit_text"),
    [
        ("sys.exit(1)", "exit=1"),
        ("os.write(1, b'partial'); sys.exit(1)", "exit=1"),
        ("os.kill(os.getpid(), signal.SIGKILL)", "exit=-9"),
    ],
    ids=["exit1", "exit1-mid-frame", "external-sigkill"],
)
def test_crash_after_frames_raises_cv_ingest_002(
    tmp_path: Path, case: str, ending: str, exit_text: str
) -> None:
    frame_bytes, open_src, read = _CASES[case]
    src = open_src(_stub_ffmpeg(tmp_path, frame_bytes=frame_bytes, ending=ending))
    try:
        for _ in range(3):
            assert read(src) is not None
        with pytest.raises(AppError) as exc_info:
            read(src)
        err = exc_info.value
        assert err.code_str == "CV_INGEST_002"
        assert exit_text in err.message
        assert "Invalid data found" in err.message
        assert "hunter2" not in f"{err} {err.details}"
    finally:
        src.close()


@pytest.mark.parametrize("case", _CASES)
def test_exit_zero_stays_clean_eof(tmp_path: Path, case: str) -> None:
    frame_bytes, open_src, read = _CASES[case]
    src = open_src(_stub_ffmpeg(tmp_path, frame_bytes=frame_bytes, ending="sys.exit(0)"))
    try:
        for _ in range(3):
            assert read(src) is not None
        assert read(src) is None
        assert read(src) is None
    finally:
        src.close()


@pytest.mark.parametrize("case", _CASES)
def test_own_close_during_blocked_read_does_not_raise(tmp_path: Path, case: str) -> None:
    frame_bytes, open_src, read = _CASES[case]
    src = open_src(_stub_ffmpeg(tmp_path, frame_bytes=frame_bytes, ending="time.sleep(60)"))
    for _ in range(3):
        assert read(src) is not None

    outcome: list[object] = []

    def _reader() -> None:
        try:
            outcome.append(read(src))
        except BaseException as exc:
            outcome.append(exc)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    time.sleep(0.2)
    assert not outcome, "reader should be blocked waiting for frame 4"
    src.close()
    t.join(timeout=10.0)
    assert outcome == [None]
    assert read(src) is None


@pytest.mark.parametrize("kind", ["cpu", "multi"])
def test_live_source_still_reconnects_after_nonzero_exit(tmp_path: Path, kind: str) -> None:
    frame_bytes = _NV12_BYTES * (2 if kind == "multi" else 1)
    stub = _stub_ffmpeg(tmp_path, frame_bytes=frame_bytes, ending="sys.exit(1)")
    kw: dict[str, Any] = {"max_reconnects": 1, "base_backoff_sec": 0.0}
    src: Any
    read: Callable[[], Any]
    if kind == "cpu":
        src = _single(stub, "rtsp://cam.invalid/live", **kw)
        read = src.read
    else:
        src = _multi(stub, ("rtsp://cam.invalid/live", "b.mp4"), **kw)
        read = src.read_tick
    try:
        # 3 frames per process: reading 7 crosses two crash + relaunch boundaries.
        for _ in range(7):
            assert read() is not None
    finally:
        src.close()


# (input URI, fragments that must not leak, URI as it may appear in error details)
_SECRET_URIS = [
    pytest.param(
        "srt://host:9000?passphrase=hunter2hunter2", ("hunter2",), "srt://host:9000", id="srt-query"
    ),
    pytest.param(
        "rtmp://host/app/sk_live_hunter2", ("hunter2", "sk_live"), "rtmp://host", id="rtmp-path"
    ),
    pytest.param(
        "ftp://admin:hun/ter2@host/x.mp4",
        ("admin", "hun", "ter2"),
        "ftp://<redacted>",
        id="ftp-slash-in-password",
    ),
    # scrub_secrets rewrites the token first, so the raw URI must be replaced before scrubbing.
    pytest.param(
        "srt://host:9000?token=abc123&passphrase=hunter2hunter2",
        ("hunter2", "abc123"),
        "srt://host:9000",
        id="srt-partially-scrubbable",
    ),
]


def _stub_echoing(tmp_path: Path, *, frames: int, frame_bytes: int, stderr_line: str) -> str:
    script = tmp_path / "ffmpeg-stub"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        f"os.write(1, bytes({frame_bytes}) * {frames})\n"
        f"sys.stderr.write({stderr_line + chr(10)!r})\n"
        "sys.exit(1)\n"
    )
    script.chmod(0o755)
    return str(script)


def _open_with_uri(kind: str, ffmpeg_bin: str, uri: str) -> tuple[Any, Callable[[], Any]]:
    if kind == "cpu":
        cpu = _single(ffmpeg_bin, uri)
        return cpu, cpu.read
    if kind == "multi":
        multi = _multi(ffmpeg_bin, ("a.mp4", uri))
        return multi, multi.read_tick
    nvdec = FFmpegNvdecSource(uri, ffmpeg_bin=ffmpeg_bin, allow_cpu_fallback=False)
    with patch("cv_edge_sdk.ingest.ffmpeg_nvdec.probe_video_stream", return_value=(_W, _H, 30.0)):
        nvdec.open()
    return nvdec, nvdec.read


_FRAME_BYTES = {"cpu": _NV12_BYTES, "multi": _NV12_BYTES * 2, "nvdec": _W * _H * 3}


@pytest.mark.parametrize(("uri", "secrets", "shown"), _SECRET_URIS)
@pytest.mark.parametrize("frames", [0, 3], ids=["at-open", "mid-stream"])
@pytest.mark.parametrize("kind", ["cpu", "multi", "nvdec"])
def test_cv_ingest_002_does_not_leak_input_uri_secrets(
    tmp_path: Path, kind: str, frames: int, uri: str, secrets: tuple[str, ...], shown: str
) -> None:
    stub = _stub_echoing(
        tmp_path,
        frames=frames,
        frame_bytes=_FRAME_BYTES[kind],
        stderr_line=f"Error opening input file {uri}.",
    )
    src: Any = None
    try:
        with pytest.raises(AppError) as exc_info:
            src, read = _open_with_uri(kind, stub, uri)
            for _ in range(4):
                read()
    finally:
        if src is not None:
            src.close()
    err = exc_info.value
    assert err.code_str == "CV_INGEST_002"
    assert "Error opening input file <input>" in err.message
    exposed = f"{err} {err.message} {err.details!r}"
    for fragment in secrets:
        assert fragment not in exposed
    if kind != "multi":
        assert err.details["source_uri"] == shown


def test_cv_ingest_002_redacts_urls_ffmpeg_rewrote(tmp_path: Path) -> None:
    """FFmpeg may print a normalized URL that no longer equals the input string."""
    stub = _stub_echoing(
        tmp_path,
        frames=3,
        frame_bytes=_NV12_BYTES,
        stderr_line="Server error on rtmp://host:1935/app/sk_live_hunter2 while reading",
    )
    src = _single(stub, "rtmp://host/app/sk_live_hunter2")
    try:
        with pytest.raises(AppError) as exc_info:
            for _ in range(4):
                src.read()
    finally:
        src.close()
    assert "hunter2" not in exc_info.value.message
    assert "Server error on <url> while reading" in exc_info.value.message


@pytest.mark.parametrize(("uri", "secrets", "shown"), _SECRET_URIS)
def test_nvdec_fallback_warning_does_not_leak_input_uri_secrets(
    tmp_path: Path, uri: str, secrets: tuple[str, ...], shown: str
) -> None:
    stub = _stub_echoing(
        tmp_path, frames=0, frame_bytes=1, stderr_line=f"Error opening input file {uri}."
    )
    stream = io.StringIO()
    src = FFmpegNvdecSource(uri, ffmpeg_bin=stub, logger=StructuredLogger("t", stream=stream))
    with (
        patch("cv_edge_sdk.ingest.ffmpeg_nvdec.probe_video_stream", return_value=(_W, _H, 30.0)),
        patch("cv_edge_sdk.ingest.ffmpeg_nvdec.OpenCvVideoSource"),
    ):
        src.open()
    logged = stream.getvalue()
    assert "CV_INGEST_002" in logged
    for fragment in secrets:
        assert fragment not in logged


@pytest.mark.parametrize(("uri", "secrets", "shown"), _SECRET_URIS)
@pytest.mark.parametrize("kind", ["probe", "opencv"])
def test_cv_ingest_001_does_not_leak_input_uri_secrets(
    kind: str, uri: str, secrets: tuple[str, ...], shown: str
) -> None:
    cap = MagicMock()
    cap.isOpened.return_value = False
    with patch("cv2.VideoCapture", return_value=cap), pytest.raises(AppError) as exc_info:
        if kind == "probe":
            probe_video_stream(uri)
        else:
            OpenCvVideoSource(uri).open()
    err = exc_info.value
    assert err.code_str == "CV_INGEST_001"
    assert err.message == f"Failed to open video source: {shown}"
    assert err.details == {"source_uri": shown}
    exposed = f"{err} {err.message} {err.details!r}"
    for fragment in secrets:
        assert fragment not in exposed
