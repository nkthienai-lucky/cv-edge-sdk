"""Unit tests for Wave 5 VA-API/QSV hardware decode, VPP scaling, and CPU scale/skip."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from cv_edge_sdk import __version__
from cv_edge_sdk.ingest import (
    FFmpegCpuSource,
    SharedCpuFFmpegMultiSource,
    probe_hw_decoders,
)


def test_version_bumped_to_0_6_0() -> None:
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 6, 0)


def test_probe_hw_decoders_missing_binary_and_available_vaapi_qsv() -> None:
    empty = probe_hw_decoders(ffmpeg_bin="nonexistent_ffmpeg_bin_wave5")
    assert empty == {"vaapi": False, "qsv": False, "cuda": False, "rkmpp": False}

    fake_proc = subprocess.CompletedProcess(
        args=["ffmpeg"],
        returncode=0,
        stdout="Hardware acceleration methods:\nvaapi\nqsv\ncuda\nrkmpp\n",
        stderr="",
    )
    with (
        patch("cv_edge_sdk.ingest.ffmpeg_cpu.subprocess.run", return_value=fake_proc),
        patch.object(Path, "exists", return_value=True),
        patch("cv_edge_sdk.ingest.ffmpeg_cpu.os.access", return_value=True),
    ):
        found = probe_hw_decoders(ffmpeg_bin="ffmpeg", vaapi_device="/dev/dri/renderD128")
        assert found == {"vaapi": True, "qsv": True, "cuda": True, "rkmpp": True}


def test_ffmpeg_cpu_source_cmds_scale_elision_and_vaapi_fallback() -> None:
    src = FFmpegCpuSource(
        "clip.mp4",
        target_size=(640, 384),
        hwaccel="none",
        skip_frame_noref=True,
        decode_fps=15.0,
    )
    src._needs_scale = False
    cmd_cpu = src._build_cmd(640, 384, hwaccel="none")
    assert "-skip_frame" in cmd_cpu and "noref" in cmd_cpu
    assert "scale=" not in " ".join(cmd_cpu)
    assert "fps=15,format=nv12" in " ".join(cmd_cpu)

    src._needs_scale = True
    cmd_vaapi = src._build_cmd(640, 384, hwaccel="vaapi")
    joined_v = " ".join(cmd_vaapi)
    assert "-hwaccel vaapi" in joined_v
    assert "scale_vaapi=w=640:h=384:format=nv12,hwdownload,format=nv12,fps=15" in joined_v

    cmd_qsv = src._build_cmd(640, 384, hwaccel="qsv")
    joined_q = " ".join(cmd_qsv)
    assert "-qsv_device /dev/dri/renderD128" in joined_q
    assert "-hwaccel qsv" in joined_q
    assert "scale_qsv=w=640:h=384:format=nv12,hwdownload,format=nv12,fps=15" in joined_q

    # Verify automatic fallback: vaapi launch fails frame 0 -> retries CPU cleanly,
    # and decode_fps > source_fps does not duplicate frames or skew _fps.
    src_fb = FFmpegCpuSource("clip.mp4", target_size=(640, 384), hwaccel="vaapi", decode_fps=60.0)
    seen_hw: list[str] = []

    def _fake_launch() -> None:
        seen_hw.append(src_fb.active_hwaccel)
        proc = MagicMock()
        proc.returncode = 1 if src_fb.active_hwaccel != "none" else 0
        src_fb._proc = proc

    def _fake_read(_stream: Any, _buf: bytearray, _n: int) -> bool:
        return src_fb.active_hwaccel == "none"

    with (
        patch("cv_edge_sdk.ingest.ffmpeg_cpu.probe_video_stream", return_value=(640, 384, 30.0)),
        patch.object(src_fb, "_launch_proc", side_effect=_fake_launch),
        patch("cv_edge_sdk.ingest.ffmpeg_cpu.read_exact_into", side_effect=_fake_read),
    ):
        src_fb.open()
    assert seen_hw == ["vaapi", "none"]
    assert src_fb.active_hwaccel == "none"
    assert src_fb.active_kind == "ffmpeg_cpu"
    assert src_fb._needs_scale is False
    assert src_fb.fps == 30.0 and src_fb._eff_decode_fps is None

    # Mid-stream reconnect fallback from active vaapi -> CPU.
    src_fb._resolved_hwaccel = "vaapi"
    src_fb._active_kind = "ffmpeg_vaapi"
    src_fb._max_reconnects = 1
    src_fb._base_backoff_sec = 0.0
    src_fb._max_backoff_sec = 0.0
    with (
        patch.object(src_fb, "_launch_proc", side_effect=_fake_launch),
        patch("cv_edge_sdk.ingest.ffmpeg_cpu.read_exact_into", side_effect=_fake_read),
    ):
        assert src_fb._reconnect_stream(0) is True
    assert src_fb.active_hwaccel == "none" and src_fb.active_kind == "ffmpeg_cpu"
    src_fb.close()


def test_shared_cpu_multi_source_hwaccel_and_scale_elision() -> None:
    multi = SharedCpuFFmpegMultiSource(
        ["a.mp4", "b.mp4"],
        target_size=(640, 384),
        hwaccel="vaapi",
        skip_frame_noref=True,
    )
    multi._src_sizes = [(1280, 720), (640, 384)]
    cmd_v = multi._build_cmd(640, 384, hwaccel="vaapi")
    joined = " ".join(cmd_v)
    assert "-init_hw_device vaapi=va:/dev/dri/renderD128" in joined
    assert "[0:v]scale_vaapi=w=640:h=384:format=nv12,hwdownload,format=nv12[v0]" in joined
    assert "[1:v]hwdownload,format=nv12[v1]" in joined
    assert "vstack=inputs=2,format=nv12[vout]" in joined

    # 1-cam with matching size & pure CPU omits filter_complex completely.
    one = SharedCpuFFmpegMultiSource(["a.mp4"], target_size=(640, 384), hwaccel="none")
    one._src_sizes = [(640, 384)]
    cmd_one = one._build_cmd(640, 384, hwaccel="none")
    assert "-filter_complex" not in cmd_one
    assert "-vf" not in cmd_one

    # Automatic fallback from vaapi to CPU in SharedCpuFFmpegMultiSource.open().
    seen_hw: list[str] = []

    def _fake_multi_launch(_w: int, _h: int) -> None:
        seen_hw.append(multi.active_hwaccel)
        proc = MagicMock()
        proc.poll.return_value = 1 if multi.active_hwaccel != "none" else None
        multi._proc = proc

    def _fake_read(_stream: Any, _buf: bytearray, _n: int) -> bool:
        return multi.active_hwaccel == "none"

    with (
        patch(
            "cv_edge_sdk.ingest.ffmpeg_cpu.probe_video_stream_batch",
            return_value=[(640, 384, 30.0), (640, 384, 30.0)],
        ),
        patch.object(multi, "_launch_proc", side_effect=_fake_multi_launch),
        patch("cv_edge_sdk.ingest.ffmpeg_cpu.read_exact_into", side_effect=_fake_read),
    ):
        multi.open()
    assert seen_hw == ["vaapi", "none"]
    assert multi.active_hwaccel == "none"
    assert multi.active_kind == "ffmpeg_cpu"
    multi.close()
