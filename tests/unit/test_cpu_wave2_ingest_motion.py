"""Unit tests for CPU Wave 2 (Stage 1): FFmpeg CPU ingest, Shared vstack, and Batch MotionGate."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_edge_sdk.inference.runner import normalize_tensor_shape
from cv_edge_sdk.ingest import (
    BatchCpuMotionGate,
    FFmpegCpuSource,
    MotionGate,
    MotionGateConfig,
    OpenCvVideoSource,
    SharedCpuFFmpegMultiSource,
    probe_video_stream_batch,
)
from cv_edge_sdk.observability.errors import AppError


def _make_test_mp4(path: Path, *, color_bgr: tuple[int, int, int], frames: int = 4) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "64x64",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-c:v",
        "mpeg4",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    raw = np.full((64, 64, 3), color_bgr, dtype=np.uint8).tobytes() * frames
    subprocess.run(cmd, input=raw, check=True)


def test_normalize_tensor_shape_openvino_dim() -> None:
    class _FakeOvDim:
        def __init__(self, static: bool, length: int = -1) -> None:
            self.is_static = static
            self._len = length

        def get_length(self) -> int:
            return self._len

    assert normalize_tensor_shape(
        [_FakeOvDim(True, 1), _FakeOvDim(True, 10), _FakeOvDim(False)]
    ) == (1, 10, None)


def test_probe_batch_and_ffmpeg_cpu_sources(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    red_mp4 = tmp_path / "red.mp4"
    blue_mp4 = tmp_path / "blue.mp4"
    _make_test_mp4(red_mp4, color_bgr=(0, 0, 255), frames=4)
    _make_test_mp4(blue_mp4, color_bgr=(255, 0, 0), frames=4)

    probed = probe_video_stream_batch([red_mp4, blue_mp4], max_workers=2)
    assert probed == [(64, 64, 25.0), (64, 64, 25.0)]
    assert probe_video_stream_batch([]) == []

    with OpenCvVideoSource(red_mp4, ffmpeg_threads=1) as ocv_src:
        fr0 = ocv_src.read()
        assert fr0 is not None and fr0.frame_bgr.shape == (64, 64, 3)

    with FFmpegCpuSource(
        red_mp4,
        cam_id="c0",
        target_size=(64, 64),
        threads=1,
        output_pix_fmt="nv12",
        skip_frame_noref=True,
    ) as src:
        assert src.active_kind == "ffmpeg_cpu"
        cmd = src._build_cmd(64, 64)
        assert "-threads" in cmd and "-skip_frame" in cmd and "scale=" not in " ".join(cmd)
        assert src._sws_flags == "fast_bilinear"
        idx0, y0 = src.read_luma_y() or (-1, np.empty(0))
        assert idx0 == 0 and y0.shape == (64, 64)
        idx1, nv12_1 = src.read_nv12_bytes() or (-1, np.empty(0))
        assert idx1 == 1 and nv12_1.shape == (96, 64)
        vf2 = src.read()
        assert vf2 is not None and vf2.frame_idx == 2 and float(vf2.frame_bgr[:, :, 2].mean()) > 200

    with FFmpegCpuSource(blue_mp4, target_size=(64, 64), output_pix_fmt="bgr24") as bgr_src:
        vf0 = bgr_src.read()
        assert vf0 is not None and float(vf0.frame_bgr[:, :, 0].mean()) > 200

    with SharedCpuFFmpegMultiSource(
        [red_mp4, blue_mp4],
        target_size=(64, 64),
        threads_per_input=1,
        output_pix_fmt="nv12",
    ) as multi:
        tick = multi.read_tick()
        assert tick is not None and tick.frame_idx == 0
        lumas = tick.luma_planes()
        assert len(lumas) == 2 and lumas[0].shape == (64, 64) and lumas[1].base is not None

        # Selective extraction: cam 1 (blue) BGR only, cam 0 (red) NV12 only
        bgr_cam1 = tick.extract_bgr([1])
        assert len(bgr_cam1) == 1
        assert float(bgr_cam1[0][:, :, 0].mean()) > 200.0
        assert float(bgr_cam1[0][:, :, 2].mean()) < 20.0

        nv12_cam0 = tick.extract_nv12([0])
        assert len(nv12_cam0) == 1 and nv12_cam0[0].shape == (96, 64)
        bgr_cam0 = cv2.cvtColor(nv12_cam0[0], cv2.COLOR_YUV2BGR_NV12)
        assert float(bgr_cam0[:, :, 2].mean()) > 200.0
        with pytest.raises(IndexError):
            tick.extract_nv12([2])
        with pytest.raises(IndexError):
            tick.extract_bgr([-1])

    with pytest.raises(AppError, match="Failed to open video source"):
        FFmpegCpuSource(tmp_path / "missing.mp4").open()

    with pytest.raises(AppError, match="Failed to launch FFmpeg CPU"):
        FFmpegCpuSource(red_mp4, ffmpeg_bin="/nonexistent/ffmpeg-missing").open()


def test_motion_gate_zero_alloc_and_batch_parity() -> None:
    with pytest.raises(ValueError, match="num_cams must be >= 1"):
        BatchCpuMotionGate(0)

    # Exercise default 160x90 (>128 cols) and blur_ksize=5 against 2D OpenCV absdiff
    default_gate = MotionGate(MotionGateConfig())
    default_batch = BatchCpuMotionGate(2, MotionGateConfig())
    p0 = np.full((180, 320), 20, dtype=np.uint8)
    assert [d.reason for d in default_batch.evaluate_batch_luma([p0, p0])] == ["warmup", "warmup"]
    assert default_gate.evaluate_luma(p0).reason == "warmup"
    assert [d.reason for d in default_batch.evaluate_batch_luma([p0, p0])] == [
        "hysteresis_hold",
        "hysteresis_hold",
    ]
    default_batch.reset(0)
    decs_after_reset = default_batch.evaluate_batch_luma([p0, p0])
    assert (
        decs_after_reset[0].reason == "warmup" and decs_after_reset[1].reason == "hysteresis_hold"
    )

    cfg = MotionGateConfig(
        downscale_width=32,
        downscale_height=24,
        pixel_diff_threshold=15,
        min_changed_ratio=0.05,
        hold_frames=1,
        max_skip_frames=2,
        blur_ksize=5,
    )
    gates = [MotionGate(cfg) for _ in range(3)]
    batch_gate = BatchCpuMotionGate(3, cfg)

    seq_y: list[list[np.ndarray]] = [
        [np.full((48, 64), 30, dtype=np.uint8) for _ in range(3)],
        [np.full((48, 64), 30, dtype=np.uint8) for _ in range(3)],  # 2nd tick -> hold (1)
        [np.full((48, 64), 30, dtype=np.uint8) for _ in range(3)],  # static skip 1
        [np.full((48, 64), 30, dtype=np.uint8) for _ in range(3)],  # static skip 2
        [np.full((48, 64), 30, dtype=np.uint8) for _ in range(3)],  # periodic refresh
        [
            np.full((48, 64), 200, dtype=np.uint8),
            np.full((48, 64), 30, dtype=np.uint8),
            np.full((48, 64), 30, dtype=np.uint8),
        ],  # motion only on cam 0
    ]
    for step_planes in seq_y:
        single_decs = [g.evaluate_luma(y) for g, y in zip(gates, step_planes, strict=True)]
        batch_decs = batch_gate.evaluate_batch_luma(step_planes)
        assert single_decs == batch_decs

    # Batch BGR parity + reset
    batch_gate.reset()
    bgr_frames = [np.full((48, 64, 3), 40, dtype=np.uint8) for _ in range(3)]
    warmup = batch_gate.evaluate_batch(bgr_frames)
    assert [d.reason for d in warmup] == ["warmup", "warmup", "warmup"]
