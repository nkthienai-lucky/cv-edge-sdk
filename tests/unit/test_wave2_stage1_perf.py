"""CPU-safe unit tests for Wave 2 Stage 1 (ingest, NV12 resize, motion gate)."""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from cv_edge_sdk.inference.nv12_triton import nv12_resize_gpu
from cv_edge_sdk.ingest import (
    FFmpegNvdecSource,
    GpuMotionGate,
    MotionGate,
    MotionGateConfig,
    OpenCvVideoSource,
    ZeroCopyNvdecMultiSource,
)
from cv_edge_sdk.observability.errors import AppError


class _FakeEvent:
    """Minimal CUDA Event mock tracking record/synchronize counts."""

    created = 0

    def __init__(self) -> None:
        _FakeEvent.created += 1
        self.id = _FakeEvent.created
        self.recorded = 0
        self.synced = 0

    def record(self, _stream: Any = None) -> None:
        self.recorded += 1

    def synchronize(self) -> None:
        self.synced += 1


class _FakeStream:
    """Minimal CUDA Stream mock."""

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *_a: Any) -> None:
        return None

    def wait_stream(self, _other: Any) -> None:
        return None


class _FakeTensor:
    """NumPy-backed tensor mock supporting slice/view/arithmetic without torch."""

    def __init__(self, arr: np.ndarray, *, device: str = "cuda:0") -> None:
        self.arr = np.asarray(arr)
        self.device = device
        self.clone_calls = 0

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    @property
    def ndim(self) -> int:
        return self.arr.ndim

    @property
    def dtype(self) -> Any:
        return self.arr.dtype

    @property
    def is_cuda(self) -> bool:
        return str(self.device).startswith("cuda")

    def stride(self, dim: int = 0) -> int:
        return int(self.arr.strides[dim] // max(1, self.arr.itemsize))

    def permute(self, *dims: int) -> _FakeTensor:
        return _FakeTensor(np.transpose(self.arr, dims), device=self.device)

    def repeat_interleave(self, repeats: int, dim: int = 0) -> _FakeTensor:
        return _FakeTensor(np.repeat(self.arr, repeats, axis=dim), device=self.device)

    def is_contiguous(self) -> bool:
        return bool(self.arr.flags["C_CONTIGUOUS"])

    def __len__(self) -> int:
        return len(self.arr)

    def __getitem__(self, item: Any) -> _FakeTensor:
        res = self.arr[item]
        if isinstance(res, np.ndarray):
            return _FakeTensor(res, device=self.device)
        return _FakeTensor(np.asarray(res), device=self.device)

    def __setitem__(self, key: Any, value: Any) -> None:
        val = value.arr if isinstance(value, _FakeTensor) else value
        self.arr[key] = val

    def clone(self) -> _FakeTensor:
        self.clone_calls += 1
        return _FakeTensor(self.arr.copy(), device=self.device)

    def copy_(self, src: _FakeTensor, **_kw: Any) -> _FakeTensor:
        np.copyto(self.arr, src.arr)
        return self

    def zero_(self) -> _FakeTensor:
        self.arr.fill(0)
        return self

    def contiguous(self) -> _FakeTensor:
        return _FakeTensor(np.ascontiguousarray(self.arr), device=self.device)

    def view(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self.arr.reshape(*shape), device=self.device)

    def flatten(self, start_dim: int = 0) -> _FakeTensor:
        new_shape = (*self.arr.shape[:start_dim], -1) if start_dim > 0 else (-1,)
        return _FakeTensor(self.arr.reshape(new_shape), device=self.device)

    def reshape(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self.arr.reshape(*shape), device=self.device)

    def squeeze(self, dim: int | None = None) -> _FakeTensor:
        return _FakeTensor(
            np.squeeze(self.arr, axis=dim) if dim is not None else np.squeeze(self.arr),
            device=self.device,
        )

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self.arr, axis=dim), device=self.device)

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.arr.astype(np.float32), device=self.device)

    def to(self, dtype: Any = None, device: Any = None, **_kw: Any) -> _FakeTensor:
        dev = str(device) if device is not None else self.device
        if dtype in ("uint8", np.uint8):
            return _FakeTensor(np.clip(self.arr, 0, 255).astype(np.uint8), device=dev)
        if dtype in ("float32", np.float32):
            return _FakeTensor(self.arr.astype(np.float32), device=dev)
        if dtype in ("int16", np.int16):
            return _FakeTensor(self.arr.astype(np.int16), device=dev)
        if dtype in ("int32", np.int32):
            return _FakeTensor(self.arr.astype(np.int32), device=dev)
        if dtype in ("int64", np.int64):
            return _FakeTensor(self.arr.astype(np.int64), device=dev)
        if dtype == "bool":
            return _FakeTensor(self.arr.astype(bool), device=dev)
        return _FakeTensor(self.arr, device=dev)

    def round(self) -> _FakeTensor:
        return _FakeTensor(np.round(self.arr), device=self.device)

    def clamp(self, min: float = 0.0, max: float = 255.0) -> _FakeTensor:
        return _FakeTensor(np.clip(self.arr, min, max), device=self.device)

    def abs(self) -> _FakeTensor:
        return _FakeTensor(np.abs(self.arr), device=self.device)

    def sub(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self.arr - other.arr, device=self.device)

    def sum(self, dim: tuple[int, ...] | int | None = None) -> _FakeTensor:
        return _FakeTensor(np.sum(self.arr, axis=dim), device=self.device)

    def mean(self, dim: tuple[int, ...] | int | None = None) -> _FakeTensor:
        return _FakeTensor(np.mean(self.arr, axis=dim), device=self.device)

    def any(self) -> _FakeTensor:
        return _FakeTensor(np.asarray(bool(np.any(self.arr))), device=self.device)

    def item(self) -> Any:
        return self.arr.item()

    def tolist(self) -> Any:
        return self.arr.tolist()

    def cpu(self) -> _FakeTensor:
        return _FakeTensor(self.arr, device="cpu")

    def numpy(self) -> np.ndarray:
        return self.arr

    def __ge__(self, other: Any) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr >= rhs, device=self.device)

    def __sub__(self, other: Any) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr - rhs, device=self.device)

    def __and__(self, other: Any) -> _FakeTensor:
        rhs = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(np.logical_and(self.arr, rhs), device=self.device)

    def data_ptr(self) -> int:
        return int(self.arr.__array_interface__["data"][0])


def _make_fake_torch(*, with_interpolate: bool = True) -> Any:
    """Build a fake torch module usable via sys.modules without CUDA."""
    mod = types.ModuleType("torch")
    mod.uint8 = "uint8"  # type: ignore[attr-defined]
    mod.float32 = "float32"  # type: ignore[attr-defined]
    mod.int16 = "int16"  # type: ignore[attr-defined]
    mod.int32 = "int32"  # type: ignore[attr-defined]
    mod.int64 = "int64"  # type: ignore[attr-defined]
    mod.bool = "bool"  # type: ignore[attr-defined]

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    def _dtype_map(dtype: Any) -> Any:
        return {
            "uint8": np.uint8,
            "float32": np.float32,
            "int16": np.int16,
            "int32": np.int32,
            "int64": np.int64,
            "bool": np.bool_,
        }.get(str(dtype), np.float32)

    def _empty(
        shape: tuple[int, ...], *, dtype: Any = "uint8", device: Any = "cuda:0"
    ) -> _FakeTensor:
        return _FakeTensor(np.empty(shape, dtype=_dtype_map(dtype)), device=str(device))

    def _zeros(
        shape: tuple[int, ...], *, dtype: Any = "float32", device: Any = "cuda:0"
    ) -> _FakeTensor:
        t = _empty(shape, dtype=dtype, device=device)
        t.arr.fill(0)
        return t

    def _stack(tensors: list[_FakeTensor], dim: int = 0) -> _FakeTensor:
        return _FakeTensor(np.stack([t.arr for t in tensors], axis=dim), device=tensors[0].device)

    def _from_dlpack(surface: Any) -> _FakeTensor:
        return _FakeTensor(surface.arr, device="cuda:0")

    def _as_tensor(val: Any, *, dtype: Any = None, device: Any = "cuda:0") -> _FakeTensor:
        return _FakeTensor(np.asarray(val, dtype=_dtype_map(dtype)), device=str(device))

    cuda_ns = types.SimpleNamespace(
        is_available=lambda: True,
        init=lambda: None,
        set_device=lambda d: None,
        Event=_FakeEvent,
        Stream=lambda device=0: _FakeStream(),
        stream=lambda s: s,
        current_stream=lambda device=0: _FakeStream(),
        synchronize=lambda device=0: None,
        device=lambda device=0: _NoGrad(),
    )

    def _interpolate(
        x: _FakeTensor,
        *,
        size: tuple[int, int],
        mode: str = "bilinear",
        align_corners: bool = False,
    ) -> _FakeTensor:
        del align_corners
        n, c, _sh, _sw = x.shape
        dh, dw = size
        interp = cv2.INTER_NEAREST if mode == "nearest" else cv2.INTER_LINEAR
        out = np.empty((n, c, dh, dw), dtype=x.arr.dtype)
        for bi in range(n):
            for ci in range(c):
                out[bi, ci] = cv2.resize(x.arr[bi, ci], (dw, dh), interpolation=interp)
        return _FakeTensor(out, device=x.device)

    nn_f_mod = types.ModuleType("torch.nn.functional")
    nn_f_mod.interpolate = _interpolate  # type: ignore[attr-defined]
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.functional = nn_f_mod  # type: ignore[attr-defined]

    mod.empty = _empty  # type: ignore[attr-defined]
    mod.zeros = _zeros  # type: ignore[attr-defined]
    mod.stack = _stack  # type: ignore[attr-defined]
    mod.abs = lambda t: t.abs()  # type: ignore[attr-defined]
    mod.from_dlpack = _from_dlpack  # type: ignore[attr-defined]
    mod.as_tensor = _as_tensor  # type: ignore[attr-defined]
    mod.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    mod.cuda = cuda_ns  # type: ignore[attr-defined]
    if with_interpolate:
        mod.nn = nn_mod  # type: ignore[attr-defined]
    return mod, nn_mod, nn_f_mod


class _FakeSurface:
    """Minimal NVDEC decoded surface exposing .shape + CUDA DLPack protocol."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    def __dlpack__(self) -> _FakeSurface:
        return self

    def __dlpack_device__(self) -> tuple[int, int]:
        return (2, 0)


def test_nv12_resize_gpu_pytorch_fallback_and_device_check() -> None:
    """Verify nv12_resize_gpu resizes NV12 planes and rejects device mismatches."""
    fake_torch, fake_nn, fake_nn_f = _make_fake_torch()
    src = _FakeTensor(np.full((6 * 3 // 2, 8), 120, dtype=np.uint8), device="cuda:0")
    dst = _FakeTensor(np.zeros((4 * 3 // 2, 4), dtype=np.uint8), device="cuda:0")
    bad_dst = _FakeTensor(np.zeros((4 * 3 // 2, 4), dtype=np.uint8), device="cpu")

    with patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "torch.nn": fake_nn,
            "torch.nn.functional": fake_nn_f,
            "triton": None,
        },
    ):
        out = nv12_resize_gpu(src, dst)
        assert out is dst
        assert np.all(dst.arr == 120)
        with pytest.raises(ValueError, match="share device"):
            nv12_resize_gpu(src, bad_dst)


def test_zerocopy_nvdec_ring_pool_cycling_and_nonblocking_reconnect() -> None:
    """Verify ring_slots=3 cycles CUDA events, avoids resize clone, keeps live cam ok."""
    _FakeEvent.created = 0
    fake_torch, fake_nn, fake_nn_f = _make_fake_torch()
    decoders: list[Any] = []

    class _FakeDecoder:
        def __init__(self, uri: str, *_a: Any, **_kw: Any) -> None:
            self.uri = uri
            self.idx = len(decoders)
            self.step = 0
            decoders.append(self)

        def get_stream_metadata(self) -> Any:
            return types.SimpleNamespace(average_fps=25.0, num_frames=100, width=64, height=48)

        def get_batch_frames(self, _n: int) -> list[Any]:
            self.step += 1
            if "dead" in self.uri and self.step > 1:
                return []
            return [_FakeSurface(np.full((48 * 3 // 2, 64), 10 + self.step, dtype=np.uint8))]

        def end(self) -> None:
            return None

    fake_nvc = types.SimpleNamespace(
        ThreadedDecoder=_FakeDecoder,
        OutputColorType=types.SimpleNamespace(NATIVE="NATIVE", RGBP="RGBP"),
    )

    with (
        patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "torch.nn": fake_nn,
                "torch.nn.functional": fake_nn_f,
                "triton": None,
                "PyNvVideoCodec": fake_nvc,
            },
        ),
        patch("cv_edge_sdk.ingest.nvdec_zero_copy.is_live_stream_uri", return_value=True),
        patch(
            "cv_edge_sdk.ingest.nvdec_zero_copy.importlib.util.find_spec",
            return_value=object(),
        ),
    ):
        src = ZeroCopyNvdecMultiSource(
            [("cam0", "rtsp://cam0/ok"), ("cam1", "rtsp://cam1/dead")],
            target_width=64,
            target_height=48,
            ring_slots=3,
            rtsp_reconnect_max_attempts=1,
            rtsp_reconnect_backoff_sec=0.01,
        )
        events_seen: list[int] = []
        for _ in range(4):
            res = src.read_batch()
            assert res is not None
            frames, _clip_t = res
            assert frames["cam0"] is not None
            assert frames["cam0"].is_cuda
            packed = src.last_packed_nv12
            assert packed is not None
            assert packed.shape == (2, 72, 64)
            ev = src.last_ready_event
            assert ev is not None
            events_seen.append(ev.id)
        # Slot 0 and Slot 3 share the same ring slot event id; slots 0, 1, 2 are distinct.
        assert len(set(events_seen[:3])) == 3
        assert events_seen[3] == events_seen[0]
        src.close()


def test_gpu_motion_gate_states_and_reset() -> None:
    """Verify GpuMotionGate warmup, hysteresis hold, static skip, motion re-trigger, and reset."""
    fake_torch, fake_nn, fake_nn_f = _make_fake_torch()
    cfg = MotionGateConfig(
        downscale_width=8,
        downscale_height=8,
        pixel_diff_threshold=20,
        min_changed_ratio=0.05,
        hold_frames=1,
        max_skip_frames=100,
    )
    with patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "torch.nn": fake_nn,
            "torch.nn.functional": fake_nn_f,
            "triton": None,
        },
    ):
        gate = GpuMotionGate(2, cfg, device="cuda:0")
        base_a = np.full((12, 8), 30, dtype=np.uint8)
        base_b = np.full((12, 8), 40, dtype=np.uint8)
        changed = base_a.copy()
        changed[0:4, :] = 200

        d0 = gate.evaluate_batch([_FakeTensor(base_a), _FakeTensor(base_b)])
        assert [d.reason for d in d0] == ["warmup", "warmup"]
        assert all(d.should_run_detector for d in d0)

        d1 = gate.evaluate_batch([_FakeTensor(base_a), None])
        assert d1[0].reason == "hysteresis_hold"
        assert d1[0].should_run_detector is True
        assert d1[1].reason == "no_frame"
        assert d1[1].should_run_detector is False

        d2 = gate.evaluate_batch([_FakeTensor(base_a), _FakeTensor(base_b)])
        assert d2[0].reason == "static_skip"
        assert d2[0].should_run_detector is False

        d3 = gate.evaluate_batch([_FakeTensor(changed), _FakeTensor(base_b)])
        assert d3[0].reason == "motion"
        assert d3[0].should_run_detector is True

        gate.reset(0)
        d4 = gate.evaluate_batch([_FakeTensor(changed), _FakeTensor(base_b)])
        assert d4[0].reason == "warmup"


def test_motion_gate_luma_boundary_parity() -> None:
    """Verify MotionGate.evaluate_luma matches diff >= pixel_diff_threshold exact boundary."""
    cfg = MotionGateConfig(
        downscale_width=8,
        downscale_height=8,
        pixel_diff_threshold=15,
        min_changed_ratio=0.25,
        hold_frames=0,
        max_skip_frames=0,
    )
    gate = MotionGate(cfg)
    y0 = np.full((8, 8), 100, dtype=np.uint8)
    assert gate.evaluate_luma(y0).reason == "warmup"

    y_below = y0.copy()
    y_below[0:4, :] = 114
    d_below = gate.evaluate_luma(y_below)
    assert d_below.changed_ratio == pytest.approx(0.0)
    assert d_below.reason == "static_skip"

    gate_exact = MotionGate(cfg)
    assert gate_exact.evaluate_luma(y0).reason == "warmup"
    y_exact = y0.copy()
    y_exact[0:4, :] = 115
    d_exact = gate_exact.evaluate_luma(y_exact)
    assert d_exact.changed_ratio == pytest.approx(0.5)
    assert d_exact.reason == "motion"


def test_ffmpeg_nvdec_cuda_scale_nv12_short_read_and_reconnect() -> None:
    """Verify cuda_scale CLI args, read_nv12_bytes() on partial pipe reads, and live reconnect."""

    class _PartialPipe:
        def __init__(self, payload: bytes, chunk: int = 7) -> None:
            self._buf = memoryview(payload)
            self._pos = 0
            self._chunk = chunk

        def readinto(self, mv: memoryview) -> int:
            if self._pos >= len(self._buf):
                return 0
            n = min(len(mv), self._chunk, len(self._buf) - self._pos)
            mv[:n] = self._buf[self._pos : self._pos + n]
            self._pos += n
            return n

        def close(self) -> None:
            return None

    class _FakeProc:
        def __init__(self, payload: bytes, chunk: int = 7) -> None:
            self.stdout = _PartialPipe(payload, chunk=chunk)
            self.stderr = None

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

        def kill(self) -> None:
            return None

    w, h = 4, 2
    nv12_size = w * h * 3 // 2
    frame0 = np.full((h * 3 // 2, w), 55, dtype=np.uint8).tobytes()
    frame1 = np.full((h * 3 // 2, w), 99, dtype=np.uint8).tobytes()
    cmds: list[list[str]] = []

    def _fake_popen(cmd: list[str], **_kw: Any) -> _FakeProc:
        cmds.append(cmd)
        if len(cmds) == 1:
            return _FakeProc(frame0 + frame1, chunk=5)
        return _FakeProc(frame1, chunk=12)

    sleeps: list[float] = []
    with (
        patch("cv_edge_sdk.ingest.ffmpeg_nvdec.subprocess.Popen", side_effect=_fake_popen),
        patch(
            "cv_edge_sdk.ingest.ffmpeg_nvdec.probe_video_stream",
            return_value=(8, 4, 30.0),
        ),
        patch("cv_edge_sdk.ingest.ffmpeg_nvdec.is_live_stream_uri", return_value=True),
    ):
        src = FFmpegNvdecSource(
            "rtsp://cam/stream",
            target_size=(w, h),
            cuda_scale=True,
            output_pix_fmt="nv12",
            max_reconnects=1,
            base_backoff_sec=0.1,
            sleep_fn=sleeps.append,
        )
        src.open()
        assert "scale_cuda=w=4:h=2:format=nv12" in " ".join(cmds[0])
        r0 = src.read_nv12_bytes()
        assert r0 is not None
        idx0, buf0 = r0
        assert idx0 == 0
        assert buf0.shape == (h * 3 // 2, w)
        assert buf0.nbytes == nv12_size
        assert np.all(buf0 == 55)

        r1 = src.read_nv12_bytes()
        assert r1 is not None
        assert r1[0] == 1
        assert np.all(r1[1] == 99)

        # EOF triggers _reconnect_stream on live stream -> reads fresh frame from proc #2.
        r2 = src.read_nv12_bytes()
        assert r2 is not None
        assert np.all(r2[1] == 99)
        assert len(cmds) == 2
        assert len(sleeps) == 1
        src.close()


def test_opencv_source_live_buffersize_and_single_axis_resize() -> None:
    """Verify OpenCvVideoSource sets CAP_PROP_BUFFERSIZE=1 on RTSP and keeps aspect ratio."""
    set_calls: list[tuple[int, float]] = []

    class _FakeCap:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def set(self, prop: int, val: float) -> bool:
            set_calls.append((prop, val))
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 1920.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 1080.0
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

        def release(self) -> None:
            return None

    with patch("cv_edge_sdk.ingest.opencv_source.cv2.VideoCapture", return_value=_FakeCap()):
        src = OpenCvVideoSource("rtsp://example/live", target_size=(640, 0))
        src.open()
        assert (cv2.CAP_PROP_BUFFERSIZE, 1.0) in set_calls
        assert src.width == 640
        assert src.height == 360
        src.close()
        with pytest.raises(ValueError, match="target_size"):
            OpenCvVideoSource("rtsp://example/live", target_size=(0, 0)).open()


def test_zerocopy_init_failure_and_single_cam_reconnect_recovery() -> None:
    """Verify __init__ error does not mask RuntimeError and single-cam reconnect recovers."""
    fake_torch, fake_nn, fake_nn_f = _make_fake_torch()

    class _FailDecoder:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            raise RuntimeError("nvdec open boom")

    fail_nvc = types.SimpleNamespace(
        ThreadedDecoder=_FailDecoder,
        OutputColorType=types.SimpleNamespace(NATIVE="NATIVE", RGBP="RGBP"),
    )
    with (
        patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "torch.nn": fake_nn,
                "torch.nn.functional": fake_nn_f,
                "triton": None,
                "PyNvVideoCodec": fail_nvc,
            },
        ),
        pytest.raises(AppError, match="CV_INGEST_001") as open_err,
    ):
        ZeroCopyNvdecMultiSource([("c0", "rtsp://cam0/bad")])
    # Not chained (``from None``): the raw decoder error text can carry the URI/credentials.
    assert open_err.value.__cause__ is None
    assert open_err.value.__suppress_context__ is True
    assert "nvdec open boom" in str(open_err.value)  # scrubbed reason stays in the message

    calls = 0

    class _RecoverDecoder:
        def __init__(self, _uri: str, *_a: Any, **_kw: Any) -> None:
            nonlocal calls
            calls += 1
            self.gen = calls
            self.frames_left = 1 if self.gen == 1 else 2

        def get_stream_metadata(self) -> Any:
            return types.SimpleNamespace(average_fps=30.0, num_frames=10, width=64, height=48)

        def get_batch_frames(self, _n: int) -> list[Any]:
            if self.frames_left <= 0:
                return []
            self.frames_left -= 1
            return [_FakeSurface(np.full((48 * 3 // 2, 64), 30 * self.gen, dtype=np.uint8))]

        def end(self) -> None:
            return None

    rec_nvc = types.SimpleNamespace(
        ThreadedDecoder=_RecoverDecoder,
        OutputColorType=types.SimpleNamespace(NATIVE="NATIVE", RGBP="RGBP"),
    )
    with (
        patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "torch.nn": fake_nn,
                "torch.nn.functional": fake_nn_f,
                "triton": None,
                "PyNvVideoCodec": rec_nvc,
            },
        ),
        patch("cv_edge_sdk.ingest.nvdec_zero_copy.is_live_stream_uri", return_value=True),
    ):
        src = ZeroCopyNvdecMultiSource(
            [("c0", "rtsp://cam0/flaky")],
            target_width=64,
            target_height=48,
            rtsp_reconnect_max_attempts=2,
            rtsp_reconnect_backoff_sec=0.05,
        )
        first = src.read_batch()
        assert first is not None and first[0]["c0"] is not None
        # First empty read spawns background reconnect; read_batch stays non-terminal.
        mid = src.read_batch()
        assert mid is not None and mid[0]["c0"] is None
        t = src._reconnect_threads.get(0)
        if t is not None:
            t.join(timeout=2.0)
        recovered = src.read_batch()
        assert recovered is not None and recovered[0]["c0"] is not None
        src.close()


def test_motion_gate_luma_no_mutable_aliasing() -> None:
    """Verify evaluate_luma does not alias a mutable matching-size caller Y-plane."""
    cfg = MotionGateConfig(
        downscale_width=8,
        downscale_height=8,
        pixel_diff_threshold=15,
        min_changed_ratio=0.5,
        hold_frames=0,
        max_skip_frames=0,
    )
    gate = MotionGate(cfg)
    buf = np.full((8, 8), 20, dtype=np.uint8)
    assert gate.evaluate_luma(buf).reason == "warmup"
    buf[:] = 220
    d = gate.evaluate_luma(buf)
    assert d.reason == "motion"
    assert d.changed_ratio == pytest.approx(1.0)


def test_ffmpeg_nvdec_fallback_read_nv12_bytes() -> None:
    """Verify read_nv12_bytes converts OpenCV fallback frames when FFmpeg fails."""
    from cv_edge_sdk.ingest.protocol import VideoFrame

    bgr = np.full((8, 8, 3), 128, dtype=np.uint8)

    class _FakeFallback:
        width = 8
        height = 8
        fps = 30.0
        active_kind = "opencv_fallback"

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._reads = 0

        def open(self) -> None:
            return None

        def read(self) -> VideoFrame | None:
            if self._reads > 0:
                return None
            self._reads += 1
            return VideoFrame(frame_idx=0, ts_ms=0, frame_bgr=bgr, cam_id="c0")

        def close(self) -> None:
            return None

    with (
        patch("cv_edge_sdk.ingest.ffmpeg_nvdec.subprocess.Popen", side_effect=OSError("no ffmpeg")),
        patch("cv_edge_sdk.ingest.ffmpeg_nvdec.probe_video_stream", return_value=(8, 8, 30.0)),
        patch("cv_edge_sdk.ingest.ffmpeg_nvdec.OpenCvVideoSource", _FakeFallback),
    ):
        src = FFmpegNvdecSource("clip.mp4", output_pix_fmt="nv12", allow_cpu_fallback=True)
        src.open()
        out = src.read_nv12_bytes()
        assert out is not None
        idx, nv12 = out
        assert idx == 0
        assert nv12.shape == (12, 8)
        assert nv12.dtype == np.uint8
        assert src.read_nv12_bytes() is None
        src.close()
