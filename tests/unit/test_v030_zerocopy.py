"""CPU-safe unit tests for cv-edge-sdk v0.3.0 GPU zero-copy modules and per-camera EOS."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest

from cv_edge_sdk.inference.nv12_triton import nv12_to_rgb_chw
from cv_edge_sdk.ingest.nvdec_zero_copy import ZeroCopyNvdecMultiSource
from cv_edge_sdk.reid.gpu_zero_copy import extract_reid_batch_gpu


def test_v030_exports_and_empty_fast_path() -> None:
    import cv_edge_sdk

    assert tuple(int(p) for p in cv_edge_sdk.__version__.split(".")) >= (0, 3, 0)
    assert (
        extract_reid_batch_gpu(
            {},
            {},
            {},
            None,
            frame_idx_by_cam={},
            ts_ms_by_cam={},
        )
        == []
    )


def test_nv12_to_rgb_chw_validates_shape() -> None:
    with pytest.raises(ValueError, match="2D NV12"):
        nv12_to_rgb_chw(np.zeros((3, 8, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="Invalid NV12 width"):
        nv12_to_rgb_chw(np.zeros((6, 7), dtype=np.uint8))
    with pytest.raises(ValueError, match="Invalid NV12 height"):
        nv12_to_rgb_chw(np.zeros((5, 8), dtype=np.uint8))


def test_zero_copy_nvdec_per_camera_eos_without_aborting_active_cams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Issue #30 fix: 1 finished stream emits None without dropping active streams."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.ndim = arr.ndim
            self.shape = arr.shape

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self._arr.copy())

    class _FakeStream:
        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class _FakeEvent:
        def __init__(self) -> None:
            self.recorded_streams: list[Any] = []

        def record(self, stream: Any) -> None:
            self.recorded_streams.append(stream)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_torch.zeros = lambda *a, **k: _FakeTensor(np.zeros((1,), dtype=np.float32))  # type: ignore[attr-defined]
    fake_torch.from_dlpack = lambda item: _FakeTensor(item)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        init=lambda: None,
        set_device=lambda d: None,
        Stream=lambda device=0: _FakeStream(),
        stream=lambda s: s,
        Event=lambda: _FakeEvent(),
    )
    fake_torch_nn_f = types.ModuleType("torch.nn.functional")

    class _FakeDecoder:
        def __init__(self, uri: str, **kwargs: Any) -> None:
            self.uri = uri
            self.remaining = 1 if uri == "cam_short.mp4" else 2
            self.ended = False

        def get_stream_metadata(self) -> Any:
            return types.SimpleNamespace(
                average_fps=30.0, num_frames=self.remaining, width=64, height=48
            )

        def get_batch_frames(self, n: int) -> list[np.ndarray]:
            if self.remaining <= 0:
                return []
            self.remaining -= 1
            return [np.full((3, 48, 64), 42, dtype=np.uint8)]

        def end(self) -> None:
            self.ended = True

    fake_nvc = types.ModuleType("PyNvVideoCodec")
    fake_nvc.OutputColorType = types.SimpleNamespace(NATIVE="NATIVE", RGBP="RGBP")  # type: ignore[attr-defined]
    fake_nvc.ThreadedDecoder = _FakeDecoder  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_torch_nn_f)
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake_nvc)

    src = ZeroCopyNvdecMultiSource(
        [("cam_a", "cam_short.mp4"), ("cam_b", "cam_long.mp4")],
        target_width=64,
        target_height=48,
        loop_sources=False,
        use_nv12_native=False,
    )
    try:
        batch1 = src.read_batch()
        assert batch1 is not None
        frames1, clip1 = batch1
        assert frames1["cam_a"] is not None
        assert frames1["cam_b"] is not None
        assert clip1["cam_a"] == 0.0
        assert src.last_ready_event is not None
        assert len(src.last_ready_event.recorded_streams) == 1

        # Tick 2: cam_a hits EOF, cam_b still decodes cleanly!
        batch2 = src.read_batch()
        assert batch2 is not None
        frames2, _ = batch2
        assert frames2["cam_a"] is None
        assert frames2["cam_b"] is not None
        assert len(src.last_ready_event.recorded_streams) == 2

        # Tick 3: both cams have finished -> whole source returns None.
        assert src.read_batch() is None
    finally:
        src.close()


def test_zero_copy_nvdec_loop_reopen_failure_marks_eos_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify loop_sources=True catches reopen errors without calling dead decoders."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.ndim = arr.ndim
            self.shape = arr.shape

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self._arr.copy())

    class _FakeStream:
        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class _FakeEvent:
        def record(self, stream: Any) -> None:
            pass

    fake_torch = types.ModuleType("torch")
    fake_torch.zeros = lambda *a, **k: _FakeTensor(np.zeros((1,), dtype=np.float32))  # type: ignore[attr-defined]
    fake_torch.from_dlpack = lambda item: _FakeTensor(item)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        init=lambda: None,
        set_device=lambda d: None,
        Stream=lambda device=0: _FakeStream(),
        stream=lambda s: s,
        Event=lambda: _FakeEvent(),
    )
    open_calls: dict[str, int] = {}

    class _FlakyDecoder:
        def __init__(self, uri: str, **kwargs: Any) -> None:
            open_calls[uri] = open_calls.get(uri, 0) + 1
            if open_calls[uri] > 1:
                raise RuntimeError("RTSP reconnect refused")
            self.remaining = 1
            self.ended = False

        def get_stream_metadata(self) -> Any:
            return types.SimpleNamespace(average_fps=30.0, num_frames=1, width=64, height=48)

        def get_batch_frames(self, n: int) -> list[np.ndarray]:
            if self.ended:
                raise AssertionError("get_batch_frames called on ended decoder")
            if self.remaining <= 0:
                return []
            self.remaining -= 1
            return [np.full((3, 48, 64), 10, dtype=np.uint8)]

        def reconfigure_decoder(self, uri: str, start_frame: int = 0) -> None:
            raise RuntimeError("reconfigure unsupported")

        def end(self) -> None:
            self.ended = True

    fake_nvc = types.ModuleType("PyNvVideoCodec")
    fake_nvc.OutputColorType = types.SimpleNamespace(NATIVE="NATIVE", RGBP="RGBP")  # type: ignore[attr-defined]
    fake_nvc.ThreadedDecoder = _FlakyDecoder  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake_nvc)

    with ZeroCopyNvdecMultiSource(
        [("cam_flaky", "rtsp://example/flaky")],
        target_width=64,
        target_height=48,
        loop_sources=True,
        use_nv12_native=False,
    ) as src:
        first = src.read_batch()
        assert first is not None and first[0]["cam_flaky"] is not None
        assert src.read_batch() is None
        assert src.read_batch() is None
