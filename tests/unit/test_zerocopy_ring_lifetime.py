"""CPU-only regression tests: NVDEC ring slots must not be overwritten while still held."""

from __future__ import annotations

import queue
import sys
import traceback
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from cv_edge_sdk.ingest.nvdec_zero_copy import ZeroCopyNvdecMultiSource
from cv_edge_sdk.observability.errors import AppError

_W, _H = 64, 48


class _Tensor:
    """NumPy-backed tensor stub: indexing returns a new object aliasing the same memory."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr
        self.ndim = arr.ndim
        self.shape = arr.shape

    def __getitem__(self, item: Any) -> _Tensor:
        return _Tensor(self.arr[item])

    def clone(self) -> _Tensor:
        return _Tensor(self.arr.copy())

    def numpy(self) -> np.ndarray:
        return self.arr

    def copy_(self, src: _Tensor, **_kw: Any) -> _Tensor:
        np.copyto(self.arr, src.arr)
        return self

    def pixel(self) -> int:
        lo, hi = int(self.arr.min()), int(self.arr.max())
        assert lo == hi, f"torn frame: {lo}..{hi}"
        return lo


class _Stream:
    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *_a: object) -> None:
        return None


class _Event:
    def record(self, _stream: Any = None) -> None:
        return None


class _Decoder:
    """Emits NV12 frames whose every byte equals the 1-based frame number."""

    def __init__(self, _uri: str, **_kw: Any) -> None:
        self.n = 0

    def get_stream_metadata(self) -> Any:
        return types.SimpleNamespace(average_fps=30.0, num_frames=250, width=_W, height=_H)

    def get_batch_frames(self, _n: int) -> list[_Tensor]:
        self.n += 1
        return [_Tensor(np.full((_H * 3 // 2, _W), self.n, dtype=np.uint8))]

    def end(self) -> None:
        return None


@pytest.fixture
def src() -> Iterator[ZeroCopyNvdecMultiSource]:
    with _source() as source:
        yield source


@contextmanager
def _source(
    n_cams: int = 2, decoder_cls: type = _Decoder, **kwargs: Any
) -> Iterator[ZeroCopyNvdecMultiSource]:
    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_torch.zeros = lambda *_a, **_k: _Tensor(np.zeros(1))  # type: ignore[attr-defined]
    fake_torch.empty = lambda shape, **_k: _Tensor(np.zeros(shape, dtype=np.uint8))  # type: ignore[attr-defined]
    fake_torch.from_dlpack = lambda item: item  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        init=lambda: None,
        set_device=lambda _d: None,
        Stream=lambda device=0: _Stream(),
        stream=lambda s: s,
        Event=_Event,
    )
    fake_nvc = types.ModuleType("PyNvVideoCodec")
    fake_nvc.OutputColorType = types.SimpleNamespace(NATIVE="NATIVE", RGBP="RGBP")  # type: ignore[attr-defined]
    fake_nvc.ThreadedDecoder = decoder_cls  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"torch": fake_torch, "PyNvVideoCodec": fake_nvc}),
        patch(
            "cv_edge_sdk.ingest.nvdec_zero_copy.importlib.util.find_spec",
            return_value=object(),
        ),
    ):
        source = ZeroCopyNvdecMultiSource(
            [(f"c{i}", f"{i}.mp4") for i in range(n_cams)],
            target_width=_W,
            target_height=_H,
            ring_slots=3,
            **kwargs,
        )
        try:
            yield source
        finally:
            source.close()


def _read(source: ZeroCopyNvdecMultiSource) -> dict[str, _Tensor]:
    res = source.read_batch()
    assert res is not None
    frames: dict[str, _Tensor] = res[0]
    return frames


def _pixels(frames: dict[str, _Tensor]) -> dict[str, int]:
    return {cid: fr.pixel() for cid, fr in frames.items()}


def test_blocking_queue_of_two_does_not_overwrite_batch_in_processing(
    src: ZeroCopyNvdecMultiSource,
) -> None:
    q: queue.Queue[dict[str, _Tensor]] = queue.Queue(maxsize=2)
    q.put_nowait(_read(src))
    processing = q.get_nowait()
    q.put_nowait(_read(src))
    q.put_nowait(_read(src))
    assert q.full()
    blocked_on_put = _read(src)

    assert _pixels(processing) == {"c0": 1, "c1": 1}
    assert _pixels(q.get_nowait()) == {"c0": 2, "c1": 2}
    assert _pixels(q.get_nowait()) == {"c0": 3, "c1": 3}
    assert _pixels(blocked_on_put) == {"c0": 4, "c1": 4}


def test_drop_oldest_producer_lapping_the_ring_does_not_overwrite_held_batch(
    src: ZeroCopyNvdecMultiSource,
) -> None:
    processing = _read(src)
    q: queue.Queue[dict[str, _Tensor]] = queue.Queue(maxsize=1)
    for _ in range(20):
        item = _read(src)
        if q.full():
            q.get_nowait()
        q.put_nowait(item)
        del item
        assert _pixels(processing) == {"c0": 1, "c1": 1}
    assert _pixels(q.get_nowait()) == {"c0": 21, "c1": 21}


def test_single_held_camera_frame_pins_its_slot(src: ZeroCopyNvdecMultiSource) -> None:
    held = _read(src)["c1"]
    for _ in range(10):
        _read(src)
    assert held.pixel() == 1


def test_held_last_packed_nv12_pins_its_slot(src: ZeroCopyNvdecMultiSource) -> None:
    _read(src)
    packed = src.last_packed_nv12
    assert packed is not None
    for _ in range(10):
        _read(src)
    assert packed.pixel() == 1


@pytest.mark.parametrize(
    "keep",
    [
        lambda frames: frames["c0"],
        lambda frames: frames,
        lambda frames: [frames["c0"]],
        lambda frames: (frames["c0"], frames["c0"][:_H]),
    ],
    ids=["frame-object", "frames-dict", "container-of-frame", "view-plus-its-frame"],
)
def test_contract_holding_the_returned_frame_object_pins_the_slot(
    src: ZeroCopyNvdecMultiSource, keep: Callable[[dict[str, _Tensor]], Any]
) -> None:
    frames = _read(src)
    kept = keep(frames)
    del frames
    for _ in range(10):
        _read(src)
    assert not _slot_is_free(src, 0)
    del kept
    assert _slot_is_free(src, 0)


@pytest.mark.parametrize(
    "derive",
    [lambda fr: fr[:_H], lambda fr: fr[:_H][:8], lambda fr: fr.numpy()],
    ids=["slice", "slice-of-slice", "numpy"],
)
def test_contract_derived_view_alone_does_not_pin_the_slot(
    src: ZeroCopyNvdecMultiSource, derive: Callable[[_Tensor], Any]
) -> None:
    """Documented limit: only the objects handed out are tracked, not aliases of their memory."""
    frames = _read(src)
    view = derive(frames["c0"])
    del frames
    assert _slot_is_free(src, 0)
    for _ in range(3):
        _read(src)
    arr = view.arr if isinstance(view, _Tensor) else view
    assert int(arr.flat[0]) != 1, "slot 0 was reused under the unpinned view"


def test_contract_clone_is_independent_and_does_not_pin_the_slot(
    src: ZeroCopyNvdecMultiSource,
) -> None:
    frames = _read(src)
    owned = frames["c0"].clone()
    del frames
    assert _slot_is_free(src, 0)
    for _ in range(10):
        _read(src)
    assert owned.pixel() == 1


def _slot_is_free(source: ZeroCopyNvdecMultiSource, slot: int) -> bool:
    return all(ref() is None for ref in source._slot_refs[slot])


def test_ring_does_not_grow_for_consumer_that_drops_batches(
    src: ZeroCopyNvdecMultiSource,
) -> None:
    res: Any = None
    for _ in range(50):
        res = src.read_batch()
    assert res is not None
    assert len(src._ring_nv12) == 3


def test_ring_growth_is_bounded_by_batches_actually_held(
    src: ZeroCopyNvdecMultiSource,
) -> None:
    # Steady state of a blocking maxsize=2 pipeline: 1 processing + 2 queued + 1 being produced.
    q: queue.Queue[dict[str, _Tensor]] = queue.Queue(maxsize=2)
    q.put_nowait(_read(src))
    q.put_nowait(_read(src))
    processing = q.get_nowait()
    q.put_nowait(_read(src))
    blocked_on_put = _read(src)
    for expected in range(1, 101):
        assert _pixels(processing) == {"c0": expected, "c1": expected}
        processing = q.get_nowait()
        q.put_nowait(blocked_on_put)
        blocked_on_put = _read(src)
    assert len(src._ring_nv12) == 4
    assert len(src._slot_events) == 4


def test_max_ring_slots_raises_registry_error_instead_of_growing() -> None:
    with _source(max_ring_slots=5) as source:
        held = [_read(source) for _ in range(5)]
        with pytest.raises(AppError) as exc_info:
            source.read_batch()
        err = exc_info.value
        assert err.code_str == "CV_VRAM_001"
        assert "max_ring_slots=5" in err.message
        assert err.details == {"max_ring_slots": 5, "num_cams": 2}
        assert len(source._ring_nv12) == 5
        assert [_pixels(b)["c0"] for b in held] == [1, 2, 3, 4, 5]

        # The check runs before decoding: once a batch is released, reading resumes in order.
        held.pop(0)
        assert _pixels(_read(source)) == {"c0": 6, "c1": 6}
        assert len(source._ring_nv12) == 5


def test_max_ring_slots_below_ring_slots_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_ring_slots"), _source(max_ring_slots=2):
        pass


@pytest.mark.parametrize("n_cams", [1, 2, 32])
def test_default_max_ring_slots_scales_with_camera_count(n_cams: int) -> None:
    cap = 3 + n_cams + 8
    with _source(n_cams) as source:
        held = [_read(source) for _ in range(cap)]
        with pytest.raises(AppError, match="CV_VRAM_001"):
            source.read_batch()
        assert len(source._ring_nv12) == len(held) == cap


def test_default_max_ring_slots_fits_32_staggered_cameras_with_pipeline_in_flight() -> None:
    """Worst case around the smart-traffic pipeline, plus a latest-frame-per-camera cache.

    Each batch carries one camera (fully staggered), so every cached frame pins a different
    slot. On top of that: queue of 2, one batch blocked on put, one in processing, and one
    pending plus one running Re-ID job.
    """
    n_cams = 32
    with _source(n_cams) as source:
        latest: dict[str, _Tensor] = {}
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=2)
        reid_pending: dict[str, Any] | None = None
        reid_running: dict[str, Any] | None = None
        processing: dict[str, Any] | None = None
        peak = 0
        for i in range(240):
            res = source.read_batch(clone_cids={f"c{i % n_cams}"})
            assert res is not None
            blocked_on_put: dict[str, Any] = res[0]
            del res
            if q.full():
                reid_running, reid_pending = reid_pending, processing
                processing = q.get_nowait()
                latest.update({c: f for c, f in processing.items() if f is not None})
            q.put_nowait(blocked_on_put)
            del blocked_on_put
            peak = max(peak, len(source._ring_nv12))
        assert len(latest) == n_cams
        assert reid_running is not None
        assert n_cams <= peak <= 3 + n_cams + 8


class _OpenFails(_Decoder):
    """Mimics ``PyNvVCException`` from a corrupt/missing file, with the URI in the message."""

    def __init__(self, uri: str, **_kw: Any) -> None:
        raise RuntimeError(f"CreateFormatContext: avformat_open_input({uri}) returned error")


def test_decoder_open_failure_is_wrapped_as_cv_ingest_001() -> None:
    with pytest.raises(AppError) as exc_info, _source(1, decoder_cls=_OpenFails):
        pass
    assert exc_info.value.code_str == "CV_INGEST_001"
    assert exc_info.value.__cause__ is None


def test_decoder_open_failure_never_leaks_uri_credentials() -> None:
    uri = "rtsp://user:s3cret@cam.example:554/stream?key=abc"
    fake_torch = types.ModuleType("torch")
    fake_nvc = types.ModuleType("PyNvVideoCodec")
    fake_nvc.OutputColorType = types.SimpleNamespace(NATIVE="NATIVE", RGBP="RGBP")  # type: ignore[attr-defined]
    fake_nvc.ThreadedDecoder = _OpenFails  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        init=lambda: None, set_device=lambda _d: None
    )
    fake_torch.zeros = lambda *_a, **_k: _Tensor(np.zeros(1))  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"torch": fake_torch, "PyNvVideoCodec": fake_nvc}),
        patch(
            "cv_edge_sdk.ingest.nvdec_zero_copy.importlib.util.find_spec",
            return_value=object(),
        ),
        pytest.raises(AppError) as exc_info,
    ):
        ZeroCopyNvdecMultiSource([("front", uri)], target_width=_W, target_height=_H)
    err = exc_info.value
    text = str(err) + repr(err.details) + "".join(traceback.format_exception(err))
    assert err.__cause__ is None
    assert exc_info.value.code_str == "CV_INGEST_001"
    assert "s3cret" not in text and "key=abc" not in text and "user" not in text
    assert "cam.example:554" in text


class _TruncatedDecoder(_Decoder):
    """Header says 250 frames, but decoding stops after 5 with no error (truncated file)."""

    def get_batch_frames(self, n: int) -> list[_Tensor]:
        return super().get_batch_frames(n) if self.n < 5 else []


class _RecordingLogger:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def warning(self, msg: str, **kw: Any) -> bool:
        self.events.append((msg, kw))
        return True


def test_early_eos_before_header_frame_count_logs_warning_but_still_ends_cleanly() -> None:
    log = _RecordingLogger()
    with _source(1, decoder_cls=_TruncatedDecoder, logger=log) as source:  # type: ignore[arg-type]
        n = 0
        while (res := source.read_batch()) is not None and res[0]["c0"] is not None:
            n += 1
        assert n == 5
        assert source.read_batch() is None
    early = [kw for msg, kw in log.events if msg == "nvdec_early_eos"]
    assert len(early) == 1
    assert early[0]["error_code"] == "CV_INGEST_003"
    assert early[0]["context"] == {"frames_decoded": 5, "frames_expected": 250}


def test_complete_stream_does_not_log_early_eos() -> None:
    class _Complete(_Decoder):
        def get_batch_frames(self, n: int) -> list[_Tensor]:
            return super().get_batch_frames(n) if self.n < 250 else []

    log = _RecordingLogger()
    with _source(1, decoder_cls=_Complete, logger=log) as source:  # type: ignore[arg-type]
        while (res := source.read_batch()) is not None and res[0]["c0"] is not None:
            pass
    assert [m for m, _ in log.events if m == "nvdec_early_eos"] == []


def _eos_events(decoder_cls: type, **kwargs: Any) -> list[str]:
    log = _RecordingLogger()
    with _source(1, decoder_cls=decoder_cls, logger=log, **kwargs) as source:  # type: ignore[arg-type]
        while (res := source.read_batch()) is not None and res[0]["c0"] is not None:
            pass
    return [m for m, _ in log.events if m == "nvdec_early_eos"]


def test_early_eos_tolerates_header_overcount_of_up_to_two_frames() -> None:
    class _Short(_Decoder):  # header says 250, delivers 248
        def get_batch_frames(self, n: int) -> list[_Tensor]:
            return super().get_batch_frames(n) if self.n < 248 else []

    assert _eos_events(_Short) == []


def test_early_eos_warns_when_three_frames_short() -> None:
    class _Short(_Decoder):  # delivers 247 of 250
        def get_batch_frames(self, n: int) -> list[_Tensor]:
            return super().get_batch_frames(n) if self.n < 247 else []

    assert len(_eos_events(_Short)) == 1


def test_early_eos_skipped_when_header_frame_count_unknown() -> None:
    class _NoCount(_TruncatedDecoder):
        def get_stream_metadata(self) -> Any:
            return types.SimpleNamespace(average_fps=30.0, num_frames=0, width=_W, height=_H)

    assert _eos_events(_NoCount) == []


def test_color_range_defaults_to_limited_for_every_camera() -> None:
    with _source(2) as source:
        assert source.full_range_by_cam == {"c0": False, "c1": False}
        assert source.color_range_by_cam == {"c0": "limited", "c1": "limited"}


def test_color_range_global_and_per_camera_mapping() -> None:
    with _source(2, color_range="full") as source:
        assert source.color_range_by_cam == {"c0": "full", "c1": "full"}
    with _source(2, color_range={"c1": "full"}) as source:
        assert source.full_range_by_cam == {"c0": False, "c1": True}


def test_color_range_auto_uses_ffprobe_result_and_warns_when_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cv_edge_sdk.ingest import color_range as cr

    answers = {"0.mp4": "full", "1.mp4": None}
    monkeypatch.setattr(cr, "probe_color_range", lambda p, **_k: answers[p])
    log = _RecordingLogger()
    with _source(2, color_range="auto", logger=log) as source:  # type: ignore[arg-type]
        assert source.color_range_by_cam == {"c0": "full", "c1": "limited"}
    warned = [kw for msg, kw in log.events if msg == "nvdec_color_range_unknown_using_limited"]
    assert [w["cam_id"] for w in warned] == ["c1"]
    assert warned[0]["error_code"] == "CV_INGEST_004"


def test_invalid_color_range_is_rejected_before_any_decoder_is_opened() -> None:
    with pytest.raises(ValueError, match="color_range"), _source(1, color_range="pc"):
        pass


def test_rgb_path_ignores_color_range_with_one_warning_and_reports_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cv_edge_sdk.ingest import color_range as cr

    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("no ffprobe on the RGB path")

    monkeypatch.setattr(cr, "probe_color_range", boom)
    log = _RecordingLogger()
    with _source(  # type: ignore[arg-type]
        2, use_nv12_native=False, color_range={"c0": "full", "c1": "auto"}, logger=log
    ) as source:
        assert source.full_range_by_cam == {"c0": False, "c1": False}
        assert source.color_range_by_cam == {"c0": "limited", "c1": "limited"}
    warned = [kw for msg, kw in log.events if msg == "nvdec_color_range_ignored_rgb_path"]
    assert len(warned) == 1
    assert warned[0]["error_code"] == "CV_INGEST_004"
    assert warned[0]["context"]["cameras"] == ["c0=full", "c1=auto"]


def test_rgb_path_with_default_limited_range_does_not_warn() -> None:
    log = _RecordingLogger()
    with _source(1, use_nv12_native=False, logger=log):  # type: ignore[arg-type]
        pass
    assert [m for m, _ in log.events if m == "nvdec_color_range_ignored_rgb_path"] == []
