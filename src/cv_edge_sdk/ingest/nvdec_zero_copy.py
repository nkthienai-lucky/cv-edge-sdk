"""True GPU Zero-Copy NVDEC -> CUDA DLPack multi-stream ingest (PyNvVideoCodec 3.0+)."""

from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import os
import random
import tempfile
import threading
import time
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cv_edge_sdk.inference.nv12_triton import nv12_resize_gpu, nv12_to_rgb_chw
from cv_edge_sdk.ingest._pipe_utils import describe_source_uri, format_stderr_tail
from cv_edge_sdk.ingest.color_range import (
    ColorRangeSpec,
    normalize_color_range_spec,
    resolve_full_range,
)
from cv_edge_sdk.ingest.opencv_source import is_live_stream_uri
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.observability.logging import StructuredLogger

# Header frame counts can over-count by a frame or two (VFR, edit lists); warn only past this.
_EARLY_EOS_TOLERANCE_FRAMES = 2

# Slots allowed beyond ``ring_slots + num_cams`` by default; see ``max_ring_slots``.
_DEFAULT_RING_HEADROOM = 8


def is_zero_copy_nvdec_available() -> bool:
    """Return True when PyNvVideoCodec and PyTorch CUDA are both available."""
    if importlib.util.find_spec("PyNvVideoCodec") is None:
        return False
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class ZeroCopyNvdecMultiSource:
    """Decode N streams via NVDEC into preallocated CUDA ring buffers (zero host copies).

    Buffer lifetime contract
    ------------------------
    In NV12-native mode the frames from ``read_batch()`` and the tensor from
    ``last_packed_nv12`` alias a ring slot. ``ring_slots`` is the initial slot count; the ring
    grows when every slot is pinned, and ``read_batch()`` never blocks waiting for a consumer.

    A slot is pinned by the *Python tensor objects this class returned*, tracked by weakref.
    One live object pins its whole slot, i.e. the frames of all cameras in that batch.

    Pins the slot:

    - a frame object from the ``read_batch()`` dict, held directly or inside any container
      (the dict itself, a tuple, a queue item, a dataclass);
    - the tensor object returned by ``last_packed_nv12``.

    Does NOT pin the slot, even though it may still point at the slot's memory:

    - views and slices of a frame: ``frame[:h]``, ``frame.view(...)``, ``frame.reshape(...)``,
      ``frame.unsqueeze(0)``, ``frame.detach()``;
    - arrays or other aliases built over the frame's memory, such as ``.numpy()`` on a
      host tensor, or a saved ``data_ptr()``;
    - CUDA kernels or async copies that are still reading the frame on another stream.

    Once the last pinning object is gone, a later ``read_batch()`` may overwrite all of the
    above without any error. To keep data safely:

    - to use a view or alias, hold the frame object for at least as long as the view;
    - to keep pixels beyond the batch, take a copy with ``frame.clone()`` (or
      ``frame[:h].clone()``), which owns its memory and pins nothing;
    - before dropping a frame that was read asynchronously on the GPU, finish or
      synchronize that work.

    Colour range
    ------------
    NVDEC returns raw NV12 with no range metadata. ``color_range`` (``"limited"`` default,
    ``"full"``, ``"auto"``, or a ``{cam_id: setting}`` mapping, missing cameras ``"limited"``)
    decides which cameras are full range; ``"auto"`` probes local files with ``ffprobe``
    (``color_range=pc`` or ``yuvj*``) and uses limited with a ``CV_INGEST_004`` warning when
    unknown. ``color_range`` only applies to the NV12-native path (``use_nv12_native=True`` with
    Triton available): with ``use_nv12_native=False`` NVDEC returns RGB, honours only the
    stream's own range tag (an untagged full-range stream is expanded as limited range), logs
    ``nvdec_color_range_ignored_rgb_path`` (``CV_INGEST_004``) once if a camera asked for
    anything but ``"limited"``, and ``full_range_by_cam`` reports False.

    On the NV12 path the result is exposed as ``full_range_by_cam`` / ``color_range_by_cam``;
    pass ``full_range=...`` to the ``nv12_triton`` kernels (and the TensorRT / Re-ID entry
    points) for those cameras. Slot data itself stays raw NV12.

    Growth limit
    ------------
    ``max_ring_slots`` caps the ring. When every slot is pinned and the cap is reached,
    ``read_batch()`` raises ``AppError`` ``CV_VRAM_001`` before decoding anything; it can be
    called again after the consumer releases a batch. A slot holds
    ``num_cams * height * 3 // 2 * width`` bytes.

    The default is ``ring_slots + num_cams + 8``: one slot per camera, because a consumer
    caching the latest frame of each camera can pin that many different slots when cameras
    are staggered across batches, plus 8 for whole batches in flight (a queue of 2, one
    blocked on put, one in processing, a pending and a running async job, one being
    decoded). It is a guard against consumers that never release, not a VRAM budget; pass
    a lower value to enforce one.
    """

    is_cuda_zero_copy: bool = True

    def __init__(
        self,
        streams: Sequence[tuple[str, str | Path]],
        *,
        target_width: int = 832,
        target_height: int = 480,
        loop_sources: bool = False,
        device_id: int = 0,
        buffer_size: int = 2,
        ring_slots: int = 3,
        max_ring_slots: int | None = None,
        rtsp_reconnect_max_attempts: int = 5,
        rtsp_reconnect_backoff_sec: float = 0.5,
        max_rtsp_backoff_sec: float = 10.0,
        use_nv12_native: bool = True,
        color_range: ColorRangeSpec = "limited",
        logger: StructuredLogger | None = None,
    ) -> None:
        if not streams:
            raise ValueError("ZeroCopyNvdecMultiSource requires at least 1 stream")
        self._logger = logger or StructuredLogger("nvdec_zero_copy")
        self._cam_ids = [str(cid) for cid, _ in streams]
        self._uris = [str(uri) for _, uri in streams]
        self._is_live = [is_live_stream_uri(uri) for uri in self._uris]
        range_settings = normalize_color_range_spec(color_range, self._cam_ids)
        self._use_nv12_native = (
            bool(use_nv12_native) and importlib.util.find_spec("triton") is not None
        )
        raw_w = max(64, int(target_width))
        raw_h = max(48, int(target_height))
        if self._use_nv12_native:
            raw_w = raw_w & ~1
            raw_h = raw_h & ~1
        self._width = raw_w
        self._height = raw_h
        self._loop_sources = bool(loop_sources)
        self._device_id = int(device_id)
        self._buffer_size = max(2, int(buffer_size))
        self._ring_slots = max(2, int(ring_slots))
        self._max_ring_slots = (
            self._ring_slots + len(self._cam_ids) + _DEFAULT_RING_HEADROOM
            if max_ring_slots is None
            else int(max_ring_slots)
        )
        if self._max_ring_slots < self._ring_slots:
            raise ValueError(
                f"max_ring_slots ({self._max_ring_slots}) must be >= ring_slots "
                f"({self._ring_slots})"
            )
        self._max_rtsp_reconnects = max(0, int(rtsp_reconnect_max_attempts))
        self._base_rtsp_backoff_sec = max(0.05, float(rtsp_reconnect_backoff_sec))
        self._max_rtsp_backoff_sec = max(self._base_rtsp_backoff_sec, float(max_rtsp_backoff_sec))

        import PyNvVideoCodec as nvc
        import torch

        self._torch: Any = torch
        self._nvc: Any = nvc
        try:
            import torch.nn.functional as f_mod

            self._torch_f: Any = f_mod
        except Exception:
            self._torch_f = None

        # Keep PyTorch's CUDA primary context active so all N decoders share one GPU context
        # with TensorRT without per-stream cuCtxCreate VRAM bloat.
        torch.cuda.init()
        torch.cuda.set_device(self._device_id)
        _ = torch.zeros(1, device=f"cuda:{self._device_id}")

        self._closed = False
        self._decoders: list[Any] = []
        self._eos_cams: set[int] = set()
        self._fps_by_cam: dict[str, float] = {}
        self._dur_by_cam: dict[str, float] = {}
        self._src_wh: list[tuple[int, int]] = []
        self._expected_frames: list[int] = []
        self._full_range: list[bool] = []
        self._reconnect_lock = threading.Lock()
        self._reconnect_threads: dict[int, threading.Thread] = {}
        self._pending_decoders: dict[int, Any] = {}
        self._reconnect_attempts: list[int] = [0] * len(self._cam_ids)
        self._next_reconnect_ts: list[float] = [0.0] * len(self._cam_ids)
        self._decode_stream: Any = None
        self._slot_events: list[Any] = []
        self._ring_nv12: list[Any] = []
        self._slot_refs: list[list[weakref.ref[Any]]] = []
        self._slot_refs_lock = threading.Lock()
        self._ready_event: Any = None
        self._has_ready_event = False
        self._slot_idx = 0
        self._last_slot_idx: int | None = None
        try:
            for cam_idx, (cid, uri) in enumerate(zip(self._cam_ids, self._uris, strict=True)):
                try:
                    dec = self._open_decoder(uri)
                except Exception as exc:
                    # PyNvVCException is not an AppError; surface the registry code instead.
                    # ``from None``: the original exception text embeds the raw URI (possibly
                    # with credentials) and would reappear in any traceback via __cause__.
                    reason = format_stderr_tail([str(exc).replace(uri, "<input>")[:300]])
                    raise AppError(
                        "CV_INGEST_001",
                        f"Failed to open NVDEC source {describe_source_uri(uri)} "
                        f"(cam {cid}): {type(exc).__name__}: {reason}",
                        details={"source_uri": describe_source_uri(uri), "cam_id": cid},
                    ) from None
                # On the RGB path (use_nv12_native=False) NVDEC converts to RGB itself, so there
                # is no NV12 for ``full_range`` to apply to: never probe, always report False.
                self._full_range.append(
                    resolve_full_range(
                        range_settings[cam_idx] if self._use_nv12_native else "limited",
                        uri,
                        cam_id=cid,
                        logger=self._logger,
                    )
                )
                md = dec.get_stream_metadata()
                raw_fps = float(getattr(md, "average_fps", 0.0) or 0.0)
                fps = raw_fps if 1.0 <= raw_fps <= 120.0 else 30.0
                n_frames = int(getattr(md, "num_frames", 0) or 0)
                dur = float(getattr(md, "duration", 0.0) or 0.0)
                if dur <= 1e-3 and n_frames > 1:
                    dur = float(n_frames) / fps
                mw = int(getattr(md, "width", self._width) or self._width)
                mh = int(getattr(md, "height", self._height) or self._height)
                self._decoders.append(dec)
                self._fps_by_cam[cid] = fps
                self._dur_by_cam[cid] = dur
                self._src_wh.append((mw, mh))
                self._expected_frames.append(n_frames)
        except BaseException:
            self.close()
            raise

        ignored = [
            f"{cid}={st}"
            for cid, st in zip(self._cam_ids, range_settings, strict=True)
            if st != "limited"
        ]
        if ignored and not self._use_nv12_native:
            self._logger.warning(
                "nvdec_color_range_ignored_rgb_path",
                error_code="CV_INGEST_004",
                context={
                    "cameras": ignored,
                    "reason": "use_nv12_native=False (or triton missing): NVDEC outputs RGB and "
                    "honours only the stream's own range tag; an untagged full-range stream is "
                    "expanded as limited range. Use the NV12-native path for color_range.",
                },
            )

        n_cams = len(self._cam_ids)
        self._cam_frame_idx: list[int] = [0] * n_cams
        self._decode_stream = torch.cuda.Stream(device=self._device_id)
        self._slot_events = [torch.cuda.Event() for _ in range(self._ring_slots)]
        self._ready_event = self._slot_events[0]
        self._has_ready_event = False
        self._slot_idx = 0
        self._last_slot_idx = None

        self._ring_nv12 = []
        if self._use_nv12_native and hasattr(torch, "empty") and hasattr(torch, "uint8"):
            self._ring_nv12 = [self._alloc_slot_buffer() for _ in range(self._ring_slots)]
        self._slot_refs = [[] for _ in self._ring_nv12]

    def _alloc_slot_buffer(self) -> Any:
        return self._torch.empty(
            (len(self._cam_ids), (self._height * 3) // 2, self._width),
            dtype=self._torch.uint8,
            device=f"cuda:{self._device_id}",
        )

    def _pin_slot(self, slot: int, handed_out: Any) -> None:
        with self._slot_refs_lock:
            self._slot_refs[slot].append(weakref.ref(handed_out))

    def _acquire_slot(self) -> int:
        """Return the next ring slot no consumer still references, growing the ring if none."""
        n_slots = len(self._ring_nv12)
        with self._slot_refs_lock:
            for offset in range(n_slots):
                slot = (self._slot_idx + offset) % n_slots
                refs = self._slot_refs[slot]
                refs[:] = [r for r in refs if r() is not None]
                if not refs:
                    self._slot_idx = (slot + 1) % n_slots
                    return slot
        if n_slots >= self._max_ring_slots:
            raise AppError(
                "CV_VRAM_001",
                f"NVDEC ring exhausted: all slots are still referenced by the consumer "
                f"(max_ring_slots={self._max_ring_slots}). Release or clone() retained frames, "
                f"or raise max_ring_slots.",
                details={"max_ring_slots": self._max_ring_slots, "num_cams": len(self._cam_ids)},
            )
        # Allocate on the decode stream so the caching allocator orders reuse against it.
        with self._torch.cuda.stream(self._decode_stream):
            buf = self._alloc_slot_buffer()
        event = self._torch.cuda.Event()
        with self._slot_refs_lock:
            self._ring_nv12.append(buf)
            self._slot_events.append(event)
            self._slot_refs.append([])
            self._slot_idx = 0
        self._logger.warning(
            "nvdec_ring_grown",
            context={"ring_slots": n_slots + 1, "configured": self._ring_slots},
        )
        return n_slots

    def _mark_eos(self, cam_i: int) -> None:
        """Record end of a non-live, non-looping stream; warn if it ended before its header says.

        A truncated or corrupt file makes NVDEC stop early without an error, which is
        otherwise indistinguishable from a normal end of file.
        """
        with self._reconnect_lock:
            self._eos_cams.add(cam_i)
        expected = self._expected_frames[cam_i] if cam_i < len(self._expected_frames) else 0
        decoded = self._cam_frame_idx[cam_i]
        if expected > 0 and decoded < expected - _EARLY_EOS_TOLERANCE_FRAMES:
            self._logger.warning(
                "nvdec_early_eos",
                cam_id=self._cam_ids[cam_i],
                error_code="CV_INGEST_003",
                context={"frames_decoded": decoded, "frames_expected": expected},
            )

    def _open_decoder(self, uri: str) -> Any:
        color_type = (
            self._nvc.OutputColorType.NATIVE
            if self._use_nv12_native
            else self._nvc.OutputColorType.RGBP
        )
        runtime_base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        lock_dir = Path(runtime_base) / f"cv_edge_sdk_{os.getuid()}"
        lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = lock_dir / "nvdec_init.lock"
        with open(lock_path, "a", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                return self._nvc.ThreadedDecoder(
                    uri,
                    buffer_size=self._buffer_size,
                    gpu_id=self._device_id,
                    use_device_memory=True,
                    output_color_type=color_type,
                )
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def _schedule_live_reconnect(self, cam_i: int) -> None:
        if self._closed:
            return
        with self._reconnect_lock:
            existing = self._reconnect_threads.get(cam_i)
            if existing is not None and existing.is_alive():
                return
            if self._reconnect_attempts[cam_i] >= self._max_rtsp_reconnects:
                self._eos_cams.add(cam_i)
                return
            now = time.monotonic()
            if now < self._next_reconnect_ts[cam_i]:
                return
            attempt = self._reconnect_attempts[cam_i]
            self._reconnect_attempts[cam_i] = attempt + 1
            delay = min(
                self._max_rtsp_backoff_sec,
                self._base_rtsp_backoff_sec * (2**attempt) * (0.5 + 0.5 * random.random()),
            )
            self._next_reconnect_ts[cam_i] = now + delay
            cid = self._cam_ids[cam_i]
            uri = self._uris[cam_i]
            old_dec = self._decoders[cam_i]
            self._decoders[cam_i] = None

            def _worker() -> None:
                if old_dec is not None:
                    with contextlib.suppress(Exception):
                        old_dec.end()
                if self._closed:
                    return
                try:
                    new_dec = self._open_decoder(uri)
                except Exception as exc:
                    self._logger.warning(
                        "nvdec_live_reconnect_failed",
                        cam_id=cid,
                        context={"attempt": attempt + 1, "error": str(exc)},
                    )
                    with self._reconnect_lock:
                        if self._reconnect_attempts[cam_i] >= self._max_rtsp_reconnects:
                            self._eos_cams.add(cam_i)
                    return
                with self._reconnect_lock:
                    if bool(getattr(self, "_closed", False)):
                        with contextlib.suppress(Exception):
                            new_dec.end()
                        return
                    self._pending_decoders[cam_i] = new_dec
                    self._reconnect_attempts[cam_i] = 0

            t = threading.Thread(
                target=_worker,
                daemon=True,
                name=f"cv-edge-nvdec-reconn-{cam_i}",
            )
            self._reconnect_threads[cam_i] = t
            t.start()

    @property
    def width_by_cam(self) -> dict[str, tuple[int, int]]:
        return {cid: (self._width, self._height) for cid in self._cam_ids}

    @property
    def full_range_by_cam(self) -> dict[str, bool]:
        """Per camera: True if its NV12 must be converted with ``full_range=True``."""
        return dict(zip(self._cam_ids, self._full_range, strict=False))

    @property
    def color_range_by_cam(self) -> dict[str, str]:
        """Resolved range per camera: ``"full"`` or ``"limited"``."""
        return {c: ("full" if f else "limited") for c, f in self.full_range_by_cam.items()}

    @property
    def fps_by_cam(self) -> dict[str, float]:
        return dict(self._fps_by_cam)

    @property
    def last_ready_event(self) -> Any | None:
        return self._ready_event if self._has_ready_event else None

    @property
    def last_packed_nv12(self) -> Any | None:
        """Return a view of the active ring slot ``(N, H*3//2, W)`` for Triton/MotionGate.

        The slot is not reused while the returned tensor object is referenced.
        """
        slot = self._last_slot_idx
        if not self._ring_nv12 or slot is None:
            return None
        view = self._ring_nv12[slot][:]
        self._pin_slot(slot, view)
        return view

    def _copy_frame_to_slot(
        self,
        raw_t: Any,
        cam_i: int,
        slot_buf: Any | None,
    ) -> Any:
        torch = self._torch
        if raw_t.ndim == 2:
            exp_h = (self._height * 3) // 2
            if slot_buf is not None and hasattr(slot_buf[cam_i], "copy_"):
                dst = slot_buf[cam_i]
                if int(raw_t.shape[0]) == exp_h and int(raw_t.shape[1]) == self._width:
                    dst.copy_(raw_t, non_blocking=True)
                    return dst
                return nv12_resize_gpu(raw_t, dst)
            if int(raw_t.shape[0]) == exp_h and int(raw_t.shape[1]) == self._width:
                return raw_t.clone()
            f_mod = self._torch_f
            if f_mod is None:
                import torch.nn.functional as torch_f

                f_mod = torch_f
            rgb_f = nv12_to_rgb_chw(
                raw_t,
                scale=1.0,
                dtype=torch.float32,
                full_range=self._full_range[cam_i] if cam_i < len(self._full_range) else False,
            )
            return (
                f_mod.interpolate(
                    rgb_f.unsqueeze(0),
                    size=(self._height, self._width),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze(0)
                .clamp(0.0, 255.0)
                .to(dtype=torch.uint8)
            )
        if raw_t.ndim == 3 and raw_t.shape[0] == 3:
            h_cur, w_cur = int(raw_t.shape[1]), int(raw_t.shape[2])
            if w_cur != self._width or h_cur != self._height:
                f_mod = self._torch_f
                if f_mod is None:
                    import torch.nn.functional as torch_f

                    f_mod = torch_f
                return (
                    f_mod.interpolate(
                        raw_t.unsqueeze(0).to(dtype=torch.float32),
                        size=(self._height, self._width),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze(0)
                    .to(dtype=torch.uint8)
                )
            return raw_t.clone()
        return raw_t.clone()

    def read_batch(
        self,
        *,
        clone_cids: set[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]] | None:
        """Read next synchronized multi-camera batch ``(cuda_tensor_by_cam, clip_t_by_cam)``.

        When ``loop_sources=False``, per-camera EOF emits ``None`` for that camera while
        active cameras continue decoding; returns ``None`` once every camera ends.
        """
        if self._closed:
            return None
        n_cams = len(self._cam_ids)
        with self._reconnect_lock:
            if len(self._eos_cams) >= n_cams and not self._pending_decoders:
                return None
            if self._pending_decoders:
                for cam_i, new_dec in self._pending_decoders.items():
                    self._decoders[cam_i] = new_dec
                    self._eos_cams.discard(cam_i)
                self._pending_decoders.clear()
            eos_snapshot = set(self._eos_cams)

        torch = self._torch
        slot = self._acquire_slot() if self._ring_nv12 else 0
        slot_buf = self._ring_nv12[slot] if self._ring_nv12 else None
        slot_event = self._slot_events[slot] if self._ring_nv12 else self._slot_events[0]

        frames: dict[str, Any] = {}
        clip_t: dict[str, float] = {}
        decoded_any = False

        with torch.cuda.stream(self._decode_stream):
            for cam_i, (cid, uri, dec) in enumerate(
                zip(self._cam_ids, self._uris, self._decoders, strict=True)
            ):
                fps = max(1.0, self._fps_by_cam[cid])
                if cam_i in eos_snapshot:
                    frames[cid] = None
                    clip_t[cid] = float(self._cam_frame_idx[cam_i]) / fps
                    continue

                if dec is None:
                    if self._is_live[cam_i] and not self._loop_sources:
                        self._schedule_live_reconnect(cam_i)
                    else:
                        with self._reconnect_lock:
                            self._eos_cams.add(cam_i)
                        eos_snapshot.add(cam_i)
                    frames[cid] = None
                    clip_t[cid] = float(self._cam_frame_idx[cam_i]) / fps
                    continue

                frs = dec.get_batch_frames(1)
                if not frs:
                    if not self._loop_sources:
                        if self._is_live[cam_i] and self._max_rtsp_reconnects > 0:
                            self._schedule_live_reconnect(cam_i)
                        else:
                            self._mark_eos(cam_i)
                            eos_snapshot.add(cam_i)
                        frames[cid] = None
                        clip_t[cid] = float(self._cam_frame_idx[cam_i]) / fps
                        continue
                    self._cam_frame_idx[cam_i] = 0
                    try:
                        dec.reconfigure_decoder(uri, start_frame=0)
                        frs = dec.get_batch_frames(1)
                    except Exception:
                        frs = []
                    if not frs:
                        with contextlib.suppress(Exception):
                            dec.end()
                        try:
                            dec = self._open_decoder(uri)
                            self._decoders[cam_i] = dec
                            frs = dec.get_batch_frames(1)
                        except Exception as exc:
                            self._logger.warning(
                                "nvdec_reopen_failed",
                                cam_id=cid,
                                context={"error": str(exc)},
                            )
                            self._decoders[cam_i] = None
                            frs = []
                    if not frs:
                        with self._reconnect_lock:
                            self._eos_cams.add(cam_i)
                        eos_snapshot.add(cam_i)
                        frames[cid] = None
                        clip_t[cid] = float(self._cam_frame_idx[cam_i]) / fps
                        continue

                decoded_any = True
                if clone_cids is not None and cid not in clone_cids:
                    frames[cid] = None
                else:
                    raw_t = torch.from_dlpack(frs[0])
                    frame = self._copy_frame_to_slot(raw_t, cam_i, slot_buf)
                    if slot_buf is not None and raw_t.ndim == 2:
                        self._pin_slot(slot, frame)
                    frames[cid] = frame

                cam_fi = self._cam_frame_idx[cam_i]
                self._cam_frame_idx[cam_i] = cam_fi + 1
                clip_t[cid] = float(cam_fi) / fps

            if decoded_any:
                # Per-slot CUDA event eliminates prefetch races across queued batches.
                slot_event.record(self._decode_stream)
                self._ready_event = slot_event
                self._has_ready_event = True
                self._last_slot_idx = slot

        if not decoded_any:
            with self._reconnect_lock:
                all_eos = len(self._eos_cams) >= n_cams and not self._pending_decoders
            if all_eos:
                return None
        return frames, clip_t

    def __enter__(self) -> ZeroCopyNvdecMultiSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop all NVDEC ThreadedDecoder workers and background reconnect threads cleanly."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        with self._reconnect_lock:
            threads = list(self._reconnect_threads.values())
            self._reconnect_threads.clear()
        for t in threads:
            if t.is_alive():
                t.join(timeout=2.0)
        with self._reconnect_lock:
            for dec in self._pending_decoders.values():
                if dec is not None:
                    with contextlib.suppress(Exception):
                        dec.end()
            self._pending_decoders.clear()
        for dec in self._decoders:
            if dec is not None:
                with contextlib.suppress(Exception):
                    dec.end()
        self._decoders.clear()
        self._ring_nv12.clear()
        self._slot_refs.clear()
        self._slot_events.clear()
        self._has_ready_event = False
        self._last_slot_idx = None
        self._decode_stream = None
