"""Lock-free POSIX SharedMemory double-buffered latest-slot IPC transport."""

from __future__ import annotations

import contextlib
import json
import struct
import time
from collections.abc import Buffer, Mapping
from multiprocessing.shared_memory import SharedMemory
from types import TracebackType
from typing import Any, Self

import numpy as np

_orjson: Any = None
try:
    import orjson as _orjson_mod  # type: ignore[import-not-found]

    _orjson = _orjson_mod
except ImportError:
    _orjson = None

_HEAD_FORMAT = "<QIIId4x"
_META_FORMAT = "<IIId4x"
_HEAD_SIZE = struct.calcsize(_HEAD_FORMAT)  # 32 bytes
_SEQ_ONLY_FORMAT = "<Q"
_META_OFFSET = 8
_MAX_U32 = 0xFFFF_FFFF


class ShmLatestSlot:
    """Single-producer, multi-consumer lock-free double-buffered POSIX SHM latest slot."""

    def __init__(
        self,
        name: str,
        *,
        slot_bytes: int,
        create: bool = True,
    ) -> None:
        if int(slot_bytes) <= 0 or int(slot_bytes) > _MAX_U32:
            raise ValueError(f"slot_bytes must be in [1, {_MAX_U32}], got {slot_bytes}")
        self._name = str(name)
        self._slot_bytes = int(slot_bytes)
        self._create = bool(create)
        self._total_bytes = _HEAD_SIZE + 2 * self._slot_bytes
        self._seq = 0
        self._active_buf = 0
        self._closed = False

        if create:
            try:
                self._shm = SharedMemory(name=self._name, create=True, size=self._total_bytes)
            except FileExistsError:
                stale = SharedMemory(name=self._name, create=False)
                stale.close()
                stale.unlink()
                self._shm = SharedMemory(name=self._name, create=True, size=self._total_bytes)
            assert self._shm.buf is not None
            self._shm.buf[:_HEAD_SIZE] = b"\x00" * _HEAD_SIZE
        else:
            self._shm = SharedMemory(name=self._name, create=False)
            if self._shm.size < self._total_bytes:
                self._shm.close()
                raise ValueError(
                    f"Existing SHM '{self._name}' size {self._shm.size} "
                    f"< required {self._total_bytes}"
                )

    @property
    def name(self) -> str:
        return self._name

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    def _ensure_open(self) -> memoryview:
        if self._closed:
            raise RuntimeError(f"ShmLatestSlot '{self._name}' is closed")
        assert self._shm.buf is not None
        return self._shm.buf

    def current_seq(self) -> int:
        buf = self._ensure_open()
        return int(struct.unpack_from(_SEQ_ONLY_FORMAT, buf, 0)[0]) // 2

    def write_bytes(
        self,
        payload: Buffer,
        *,
        meta_len: int = 0,
        ts_sec: float | None = None,
    ) -> int:
        """Write raw payload bytes into inactive SHM buffer and atomically flip header."""
        mv = memoryview(payload)
        nbytes = int(mv.nbytes)
        if nbytes > self._slot_bytes:
            raise ValueError(f"Payload {nbytes}B exceeds slot_bytes {self._slot_bytes}B")
        if meta_len < 0 or meta_len > nbytes:
            raise ValueError(f"Invalid meta_len={meta_len} for payload {nbytes}B")

        buf = self._ensure_open()
        stamp = float(time.monotonic() if ts_sec is None else ts_sec)
        next_buf = 1 - self._active_buf
        seq_writing = self._seq + 1
        seq_done = self._seq + 2

        # Signal in-progress write, copy payload, write metadata, then publish seq_done last.
        struct.pack_into(_SEQ_ONLY_FORMAT, buf, 0, seq_writing)
        dst_off = _HEAD_SIZE + next_buf * self._slot_bytes
        buf[dst_off : dst_off + nbytes] = mv
        struct.pack_into(_META_FORMAT, buf, _META_OFFSET, next_buf, nbytes, int(meta_len), stamp)
        struct.pack_into(_SEQ_ONLY_FORMAT, buf, 0, seq_done)

        self._active_buf = next_buf
        self._seq = seq_done
        return seq_done // 2

    def read_bytes(
        self,
        *,
        after_seq: int = 0,
        max_retries: int = 8,
    ) -> tuple[int, bytes, float] | None:
        """Read latest payload if committed seq > after_seq, avoiding torn reads via seqlock."""
        buf = self._ensure_open()
        after_raw = int(after_seq) * 2
        for _ in range(max(1, int(max_retries))):
            seq1 = int(struct.unpack_from(_SEQ_ONLY_FORMAT, buf, 0)[0])
            if seq1 == 0 or seq1 <= after_raw:
                return None
            if (seq1 & 1) == 1:
                continue
            active_buf, payload_len, _meta_len, ts_sec = struct.unpack_from(
                _META_FORMAT, buf, _META_OFFSET
            )
            if active_buf not in (0, 1) or payload_len > self._slot_bytes:
                continue
            src_off = _HEAD_SIZE + active_buf * self._slot_bytes
            data = bytes(buf[src_off : src_off + payload_len])
            seq2 = int(struct.unpack_from(_SEQ_ONLY_FORMAT, buf, 0)[0])
            if seq1 == seq2:
                return seq1 // 2, data, float(ts_sec)
        return None

    def write_array(self, arr: np.ndarray, *, ts_sec: float | None = None) -> int:
        """Copy contiguous NumPy array bytes into SHM slot (zero pickle)."""
        c_arr = np.ascontiguousarray(arr)
        return self.write_bytes(c_arr.view(np.uint8).reshape(-1), ts_sec=ts_sec)

    def read_array(
        self,
        *,
        dtype: Any,
        shape: tuple[int, ...],
        after_seq: int = 0,
        max_retries: int = 8,
    ) -> tuple[int, np.ndarray, float] | None:
        """Read latest typed NumPy ndarray of expected shape from SHM slot."""
        res = self.read_bytes(after_seq=after_seq, max_retries=max_retries)
        if res is None:
            return None
        seq, raw, ts_sec = res
        dt = np.dtype(dtype)
        expected_bytes = int(np.prod(shape)) * dt.itemsize
        if len(raw) != expected_bytes:
            raise ValueError(
                f"SHM payload length {len(raw)}B != expected {expected_bytes}B "
                f"for shape={shape} dtype={dt}"
            )
        arr = np.frombuffer(raw, dtype=dt).reshape(shape).copy()
        return seq, arr, ts_sec

    def read_array_into(
        self,
        out: np.ndarray,
        *,
        after_seq: int = 0,
        max_retries: int = 8,
    ) -> tuple[int, float] | None:
        """Read latest NumPy payload directly into a preallocated contiguous writable buffer.

        If ``max_retries`` torn reads occur and ``None`` is returned, ``out`` may contain
        partially overwritten bytes from a retry attempt.
        """
        if out.dtype.hasobject:
            raise ValueError("out array must not have object dtype")
        if not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("out array must be C-contiguous and writeable")
        buf = self._ensure_open()
        after_raw = int(after_seq) * 2
        expected_bytes = int(out.nbytes)
        mv_out = memoryview(out).cast("B") if expected_bytes > 0 else None
        for _ in range(max(1, int(max_retries))):
            seq1 = int(struct.unpack_from(_SEQ_ONLY_FORMAT, buf, 0)[0])
            if seq1 == 0 or seq1 <= after_raw:
                return None
            if (seq1 & 1) == 1:
                continue
            active_buf, payload_len, _meta_len, ts_sec = struct.unpack_from(
                _META_FORMAT, buf, _META_OFFSET
            )
            if active_buf not in (0, 1) or payload_len > self._slot_bytes:
                continue
            if payload_len != expected_bytes:
                seq2_check = int(struct.unpack_from(_SEQ_ONLY_FORMAT, buf, 0)[0])
                if seq1 != seq2_check:
                    continue
                raise ValueError(
                    f"SHM payload length {payload_len}B != expected {expected_bytes}B "
                    f"for shape={out.shape} dtype={out.dtype}"
                )
            if payload_len > 0 and mv_out is not None:
                src_off = _HEAD_SIZE + active_buf * self._slot_bytes
                mv_out[:] = buf[src_off : src_off + payload_len]
            seq2 = int(struct.unpack_from(_SEQ_ONLY_FORMAT, buf, 0)[0])
            if seq1 == seq2:
                return seq1 // 2, float(ts_sec)
        return None

    def write_json(self, payload: Mapping[str, Any], *, ts_sec: float | None = None) -> int:
        """Serialize mapping as compact UTF-8 JSON into SHM slot."""
        if _orjson is not None:
            try:
                raw = _orjson.dumps(payload)
            except TypeError:
                raw = json.dumps(
                    payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
                ).encode("utf-8")
        else:
            raw = json.dumps(
                payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        return self.write_bytes(raw, ts_sec=ts_sec)

    def read_json(
        self,
        *,
        after_seq: int = 0,
        max_retries: int = 8,
    ) -> tuple[int, dict[str, Any], float] | None:
        """Read latest UTF-8 JSON mapping from SHM slot."""
        res = self.read_bytes(after_seq=after_seq, max_retries=max_retries)
        if res is None:
            return None
        seq, raw, ts_sec = res
        obj = _orjson.loads(raw) if _orjson is not None else json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in SHM slot, got {type(obj).__name__}")
        return seq, obj, ts_sec

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._shm.close()

    def unlink(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self._shm.unlink()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
        if self._create:
            self.unlink()
