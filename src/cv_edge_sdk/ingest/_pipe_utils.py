"""Shared non-blocking stderr drain and readinto pipe helpers for FFmpeg sources."""

from __future__ import annotations

import subprocess
import threading
from collections import deque
from typing import IO

from cv_edge_sdk.observability.logging import scrub_secrets


def drain_stderr(pipe: IO[bytes] | None, tail: deque[str]) -> None:
    """Drain subprocess stderr into bounded deque without blocking stdout."""
    if pipe is None:
        return
    try:
        for raw_line in iter(pipe.readline, b""):
            text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            tail.append(str(scrub_secrets(text)))
    except ValueError:
        pass


def read_exact_into(stdout: IO[bytes] | None, buf: bytearray, frame_bytes: int) -> bool:
    """Read exactly ``frame_bytes`` from ``stdout`` directly into pre-allocated ``buf``."""
    if stdout is None or frame_bytes <= 0 or len(buf) != frame_bytes:
        return False
    readinto = getattr(stdout, "readinto", None)
    if callable(readinto):
        mv = memoryview(buf)
        offset = 0
        while offset < frame_bytes:
            n = readinto(mv[offset:])
            if n is None:
                continue
            if not n:
                return False
            offset += int(n)
        return True

    chunks: list[bytes] = []
    remaining = frame_bytes
    while remaining > 0:
        chunk = stdout.read(remaining)
        if not chunk:
            return False
        chunks.append(chunk)
        remaining -= len(chunk)
    buf[:] = b"".join(chunks)
    return True


def cleanup_subprocess(
    proc: subprocess.Popen[bytes] | None,
    stderr_thread: threading.Thread | None,
) -> None:
    """Terminate FFmpeg child process, close pipes, and join stderr drainer thread."""
    if proc is not None:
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
    if stderr_thread is not None:
        stderr_thread.join(timeout=1.0)
