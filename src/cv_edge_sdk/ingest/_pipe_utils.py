"""Shared non-blocking stderr drain and readinto pipe helpers for FFmpeg sources."""

from __future__ import annotations

import re
import subprocess
import threading
from collections import deque
from collections.abc import Iterable, Sequence
from typing import IO, Any

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.observability.logging import scrub_secrets

_URL_RE = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://\S+")
_HOST_PORT_RE = re.compile(r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::\d+)?")


def describe_source_uri(uri: str) -> str:
    """Return ``uri`` in a form safe for errors and logs.

    Network URIs are reduced to ``scheme://host[:port]``: userinfo, path and query can all
    carry credentials (passwords, stream keys, SRT passphrases). If the host cannot be told
    apart from credentials with certainty, only the scheme is kept.
    """
    scheme, sep, rest = uri.partition("://")
    if not sep:
        return str(scrub_secrets(uri))
    authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    if "@" in rest:
        if rest.count("@") != 1 or "@" not in authority:
            return f"{scheme}://<redacted>"
        authority = authority.rsplit("@", 1)[1]
    if not _HOST_PORT_RE.fullmatch(authority):
        return f"{scheme}://<redacted>"
    return f"{scheme}://{authority}"


def format_stderr_tail(tail: Iterable[str]) -> str:
    """Join drained stderr lines for an error or log, dropping any URL FFmpeg printed."""
    return _URL_RE.sub("<url>", str(scrub_secrets("; ".join(tail))))


def drain_stderr(pipe: IO[bytes] | None, tail: deque[str], input_uris: Sequence[str] = ()) -> None:
    """Drain subprocess stderr into bounded deque without blocking stdout.

    ``input_uris`` are replaced with ``<input>`` before scrubbing: scrubbing rewrites parts of
    a URI, after which it could no longer be matched and its other secrets would survive.
    """
    if pipe is None:
        return
    inputs = sorted({u for u in input_uris if u}, key=len, reverse=True)
    try:
        for raw_line in iter(pipe.readline, b""):
            text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            for uri in inputs:
                text = text.replace(uri, "<input>")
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


def decoder_exit_error(
    proc: subprocess.Popen[bytes],
    stderr_thread: threading.Thread | None,
    tail: deque[str],
    *,
    label: str,
    details: dict[str, Any],
    registry: ErrorRegistry | None,
    exit_timeout: float = 5.0,
) -> AppError | None:
    """Return ``CV_INGEST_002`` if a child whose stdout hit EOF exited abnormally, else ``None``.

    Must run before ``cleanup_subprocess``: cleanup terminates a child that is still shutting
    down (replacing its real exit status with ours) and closes stderr under the drainer.

    FFmpeg handles SIGINT and SIGTERM itself and exits with status 255. A child stopped from
    outside, including by Ctrl-C or any other signal sent to the whole process group, is
    therefore reported as ``CV_INGEST_002`` (``exit=255``) unless the source's ``close()``
    was called first. 255 is deliberately not treated as clean: FFmpeg also uses it for
    real failures. Applications that shut down on a signal should call ``close()`` or
    ignore this error while stopping.
    """
    try:
        rc = proc.wait(timeout=exit_timeout)
    except subprocess.TimeoutExpired:
        return None
    if rc == 0:
        return None
    if stderr_thread is not None:
        stderr_thread.join(timeout=1.0)
    return AppError(
        "CV_INGEST_002",
        f"{label} terminated mid-stream (exit={rc}): {format_stderr_tail(tail)}",
        details={**details, "exit_code": rc},
        registry=registry,
    )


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
