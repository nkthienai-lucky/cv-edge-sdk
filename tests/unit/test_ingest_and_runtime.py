"""Unit, property, and concurrency tests for ingest and runtime primitives."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cv_edge_sdk.ingest import (
    FFmpegNvdecSource,
    MotionGate,
    MotionGateConfig,
    OpenCvVideoSource,
    probe_video_stream,
)
from cv_edge_sdk.observability import AppError, StructuredLogger
from cv_edge_sdk.runtime import LiveFrameHub, SQLiteWalConnection


def _write_synthetic_mp4(
    path: Path,
    *,
    num_frames: int = 8,
    width: int = 128,
    height: int = 96,
    fps: float = 20.0,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"VideoWriter failed to open {path}"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 20, dtype=np.uint8)
            cv2.rectangle(frame, (10 + i * 5, 20), (40 + i * 5, 60), (0, 220, 120), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_opencv_source_and_probe_synthetic_mp4(tmp_path: Path) -> None:
    mp4 = _write_synthetic_mp4(
        tmp_path / "sample.mp4", num_frames=6, width=160, height=120, fps=24.0
    )
    w, h, fps = probe_video_stream(mp4)
    assert (w, h) == (160, 120)
    assert fps == pytest.approx(24.0, abs=0.5)

    with OpenCvVideoSource(mp4, cam_id="cam01", target_size=(80, 60)) as src:
        assert src.active_kind == "opencv"
        assert (src.width, src.height) == (80, 60)
        frames = list(src)
        assert len(frames) == 6
        assert frames[0].frame_bgr.shape == (60, 80, 3)
        assert frames[0].cam_id == "cam01"
        assert frames[-1].frame_idx == 5

    with pytest.raises(AppError) as missing_exc:
        probe_video_stream("rtsp://admin:s3cr3t@127.0.0.1:19999/nonexistent")
    assert missing_exc.value.code_str == "CV_INGEST_001"
    assert "s3cr3t" not in str(missing_exc.value)


def test_ffmpeg_nvdec_cpu_fallback_and_stderr_drain(tmp_path: Path) -> None:
    mp4 = _write_synthetic_mp4(tmp_path / "nvdec_fallback.mp4", num_frames=5, width=128, height=96)
    log_buf = io.StringIO()
    logger = StructuredLogger("ingest", stream=log_buf, rate_limit_sec=0.0)

    # Use a non-existent binary to force NVDEC launch failure -> CV_INGEST_002 fallback
    with FFmpegNvdecSource(
        mp4,
        cam_id="cam_nv",
        ffmpeg_bin="/nonexistent/ffmpeg-nvdec-missing",
        logger=logger,
    ) as src:
        assert src.active_kind == "opencv_fallback"
        frames = list(src)
        assert len(frames) == 5

    records = [json.loads(line) for line in log_buf.getvalue().splitlines()]
    assert any(r["error_code"] == "CV_INGEST_002" for r in records)

    # Strict mode without fallback must raise CV_INGEST_002
    strict_src = FFmpegNvdecSource(
        mp4,
        ffmpeg_bin="/nonexistent/ffmpeg-nvdec-missing",
        allow_cpu_fallback=False,
    )
    with pytest.raises(AppError) as exc_info:
        strict_src.open()
    assert exc_info.value.code_str == "CV_INGEST_002"


def test_motion_gate_state_machine() -> None:
    gate = MotionGate(
        MotionGateConfig(
            enabled=True,
            downscale_width=64,
            downscale_height=48,
            pixel_diff_threshold=15,
            min_changed_ratio=0.05,
            hold_frames=2,
            max_skip_frames=3,
        )
    )
    static_frame = np.zeros((48, 64, 3), dtype=np.uint8)
    moving_frame = np.full((48, 64, 3), 200, dtype=np.uint8)

    d0 = gate.evaluate(static_frame)
    assert (d0.should_run_detector, d0.reason) == (True, "warmup")
    assert gate.evaluate(static_frame).reason == "hysteresis_hold"
    assert gate.evaluate(static_frame).reason == "hysteresis_hold"

    # Next 3 static frames skip; 4th triggers periodic_refresh
    for expected_streak in (1, 2, 3):
        dec = gate.evaluate(static_frame)
        assert dec.should_run_detector is False
        assert dec.reason == "static_skip"
        assert dec.skipped_streak == expected_streak

    refresh = gate.evaluate(static_frame)
    assert (refresh.should_run_detector, refresh.reason) == (True, "periodic_refresh")

    motion = gate.evaluate(moving_frame)
    assert (motion.should_run_detector, motion.reason) == (True, "motion")
    assert gate.evaluate(moving_frame).reason == "hysteresis_hold"


@given(
    hold=st.integers(min_value=0, max_value=4),
    max_skip=st.integers(min_value=1, max_value=5),
    n_static=st.integers(min_value=1, max_value=20),
)
@settings(max_examples=30)
def test_motion_gate_invariants_property(hold: int, max_skip: int, n_static: int) -> None:
    gate = MotionGate(
        MotionGateConfig(
            enabled=True,
            downscale_width=32,
            downscale_height=24,
            hold_frames=hold,
            max_skip_frames=max_skip,
        )
    )
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    first = gate.evaluate(frame)
    assert first.should_run_detector and first.reason == "warmup"

    for _ in range(n_static):
        dec = gate.evaluate(frame)
        assert dec.skipped_streak <= max_skip
        if dec.reason == "static_skip":
            assert not dec.should_run_detector
        else:
            assert dec.should_run_detector


def test_sqlite_wal_memory_and_multithread_stress(tmp_path: Path) -> None:
    with SQLiteWalConnection(":memory:") as mem_db:
        mem_db.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v INT)")
        with mem_db.transaction():
            mem_db.execute("INSERT INTO kv VALUES (?, ?)", ("a", 1))
        assert mem_db.fetchone("SELECT v FROM kv WHERE k = ?", ("a",)) == (1,)

    db_file = tmp_path / "nested" / "state.db"
    with SQLiteWalConnection(db_file) as wal_db:
        assert wal_db.query_journal_mode() == "wal"
        wal_db.execute(
            "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, worker INT, seq INT)"
        )

        with pytest.raises(RuntimeError), wal_db.transaction():
            wal_db.execute("INSERT INTO events (worker, seq) VALUES (?, ?)", (99, 0))
            raise RuntimeError("abort tx")
        assert wal_db.fetchone("SELECT COUNT(*) FROM events") == (0,)

        def writer(wid: int) -> None:
            for seq in range(40):
                with wal_db.transaction():
                    wal_db.execute("INSERT INTO events (worker, seq) VALUES (?, ?)", (wid, seq))

        threads = [threading.Thread(target=writer, args=(w,)) for w in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert wal_db.fetchone("SELECT COUNT(*) FROM events") == (240,)


def test_sqlite_wal_row_factory_and_connection_lock(tmp_path: Path) -> None:
    import sqlite3

    db_file = tmp_path / "rows.db"
    with SQLiteWalConnection(db_file, row_factory=sqlite3.Row) as wal_db:
        assert isinstance(wal_db.connection, sqlite3.Connection)
        with wal_db.lock:
            wal_db.execute("CREATE TABLE items (id INT PRIMARY KEY, name TEXT)")
            wal_db.execute("INSERT INTO items VALUES (?, ?)", (7, "cam-a"))
            row = wal_db.execute("SELECT id, name FROM items WHERE id = ?", (7,)).fetchone()
            rows = wal_db.fetchall("SELECT id, name FROM items WHERE id = ?", (7,))
        assert isinstance(row, sqlite3.Row)
        assert row["id"] == 7
        assert row["name"] == "cam-a"
        assert isinstance(rows[0], sqlite3.Row)
        assert rows[0]["name"] == "cam-a"


def test_live_frame_hub_pubsub_and_wait() -> None:
    hub = LiveFrameHub()
    assert hub.snapshot() == (0, None)

    received: list[tuple[int, bytes | None]] = []

    def consumer() -> None:
        received.append(hub.wait_for_jpeg(0, timeout_sec=1.0))

    th = threading.Thread(target=consumer)
    th.start()
    seq = hub.publish({"cam_id": "cam01", "fps": 25.0}, jpeg_bytes=b"\xff\xd8\xff\xd9")
    th.join(timeout=2.0)

    assert seq == 1
    assert received == [(1, b"\xff\xd8\xff\xd9")]
    s_with, payload_with = hub.snapshot(include_frame=True)
    s_no, payload_no = hub.snapshot(include_frame=False)
    assert s_with == s_no == 1
    assert payload_with is not None and "jpeg_b64" in payload_with
    assert payload_no is not None and "jpeg_b64" not in payload_no
