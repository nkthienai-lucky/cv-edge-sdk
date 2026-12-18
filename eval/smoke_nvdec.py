"""Real-GPU smoke test for the NVDEC ingest paths (not run in CI: needs a CUDA GPU + NVDEC).

Exercises, against real video files and the real decoder:

* ``ZeroCopyNvdecMultiSource`` (PyNvVideoCodec) - frame count / shape / colour vs an OpenCV CPU
  decode, decode fps + VRAM for 1 and 4 concurrent streams, the ``max_ring_slots``
  (``CV_VRAM_001``) limit, and ``GpuMotionGate`` on real NV12 frames.
* ``FFmpegNvdecSource`` (FFmpeg ``-hwaccel cuda``) - frame count vs OpenCV and the
  ``CV_INGEST_002`` path when the FFmpeg child dies mid-stream.
* Failure paths (truncated / corrupt / garbage / missing files) in a subprocess with a timeout,
  plus a VRAM-leak check over repeated open/close cycles.

Usage::

    uv run --extra gpu python eval/smoke_nvdec.py --videos DIR_WITH_MP4S --out result.json

The module imports only stdlib + numpy at import time so unit tests can load its helpers on
CPU-only machines. Videos are only read; derived corrupt/transcoded copies go to a temp dir.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Mean |RGB diff| allowed between the Triton NV12->RGB kernel (with the range resolved by
# ``color_range="auto"``) and OpenCV's decode of the same file: measured 0.47 limited-range,
# 0.12-0.15 full-range (``yuvj420p``); the GPU 1080p -> 832x480 resize case is checked with 3.0.
COLOUR_TOL_LIMITED = 1.5
FAILURE_CASE_TIMEOUT_SEC = 90.0


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute per-element difference of two same-shaped uint8 images."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def percentile_summary(values: list[float]) -> dict[str, float]:
    """``mean/max`` summary of a non-empty list (empty -> zeros)."""
    if not values:
        return {"mean": 0.0, "max": 0.0}
    return {"mean": float(np.mean(values)), "max": float(np.max(values))}


def _gpu_used_mb() -> int:
    from cv_edge_sdk.runtime.nvml_probe import NvmlGpuProbe

    return NvmlGpuProbe(0).used_vram_mb()


def _gpu_idle() -> bool:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return out == ""


def _cv2_decode(path: str) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(path)
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    finally:
        cap.release()
    return frames


def classify_range(pix_fmt: str, color_range: str) -> str:
    """``full`` | ``limited`` | ``unknown`` from ffprobe ``pix_fmt`` / ``color_range`` fields."""
    if color_range == "pc" or pix_fmt.startswith("yuvj"):
        return "full"
    if color_range == "tv" or pix_fmt:
        # pix_fmt present with no range tag: ffmpeg treats plain yuv420p as limited.
        return "limited"
    return "unknown"


def _ffprobe_range(path: str) -> str:
    if shutil.which("ffprobe") is None:
        return "unknown"
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt,color_range",
            "-of",
            "default=noprint_wrappers=1",
            path,
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    fields = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    return classify_range(fields.get("pix_fmt", "").strip(), fields.get("color_range", "").strip())


def check_correctness(
    video: str, target_wh: tuple[int, int] | None = None, tol: float = COLOUR_TOL_LIMITED
) -> dict[str, Any]:
    """Decode ``video`` with ZeroCopyNvdecMultiSource and compare against OpenCV CPU decode.

    With ``target_wh`` the GPU path resizes NV12 on the device (``nv12_resize_gpu``) and the
    reference is the OpenCV frame resized with ``cv2.INTER_AREA`` to the same size.
    """
    import torch

    from cv_edge_sdk.inference.nv12_triton import nv12_to_rgb_chw
    from cv_edge_sdk.ingest import ZeroCopyNvdecMultiSource

    ref = _cv2_decode(video)
    h, w = ref[0].shape[:2]
    if target_wh is not None:
        import cv2 as _cv2

        w, h = target_wh
        ref = [_cv2.resize(fr, (w, h), interpolation=_cv2.INTER_AREA) for fr in ref]
    diffs: list[float] = []
    same_bytes: list[float] = []
    n = 0
    shape_ok = True
    import cv2

    limited_default: list[float] = []
    with ZeroCopyNvdecMultiSource(
        [("c0", video)], target_width=w, target_height=h, color_range="auto"
    ) as src:
        resolved = src.color_range_by_cam["c0"]
        full = src.full_range_by_cam["c0"]
        while True:
            res = src.read_batch()
            if res is None or res[0]["c0"] is None:
                break
            frame = res[0]["c0"]
            # The slot is filled on the decode stream; order our default-stream reads after it.
            torch.cuda.current_stream().wait_event(src.last_ready_event)
            shape_ok &= (
                tuple(frame.shape) == ((h * 3) // 2, w) and str(frame.dtype) == "torch.uint8"
            )
            rgb = nv12_to_rgb_chw(frame, scale=1.0, dtype=torch.uint8, full_range=full)
            bgr = rgb.permute(1, 2, 0).flip(-1).cpu().numpy()
            if n < len(ref):
                diffs.append(mean_abs_diff(bgr, ref[n]))
                # Control: what the pre-color_range behaviour (always limited) would give.
                rgb_lim = nv12_to_rgb_chw(frame, scale=1.0, dtype=torch.uint8, full_range=False)
                bgr_lim = rgb_lim.permute(1, 2, 0).flip(-1).cpu().numpy()
                limited_default.append(mean_abs_diff(bgr_lim, ref[n]))
                if not full:
                    host = cv2.cvtColor(frame.cpu().numpy(), cv2.COLOR_YUV2BGR_NV12)
                    same_bytes.append(mean_abs_diff(bgr, host))
            n += 1
    rng = _ffprobe_range(video)
    # ``color_range="auto"`` must agree with the independent ffprobe classification here, and
    # the picture must then match OpenCV's own decode of the same file.
    colour_ok = rng in ("full", "limited") and resolved == rng
    colour_ok = colour_ok and percentile_summary(diffs)["mean"] <= tol
    finding = None
    if rng == "unknown":
        finding = "RANGE_UNKNOWN_COLOUR_NOT_VERIFIED"
    elif resolved != rng:
        finding = "AUTO_RANGE_DISAGREES_WITH_FFPROBE"
    elif not colour_ok:
        finding = "COLOUR_DIFF_ABOVE_TOLERANCE"
    return {
        "video": Path(video).name,
        "target_wh": [w, h],
        "range": rng,
        "color_range_resolved": resolved,
        "mean_abs_diff_if_limited_matrix_forced": percentile_summary(limited_default),
        "cv2_frames": len(ref),
        "nvdec_frames": n,
        "frame_count_equal": n == len(ref),
        "shape_ok": bool(shape_ok),
        "mean_abs_diff_vs_cv2": percentile_summary(diffs),
        "mean_abs_diff_vs_cv2_nv12_same_bytes": percentile_summary(same_bytes),
        "colour_ok": bool(colour_ok),
        "colour_finding": finding,
        "ok": bool(n == len(ref) and shape_ok and colour_ok),
    }


def bench_kernels(iters: int = 300) -> dict[str, Any]:
    """ms/call of the NV12->RGB entry points on 4 stacked 480p frames, limited vs full range."""
    import inspect

    import torch

    from cv_edge_sdk.inference import nv12_triton as nv

    has_flag = "full_range" in inspect.signature(nv.nv12_batch_to_rgb_scaled).parameters
    frames = torch.randint(0, 256, (4, 720, 854), dtype=torch.uint8, device="cuda")
    out = torch.empty((4, 3, 480, 854), dtype=torch.float16, device="cuda")
    lb = torch.empty((4, 3, 640, 640), dtype=torch.float16, device="cuda")
    res: dict[str, Any] = {"iters": iters, "full_range_flag_available": has_flag}
    modes = [("limited", {})] + ([("full", {"full_range": True})] if has_flag else [])
    for mode, kw in modes:
        for name, fn in (
            ("batch_to_rgb_scaled", lambda kw=kw: nv.nv12_batch_to_rgb_scaled(frames, out, **kw)),
            (
                "letterbox_640",
                lambda kw=kw: nv.nv12_batch_letterbox_chw(frames, 640, 640, out=lb, **kw),
            ),
        ):
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            res[f"{name}_{mode}_ms"] = round((time.perf_counter() - t0) / iters * 1000, 4)
    return res


def bench_zero_copy(
    videos: list[str], n_streams: int, batches: int, target_wh: tuple[int, int] = (854, 480)
) -> dict[str, Any]:
    """Decode-only throughput + VRAM for ``n_streams`` looped streams."""
    import torch

    from cv_edge_sdk.ingest import ZeroCopyNvdecMultiSource

    streams = [(f"c{i}", videos[i % len(videos)]) for i in range(n_streams)]
    torch.cuda.synchronize()
    base_mb = _gpu_used_mb()
    peak_mb = base_mb
    none_frames = 0
    with ZeroCopyNvdecMultiSource(
        streams, target_width=target_wh[0], target_height=target_wh[1], loop_sources=True
    ) as src:
        for _ in range(20):  # warmup
            src.read_batch()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(batches):
            res = src.read_batch()
            if res is None:
                break
            none_frames += sum(1 for v in res[0].values() if v is None)
            if i % 50 == 0:
                peak_mb = max(peak_mb, _gpu_used_mb())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mb = max(peak_mb, _gpu_used_mb())
    return {
        "streams": n_streams,
        "target_wh": list(target_wh),
        "batches": batches,
        "wall_sec": round(dt, 3),
        "batches_per_sec": round(batches / dt, 1),
        "decode_fps_total": round(batches * n_streams / dt, 1),
        "decode_fps_per_stream": round(batches / dt, 1),
        "none_frames": none_frames,
        "vram_baseline_mb": base_mb,
        "vram_peak_mb": peak_mb,
        "vram_delta_mb": peak_mb - base_mb,
    }


def bench_motion_gate(videos: list[str], batches: int) -> dict[str, Any]:
    """Decode 2 streams, run GpuMotionGate on the NV12 batch; also a frozen-frame sanity check."""
    import torch

    from cv_edge_sdk.ingest import GpuMotionGate, MotionGateConfig, ZeroCopyNvdecMultiSource

    streams = [("a", videos[0]), ("b", videos[1 % len(videos)])]
    gate = GpuMotionGate(2, MotionGateConfig(hold_frames=0, max_skip_frames=1000))
    run_flags: list[bool] = []
    with ZeroCopyNvdecMultiSource(
        streams, target_width=854, target_height=480, loop_sources=True
    ) as src:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(batches):
            res = src.read_batch()
            assert res is not None
            packed = src.last_packed_nv12
            decisions = gate.evaluate_batch(packed, ready_event=src.last_ready_event)
            run_flags.extend(d.should_run_detector for d in decisions)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        # Frozen input: the same packed frame repeated must end up as static_skip.
        frozen = src.last_packed_nv12
        assert frozen is not None
        gate.reset()
        reasons = [gate.evaluate_batch(frozen)[0].reason for _ in range(6)]
    return {
        "batches": batches,
        "wall_sec": round(dt, 3),
        "detector_run_ratio_real_video": round(sum(run_flags) / max(1, len(run_flags)), 3),
        "frozen_frame_reasons": reasons,
        "frozen_ends_static_skip": reasons[-1] == "static_skip",
        "ok": reasons[-1] == "static_skip",
    }


def check_ring_limit(video: str) -> dict[str, Any]:
    """``max_ring_slots`` -> ``CV_VRAM_001`` before decoding; recovers once a batch is released."""
    import torch

    from cv_edge_sdk.ingest import ZeroCopyNvdecMultiSource
    from cv_edge_sdk.observability import AppError

    out: dict[str, Any] = {}
    torch.cuda.synchronize()
    base = _gpu_used_mb()
    with ZeroCopyNvdecMultiSource(
        [("c0", video)],
        target_width=854,
        target_height=480,
        ring_slots=2,
        max_ring_slots=3,
    ) as src:
        held = [src.read_batch() for _ in range(3)]
        torch.cuda.synchronize()  # decode-stream copies must be done before checksumming
        sums = [int(b[0]["c0"].to(torch.int64).sum().item()) for b in held if b is not None]
        code = None
        try:
            src.read_batch()
        except AppError as exc:
            code = exc.code_str
        out["raises_cv_vram_001_when_all_pinned"] = code == "CV_VRAM_001"
        sums_after = [int(b[0]["c0"].to(torch.int64).sum().item()) for b in held if b is not None]
        out["held_pixels_unchanged"] = sums == sums_after
        held.pop(0)
        gc.collect()
        res = src.read_batch()
        out["recovers_after_release"] = res is not None and res[0]["c0"] is not None
        out["resumes_at_frame_index_3"] = res is not None and abs(res[1]["c0"] - 3 / 24.0) < 1e-6
    # Default cap = ring_slots + num_cams + 8 -> a consumer that never releases is cut off there.
    with ZeroCopyNvdecMultiSource(
        [("c0", video)], target_width=854, target_height=480, loop_sources=True
    ) as src2:
        keep = []
        n_ok = 0
        for _ in range(64):
            try:
                r = src2.read_batch()
            except AppError:
                break
            keep.append(r)
            n_ok += 1
        out["default_cap_batches_before_cv_vram_001"] = n_ok
        out["default_cap_expected"] = 3 + 1 + 8
        keep.clear()
    del held
    gc.collect()
    torch.cuda.empty_cache()
    out["vram_after_close_delta_mb"] = _gpu_used_mb() - base
    out["ok"] = bool(
        out["raises_cv_vram_001_when_all_pinned"]
        and out["held_pixels_unchanged"]
        and out["recovers_after_release"]
        and out["resumes_at_frame_index_3"]
        and out["default_cap_batches_before_cv_vram_001"] == out["default_cap_expected"]
    )
    return out


def _ffmpeg_nv12_colour(video: str) -> dict[str, Any]:
    """FFmpeg NVDEC ``output_pix_fmt="nv12"``: BGR frames and raw NV12 + kernel match OpenCV."""
    import torch

    from cv_edge_sdk.inference.nv12_triton import nv12_to_rgb_chw
    from cv_edge_sdk.ingest import FFmpegNvdecSource

    ref = _cv2_decode(video)[0]
    with FFmpegNvdecSource(
        video, output_pix_fmt="nv12", color_range="auto", allow_cpu_fallback=False
    ) as src:
        bgr = src.read()
        full = src.full_range
    with FFmpegNvdecSource(
        video, output_pix_fmt="nv12", color_range="auto", allow_cpu_fallback=False
    ) as src2:
        got = src2.read_nv12_bytes()
        assert got is not None
        nv12 = torch.from_numpy(got[1]).cuda()
        rgb = nv12_to_rgb_chw(nv12, scale=1.0, dtype=torch.uint8, full_range=src2.full_range)
        raw_bgr = rgb.permute(1, 2, 0).flip(-1).cpu().numpy()
    assert bgr is not None
    d_read = mean_abs_diff(bgr.frame_bgr, ref)
    d_raw = mean_abs_diff(raw_bgr, ref)
    return {
        "nv12_source_full_range": bool(full),
        "nv12_read_bgr_mean_abs_diff": round(d_read, 3),
        "nv12_raw_plus_kernel_mean_abs_diff": round(d_raw, 3),
        "nv12_colour_ok": bool(d_read <= COLOUR_TOL_LIMITED and d_raw <= COLOUR_TOL_LIMITED),
    }


def check_ffmpeg_nvdec(video: str) -> dict[str, Any]:
    """``FFmpegNvdecSource`` frame count vs OpenCV, throughput, and the mid-stream-kill path."""
    import signal

    from cv_edge_sdk.ingest import FFmpegNvdecSource
    from cv_edge_sdk.observability import AppError

    ref_n = len(_cv2_decode(video))
    t0 = time.perf_counter()
    with FFmpegNvdecSource(video, allow_cpu_fallback=False) as src:
        kind = src.active_kind
        n = sum(1 for _ in src)
    dt = time.perf_counter() - t0
    out: dict[str, Any] = {
        "active_kind": kind,
        "frames": n,
        "cv2_frames": ref_n,
        "frame_count_equal": n == ref_n,
        "fps_incl_startup": round(n / dt, 1),
    }
    # Kill FFmpeg after 3 frames -> must surface CV_INGEST_002, not look like a clean EOF.
    code: str | None = None
    got = 0
    t0 = time.perf_counter()
    src2 = FFmpegNvdecSource(video, allow_cpu_fallback=False)
    src2.open()
    try:
        for _ in range(3):
            if src2.read() is not None:
                got += 1
        proc = src2._proc
        assert proc is not None
        os.kill(proc.pid, signal.SIGKILL)
        try:
            while src2.read() is not None:
                got += 1
        except AppError as exc:
            code = exc.code_str
    finally:
        src2.close()
    out["kill_midstream_error_code"] = code
    out["kill_midstream_frames_before_error"] = got
    out["kill_midstream_sec"] = round(time.perf_counter() - t0, 2)
    out.update(_ffmpeg_nv12_colour(video))
    leftovers = subprocess.run(
        ["pgrep", "-f", f"ffmpeg.*{Path(video).name}"], capture_output=True, text=True, check=False
    ).stdout.split()
    out["leftover_ffmpeg_procs"] = len(leftovers)
    out["ok"] = bool(
        kind == "ffmpeg_nvdec"
        and n == ref_n
        and out["nv12_colour_ok"]
        and code is not None
        and "CV_INGEST_002" in str(code)
        and not leftovers
    )
    return out


def _make_broken_files(video: str, tmp: Path) -> dict[str, Path]:
    """Derive truncated / corrupt / garbage copies of ``video`` (original untouched)."""
    data = Path(video).read_bytes()
    faststart = tmp / "faststart.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(faststart),
        ],
        check=True,
    )
    fs = faststart.read_bytes()
    rng = np.random.default_rng(1)
    corrupt = bytearray(fs)
    lo, hi = len(fs) // 3, len(fs) // 3 + 30000
    corrupt[lo:hi] = rng.integers(0, 256, hi - lo, dtype=np.uint8).tobytes()
    files = {
        "truncated_no_moov": data[: len(data) // 3],
        "truncated_faststart_half": fs[: len(fs) // 2],
        "corrupt_middle": bytes(corrupt),
        "garbage": rng.integers(0, 256, 100_000, dtype=np.uint8).tobytes(),
    }
    out: dict[str, Path] = {}
    for name, blob in files.items():
        p = tmp / f"{name}.mp4"
        p.write_bytes(blob)
        out[name] = p
    out["missing_file"] = tmp / "does_not_exist.mp4"
    return out


class _RecordingLogger:
    """Collects warning events so the child can report which ones the source emitted."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def warning(self, msg: str, **_kw: Any) -> bool:
        self.events.append(msg)
        return True


def _failure_case_child(path: str) -> None:
    """Subprocess body: open + drain ZeroCopyNvdecMultiSource, print one JSON line."""
    from cv_edge_sdk.ingest import ZeroCopyNvdecMultiSource
    from cv_edge_sdk.observability import AppError

    log = _RecordingLogger()
    res: dict[str, Any] = {"init": "ok", "frames": 0, "error": None, "early_eos_warned": False}
    try:
        src = ZeroCopyNvdecMultiSource(
            [("c0", path)],
            target_width=854,
            target_height=480,
            logger=log,  # type: ignore[arg-type]
        )
    except AppError as exc:
        res.update(init="raised", error=f"AppError:{exc.code_str}")
        print("RESULT " + json.dumps(res))
        return
    except Exception as exc:
        res.update(init="raised", error=f"{type(exc).__name__} (not AppError)")
        print("RESULT " + json.dumps(res))
        return
    try:
        while True:
            r = src.read_batch()
            if r is None or r[0]["c0"] is None:
                break
            res["frames"] += 1
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
    finally:
        src.close()
    res["early_eos_warned"] = "nvdec_early_eos" in log.events
    print("RESULT " + json.dumps(res))


def check_failure_paths(video: str, expected_frames: int) -> dict[str, Any]:
    """Run each broken input in a subprocess with a timeout; verify VRAM returns to baseline."""
    results: dict[str, Any] = {}
    base = _gpu_used_mb()
    with tempfile.TemporaryDirectory(prefix="cv_edge_smoke_") as td:
        files = _make_broken_files(video, Path(td))
        for name, path in files.items():
            t0 = time.perf_counter()
            try:
                cp = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--_failure-case", str(path)],
                    capture_output=True,
                    text=True,
                    timeout=FAILURE_CASE_TIMEOUT_SEC,
                    check=False,
                )
                line = next((ln for ln in cp.stdout.splitlines() if ln.startswith("RESULT ")), None)
                case: dict[str, Any] = json.loads(line[7:]) if line else {"error": "no result"}
                case["exit_code"] = cp.returncode
            except subprocess.TimeoutExpired:
                case = {"error": "HANG (timeout)", "hang": True}
            case["sec"] = round(time.perf_counter() - t0, 2)
            case["expected_frames_if_complete"] = expected_frames
            results[name] = case
    time.sleep(0.5)
    results["vram_after_all_failures_delta_mb"] = _gpu_used_mb() - base
    results["any_hang"] = any(isinstance(v, dict) and v.get("hang") for v in results.values())
    unopenable = ("truncated_no_moov", "garbage", "missing_file")
    results["unopenable_raise_cv_ingest_001"] = all(
        results[k].get("error") == "AppError:CV_INGEST_001" for k in unopenable
    )
    partial = ("truncated_faststart_half", "corrupt_middle")
    results["partial_streams_warn_early_eos"] = all(
        results[k].get("early_eos_warned") and results[k]["frames"] < expected_frames
        for k in partial
    )
    results["ok"] = bool(
        not results["any_hang"]
        and abs(results["vram_after_all_failures_delta_mb"]) <= 8
        and results["unopenable_raise_cv_ingest_001"]
        and results["partial_streams_warn_early_eos"]
    )
    return results


def check_leak(video: str, cycles: int = 20) -> dict[str, Any]:
    """Open/read/close ``cycles`` times in-process; VRAM must return to baseline."""
    import torch

    from cv_edge_sdk.ingest import ZeroCopyNvdecMultiSource

    with ZeroCopyNvdecMultiSource([("c0", video)], target_width=854, target_height=480) as warm:
        warm.read_batch()  # primes CUDA/NVDEC context so baseline includes it
    gc.collect()
    torch.cuda.empty_cache()
    base = _gpu_used_mb()
    samples: list[int] = []
    for _ in range(cycles):
        with ZeroCopyNvdecMultiSource(
            [("c0", video), ("c1", video)], target_width=854, target_height=480
        ) as src:
            for _ in range(5):
                src.read_batch()
        gc.collect()
        torch.cuda.empty_cache()
        samples.append(_gpu_used_mb() - base)
    return {
        "cycles": cycles,
        "baseline_mb": base,
        "delta_mb_after_each_cycle_first5": samples[:5],
        "delta_mb_final": samples[-1],
        "ok": bool(samples[-1] <= 16),
    }


def _transcode_limited(video: str, tmp: Path) -> str:
    out = tmp / "limited_range.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-vf",
            "scale=in_range=full:out_range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-color_range",
            "tv",
            str(out),
        ],
        check=True,
    )
    return str(out)


def _transcode_1080p(video: str, tmp: Path) -> str:
    out = tmp / "fhd.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-vf",
            "scale=1920:1080:in_range=full:out_range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-color_range",
            "tv",
            str(out),
        ],
        check=True,
    )
    return str(out)


def run_all(videos_dir: Path, batches: int) -> dict[str, Any]:
    import torch

    import cv_edge_sdk

    vids = sorted(str(p) for p in videos_dir.glob("*.mp4"))
    if len(vids) < 2:
        raise SystemExit(f"need >=2 .mp4 files in {videos_dir}")
    repo = Path(__file__).resolve().parents[1]

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=False
        ).stdout.strip()

    report: dict[str, Any] = {
        "git_sha": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "cv_edge_sdk": getattr(cv_edge_sdk, "__version__", "unknown"),
        "gpu_idle_at_start": _gpu_idle(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "platform": platform.platform(),
    }
    import PyNvVideoCodec

    report["PyNvVideoCodec"] = getattr(PyNvVideoCodec, "__version__", "3.x")
    with tempfile.TemporaryDirectory(prefix="cv_edge_smoke_tv_") as td:
        correctness = [check_correctness(v) for v in vids]
        correctness.append(check_correctness(_transcode_limited(vids[0], Path(td))))
        correctness[-1]["video"] = f"{Path(vids[0]).name} (transcoded to limited range)"
        fhd = _transcode_1080p(vids[0], Path(td))
        resize = check_correctness(fhd, target_wh=(832, 480), tol=3.0)
        resize["video"] = (
            f"{Path(vids[0]).name} (transcoded 1920x1080 -> NVDEC -> GPU resize 832x480)"
        )
        correctness.append(resize)
        report["bench_1080p_1_stream"] = bench_zero_copy([fhd], 1, batches, (832, 480))
        report["bench_1080p_4_streams"] = bench_zero_copy([fhd], 4, batches, (832, 480))
    report["correctness"] = correctness
    report["bench_kernels"] = bench_kernels()
    report["bench_1_stream"] = bench_zero_copy(vids, 1, batches)
    report["bench_4_streams"] = bench_zero_copy(vids, 4, batches)
    report["motion_gate"] = bench_motion_gate(vids, 100)
    report["ring_limit"] = check_ring_limit(vids[0])
    report["ffmpeg_nvdec"] = check_ffmpeg_nvdec(vids[0])
    report["failure_paths"] = check_failure_paths(vids[0], correctness[0]["cv2_frames"])
    report["leak"] = check_leak(vids[0])
    report["gpu_idle_at_end"] = _gpu_idle()
    checks = [
        all(c["ok"] for c in correctness),
        report["motion_gate"]["ok"],
        report["ring_limit"]["ok"],
        report["ffmpeg_nvdec"]["ok"],
        report["failure_paths"]["ok"],
        report["leak"]["ok"],
    ]
    report["findings"] = [
        {
            "video": c["video"],
            "finding": c["colour_finding"],
            "range": c["range"],
            "mean_abs_diff_vs_cv2": c["mean_abs_diff_vs_cv2"]["mean"],
        }
        for c in correctness
        if c["colour_finding"]
    ]
    report["all_ok_except_colour"] = all(
        [c["frame_count_equal"] and c["shape_ok"] for c in correctness] + checks[1:]
    )
    report["all_ok"] = all(checks)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", type=Path, help="directory with >=2 .mp4 files (read-only)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batches", type=int, default=1000)
    ap.add_argument("--_failure-case", dest="failure_case", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.failure_case:
        _failure_case_child(args.failure_case)
        return 0
    if args.videos is None:
        ap.error("--videos is required")
    report = run_all(args.videos, args.batches)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
