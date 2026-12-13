"""Reproducible parity and throughput benchmark for cv-edge-sdk M1 exit gate."""

from __future__ import annotations

import json
import platform
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper

from cv_edge_sdk.export import build_trt_engine, evaluate_precision_gate, export_openvino_ir
from cv_edge_sdk.inference import TrtTensorRunner, create_tensor_runner
from cv_edge_sdk.ingest import (
    FFmpegNvdecSource,
    MotionGate,
    MotionGateConfig,
    OpenCvVideoSource,
)
from cv_edge_sdk.observability import AppError
from cv_edge_sdk.reid import PythonVectorGallery, VectorGallery
from cv_edge_sdk.runtime import LiveFrameHub, SQLiteWalConnection
from cv_edge_sdk.tracking import (
    PythonUnifiedTracker,
    RawDetection,
    UnifiedTracker,
    UnifiedTrackerConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = REPO_ROOT / "docs" / "benchmarks" / "m1_parity_benchmark.json"


def _git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _gpu_name() -> str | None:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        text = res.stdout.strip()
        return text if text else None
    except Exception:
        return None


def _make_conv_onnx(path: Path, *, hw: int = 64) -> Path:
    rng = np.random.default_rng(7)
    w = rng.standard_normal((16, 3, 3, 3)).astype(np.float32) * 0.1
    b = rng.standard_normal((16,)).astype(np.float32) * 0.05
    w_init = helper.make_tensor("w", TensorProto.FLOAT, list(w.shape), w.flatten())
    b_init = helper.make_tensor("b", TensorProto.FLOAT, list(b.shape), b.flatten())
    conv = helper.make_node(
        "Conv", inputs=["images", "w", "b"], outputs=["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
    )
    relu = helper.make_node("Relu", inputs=["c"], outputs=["output0"])
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, hw, hw])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 16, hw, hw])
    graph = helper.make_graph([conv, relu], "bench_conv", [inp], [out], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.save(model, str(path))
    return path


def _bench_inference_cpu(tmp: Path) -> dict[str, Any]:
    onnx_path = _make_conv_onnx(tmp / "bench.onnx", hw=64)
    ov_xml = export_openvino_ir(onnx_path, tmp / "bench.xml", imgsz_hw=(64, 64))
    ort = create_tensor_runner(onnx_path, "onnx_cpu")
    ov = create_tensor_runner(
        ov_xml, "openvino_cpu", cache_dir=tmp / "ov_cache", ov_inference_precision="f32"
    )

    batch = np.random.default_rng(13).random((1, 3, 64, 64), dtype=np.float32)
    for _ in range(5):
        ort.infer(batch)
        ov.infer(batch)

    iters = 50
    t0 = time.perf_counter()
    ort_out = ort.infer(batch)
    for _ in range(iters - 1):
        ort_out = ort.infer(batch)
    ort_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    t0 = time.perf_counter()
    ov_out = ov.infer(batch)
    for _ in range(iters - 1):
        ov_out = ov.infer(batch)
    ov_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    max_diff = float(np.max(np.abs(ort_out - ov_out)))
    return {
        "ort_cpu_ms": round(ort_ms, 4),
        "openvino_cpu_ms": round(ov_ms, 4),
        "max_abs_diff": max_diff,
        "passed": max_diff < 1e-4,
    }


def _bench_inference_gpu(tmp: Path) -> dict[str, Any]:
    onnx_path = _make_conv_onnx(tmp / "bench_gpu.onnx", hw=64)
    engine_path = tmp / "bench_gpu_fp16.engine"
    try:
        ort_cuda = create_tensor_runner(onnx_path, "onnx_cuda", require_cuda=True)
        build_trt_engine(onnx_path, engine_path, precision="fp16", imgsz_hw=(64, 64))
        trt_runner = create_tensor_runner(engine_path, "trt_fp16", strict_meta=True)
    except (ImportError, AppError) as exc:
        return {"available": False, "reason": str(exc)}

    assert isinstance(trt_runner, TrtTensorRunner)
    trt_runner.warmup(iters=5)
    batch = np.random.default_rng(19).random((1, 3, 64, 64), dtype=np.float32)
    for _ in range(5):
        ort_cuda.infer(batch)

    iters = 50
    t0 = time.perf_counter()
    ort_out = ort_cuda.infer(batch)
    for _ in range(iters - 1):
        ort_out = ort_cuda.infer(batch)
    ort_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    t0 = time.perf_counter()
    trt_out = trt_runner.infer(batch)
    for _ in range(iters - 1):
        trt_out = trt_runner.infer(batch)
    trt_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    max_diff = float(np.max(np.abs(ort_out - trt_out)))
    return {
        "available": True,
        "ort_cuda_ms": round(ort_ms, 4),
        "trt_fp16_ms": round(trt_ms, 4),
        "max_abs_diff": max_diff,
        "trt_version": trt_runner.meta.trt_version,
        "sm_capability": trt_runner.meta.sm_capability,
        "passed": max_diff < 5e-3,
    }


def _bench_precision_gate() -> dict[str, Any]:
    ok = evaluate_precision_gate("yolo11n", 0.785, 0.778, max_drop=0.015)
    fail = evaluate_precision_gate("yolo11n", 0.785, 0.740, max_drop=0.015)
    return {
        "pass_case_recommended": ok.recommended_backend,
        "fail_case_recommended": fail.recommended_backend,
        "fail_case_error_code": fail.error_code,
    }


def _generate_tracker_scene(
    num_frames: int = 200, num_objects: int = 25
) -> list[list[RawDetection]]:
    rng = np.random.default_rng(101)
    vx = rng.uniform(1.5, 5.0, size=num_objects)
    vy = rng.uniform(-1.5, 1.5, size=num_objects)
    x0 = rng.uniform(40.0, 500.0, size=num_objects)
    y0 = rng.uniform(40.0, 500.0, size=num_objects)
    classes = [int(i % 8) for i in range(num_objects)]

    frames: list[list[RawDetection]] = []
    for f in range(num_frames):
        dets: list[RawDetection] = []
        for i in range(num_objects):
            if f % 17 == 0 and i % 5 == 0:
                continue
            cx = float(x0[i] + vx[i] * f)
            cy = float(y0[i] + vy[i] * f)
            dets.append(
                RawDetection((cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0), 0.88, classes[i])
            )
        frames.append(dets)
    return frames


def _bench_tracker(preset: str) -> dict[str, Any]:
    cfg = (
        UnifiedTrackerConfig.p1_cmc_preset()
        if preset == "p1_cmc"
        else UnifiedTrackerConfig.p2_perspective_preset(class_compat_groups={0: 1, 1: 1, 2: 1})
    )
    scene = _generate_tracker_scene(num_frames=200, num_objects=25)
    warp = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.2]], dtype=np.float64)

    py_trk = PythonUnifiedTracker(cfg)
    rs_trk = UnifiedTracker(cfg, backend="rust")

    py_outputs: list[list[Any]] = []
    t0 = time.perf_counter()
    for f, dets in enumerate(scene):
        if preset == "p2_perspective" and f % 5 == 2:
            py_outputs.append(py_trk.predict_only(f, f * 40, (1280, 720), is_stride_skip=True))
        else:
            py_outputs.append(
                py_trk.update(
                    dets,
                    f,
                    f * 40,
                    frame_wh=(1280, 720),
                    affine_warp=warp if preset == "p1_cmc" else None,
                )
            )
    py_ms = (time.perf_counter() - t0) * 1000.0

    rs_outputs: list[list[Any]] = []
    t0 = time.perf_counter()
    for f, dets in enumerate(scene):
        if preset == "p2_perspective" and f % 5 == 2:
            rs_outputs.append(rs_trk.predict_only(f, f * 40, (1280, 720), is_stride_skip=True))
        else:
            rs_outputs.append(
                rs_trk.update(
                    dets,
                    f,
                    f * 40,
                    frame_wh=(1280, 720),
                    affine_warp=warp if preset == "p1_cmc" else None,
                )
            )
    rs_ms = (time.perf_counter() - t0) * 1000.0

    max_diff = 0.0
    id_mismatches = 0
    for po_list, ro_list in zip(py_outputs, rs_outputs, strict=True):
        if [o.track_id for o in po_list] != [o.track_id for o in ro_list]:
            id_mismatches += 1
            continue
        for po, ro in zip(po_list, ro_list, strict=True):
            max_diff = max(max_diff, max(abs(a - b) for a, b in zip(po.xyxy, ro.xyxy, strict=True)))

    return {
        "frames": len(scene),
        "objects_per_frame": 25,
        "python_ms": round(py_ms, 3),
        "rust_ms": round(rs_ms, 3),
        "speedup": round(py_ms / max(1e-6, rs_ms), 2),
        "max_abs_bbox_diff": max_diff,
        "id_mismatches": id_mismatches,
    }


def _bench_gallery(n_entries: int) -> dict[str, Any]:
    rng = np.random.default_rng(77 + n_entries)
    dim = 512
    vecs = rng.standard_normal((n_entries, dim)).astype(np.float32)
    queries = rng.standard_normal((50, dim)).astype(np.float32)

    py_gal = PythonVectorGallery(dim=dim, max_entries=n_entries)
    rs_gal = VectorGallery(dim=dim, max_entries=n_entries, backend="rust")

    for i in range(n_entries):
        pv = (0.95, 0.30) if i % 10 == 0 else (1.0, 1.0)
        ek = f"KEY-{i // 5}" if i % 4 == 0 else None
        args = (
            f"u{i}",
            f"g{i // 2}",
            f"cam{i % 4}",
            "car" if i % 2 == 0 else "bus",
            i * 10,
            i * 10 + 5,
            vecs[i],
        )
        py_gal.upsert(*args, part_vis=pv, exact_key=ek)
        rs_gal.upsert(*args, part_vis=pv, exact_key=ek)

    t0 = time.perf_counter()
    py_res = [py_gal.search(q, top_k=10, part_vis_q=(0.9, 0.35)) for q in queries]
    py_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rs_res = [rs_gal.search(q, top_k=10, part_vis_q=(0.9, 0.35)) for q in queries]
    rs_ms = (time.perf_counter() - t0) * 1000.0

    max_diff = 0.0
    exact_top_k_matches = 0
    for ph, rh in zip(py_res, rs_res, strict=True):
        if [h.uid for h in ph] == [h.uid for h in rh]:
            exact_top_k_matches += 1
        for a, b in zip(ph, rh, strict=True):
            max_diff = max(max_diff, abs(a.sim - b.sim))

    return {
        "entries": n_entries,
        "queries": len(queries),
        "dim": dim,
        "python_ms": round(py_ms, 3),
        "rust_ms": round(rs_ms, 3),
        "speedup": round(py_ms / max(1e-6, rs_ms), 2),
        "max_abs_diff": max_diff,
        "top_k_order_matches": f"{exact_top_k_matches}/{len(queries)}",
    }


def _bench_ingest_and_runtime(tmp: Path) -> dict[str, Any]:
    mp4 = tmp / "bench.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(mp4), fourcc, 25.0, (160, 120))
    for i in range(10):
        frame = np.full((120, 160, 3), 15, dtype=np.uint8)
        if i >= 7:
            cv2.rectangle(frame, (20, 20), (80, 80), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()

    with OpenCvVideoSource(mp4) as cv_src:
        cv_frames = len(list(cv_src))

    with FFmpegNvdecSource(mp4, ffmpeg_bin="/nonexistent/ffmpeg") as nv_src:
        nv_kind = nv_src.active_kind
        nv_frames = len(list(nv_src))

    gate = MotionGate(MotionGateConfig(hold_frames=1, max_skip_frames=2))
    static = np.zeros((120, 160, 3), dtype=np.uint8)
    moving = np.full((120, 160, 3), 220, dtype=np.uint8)
    reasons = [
        gate.evaluate(static).reason,
        gate.evaluate(static).reason,
        gate.evaluate(static).reason,
        gate.evaluate(static).reason,
        gate.evaluate(static).reason,
        gate.evaluate(moving).reason,
    ]

    db_path = tmp / "stress.db"
    hub = LiveFrameHub()
    with SQLiteWalConnection(db_path) as db:
        wal_mode = db.query_journal_mode()
        db.execute("CREATE TABLE log (id INTEGER PRIMARY KEY AUTOINCREMENT, wid INT, seq INT)")

        def worker(wid: int) -> None:
            for s in range(50):
                with db.transaction():
                    db.execute("INSERT INTO log (wid, seq) VALUES (?, ?)", (wid, s))
                hub.publish({"wid": wid, "seq": s}, jpeg_bytes=b"\xff\xd8\xff\xd9")

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        row_count = db.fetchone("SELECT COUNT(*) FROM log")

    hub_seq, _ = hub.snapshot(include_frame=False)
    return {
        "opencv_frames": cv_frames,
        "ffmpeg_nvdec_fallback_kind": nv_kind,
        "ffmpeg_nvdec_fallback_frames": nv_frames,
        "motion_gate_sequence": reasons,
        "sqlite_journal_mode": wal_mode,
        "sqlite_rows_written": row_count[0] if row_count else 0,
        "live_hub_seq": hub_seq,
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        report: dict[str, Any] = {
            "git_sha": _git_sha(),
            "hardware": {
                "cpu": _cpu_model(),
                "gpu": _gpu_name(),
                "python": platform.python_version(),
            },
            "inference_cpu": _bench_inference_cpu(tmp),
            "inference_gpu": _bench_inference_gpu(tmp),
            "precision_gate": _bench_precision_gate(),
            "tracker_p1_cmc": _bench_tracker("p1_cmc"),
            "tracker_p2_perspective": _bench_tracker("p2_perspective"),
            "vector_gallery_1k": _bench_gallery(1000),
            "vector_gallery_10k": _bench_gallery(10000),
            "ingest_and_runtime": _bench_ingest_and_runtime(tmp),
        }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
