# STATUS — Trạng thái Triển khai & Benchmark Ledger (`cv-edge-sdk`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark & Parity Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Toàn bộ chỉ số khởi tạo là `TBD` và chỉ được cập nhật sau khi chạy script kiểm chứng thực tế kèm **Git SHA**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

---

## 1. Trạng thái Milestone (`M0–M3`, `v0.2.0–v0.6.1`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo `cv-edge-sdk`, PRD, Kiến trúc Dual-Package, Error Registry & Conventions, 4 ADRs, tổng hợp Pre-Code Research từ P1 & P2, **M1 Design Spec** đã qua Adversarial Spec Audit | **Done** | Đầy đủ `README.md`, `STATUS.md` (toàn bộ số đo `TBD`), `LESSONS.md`, `docs/01..03`, `docs/adr/ADR-001..004`, `M1 Spec` sạch finding Critical/Major, push `origin/main` |
| **M1** | Dựng SDK độc lập (chưa sửa P1/P2): Layer 6+2 (`./ops/verify.sh` + CI + `TID251` + `mypy --strict`), `observability`, `inference` (`ORT`/`OpenVINO`/`TRT`), `ingest` + `MotionGate`, `export` (`CV_MODEL_004`), `runtime` (`SQLite WAL`/`LiveFrameHub`), `tracking` + `reid` + `crates/cv-edge-sdk-rs` (`PyO3 0.28`) & Parity Tests | **Done** | `./ops/verify.sh` PASS, `cargo test` PASS (`0` `openssl-sys`), Python↔Rust parity PASS (`tracker <= 1e-9`, `gallery <= 1e-6`), ONNX/OpenVINO/TRT fixture parity PASS (`RTX 5060 sm_120` TRT FP16 `max_abs_diff = 7.711e-04 < 5e-3`, **`45 passed`** 0 skipped với `--extra gpu`), ghi nhận số đo thật vào Ledger |
| **M2** | Retrofit **Project 2 (`smart-traffic-vn`)** sang sử dụng `cv-edge-sdk` + `cv_edge_sdk_rs` (giữ nguyên toàn bộ VN LPR, Homography, Violation FSM & Data-Centric logic tại P2) | **Done** | SDK M2a P2 compat modes & Rust parity (`8dc2563`) PASS (`58` formatted, `mypy --strict 35` files, `42 passed, 1 skipped` GPU test, `test_m2_p2_compat.py` + `test_rust_parity.py` `11/11 passed`, `cargo test 3/3`); `smart-traffic-vn` PR `#5` (`32a34a0`) xóa `crates/tracker-rs/`, `./ops/verify.sh` PASS (`125` unit/prop tests), `CI/verify` PASS, Adversarial Audit clean |
| **M3** | Retrofit **Project 1 (`edge-mtmc-tracker`)** sang sử dụng `cv-edge-sdk` + `cv_edge_sdk_rs` (giữ nguyên NATS, Central, Rules, DualRateMOD, Cloudflare Control Plane tại P1) | **Done** | SDK M3a (`9ce4811`, `44 passed, 1 skipped` GPU test, `cargo test 3/3`) PASS; `edge-mtmc-tracker` PR `#15` (`aa2fc02`) xóa `crates/sct-rs/`, `ruff check .` sạch, `411 passed` (`-m "not gpu"`), 4/4 CI checks PASS (`Ruff`, `Python unit tests (CPU)`, `Python integration tests`, `Cloudflare Worker`), Adversarial Audit clean |
| **`v0.2.0`** | Trích xuất thành phần sản xuất đã kiểm chứng từ Project 3 (`open-vocab-video-analytics`) chuẩn bị cho Project 4 (`bev-3d-perception`): `CV_VRAM_001/002`, `PrometheusMetricsBuilder`, `NvmlGpuProbe`/`StaticGpuProbe`, `VramBudgetGovernor`, `MultiTensorRunner` (`OnnxMultiTensorRunner` + `TrtMultiTensorRunner`) | **Done** (`7dc641c`) | `./ops/verify.sh` PASS (`64` formatted, `ruff` + `TID251` 0 errors, `mypy --strict 39` files 0 issues, **`51 passed, 2 skipped`** GPU tests, `cargo test 3/3` + zero `openssl-sys`), AST boundaries PASS |
| **`v0.2.1`** | Tối ưu hóa GPU/CPU/Rust P0: dedicated CUDA `Stream` + `infer_gpu_tensors()` + pooled output buffers trong `TrtMultiTensorRunner`; lazy Base64 + `subscribe()` trên `LiveFrameHub`; zero-copy `PyBuffer` + `py.detach()` nhả GIL + `select_nth_unstable_by` top-K + AVX2+FMA `f32` dot product trên `cv-edge-sdk-rs` + `PyRustMultiCamEngine` Rayon+NumPy | **Done** (`748d236`) | `./ops/verify.sh` PASS (`65` formatted, `ruff` + `TID251` 0 errors, `mypy --strict 39` files 0 issues, **`55 passed, 2 skipped`** GPU tests, `cargo test 5/5` + zero `openssl-sys`) |
| **`v0.3.0`** | Trích xuất hạ tầng GPU Zero-Copy từ Wave 1–3 `smart-traffic-vn`: `nv12_triton` (`nv12_to_rgb_chw`, `nv12_batch_to_rgb_scaled`), `ZeroCopyNvdecMultiSource` (`PyNvVideoCodec` CUDA DLPack + UID `flock` + per-camera EOS fix), `extract_reid_batch_gpu` (`roi_align` + `(H, W)` bucketing + Laplacian + color hist), nâng cấp `TrtTensorRunner` (`infer_cuda_tensor`, `warmup_cuda_graphs`, `infer_batch_cuda_rgb_letterbox` + shared `_decode_det_batch`) | **Done** (PR #16) | `./ops/verify.sh` PASS (`69` formatted, `ruff` + `TID251` 0 errors, `mypy --strict 42` files 0 issues, **`59 passed, 2 skipped`** GPU tests, `cargo test 5/5` + zero `openssl-sys`) |
| **`v0.4.0`** | Fused Triton NV12 letterbox + single-sync GPU NMS + TRT CUDA Graphs + OpenVINO `AsyncInferQueue` (#21); zero-copy NVDEC ring pool + Triton NV12 resize + `GpuMotionGate` (#22); zero-alloc Rust LSAP/Kalman/Tracker + NumPy FFI + fast CMC (#23); Triton NV12 ROI crop + SoA i8/Rayon gallery + SHM IPC (#24) | **Done** (`2580564`, tag `v0.4.0`) | PR #21, #22, #23, #24 merged, CI `python-cpu` + `rust-pyo3` SUCCESS trên cả 4 PR; không có artifact benchmark mới được commit |
| **`v0.5.0`** | OpenVINO THROUGHPUT PPP pool + NNCF export + Rust YOLO decode (#29); `FFmpegCpuSource` + `SharedCpuFFmpegMultiSource` + `BatchCpuMotionGate` (#30); bounded Rayon pool + CMC static skips (#31); vectorized gallery `search_batch` + `quality_gate`/SHM IPC (#32) | **Done** (`95abee2`, tag `v0.5.0`) | PR #29, #30, #31, #32 merged, CI `python-cpu` + `rust-pyo3` SUCCESS trên cả 4 PR; không có artifact benchmark mới được commit |
| **`v0.6.0`** | VA-API / QSV hardware decode + VPP scaling + scale elision (#34) | **Done** (`8d0694e`, tag `v0.6.0`) | PR #34 merged, CI `python-cpu` + `rust-pyo3` SUCCESS; không có artifact benchmark mới được commit |
| **`v0.6.1`** | Khôi phục lazy import `cv2` và `cv_edge_sdk_rs` trong `reid` và `tracking` (#35) | **Done** (`efaccf3`, tag `v0.6.1`) | PR #35 merged, CI `python-cpu` + `rust-pyo3` SUCCESS |

---

## 2. Benchmark & Parity Ledger (`M1` — Verified Real Measurements)

### 2.1. M1 Static Verification & Import Boundary Hygiene

| Hạng mục kiểm chứng | Kết quả thực đo | Git SHA / Artifact |
|---|---|---|
| `./ops/verify.sh` (`ruff format`, `ruff check + TID251`, `mypy --strict`, `pytest tests/unit`) | **PASS** (55 formatted, `ruff` 0 errors, `mypy --strict` 35 files 0 issues, `31 passed, 1 skipped` GPU test; `test_rust_parity.py`: `5/5 passed` 0 skipped) | `27c9995` / [m1_parity_benchmark.json @ `9fce8a4`](https://github.com/nkthienai-lucky/cv-edge-sdk/blob/9fce8a4/docs/benchmarks/m1_parity_benchmark.json) |
| `./ops/verify.sh` (P1/M3 SDK compat + Rust parity suite) | **PASS** (55 formatted, `ruff` 0 errors, `mypy --strict` 35 files 0 issues, `37 passed, 1 skipped` GPU test; `test_rust_parity.py`: `6/6 passed` 0 skipped) | `0254a15` / `tests/unit/test_rust_parity.py` |
| Rust crate (`cargo test` + `Cargo.lock` zero `openssl-sys`) | **PASS** (`3/3` Rust unit tests + `0` `openssl-sys` in `Cargo.lock`) | `0254a15` / `crates/cv-edge-sdk-rs/Cargo.lock` |
| AST Boundary (`zero ultralytics`, `zero cv2.imshow`, isolated `torch`/`trt`/`qdrant_client`) | **PASS** (`test_import_boundaries.py`: 0 violations across `src/`, `tests/`, `eval/`, `ops/`) | `27c9995` / `tests/unit/test_import_boundaries.py` |
| `./ops/verify.sh` (P2/M2a SDK compat modes + Rust parity) | **PASS** (58 formatted, `ruff` 0 errors, `mypy --strict` 35 files 0 issues, `42 passed, 1 skipped` GPU test; `test_m2_p2_compat.py` + `test_rust_parity.py`: `11/11 passed`) | `8dc2563` / `tests/unit/test_m2_p2_compat.py` |
| `smart-traffic-vn` M2b Retrofit (pin `cv-edge-sdk @ 8dc2563`, delete `crates/tracker-rs/`) | **PASS** (`152` formatted, `ruff` + `TID251` 0 errors, `mypy --strict 75` files 0 issues, **`125 passed`**, `CI/verify` `1m5s`, `0` matches `traffic_vn_tracker_rs`) | [`32a34a0`](https://github.com/nkthienai-lucky/smart-traffic-vn/commit/32a34a0ff481fb5623740a4b43c0e46a10ed0b72) |
| `./ops/verify.sh` (P1/M3a `UnifiedTrackerConfig.size_ratio_max` `ge=1.0` + parity) | **PASS** (59 formatted, `ruff` + `TID251` 0 errors, `mypy --strict` 35 files 0 issues, `44 passed, 1 skipped` GPU test, `cargo test 3/3` + `0` `openssl-sys`) | [`9ce4811`](https://github.com/nkthienai-lucky/cv-edge-sdk/commit/9ce48116d0944df39d9010848c83484178b58256) / `PR #8` |
| `edge-mtmc-tracker` M3b Retrofit (pin `cv-edge-sdk @ 9ce4811`, delete `crates/sct-rs/`) | **PASS** (`ruff check .` 0 errors, `uv lock --check` 123 pkgs, **`411 passed`** `-m "not gpu"`, 4/4 CI checks PASS, `0` matches `edge_mtmc_sct_rs`/`sct-rs`) | [`aa2fc02`](https://github.com/nkthienai-lucky/edge-mtmc-tracker/commit/aa2fc02283d2ff1f77cb24a278a1d2a758720bad) / `PR #15` |
| `./ops/verify.sh` (`v0.2.0`: `CV_VRAM_001/002`, `PrometheusMetricsBuilder`, `NvmlGpuProbe`, `VramBudgetGovernor`, `MultiTensorRunner`) | **PASS** (`64` formatted, `ruff` + `TID251` 0 errors, `mypy --strict 39` files 0 issues, **`51 passed, 2 skipped`** GPU tests, `cargo test 3/3` + zero `openssl-sys`, AST boundaries clean) | `7dc641c` / `tests/unit/test_v020_runtime_and_multi_tensor.py` |
| `./ops/verify.sh` (`v0.2.1`: dedicated TRT CUDA stream + `infer_gpu_tensors`, lazy `LiveFrameHub`, PyO3 zero-copy + AVX2+FMA + GIL release) | **PASS** (`65` formatted, `ruff` + `TID251` 0 errors, `mypy --strict 39` files 0 issues, **`54 passed, 2 skipped`** GPU tests, `cargo test 3/3` + zero `openssl-sys`) | `tests/unit/test_v021_perf.py` |
| `./ops/verify.sh` (`v0.3.0`: Triton `nv12_triton`, `ZeroCopyNvdecMultiSource` per-cam EOS, `extract_reid_batch_gpu`, `TrtTensorRunner` CUDA Graphs + `infer_cuda_tensor`) | **PASS** (`69` formatted, `ruff` + `TID251` 0 errors, `mypy --strict 42` files 0 issues, **`59 passed, 2 skipped`** GPU tests, `cargo test 5/5` + zero `openssl-sys`, AST boundaries clean) | `tests/unit/test_v030_zerocopy.py` |

### 2.2. Inference Backend & Export Precision Gate Parity

| Kiểm chứng | Chỉ số đo (Latency / Max Diff / Gate) | Hardware Profile | Git SHA / Artifact |
|---|---|---|---|
| `OnnxTensorRunner` (CPU) vs `OpenVinoTensorRunner` (synthetic `onnx.helper` `ir_version=10`) | ORT `0.0521 ms` · OV `0.2718 ms` · `max_abs_diff = 1.192e-07` (**PASS** `< 1e-4`) | `i7-10700` CPU (`Python 3.12.16`) | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |
| `OnnxTensorRunner` (CUDA) vs `TrtTensorRunner` (`FP16`, singleton `_TRT_LOGGER`) | ORT CUDA `0.3754 ms` · TRT FP16 `15.4222 ms` · `max_abs_diff = 7.711e-04` (**PASS** `< 5e-3`) · `TRT 10.16.1.11` | `RTX 5060 sm_120` (`Python 3.12.16`, `--extra gpu`) | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |
| `evaluate_precision_gate` (`CV_MODEL_004` threshold + fallback recommendation) | Pass -> `trt_int8` (`None`) · Fail -> `trt_fp16` (`CV_MODEL_004`) | `i7-10700` CPU | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |

### 2.3. Rust (`cv_edge_sdk_rs`) vs Pure-Python Parity & Throughput

| Thành phần | Scenario / Quy mô | Parity (`max_abs_diff` / `ID mismatches`) | Speedup (`Rust` vs `Python`) | Git SHA / Artifact |
|---|---|---|---|---|
| `UnifiedTracker` (`P1 CMC + C-BIoU + NSA` profile) | `200` frames × `25` objects | `max_abs_bbox_diff = 0.0` · `0` ID mismatches | **`38.87×`** (`906.554 ms` -> `23.324 ms`) | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |
| `UnifiedTracker` (`P2 Perspective + OC-SORT/ORU + stride_skip` profile) | `200` frames × `25` objects | `max_abs_bbox_diff = 1.137e-13` · `0` ID mismatches | **`10.45×`** (`885.646 ms` -> `84.727 ms`) | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |
| `VectorGallery` (`exact_key` O(1) + `part_vis` + eviction @ `N=1,000` / `N=10,000`) | `dim=512`, `50` queries `top_k=10` | `N=1k`: `2.715e-09` (`50/50`) · `N=10k`: `2.877e-09` (`50/50`) | **`9.95×`** (`1165.8 -> 117.2 ms`) / **`8.77×`** (`10920.3 -> 1245.2 ms`) | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |

> Các số ở §2.2–§2.4 lấy từ [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) hiện hành (`git_sha` = `08d5b82`, file được commit tại `60998c0`). Lần chạy trước đó tại `27c9995` ghi `33.62×` / `28.16×` cho hai profile tracker và nằm trong lịch sử git: `git show 9fce8a4:docs/benchmarks/m1_parity_benchmark.json`. Từ `60998c0` đến `efaccf3` (`v0.6.1`) artifact này chưa được chạy lại.

### 2.4. Media Ingest, `MotionGate` & `SQLiteWalConnection` Concurrency

| Thành phần | Kịch bản kiểm chứng | Kết quả thực đo | Git SHA / Artifact |
|---|---|---|---|
| `OpenCvVideoSource` + `FFmpegNvdecSource` (`CV_INGEST_002` CPU fallback + stderr drain) | Synthetic `160x120` MP4 (`10` frames) | `opencv_frames=10` · `opencv_fallback` (`10` frames, zero deadlock) | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |
| `MotionGate` (`warmup`, `motion`, `hysteresis_hold`, `periodic_refresh`, `static_skip`) | `hold_frames=1`, `max_skip_frames=2` | `warmup -> hysteresis_hold -> static_skip -> static_skip -> periodic_refresh -> motion` | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |
| `SQLiteWalConnection` + `LiveFrameHub` multi-thread stress | `6` threads × `50` WAL transactions + pub/sub | `journal_mode=wal` · `300/300` rows · `live_hub_seq=300` | `08d5b82` / [m1_parity_benchmark.json](./docs/benchmarks/m1_parity_benchmark.json) |
