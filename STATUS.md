# STATUS — Trạng thái Triển khai & Benchmark Ledger (`cv-edge-sdk`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark & Parity Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Toàn bộ chỉ số khởi tạo là `TBD` và chỉ được cập nhật sau khi chạy script kiểm chứng thực tế kèm **Git SHA**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

---

## 1. Trạng thái Milestone (`M0–M3`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo `cv-edge-sdk`, PRD, Kiến trúc Dual-Package, Error Registry & Conventions, 4 ADRs, tổng hợp Pre-Code Research từ P1 & P2, **M1 Design Spec** đã qua Adversarial Spec Audit | **Done** | Đầy đủ `README.md`, `STATUS.md` (toàn bộ số đo `TBD`), `LESSONS.md`, `docs/01..03`, `docs/adr/ADR-001..004`, `M1 Spec` sạch finding Critical/Major, push `origin/main` |
| **M1** | Dựng SDK độc lập (chưa sửa P1/P2): Layer 6+2 (`./ops/verify.sh` + CI + `TID251` + `mypy --strict`), `observability`, `inference` (`ORT`/`OpenVINO`/`TRT`), `ingest` + `MotionGate`, `export` (`CV_MODEL_004`), `runtime` (`SQLite WAL`/`LiveFrameHub`), `tracking` + `reid` + `crates/cv-edge-sdk-rs` (`PyO3 0.28`) & Parity Tests | **Spec Ready** | `./ops/verify.sh` PASS, `cargo test` PASS (`0` `openssl-sys`), Python↔Rust parity PASS (`tracker <= 1e-9`, `gallery <= 1e-6`), ONNX/OpenVINO/TRT fixture parity PASS, ghi nhận số đo thật vào Ledger |
| **M2** | Retrofit **Project 2 (`smart-traffic-vn`)** sang sử dụng `cv-edge-sdk` + `cv_edge_sdk_rs` (giữ nguyên toàn bộ VN LPR, Homography, Violation FSM & Data-Centric logic tại P2) | **Planned** | Toàn bộ `./ops/verify.sh` (`119+` unit/prop) & integration/E2E benchmarks của `smart-traffic-vn` PASS không hồi quy |
| **M3** | Retrofit **Project 1 (`edge-mtmc-tracker`)** sang sử dụng `cv-edge-sdk` + `cv_edge_sdk_rs` (giữ nguyên NATS, Central, Rules, DualRateMOD, Cloudflare Control Plane tại P1) | **Planned** | Toàn bộ unit (`412+`), Rust (`18+`) & E2E suites của `edge-mtmc-tracker` PASS không hồi quy |

---

## 2. Benchmark & Parity Ledger (`TBD` — Chỉ điền sau khi chạy ở M1+)

### 2.1. M1 Static Verification & Import Boundary Hygiene

| Hạng mục kiểm chứng | Kết quả thực đo | Git SHA / Artifact |
|---|---|---|
| `./ops/verify.sh` (`ruff format`, `ruff check + TID251`, `mypy --strict`, `pytest tests/unit`) | `TBD` | `TBD` |
| Rust crate (`cargo test` + `Cargo.lock` zero `openssl-sys`) | `TBD` | `TBD` |
| AST Boundary (`zero ultralytics`, `zero cv2.imshow`, isolated `torch`/`trt`/`qdrant_client`) | `TBD` | `TBD` |

### 2.2. Inference Backend & Export Precision Gate Parity

| Kiểm chứng | Chỉ số đo (Latency / Max Diff / Gate) | Hardware Profile | Git SHA / Artifact |
|---|---|---|---|
| `OnnxTensorRunner` (CPU) vs `OpenVinoTensorRunner` (synthetic `onnx.helper` `ir_version=10`) | `TBD` | `TBD` | `TBD` |
| `OnnxTensorRunner` (CUDA) vs `TrtTensorRunner` (`FP16`, singleton `_TRT_LOGGER`) | `TBD` | `TBD` | `TBD` |
| `evaluate_precision_gate` (`CV_MODEL_004` threshold + fallback recommendation) | `TBD` | `TBD` | `TBD` |

### 2.3. Rust (`cv_edge_sdk_rs`) vs Pure-Python Parity & Throughput

| Thành phần | Scenario / Quy mô | Parity (`max_abs_diff` / `ID mismatches`) | Speedup (`Rust` vs `Python`) | Git SHA / Artifact |
|---|---|---|---|---|
| `UnifiedTracker` (`P1 CMC + C-BIoU + NSA` profile) | `TBD` | `TBD` | `TBD` | `TBD` |
| `UnifiedTracker` (`P2 Perspective + OC-SORT/ORU + stride_skip` profile) | `TBD` | `TBD` | `TBD` | `TBD` |
| `VectorGallery` (`exact_key` O(1) + `part_vis` + eviction @ `N=1,000` / `N=10,000`) | `TBD` | `TBD` | `TBD` | `TBD` |

### 2.4. Media Ingest, `MotionGate` & `SQLiteWalConnection` Concurrency

| Thành phần | Kịch bản kiểm chứng | Kết quả thực đo | Git SHA / Artifact |
|---|---|---|---|
| `OpenCvVideoSource` + `FFmpegNvdecSource` (`CV_INGEST_002` CPU fallback + stderr drain) | `TBD` | `TBD` | `TBD` |
| `MotionGate` (`warmup`, `motion`, `hysteresis_hold`, `periodic_refresh`, `static_skip`) | `TBD` | `TBD` | `TBD` |
| `SQLiteWalConnection` + `LiveFrameHub` multi-thread stress | `TBD` | `TBD` | `TBD` |
