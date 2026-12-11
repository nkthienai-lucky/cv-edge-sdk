# 01 — Product Requirements & Scope (`cv-edge-sdk`)

- **Ngày lập:** `2026-12-11`
- **Trạng thái:** `M0 Baseline Approved (Option A — Dual-Package)`
- **Repository:** `cv-edge-sdk` (`MIT` License)

---

## 1. Bối cảnh & Bài toán

Sau khi hoàn tất **Project 1 (`edge-mtmc-tracker`, M0–M7)** và **Project 2 (`smart-traffic-vn`, M0–M10)** theo mô hình Independent Polyrepos (`AI-Engineer-CV-Roadmap/CONVENTIONS.md`), hai repository đã chứng minh hiệu quả thực tế nhưng đồng thời tích lũy **7 phân hệ hạ tầng trùng lặp lớn**:
1. Structured JSON Logging + Credential Scrubbing + Error Taxonomy (`common/logging.py`, `common/errors.py` vs `logging_utils.py`, `errors.py`)
2. Unified Inference Runners + Param Budget (`trt_runtime.py` vs `runtime/backends.py`, `runtime/trt_backend.py`, `detectors/budget.py`)
3. Media Ingest (`FFmpeg NVDEC + stderr drain + CV_INGEST_002 fallback + OpenCV`) + `MotionGate`
4. Single-Camera Tracking (`C-BIoU + NSA Kalman + CMC + Perspective + OC-SORT/ORU`) bị tách đôi thành **2 Rust `PyO3` crate riêng** (`edge_mtmc_sct_rs` vs `traffic_vn_tracker_rs`)
5. Multi-Camera Re-ID & MTMC primitives (`LazyQualityGate`, `WeightedQualityPooler`, `CameraTopology`, `VectorGallery` SIMD)
6. Model Export & Precision Gate (`build_trt_engine`, `export_openvino_ir`, `CV_MODEL_004`)
7. Edge Runtime Primitives (`SQLiteWalConnection`, `LiveFrameHub`)

Theo nguyên tắc **Rule of Two/Three**, cần trích xuất phần lõi dùng chung này thành thư viện **`cv-edge-sdk`** trước khi sang **Project 3 (`open-vocab-video-analytics`)** và **Project 4 (`bev-3d-perception`)**.

---

## 2. Đối tượng sử dụng (Consumers)

| Consumer | Vai trò sử dụng `cv-edge-sdk` |
|---|---|
| **`smart-traffic-vn` (P2)** | Retrofit ở `M2`: dùng `observability`, `inference` (với `param_cap=3_000_000`), `ingest` + `MotionGate`, `tracking` (Perspective + OC-SORT/ORU + `stride_skip`), `reid` (`exact_key=plate_text` + `part_vis`), `export`, `runtime` |
| **`edge-mtmc-tracker` (P1)** | Retrofit ở `M3`: dùng `observability` (override `ErrorRegistry`), `inference` (`TrtTensorRunner` `param_cap=None`), `ingest` (`FFmpegNvdecSource`), `tracking` (`CMC` + `C-BIoU + NSA` + `ClosedTrackRecord`), `reid` (`LazyQualityGate`, `CameraTopology`, `QdrantVectorGallery`) |
| **`open-vocab-video-analytics` (P3)** *(Planned)* | Tái sử dụng `observability`, `inference`, `ingest`, `tracking`, `VectorGallery` SIMD (tìm kiếm embedding open-vocab/mask) |
| **`bev-3d-perception` (P4)** *(Backlog)* | Tái sử dụng `observability`, `inference`, `ingest`, `runtime`, `ErrorRegistry` |

---

## 3. Goals & Non-Goals

### Goals
1. **Thin, License-Clean, Taxonomy-Agnostic Core:** Giấy phép `MIT`, **tuyệt đối không phụ thuộc `ultralytics`** (`AGPL-3.0`), không hard-code bảng class `0..5`, và chạy CI CPU sạch không kéo `torch`/`tensorrt`/`qdrant-client`.
2. **Dual-Package (`Python Core + Optional Rust PyO3`):** Toàn bộ tính năng `tracking` và `VectorGallery` hoạt động 100% bằng Python/NumPy thuần và tăng tốc trong suốt qua `cv_edge_sdk_rs` khi có wheel Rust biên dịch.
3. **Zero Regression khi Retrofit P1 & P2:** Giữ 100% parity toán học (`max_abs_bbox_diff <= 1e-9` cho tracker, `<= 1e-6` cho gallery) và cho phép app override `ErrorRegistry` mà không sửa hành vi nghiệp vụ.

### Non-Goals (Không đưa vào `cv-edge-sdk`)
- **Không xây Monolith VMS:** Giữ `MediaMTX` / `go2rtc` ở tầng Media Plane bên ngoài.
- **Không chứa nghiệp vụ riêng của P2:** VN 4-Corner LPD/Warp, 2-Line Split, `NanoPlateCRNN`, VN Plate Regex Grammar, `AsyncLprWorker`, Homography Speed, Violation FSM, Data-Centric Active Learning (`HardCaseMiner`, `TeacherLabeler`, `YOLO11n` training) **giữ lại tại `smart-traffic-vn`**.
- **Không chứa hạ tầng/nghiệp vụ riêng của P1:** NATS JetStream, Central Rules (`DualRateMOD`, 4 Anti-FA rules), `CloudSyncBridge`, `GrafanaOtlpExporter`, Cloudflare Workers/D1/Vectorize, offline VisDrone/Synthehicle MOT sequence reader **giữ lại tại `edge-mtmc-tracker`**.
- **Không kéo `FastAPI` routes hay UI HTML** vào SDK (chỉ cung cấp `SQLiteWalConnection` và `LiveFrameHub`).

---

## 4. KPIs Định lượng & Lộ trình Milestone (`M0–M3`)

| Milestone | Mục tiêu & KPI Exit Gate |
|---|---|
| **M0** | Hoàn thiện tài liệu nền (`README`, `STATUS` với `TBD`, `LESSONS`, `docs/01..03`, `ADR-001..004`) và **M1 Design Spec** qua Adversarial Spec Audit. |
| **M1** | Dựng SDK độc lập + `crates/cv-edge-sdk-rs`: `./ops/verify.sh` (`< 30s`, `ruff + TID251 + mypy --strict + pytest`) PASS; `cargo test` PASS (`0` `openssl-sys`); Rust↔Python parity (`tracker <= 1e-9`, `gallery <= 1e-6`, `0` ID mismatch); ONNX/OpenVINO/TRT fixture parity PASS. |
| **M2** | Retrofit `smart-traffic-vn` dùng `cv-edge-sdk`: toàn bộ `verify.sh` & integration/E2E benchmarks P2 PASS giữ nguyên hoặc cải thiện FPS/accuracy. |
| **M3** | Retrofit `edge-mtmc-tracker` dùng `cv-edge-sdk`: toàn bộ Python/Rust/E2E suites P1 PASS giữ nguyên hoặc cải thiện hiệu năng. |
