# cv-edge-sdk

**Shared Thin Edge Computer Vision SDK (Python Core + Optional Rust PyO3 Acceleration) cho hệ sinh thái `AI-Engineer-CV`**

> **Trạng thái:** **`v0.3.0 Release (M0–M3 + Wave 3 GPU Zero-Copy, CUDA Graphs & MultiCam Rayon)`** (`CV_VRAM_001/002`, `PrometheusMetricsBuilder`, `NvmlGpuProbe`/`StaticGpuProbe`, `VramBudgetGovernor`, `MultiTensorRunner` + `TrtTensorRunner` `infer_gpu_tensors()` / `infer_cuda_tensor()` / `warmup_cuda_graphs()` / `infer_batch_cuda_rgb_letterbox()`, `nv12_triton`, `ZeroCopyNvdecMultiSource` per-cam EOS, `extract_reid_batch_gpu`, lazy `LiveFrameHub`, `PyRustMultiCamEngine` Rayon+NumPy packed multi-cam Tracking/Analytics/Overlay, PyO3 zero-copy + AVX2+FMA + `RwLock`/`Mutex` GIL release; `5` Rust tests PASS + `59 passed, 2 skipped` Python unit tests PASS)  
> Thư viện dùng chung cho [**Project 1 (`edge-mtmc-tracker`)**](https://github.com/nkthienai-lucky/edge-mtmc-tracker), [**Project 2 (`smart-traffic-vn`)**](https://github.com/nkthienai-lucky/smart-traffic-vn), và [**Project 3 (`open-vocab-video-analytics`)**](https://github.com/nkthienai-lucky/open-vocab-video-analytics), đồng thời làm nền tảng cho **Project 4 (`bev-3d-perception`)** trong [`AI-Engineer-CV-Roadmap`](https://github.com/nkthienai-lucky/AI-Engineer-CV-Roadmap).

---

## Tổng quan Kiến trúc (Dual-Package: Python Core + Optional Rust PyO3)

`cv-edge-sdk` chuẩn hóa và gom các thành phần hạ tầng CV/Edge thực sự lặp lại giữa `edge-mtmc-tracker` (P1) và `smart-traffic-vn` (P2) thành một thư viện **MIT-licensed, taxonomy-agnostic** nhẹ, tách sạch ranh giới bản quyền (`zero ultralytics`) và tách profile CPU/GPU:

```mermaid
flowchart LR
    subgraph APPS["Consumer Repositories (Independent Polyrepos)"]
        P1["edge-mtmc-tracker (P1)"]
        P2["smart-traffic-vn (P2)"]
        P3["open-vocab-video-analytics (P3)"]
        P4["bev-3d-perception (P4)"]
    end

    subgraph SDK["cv-edge-sdk (Pure Python Core — hatchling)"]
        OBS["observability (ErrorRegistry + StructuredLogger + PrometheusMetricsBuilder)"]
        INF["inference (TensorRunner + MultiTensorRunner: ORT / OpenVINO / TRT + Budget)"]
        ING["ingest (VideoSourceProtocol + NVDEC/OpenCV + MotionGate)"]
        TRK["tracking (UnifiedTracker: C-BIoU + NSA + CMC + Perspective + OC-SORT/ORU)"]
        REID["reid (LazyQualityGate + Pooler + CameraTopology + VectorGallery)"]
        EXP["export (PrecisionGate CV_MODEL_004 + TRT / OpenVINO IR)"]
        RT["runtime (SQLiteWalConnection + LiveFrameHub + NvmlGpuProbe + VramBudgetGovernor)"]
    end

    subgraph RUST["Optional Acceleration Crate (crates/cv-edge-sdk-rs — maturin)"]
        RS["cv_edge_sdk_rs (PyRustUnifiedTracker + PyRustVectorGallery SIMD + PyRustMultiCamEngine Rayon)"]
    end

    P1 --> SDK
    P2 --> SDK
    P3 --> SDK
    P4 --> SDK
    TRK -.->|"auto / fallback"| RS
    REID -.->|"auto / fallback"| RS
```

---

## Cấu hình Extras & Cài đặt

| Thành phần / Profile | Cách cài đặt | Mục đích |
|---|---|---|
| **Python Core (`CPU CI`)** | `uv sync --python 3.12 --extra cpu` | `onnxruntime` + `onnx`/`openvino`, chạy `./ops/verify.sh` nhanh không cần CUDA/Torch |
| **Edge GPU (`RTX 5060 sm_120` / Jetson)** | `uv sync --python 3.12 --extra gpu` | `torch` + `torchvision` + `onnxruntime-gpu` + `tensorrt-cu12` + `nvidia-ml-py` (`openvino`/`onnx` sẵn ở core cho `export`) |
| **Qdrant Vector Backend** | `--extra qdrant` | Kéo tùy chọn `qdrant-client` cho `QdrantVectorGallery` (P1 Central) |
| **Dev & Test Tooling** | `uv sync --group dev ...` | Cài `pytest`, `ruff`, `mypy`, `hypothesis`, `types-PyYAML` (PEP 735 dependency group) |
| **Optional Rust PyO3 (`cv_edge_sdk_rs`)** | `uvx maturin build --release -m crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels && uv pip install --reinstall /tmp/sdk_wheels/*.whl` | Tăng tốc Rust cho `UnifiedTracker` & `VectorGallery` SIMD (pure-Python luôn sẵn sàng làm fallback) |

---

## Mục lục tài liệu dự án

| Tài liệu | Nội dung chính |
|---|---|
| **[STATUS.md](./STATUS.md)** | Trạng thái milestone `M0–M3` và **Benchmark & Parity Ledger** (khởi tạo `TBD`, chỉ ghi số đo thật từ script sau khi chạy) |
| **[LESSONS.md](./LESSONS.md)** | Bài học kế thừa từ P1 & P2 (`Pre-Code Research`) tách riêng khỏi nhật ký sự cố thực thi (`Post-Execution Incidents`) |
| **[01 — PRD & Scope](./docs/01-PRD-AND-SCOPE.md)** | Bài toán Rule of Two/Three, Consumers `P1–P4`, Goals/Non-Goals, KPIs định lượng & lộ trình `M0–M3` |
| **[02 — System Architecture](./docs/02-ARCHITECTURE.md)** | Cấu trúc dual-package, bảng ánh xạ trích xuất từ P1 & P2, ranh giới bản quyền/dependency và hợp đồng taxonomy-agnostic |
| **[03 — Error Registry & Conventions](./docs/03-ERROR-REGISTRY-AND-CONVENTIONS.md)** | Thiết kế `ErrorRegistry` giải quyết xung đột P1/P2, chuẩn JSON Log, rate-limit `10s` & superset credential scrubbing |
| **[M1 Design Spec](./docs/superpowers/specs/2026-12-11-m1-core-sdk-and-rust-acceleration-design.md)** | Đặc tả triển khai chi tiết Milestone `M1` (đã qua Adversarial Spec Audit): Layer 6+2 first, Python Core + Rust `cv_edge_sdk_rs` + Parity Tests |

### Architecture Decision Records (ADRs)

- **[ADR-001](./docs/adr/ADR-001-dual-package-python-core-and-optional-rust-pyo3.md):** Kiến trúc Dual-Package (`cv-edge-sdk` pure-Python + optional `crates/cv-edge-sdk-rs` `PyO3`)
- **[ADR-002](./docs/adr/ADR-002-extensible-error-registry-and-taxonomy-agnostic-contracts.md):** `ErrorRegistry` mở rộng được & Hợp đồng dữ liệu độc lập Taxonomy (`taxonomy-agnostic`)
- **[ADR-003](./docs/adr/ADR-003-inference-runner-isolation-and-trt-lifecycle-safety.md):** Cô lập Backend Inference (`ORT`/`OpenVINO`/`TRT`), Singleton `_TRT_LOGGER` & Cấu hình hóa `param_cap`
- **[ADR-004](./docs/adr/ADR-004-thin-sdk-scope-and-retrofit-order.md):** Ranh giới SDK mỏng (không VMS/Domain Logic) & Trình tự Retrofit (`M1` độc lập -> `M2` P2 -> `M3` P1)
