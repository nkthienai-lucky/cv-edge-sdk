# 02 — System Architecture (`cv-edge-sdk`)

- **Ngày lập:** `2026-12-11`
- **Mô hình đóng gói:** Dual-Package trong cùng 1 repository (**Option A**):
  - **Root Python Package (`cv-edge-sdk`, `hatchling`):** `src/cv_edge_sdk/` — cài được trên CPU CI chỉ với `numpy`, `opencv-python-headless`, `pydantic`, `pyyaml`, `scipy`, `onnx`, `openvino` (cùng extras `[cpu]`, `[gpu]`, `[qdrant]` và `[dependency-groups] dev`).
  - **Optional Rust Sub-Crate (`crates/cv-edge-sdk-rs`, `maturin`):** build ra module Python `cv_edge_sdk_rs` (chứa `PyRustUnifiedTracker` và `PyRustVectorGallery`). Khi không có wheel Rust, Python wrapper tự dùng cài đặt NumPy/SciPy thuần với parity 100%.

---

## 1. Cấu trúc Thư mục Mục tiêu (`M1`)

```text
cv-edge-sdk/
├── pyproject.toml                       # hatchling + extras [cpu, gpu, qdrant] + [dependency-groups] dev + ruff TID251 + mypy strict
├── ops/
│   └── verify.sh                        # Layer 6 local verify (< 30s), khớp 1-1 với .github/workflows/ci.yml
├── .github/workflows/ci.yml             # Job 1: python-cpu (./ops/verify.sh); Job 2: rust-pyo3 + parity
├── AGENTS.md                            # <= 30 dòng (con trỏ verify & non-mechanizable rules)
├── src/cv_edge_sdk/
│   ├── __init__.py                      # Thiết lập OPENCV_FFMPEG_CAPTURE_OPTIONS trước khi bất kỳ module nào import cv2
│   ├── py.typed
│   ├── observability/
│   │   ├── errors.py                    # ErrorMeta, ErrorRegistry, DEFAULT_ERROR_REGISTRY, AppError
│   │   └── logging.py                   # scrub_secrets (P1+P2 superset), StructuredLogger (10s rate-limit)
│   ├── inference/
│   │   ├── runner.py                    # TensorRunner Protocol, normalize_tensor_shape, read_sidecar_meta, factory
│   │   ├── budget.py                    # count_onnx_params, check_param_budget (optional max_params)
│   │   ├── onnx.py                      # OnnxTensorRunner (CPU / CUDA EP)
│   │   ├── openvino.py                  # OpenVinoTensorRunner (cached ov.Core + optional PrePostProcessor)
│   │   └── trt.py                       # TrtTensorRunner (lazy torch/trt, singleton _TRT_LOGGER, pinned H2D + GPU batched_nms)
│   ├── ingest/
│   │   ├── protocol.py                  # VideoFrame, VideoSourceProtocol, probe_video_stream
│   │   ├── opencv_source.py             # OpenCvVideoSource (resize + jittered RTSP reconnect + secret scrub)
│   │   ├── ffmpeg_nvdec.py              # FFmpegNvdecSource (stderr daemon drain + CV_INGEST_002 CPU fallback)
│   │   └── motion_gate.py               # MotionGateConfig, MotionGateDecision, MotionGate
│   ├── tracking/
│   │   ├── types.py                     # RawDetection, TrackOutput, ClosedTrackRecord (taxonomy-agnostic)
│   │   ├── kalman_nsa.py                # Constant-velocity 8-state Kalman + NSA R-scaling + coasting damping
│   │   ├── cbiou.py                     # Buffered IoU / C-BIoU & IoMin geometry helpers
│   │   ├── cmc.py                       # SparseFlowCMC (affine 2x3 + pickle-free JSON cache)
│   │   └── tracker.py                   # UnifiedTrackerConfig, PythonUnifiedTracker, UnifiedTracker (auto Rust/Py)
│   ├── reid/
│   │   ├── quality_gate.py              # LazyQualityGate, KeyframeCandidate
│   │   ├── pooling.py                   # WeightedQualityPooler, part_aware_cosine_sim
│   │   ├── topology.py                  # CameraTopology, world_sample temporal alignment
│   │   ├── gallery.py                   # VectorGalleryProtocol, GalleryHit, PythonVectorGallery, VectorGallery
│   │   └── qdrant_gallery.py            # QdrantVectorGallery (lazy qdrant_client, isolated for [qdrant])
│   ├── export/
│   │   ├── precision_gate.py            # PrecisionGateReport, evaluate_precision_gate (CV_MODEL_004)
│   │   ├── trt_builder.py               # build_trt_engine (fp16/int8, pure-INT8 sm_120 guard, .meta.json)
│   │   └── openvino_export.py           # export_openvino_ir (.xml + .bin + .meta.json)
│   └── runtime/
│       ├── sqlite_wal.py                # SQLiteWalConnection (RLock + WAL + busy_timeout)
│       └── live_hub.py                  # LiveFrameHub (thread-safe latest JPEG + metadata pub/sub)
├── crates/cv-edge-sdk-rs/
│   ├── Cargo.toml                       # pyo3 = "0.28" (zero openssl-sys)
│   ├── pyproject.toml                   # maturin build backend
│   └── src/
│       ├── lib.rs                       # PyRustUnifiedTracker + PyRustVectorGallery + strict input guards
│       ├── kalman.rs
│       ├── cbiou.rs
│       ├── lsap.rs
│       ├── tracker.rs                   # C-BIoU + NSA + CMC + Perspective + OC-SORT/ORU + stride_skip
│       └── gallery.rs                   # SIMD-friendly cosine search + O(1) exact_key index + TTL/LRU eviction
├── eval/
│   └── bench_sdk_parity.py              # Parity & throughput benchmark cho Rust vs Python và runners
└── tests/
    └── unit/                            # AST import-boundary, hypothesis properties, real fixtures, parity
```

---

## 2. Bảng Ánh xạ Trích xuất từ P1 & P2

| Module SDK | Nguồn P1 (`edge-mtmc-tracker`) | Nguồn P2 (`smart-traffic-vn`) | Điểm hợp nhất chính |
|---|---|---|---|
| `observability.errors` | `common/errors.py` | `src/traffic_vn/errors.py` | `ErrorRegistry` cho phép override metadata (`CV_MODEL_002/005`, `CV_API_001`) |
| `observability.logging` | `common/logging.py` | `src/traffic_vn/logging_utils.py` | Gộp `edge_node_id`/`trace_id` (P1) + `_KGAT_RE`/`kaggle_key` scrub (P2), chuẩn hóa param `clock` |
| `inference.*` | `common/trt_runtime.py`, `edge/detectors/base.py` | `runtime/backends.py`, `runtime/trt_backend.py`, `detectors/budget.py` | Singleton `_TRT_LOGGER` + lazy import (P1) + GPU `batched_nms` / OpenVINO `PrePostProcessor` (P2) + `param_cap` tùy chọn |
| `ingest.*` | `edge/ingest.py` (RTSP/NVDEC) | `runtime/ingest.py`, `runtime/motion_gate.py` | Chuẩn hóa `VideoSourceProtocol` (`__iter__` + `open`/`read`/`close`), `FFmpegNvdecSource` (`-timeout` RTSP + `CV_INGEST_002` fallback), `MotionGate`; MOT sequence reader & `FramePacket` adapter giữ tại P1 |
| `tracking.*` | `tracking/sct/*`, `crates/sct-rs/*` | `tracking/*`, `crates/tracker-rs/*` | Hợp nhất 1 tracker lõi có cờ bật/tắt `cmc_enabled`, `perspective_enabled`, `ocm_weight`, `enable_oru`, `is_stride_skip`, `ClosedTrackRecord`; **không hard-code class `0..5`** |
| `reid.*` | `tracking/reid/quality_gate.py`, `tracking/mtmc/{pooling,topology,gallery}.py` | `reid/{quality_gate,pooling}.py`, `mtmc/{topology,gallery}.py`, `crates/tracker-rs/src/gallery.rs` | `VectorGallery` dùng generic `exact_key` index (thay cho cứng `plate_text`), giữ `part_vis` tùy chọn; `Qdrant` tách ra `qdrant_gallery.py` |
| `export.*` | *(P1 inline export)* | `ops/export_nano.py` | Tái sử dụng `PrecisionGateReport` (`CV_MODEL_004`), pure-INT8 `sm_120` guard, ghi `imgsz_hw` + `sha256` vào `.meta.json` |
| `runtime.*` | `central/store.py` (WAL pattern) | `runtime/storage.py`, `runtime/pipeline.py` (`LiveFrameHub`) | Trích base `SQLiteWalConnection` & `LiveFrameHub`; bảng SQLite nghiệp vụ giữ tại từng app |

---

## 3. Ranh giới Dependency & Bản quyền (`TID251` + AST Gate)

1. **`ultralytics` (`AGPL-3.0`):** Cấm hoàn toàn trong toàn bộ `cv-edge-sdk` (kể cả `tests/`). Chỉ app tiêu thụ mới được giữ adapter offline nếu cần.
2. **`cv2.imshow`:** Cấm hoàn toàn (Headless Edge SDK).
3. **Heavy GPU / Torch (`torch`, `torchvision`, `tensorrt`):** Chỉ được import **lazy bên trong** `inference/trt.py` và `export/trt_builder.py` (cấm ở top-level package `__init__.py` hoặc các module CPU).
4. **`qdrant_client`:** Chỉ được import bên trong `reid/qdrant_gallery.py`.
5. **Rust Dependencies:** Cấm tuyệt đối `openssl-sys` trong `crates/cv-edge-sdk-rs/Cargo.lock` (chỉ dùng `pyo3` thuần hoặc `rustls` nếu sau này có TLS).
