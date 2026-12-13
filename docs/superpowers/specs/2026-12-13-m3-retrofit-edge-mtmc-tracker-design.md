# Milestone M3 Design Spec — Thin Retrofit of `edge-mtmc-tracker` (`P1`) onto `cv-edge-sdk`

> **Trạng thái:** Approved Execution Spec (`M3a` + `M3b`) · **Chiến lược:** Approach A (Thin Retrofit + Minimal SDK Prep)  
> **Repos:** `cv-edge-sdk` (`ed684b9` + `M3a`) -> `edge-mtmc-tracker` (`main`)

---

## 1. Mục tiêu & Phạm vi (Scope)

Di trú tầng hạ tầng tái sử dụng của **Project 1 (`edge-mtmc-tracker`)** sang sử dụng `cv-edge-sdk` (`PyPI`/`git` rev-pinned + `cv_edge_sdk_rs` PyO3), đồng thời **loại bỏ hoàn toàn crate Rust trùng lặp `crates/sct-rs/` (`edge_mtmc_sct_rs`)**.

### Nguyên tắc bảo toàn (Invariants)
- Giữ nguyên toàn bộ nghiệp vụ P1 tại `edge-mtmc-tracker`: `edge/ingest.py` (`seqinfo.ini`, ring buffer RTSP, FFmpeg NVDEC riêng P1), `tracking/sct/cmc.py` (`CMCConfig.downscale: int`, `.npz` pickle-free cache, fallback reason strings), `analytics/` (`DualRateMOD`, rules, FSM), `central/` (NATS JetStream consumers, FastAPI API, webhooks, verifier, store, cloud sync, OTLP), `common/nats_utils.py`, `cloud/worker/` (Cloudflare Worker UI/D1).
- Không thay đổi contract public (`ErrorCode`, `ERROR_META`, JSON schemas, `dataclass` types, CLI flags, API endpoints) và ranh giới import lazy (`torch`/`tensorrt`/`cv2`/`qdrant_client`/`cv_edge_sdk_rs`).

---

## 2. `M3a` Tiny SDK Prep (trước khi pin SHA)

1. **`src/cv_edge_sdk/tracking/tracker.py`:** Sửa `UnifiedTrackerConfig.size_ratio_max` từ `Field(default=None, gt=1.0)` thành `Field(default=None, ge=1.0)` để khớp P1 (`size_ratio_max >= 1.0`).
2. **`tests/unit/test_tracking_and_reid.py`:** Bổ sung unit test kiểm chứng `UnifiedTrackerConfig.p1_cmc_preset(size_ratio_max=1.0)` trên cả backend Python và Rust (`cv_edge_sdk_rs`).

---

## 3. Bảng Ánh xạ Retrofit `edge-mtmc-tracker` (`M3b`)

| Module P1 | Đích SDK (`cv_edge_sdk` / `cv_edge_sdk_rs`) | Chi tiết hợp đồng cần bảo toàn |
|---|---|---|
| `common/errors.py` | `cv_edge_sdk.observability.errors` | Giữ 29 `ErrorCode` & `ERROR_META` P1 (`CV_MODEL_005=("P2", True)`, `CV_MTMC_004=("P0", False)`, `CV_API_001=("P3", False, 400)`); tạo `P1_ERROR_REGISTRY` + `AppError(SdkAppError)` covariant `.code` + `wrap_sdk_error`. |
| `common/logging.py` | `cv_edge_sdk.observability.logging` | Ủy quyền `scrub_secrets` & `StructuredLogger` (`edge_node_id`, `clock`), giữ default `stream=sys.stdout` khi `stream is None`. |
| `common/trt_runtime.py` | `cv_edge_sdk.inference.{runner,trt}` | Ủy quyền `sha256_file`, `sidecar_meta_path`, `get_trt_logger()` (lazy-safe, zero top-level `torch`/`tensorrt`/`cv2`); giữ `TrtEngineMeta`, `read_gpu_device_vram_mb`, fail-closed codes (`CV_MODEL_002`/`CV_MODEL_001`) và dict `infer()`. |
| `central/db.py` | `cv_edge_sdk.runtime.sqlite_wal` | Bọc `SQLiteWalConnection(..., foreign_keys=True, row_factory=sqlite3.Row)`; gán `self._conn.isolation_level = "DEFERRED"` để giữ nguyên tính nguyên tử cho các khối `with self._conn:` và giữ `_require_open_unlocked()` ném `CV_API_004`. |
| `tracking/mtmc/pooling.py` | `cv_edge_sdk.reid.pooling` | Ủy quyền `.pool()` cho `WeightedQualityPooler.pool(..., registry=P1_ERROR_REGISTRY)` (bọc `wrap_sdk_error`), giữ kiểm tra tham số `__init__`. |
| `tracking/reid/quality_gate.py` | `cv_edge_sdk.reid.quality_gate` | Ủy quyền 3 helper (`point_in_polygon`, `compute_pairwise_max_iou`, `compute_crop_sharpness`); giữ state machine `LazyQualityGate`; thêm `"cv_edge_sdk"` vào AST allowlist `test_lazy_reid_gate.py`. |
| `tracking/mtmc/topology.py` | `cv_edge_sdk.reid.topology` | Ủy quyền phép chiếu ground-plane cho `CameraProjector` (giữ `_MIN_W_HOM = 1e-6`, `max_world_dist_m=float("inf")` khi `cam_origin_xyz is None`); giữ `CameraTopology` YAML loader & `SpatioTemporalGraph`. |
| `tracking/mtmc/gallery.py` | `cv_edge_sdk.reid.gallery` | Ủy quyền `InMemoryVectorGallery` vector normalization & cosine search cho `VectorGallery` (auto Rust SIMD/Python), giữ P1 metadata (`local_id`, `tracklet_key`, `received_ms`, `best_quality`, `is_occluded`), `point_uids` rebind và P1 `QdrantVectorGallery` non-fatal shadow reconciliation. |
| `tracking/sct/{cbiou,kalman}.py` | `cv_edge_sdk.tracking.{cbiou,kalman_nsa}` | Ủy quyền core BIoU (`expand_mode="half"`, giữ guard `1e308` per-pair) & NSA Kalman/warp (giữ kiểm tra `np.bool_` + fallback ma trận suy biến); thêm `"cv_edge_sdk"` vào AST allowlists `test_cbiou.py` & `test_nsa_kalman.py`. |
| `tracking/sct/{improved_tracker,rust_backend}.py` | `cv_edge_sdk.tracking.tracker` + `cv_edge_sdk_rs` | Ủy quyền cho `UnifiedTracker(UnifiedTrackerConfig.p1_cmc_preset(...))` (`biou_expand_mode="half"`, `min_lost_buffer_frames=0` khi truyền explicit `lost_track_buffer`, ngược lại `5`); dịch `ImportError -> RuntimeError` ở backend `"rust"`; mặc định `"python"` không eager-import `cv_edge_sdk_rs`. |

---

## 4. Retire `crates/sct-rs/` & CI

- Xóa `crates/sct-rs/` khỏi git, `.github/dependabot.yml`, và bỏ job `rust: Rust (crates/sct-rs)` trong `.github/workflows/ci.yml`.
- Trong `.github/workflows/ci.yml` (`python-unit`), checkout `nkthienai-lucky/cv-edge-sdk` tại `<M3A_SHA>` vào `.sdk-src/`, thêm `.sdk-src/` vào `.gitignore` và `extend-exclude = [".sdk-src"]` trong `[tool.ruff]` (`pyproject.toml`), build wheel `cv_edge_sdk_rs` bằng `.venv/bin/maturin build --release -m .sdk-src/crates/cv-edge-sdk-rs/Cargo.toml ...` và cài vào `.venv`.
- Cập nhật `tests/unit/test_rust_sct_parity.py`: gỡ phần test hàm lẻ (`compute_iou_matrix`/`PyKalmanEngine`/`PyRustSCTCore`) của crate cũ `edge_mtmc_sct_rs`, giữ & chuyển đổi toàn bộ bài test parity `ImprovedSCTTracker` Python-vs-Rust, test thiếu extension (`RuntimeError`) và lazy-import check sang `cv_edge_sdk_rs`.

---

## 5. Exit Gates

- `cv-edge-sdk`: `./ops/verify.sh` PASS 5/5, `CI/python-cpu` + `CI/rust-pyo3` PASS.
- `edge-mtmc-tracker`: `ruff check .` PASS, `pytest tests/unit -m "not gpu"` PASS toàn bộ, `CI` (`lint`, `python-unit`, `python-integration`, `worker`) PASS, `grep` cho `edge_mtmc_sct_rs`/`sct-rs` ra `0` kết quả trên `common/`, `tracking/`, `central/`, `edge/`, `analytics/`, `tests/`, `eval/`, `ops/`, `.github/`, `pyproject.toml`.
