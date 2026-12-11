# M1 Design Spec — Core SDK (`cv-edge-sdk`) & Optional Rust Acceleration (`cv_edge_sdk_rs`)

- **Ngày lập:** `2026-12-11`
- **Trạng thái:** `Approved (Adversarial Spec Audited — 4 Critical, 5 Major, 6 Minor Resolved)`
- **Phạm vi Milestone:** `M1` — Dựng thư viện dùng chung **`cv-edge-sdk`** (Pure Python `hatchling`) + optional Rust `PyO3 0.28` sub-crate **`crates/cv-edge-sdk-rs`** (`maturin`, module `cv_edge_sdk_rs`) **hoàn toàn độc lập** (chưa sửa `edge-mtmc-tracker` hay `smart-traffic-vn`), kèm Layer 6+2 CI, parity tests và benchmark ledger thật.

---

## 1. Mục tiêu, Rollout Order & Ranh giới Phạm vi `M1`

### 1.1. Rollout Order (Tuân thủ 7-Layer Deterministic Guardrails)
Triển khai `M1` theo đúng thứ tự 6 Task tuần tự (mỗi Task có unit/contract/property test đi kèm trước khi sang Task kế tiếp):
1. **Task 1 — Dựng Layer 6 + Layer 2 + Layer 7 trước khi viết code tính năng:**
   - `pyproject.toml` (root pure Python `hatchling`), `.github/workflows/ci.yml`, `./ops/verify.sh` (`< 30s`), `AGENTS.md` (`<= 30` dòng), `src/cv_edge_sdk/__init__.py` (thiết lập `OPENCV_FFMPEG_CAPTURE_OPTIONS`), và `tests/unit/test_import_boundaries.py`.
2. **Task 2 — Layer 1 + Layer 5 (`observability`):**
   - `cv_edge_sdk.observability.errors` (`ErrorMeta`, `ErrorRegistry`, `CORE_ERROR_META`, `DEFAULT_ERROR_REGISTRY`, `AppError`).
   - `cv_edge_sdk.observability.logging` (`scrub_secrets` superset P1+P2, `StructuredLogger`, `get_logger`).
3. **Task 3 — Inference & Export (`inference` + `export`):**
   - `cv_edge_sdk.inference.{runner,budget,onnx,openvino,trt}` + `cv_edge_sdk.export.{precision_gate,trt_builder,openvino_export}`.
4. **Task 4 — Media Ingest, `MotionGate` & Base Runtime (`ingest` + `runtime`):**
   - `cv_edge_sdk.ingest.{protocol,opencv_source,ffmpeg_nvdec,motion_gate}` + `cv_edge_sdk.runtime.{sqlite_wal,live_hub}`.
5. **Task 5 — Taxonomy-Agnostic Tracking Core, Re-ID/MTMC Primitives & Rust `cv_edge_sdk_rs`:**
   - Python pure implementations (`tracking/*`, `reid/*`) + Rust crate (`crates/cv-edge-sdk-rs/*` với `Cargo.lock` không `openssl-sys`) + auto-fallback wrappers (`UnifiedTracker`, `VectorGallery`).
6. **Task 6 — Layer 3 Verification, Rust↔Python Parity & Real-Fixture Benchmark Ledger:**
   - `hypothesis` property tests, `onnx.helper` (`ir_version=10`) & OpenVINO/TRT parity, synthetic MP4 ingest tests, Rust↔Python parity (`tracker <= 1e-9`, `gallery <= 1e-6`), chạy `eval/bench_sdk_parity.py` và ghi số đo thật vào `STATUS.md`.

### 1.2. Non-Goals trong `M1`
- **Không chỉnh sửa** bất kỳ file code hay config nào trong `smart-traffic-vn/` (thuộc **`M2`**) hoặc `edge-mtmc-tracker/` (thuộc **`M3`**).
- **Không đưa vào SDK:** VN 4-Corner LPD/Warp, 2-Line Split, `NanoPlateCRNN`, VN Plate Regex Grammar, `AsyncLprWorker`, Homography Speed, Violation FSM, Data-Centric Active Learning, `FastAPI` routes/HTML, `NATS`, `DualRateMOD`, Cloudflare Workers, hay offline MOT sequence reader.

---

## 2. Task 1 — Packaging, Layer 2 Static Analysis & Layer 6 CI (`pyproject.toml`, `verify.sh`, `ci.yml`)

### 2.1. Root `pyproject.toml` (`hatchling`, Pure Python)
Đặt `onnx` và `openvino` trong `dependencies` cốt lõi để vừa hỗ trợ CI CPU, vừa cho phép `smart-traffic-vn` (`--extra gpu` ở `M2`) chạy `export_nano.py --target all` (xuất đồng thời TensorRT & OpenVINO IR) mà không đụng `conflicts = [[cpu, gpu]]`:

```toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "cv-edge-sdk"
version = "0.1.0"
description = "Shared thin Edge CV SDK (observability, inference, ingest, tracking, reid, export, runtime)"
readme = "README.md"
license = { text = "MIT" }
requires-python = ">=3.12,<3.13"
dependencies = [
    "numpy>=2.0.0",
    "onnx>=1.17.0",
    "opencv-python-headless>=4.10.0",
    "openvino>=2024.6.0",
    "pydantic>=2.9.0",
    "pyyaml>=6.0.2",
    "scipy>=1.14.0",
]

[project.optional-dependencies]
cpu = [
    "onnxruntime>=1.20.0,<1.27.0",
]
gpu = [
    "onnxruntime-gpu>=1.20.0,<1.27.0",
    "onnxslim>=0.1.50",
    "nvidia-ml-py>=12.560.0",
    "tensorrt-cu12>=10.8.0,<11",
    "torch>=2.7.0",
    "torchvision>=0.22.0",
]
qdrant = [
    "qdrant-client>=1.12.0",
]

[dependency-groups]
dev = [
    "hypothesis>=6.120.0",
    "mypy>=1.14.0",
    "pytest>=8.3.0",
    "ruff>=0.8.0",
    "types-PyYAML>=6.0.12",
]

[tool.hatch.build.targets.wheel]
packages = ["src/cv_edge_sdk"]

[tool.uv]
package = true
conflicts = [[{ extra = "cpu" }, { extra = "gpu" }]]
override-dependencies = ["opencv-python; sys_platform == 'never'"]

[tool.uv.sources]
torch = [{ index = "pytorch-cu128" }]
torchvision = [{ index = "pytorch-cu128" }]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

### 2.2. Layer 2 (`ruff TID251` + `mypy --strict`)
- `[tool.ruff]`: `target-version = "py312"`, `line-length = 100`.
- `[tool.ruff.lint]`: `select = ["E", "F", "I", "UP", "B", "SIM", "TID251"]`.
- `[tool.ruff.lint.flake8-tidy-imports.banned-api]`:
  - `"ultralytics"`: *"AGPL-3.0 boundary: ultralytics is strictly forbidden in cv-edge-sdk."* (không ngoại lệ cho bất kỳ file nào).
  - `"cv2.imshow"`: *"Headless Edge SDK: cv2.imshow is banned."*
  - `"torch"` / `"torchvision"` / `"tensorrt"`: *"GPU/Torch isolation: only permitted inside inference/trt.py and export/trt_builder.py."*
  - `"qdrant_client"`: *"Optional backend isolation: qdrant_client is only permitted inside reid/qdrant_gallery.py."*
- `[tool.ruff.lint.per-file-ignores]`: chỉ mở `TID251` cho `src/cv_edge_sdk/inference/trt.py`, `src/cv_edge_sdk/export/trt_builder.py`, `src/cv_edge_sdk/reid/qdrant_gallery.py`. Test AST `test_import_boundaries.py` quét toàn bộ `src/`, `tests/`, `eval/`, `ops/` để bảo đảm:
  - Không có `ultralytics`, `cv2.imshow`, `from cv2 import imshow`, `getattr(cv2, "imshow")`, `importlib.import_module(...)` hoặc `__import__(...)` lách luật ở **bất kỳ file nào** (kể cả 3 file mở ngoại lệ).
  - `trt.py` và `trt_builder.py` **không** được import `qdrant_client`, và `qdrant_gallery.py` **không** được import `torch`/`torchvision`/`tensorrt`.
  - Mọi import `torch`/`torchvision`/`tensorrt`/`qdrant_client` đều nằm bên trong thân hàm/method (không nằm ở `Module.body` top-level).
- `[tool.mypy]`: `python_version = "3.12"`, `strict = true`, `warn_unreachable = true`, `disallow_any_generics = true`. Overrides `ignore_missing_imports = true` cho đầy đủ submodule patterns:
  `["cv2", "cv2.*", "onnx", "onnx.*", "onnxruntime", "onnxruntime.*", "openvino", "openvino.*", "pynvml", "qdrant_client", "qdrant_client.*", "scipy.*", "tensorrt", "tensorrt.*", "torch", "torch.*", "torchvision", "torchvision.*", "cv_edge_sdk_rs", "cv_edge_sdk_rs.*"]`.

### 2.3. Layer 6 (`./ops/verify.sh` & `.github/workflows/ci.yml`) & Layer 7 (`AGENTS.md`)
- `./ops/verify.sh`:
  - Thêm `$HOME/.cargo/bin` vào `PATH` nếu tồn tại.
  - Chạy tuần tự:
    1. `ruff format --check .`
    2. `ruff check .`
    3. `mypy src/cv_edge_sdk`
    4. `pytest tests/unit -q`
    5. Nếu có `cargo` và tồn tại `crates/cv-edge-sdk-rs/Cargo.toml`: `cargo test --manifest-path crates/cv-edge-sdk-rs/Cargo.toml` và kiểm tra `crates/cv-edge-sdk-rs/Cargo.lock` tồn tại + không chứa `openssl-sys`.
- `.github/workflows/ci.yml`:
  - Job `python-cpu`: setup Python `3.12`, `uv sync --python 3.12 --extra cpu --extra qdrant`, chạy `./ops/verify.sh` (giúp test luôn cả đường dẫn `QdrantVectorGallery` với `qdrant_client.models` thật mà không ép consumer cài `qdrant` mặc định).
  - Job `rust-pyo3`: setup Rust stable + Python `3.12` (`--extra cpu --extra qdrant`), build wheel `crates/cv-edge-sdk-rs` bằng `uvx maturin build --release -m crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels`, cài bằng `uv pip install --reinstall /tmp/sdk_wheels/*.whl`, chạy `cargo test` và `pytest tests/unit -q` (kích hoạt toàn bộ test parity Rust↔Python thật).
- `AGENTS.md` (`<= 30` dòng): chỉ chứa lệnh `./ops/verify.sh`, cấu trúc thư mục, lệnh build wheel Rust (`uvx maturin build --release ...`, không dùng `uv run --with maturin maturin develop`), và quy tắc không cơ khí hóa được (`STATUS.md` real-only, `LESSONS.md` incident log).

---

## 3. Task 2 — Observability (`cv_edge_sdk.observability`)

### 3.1. `errors.py`
- `Severity = Literal["P0", "P1", "P2", "P3"]`
- `@dataclass(frozen=True, slots=True) class ErrorMeta(severity: Severity, retryable: bool, http_status: int | None = None)`
- `_CODE_PATTERN = re.compile(r"^CV_[A-Z0-9]+_[0-9]{3}$")`
- `class ErrorRegistry`:
  - Lưu mapping bất biến nội bộ `_entries: dict[str, ErrorMeta]`.
  - `__init__(entries: Mapping[str, ErrorMeta])` — validate mọi key khớp `_CODE_PATTERN`.
  - `get(code: str) -> ErrorMeta | None`
  - `require(code: str) -> ErrorMeta` (raises `KeyError` rõ ràng nếu chưa đăng ký — tuyệt đối không fallback im lặng)
  - `extend(overrides: Mapping[str, ErrorMeta]) -> ErrorRegistry` (trả về registry mới đã merge `overrides`, validate key)
  - `meta_of(exc: AppError) -> ErrorMeta`
  - `__contains__`, `codes() -> frozenset[str]`.
- `CORE_ERROR_META` và `DEFAULT_ERROR_REGISTRY`: chứa đầy đủ **15 mã lõi** trong [03-ERROR-REGISTRY-AND-CONVENTIONS.md](../../03-ERROR-REGISTRY-AND-CONVENTIONS.md) (bao gồm cả `CV_MTMC_002` và `CV_MTMC_004`).
- `class AppError(Exception)`:
  - `__init__(self, code: str, message: str, details: Mapping[str, Any] | None = None, *, registry: ErrorRegistry | None = None)`
  - Giữ nguyên `self.code = code` (bảo toàn `.code.value` cho `StrEnum` của P1/P2) và cung cấp `@property def code_str(self) -> str`.
  - `@property def meta(self) -> ErrorMeta`: gọi `(self._registry or DEFAULT_ERROR_REGISTRY).require(self.code_str)`.
  - `def meta_in(self, registry: ErrorRegistry) -> ErrorMeta`: cho phép app tra cứu metadata theo registry riêng của app ngay cả khi exception phát sinh từ một helper nội bộ SDK.

### 3.2. `logging.py`
- `scrub_secrets(value: Any) -> Any`: hợp nhất superset của P1 + P2:
  - URI credentials (`rtsp://user:pass@host` -> `rtsp://***:***@host`)
  - `Bearer <token>`, `Basic <token>` (`_is_plausible_basic_token`)
  - `_KGAT_RE` (`\bKGAT_[A-Za-z0-9_-]+\b` -> `[REDACTED]`)
  - `_KV_SECRET_RE` & `_SENSITIVE_KEY_RE` gồm `password|passwd|secret|token|api[-_]?key|authorization|dsn|kaggle[-_]?key`.
- `StructuredLogger`:
  - `__init__(self, service: str, edge_node_id: str | None = None, clock: Callable[[], float] = time.monotonic, stream: TextIO | None = None, *, rate_limit_sec: float = 10.0)`
  - Cho phép truyền `edge_node_id`, `clock`, `stream` cả positional lẫn keyword để giữ tương thích gọi từ P1 (`StructuredLogger("svc", "node1", clock)`); app P2 khi retrofit dùng wrapper mỏng ánh xạ `clock_fn -> clock`.
  - Thread-safe bằng `threading.Lock`, rate-limit theo `(cam_id, code_str)` với cửa sổ `rate_limit_sec`, xuất JSON 1 dòng gồm: `ts_iso`, `level`, `service`, `edge_node_id`, `cam_id`, `frame_id`, `trace_id`, `error_code`, `msg`, `latency_ms`, `suppressed_count`, `context`.
  - `get_logger(service: str, edge_node_id: str | None = None, clock: Callable[[], float] = time.monotonic, stream: TextIO | None = None, *, rate_limit_sec: float = 10.0) -> StructuredLogger` (gõ kiểu đầy đủ cho `mypy --strict`).

---

## 4. Task 3 — Inference Runners, Budget & Export (`inference` + `export`)

### 4.1. `inference/runner.py` & `inference/budget.py`
- `TensorRunner(Protocol)` (`@runtime_checkable`):
  - Properties: `backend_name: str`, `input_name: str`, `output_name: str`, `output_names: tuple[str, ...]`, `input_shape: tuple[int | None, ...]`, `output_shape: tuple[int | None, ...]`, `param_count: int | None`, `imgsz_hw: tuple[int, int] | None`.
  - Methods: `infer(self, batch: np.ndarray) -> np.ndarray`.
- **Hợp đồng Sidecar `.meta.json` thống nhất (Superset P1 + P2):**
  - Schema v1 chuẩn phát ra khi export gồm đầy đủ các khóa: `schema_version`, `precision`, `trt_version`, `sm_capability`, `onnx_sha256`, `engine_sha256`, `param_count`, `imgsz_hw`, `input_name`, `output_names`, `input_shapes` (`{"min": ..., "opt": ..., "max": ...}`), `created_at_iso`.
  - `read_sidecar_meta(model_path: Path | str) -> dict[str, Any]` tự động chuẩn hóa tương thích ngược nếu đọc file cũ của P2 (`tensorrt_version` -> `trt_version`, `output_name` -> `output_names=[output_name]`, `input_shape` -> `input_shapes`).
- `normalize_tensor_shape(dims: Sequence[Any]) -> tuple[int | None, ...]`.
- `count_onnx_params(onnx_path: Path, *, registry: ErrorRegistry | None = None) -> int`: đếm initializer weights không load external data, raise `CV_MODEL_001` nếu thiếu file.
- `check_param_budget(param_count: int, onnx_path: Path | None = None, *, param_cap: int | None = None, max_onnx_mb: float | None = None, registry: ErrorRegistry | None = None) -> None`: chỉ kiểm tra khi `param_cap`/`max_onnx_mb` khác `None`, raise `CV_MODEL_005` nếu vượt.
- `create_tensor_runner(model_path: Path | str, backend: Literal["onnx_cpu", "onnx_cuda", "openvino_cpu", "trt_fp16", "trt_int8"], *, param_cap: int | None = None, max_onnx_mb: float | None = None, device: str = "cuda:0", require_cuda: bool = False, cache_dir: Path | str | None = None, verify_sha256: bool = True, strict_meta: bool = False, registry: ErrorRegistry | None = None) -> TensorRunner` (giữ đúng thứ tự tham số `(model_path, backend, ...)` của P2).

### 4.2. `inference/onnx.py`, `inference/openvino.py`, `inference/trt.py`
- **`OnnxTensorRunner`**:
  - Lazy import `onnxruntime`. Hỗ trợ `CPUExecutionProvider` và `CUDAExecutionProvider`; khi `require_cuda=True`, kiểm tra `session.get_providers()` chứa `CUDAExecutionProvider`, nếu không raise `CV_MODEL_002`.
  - Đọc `param_count` từ `.meta.json` hoặc `count_onnx_params`, kiểm tra `check_param_budget` khi `param_cap` được đặt.
- **`OpenVinoTensorRunner`**:
  - Lazy import `openvino`. Cache `ov.Core` theo `resolved_cache_dir: str` (dạng `_OV_CORES: dict[str, Any]` bảo vệ bằng `threading.Lock`) để các test dùng `tmp_path` độc lập không giẫm lên `CACHE_DIR` của nhau.
  - `infer(batch: np.ndarray) -> np.ndarray` luôn nhận tensor `float32 NCHW` đồng nhất `TensorRunner`.
  - Hỗ trợ riêng `infer_bgr_letterbox(frame_bgr, *, imgsz_hw, conf_thres, iou_thres, max_det, agnostic_nms, class_indices: Sequence[int] | None = None)` lazily compile thêm `PrePostProcessor` request (`u8 NHWC -> BGR->RGB -> f32 -> scale 255.0`) trên lần gọi đầu.
- **`TrtTensorRunner`** (`inference/trt.py` — file duy nhất trong `inference/` được import `tensorrt`/`torch`/`torchvision`):
  - Import `tensorrt`, `torch`, `torchvision.ops.batched_nms` **lazy bên trong hàm/method**.
  - **Process-lifetime singleton `_TRT_LOGGER`** bảo vệ bằng `_TRT_LOGGER_LOCK` (`threading.Lock`) chống lỗi TensorRT GC Use-After-Free.
  - `sha256_file(path)`, xác thực sidecar `.meta.json` (`verify_sha256`, `strict_meta` kiểm tra `trt_version` major, `sm_capability`, `engine_sha256` theo P1), và `param_cap: int | None = None`.
  - Thuộc tính `.meta` trả về đối tượng `EngineMeta` có đủ `.output_names`, `.input_shapes`, `.trt_version`, `.engine_sha256`, `.imgsz_hw`, `.param_count`.
  - Cung cấp đầy đủ các API phục vụ cả P1 & P2:
    - `infer(batch: np.ndarray) -> np.ndarray` (chuẩn `TensorRunner`)
    - `infer_gpu_tensors(input_tensor: Any) -> dict[str, Any]` (nhận và trả `torch.Tensor` trên GPU, zero D2H copy cho P1 `TrtDetector`)
    - `warmup(iters: int = 2) -> None`
    - `infer_bgr_letterbox(...)` & `infer_batch_bgr_letterbox(...)` sử dụng pinned H2D + GPU `batched_nms` với `class_indices: Sequence[int] | None = None` và `agnostic_nms: bool = False` (không hard-code `_CANONICAL_COCO_INDICES`).

### 4.3. `export/{precision_gate,trt_builder,openvino_export}.py`
- `PrecisionGateMetric(BaseModel)` (`extra="forbid"`): `name: str`, `fp32_value: float`, `candidate_value: float`, `drop: float`, `max_allowed_drop: float`, `passed: bool`.
- `PrecisionGateReport(BaseModel)` (`extra="forbid"`): `model_name: str`, `candidate_backend: str`, `fallback_backend: str`, `recommended_backend: str`, `passed: bool`, `error_code: str | None = None`, `metrics: list[PrecisionGateMetric]`.
- `evaluate_precision_gate(model_name: str, fp32_score: float, candidate_score: float, *, metric_name: str = "primary", max_drop: float = 0.015, candidate_backend: str = "trt_int8", fallback_backend: str = "trt_fp16") -> PrecisionGateReport`: kiểm tra `math.isfinite` cho cả 2 điểm (nếu `NaN`/`Inf` -> `passed=False`, `error_code="CV_MODEL_004"`), tính `drop = fp32_score - candidate_score`, trả `error_code=None` khi `passed=True` và `"CV_MODEL_004"` khi rớt cổng.
- `build_trt_engine(onnx_path, engine_path, *, precision="fp16", min_shape=None, opt_shape=None, max_shape=None, calib_batches=None, calib_cache_path=None, imgsz_hw=None, workspace_mb=2048)`:
  - Định nghĩa subclass `_ArrayCalibrator(trt.IInt8EntropyCalibrator2)` **bên trong hàm `build_trt_engine()`** sau khi lazy-import `tensorrt` (không import `tensorrt` ở top-level module).
  - Không bật `BuilderFlag.FP16` khi `precision == "int8"` (tránh `MyelinCheckException` trên TRT 10.16 `sm_120`).
  - Tự ghi `<engine_path>.meta.json` theo schema thống nhất mục §4.1.
- `export_openvino_ir(onnx_path, xml_path, *, input_shape=None, compress_to_fp16=False, imgsz_hw=None)`: xuất `.xml` + `.bin` + `.meta.json`.

---

## 5. Task 4 — Media Ingest, `MotionGate` & Base Runtime (`ingest` + `runtime`)

### 5.1. `ingest/`
- **Thiết lập sớm trong `src/cv_edge_sdk/__init__.py`:** gọi `os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")` trước bất kỳ module nào import `cv2`.
- `VideoFrame(frame_idx: int, ts_ms: int, frame_bgr: np.ndarray, cam_id: str | None = None)` (`@dataclass(frozen=True, slots=True)`).
- `VideoSourceProtocol(Protocol)`: `width`, `height`, `fps`, `active_kind`, `open() -> None`, `read() -> VideoFrame | None`, `__iter__() -> Iterator[VideoFrame]`, `close() -> None`, `__enter__`/`__exit__`.
- `probe_video_stream(source_uri: str | Path, *, registry: ErrorRegistry | None = None) -> tuple[int, int, float]` (scrub `source_uri` trước khi log/raise `CV_INGEST_001`).
- `OpenCvVideoSource`: hỗ trợ file và RTSP/HTTP, `open()`/`read()`/`__iter__()`/`close()`, optional resize `(target_width, target_height)`, jittered exponential backoff reconnect cho live stream, scrub credentials trước mọi log.
- `FFmpegNvdecSource`: khởi chạy `ffmpeg -hwaccel cuda` đọc `bgr24` raw pipe; truyền `-timeout <us>` trước `-i` cho nguồn `rtsp://`/`rtsps://`; dùng daemon thread drain `stderr` vào bounded `deque(maxlen=32)` (chống pipe deadlock); nếu NVDEC fail (`CV_INGEST_002`), log rate-limited và tự fallback sang `OpenCvVideoSource` CPU. (Các adapter chuyên biệt ở P1 như `RTSPThreadedSource` latest-frame ring buffer hoặc `MOTSequenceSource` giữ ở P1 bọc quanh `VideoSourceProtocol`/`probe_video_stream`).
- `MotionGateConfig`, `MotionGateDecision`, `MotionGate`: chuẩn từ P2 (`enabled`, `downscale_width`, `downscale_height`, `pixel_diff_threshold`, `min_changed_ratio`, `hold_frames`, `max_skip_frames`).

### 5.2. `runtime/`
- `SQLiteWalConnection`:
  - Wrapper thread-safe (`threading.RLock`) hỗ trợ cả file path lẫn `":memory:"` (bỏ qua `mkdir` & `PRAGMA journal_mode=WAL` khi `db_path == ":memory:"`), mở SQLite với `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`, tùy chọn `foreign_keys: bool = False`, `check_same_thread=False`.
  - Cung cấp `execute`, `executemany`, `executescript`, `fetchall`, `fetchone`, `transaction()` context manager, `query_journal_mode()`, `close()`. Không chứa bảng nghiệp vụ cụ thể.
- `LiveFrameHub`:
  - Thread-safe (`threading.Condition`) pub/sub frame JPEG mới nhất + metadata payload:
    `publish(payload: Mapping[str, Any], *, jpeg_bytes: bytes | None = None, jpeg_b64: str | None = None) -> int`
    `snapshot(*, include_frame: bool = True) -> tuple[int, dict[str, Any] | None]`
    `wait_for_jpeg(last_seq: int, timeout_sec: float = 1.0) -> tuple[int, bytes | None]`.

---

## 6. Task 5 — Taxonomy-Agnostic Tracking, Re-ID Primitives & Rust `cv_edge_sdk_rs`

### 6.1. `tracking/` (Taxonomy-Agnostic, Hỗ trợ Parity P1 & P2)
- `types.py`:
  - `RawDetection(xyxy: tuple[float, float, float, float], conf: float, class_id: int)`
  - `TrackOutput(track_id: int, xyxy: tuple[float, float, float, float], conf: float, class_id: int, age_frames: int, time_since_update: int, hits: int, foot_xy: tuple[float, float], is_occluded: bool)`
  - `ClosedTrackRecord(track_id: int, class_id: int, start_ts_ms: int, end_ts_ms: int, total_frames: int)`
- `kalman_nsa.py`: `KalmanConfig` (đầy đủ `sigma_p`, `sigma_s`, `sigma_qp`, `sigma_qs`, `sigma_qv`, `sigma_qvs`, `use_nsa_kalman`, `nsa_alpha_min`, `nsa_alpha_max`, `coasting_velocity_damping`), 8-state `(xc, yc, w, h, vx, vy, vw, vh)` Kalman filter + `warp_kalman_state(mean, cov, affine_2x3)` cho CMC.
- `cbiou.py`: `compute_biou_matrix` (hỗ trợ cả scalar `beta` lẫn per-box vector `(beta_a, beta_b)` cho perspective scaling), `compute_iou_matrix`, `compute_iomin_matrix`, `linear_match`.
- `cmc.py`:
  - `CMCConfig` (`downscale`, `max_corners`, `quality_level`, `min_distance`, `block_size`, `mask_margin_px`, `mask_conf_threshold`, `ransac_reproj_threshold`, `min_features`, `min_inliers`, `min_scale`, `max_scale`, `max_translation_ratio`, `max_gap_ms`).
  - `SparseFlowCMC`: `estimate(frame_bgr, mask_boxes=None, *, frame_id=None, ts_ms=None) -> np.ndarray`, `reset()`, `last_fallback_reason: str | None`, `load_warp_cache(path)` / `save_warp_cache(path)` (JSON pickle-free, lazy `cv2`).
- `tracker.py`:
  - `UnifiedTrackerConfig` (Pydantic `extra="forbid"`):
    - Tham số cascade & buffer: `high_conf`, `conf_low`, `activation_thres`, `min_consecutive_frames`, `instant_confirm_conf`, `fast_confirm_conf`, `tentative_max_miss`, `tentative_iou_threshold`, `stage3_max_tsu`, `lost_track_buffer_frames`, `frame_rate`, `buffer_seconds: float | None`, `beta_1`, `b_base`, `min_biou_s1`, `min_biou_s2`, `min_biou_s3`, `occlusion_iou_threshold`, `kalman: KalmanConfig`.
    - Behavioral switches để khớp chính xác cả 2 pipeline P1 và P2:
      - `allocate_id_on_confirm: bool` (`True` cho P1, `False` cho P2)
      - `enable_stage3_ext: bool` (`False` cho P1, `True` cho P2)
      - `enable_stage4_low: bool` (`False` cho P1, `True` cho P2)
      - `enable_class_voting: bool` (`False` cho P1, `True` cho P2)
      - `enable_dup_suppression: bool` (`False` cho P1, `True` cho P2)
      - `enable_spawn_guard: bool` (`False` cho P1, `True` cho P2)
      - `clip_to_frame: bool` (`False` cho P1, `True` cho P2)
      - `emit_coasting_on_predict_only: bool` (`False` cho P1, `True` cho P2)
      - `degenerate_box_policy: Literal["skip", "raise"]` (`"skip"` cho P1, `"raise"` cho validation nghiêm ngặt)
    - Perspective & OC-SORT/ORU: `perspective_enabled`, `y_horizon`, `y_near`, `ocm_weight`, `lost_vel_damping`, `enable_oru`, `direction_gate_enabled`, `min_direction_speed_px`, `cos_thres`.
    - Cross-class & guards (taxonomy-agnostic): `cross_class_matching`, `cross_class_min_biou`, `class_compat_groups: dict[int, int] | None = None`, `size_ratio_max`, `spawn_overlap_iou_max`, `dup_track_iou_thres`, `dup_track_nested_iou`, `dup_track_nested_iomin`.
    - Presets tiện dụng: `@classmethod def p1_cmc_preset(...)` và `@classmethod def p2_perspective_preset(...)`.
  - `PythonUnifiedTracker` và `UnifiedTracker(..., backend: Literal["auto", "rust", "python"] = "auto")`:
    - `update(detections, frame_idx, ts_ms, frame_wh=None, affine_warp=None) -> list[TrackOutput]`
    - `predict_only(frame_idx, ts_ms, frame_wh=None, *, is_stride_skip: bool = False, affine_warp=None) -> list[TrackOutput]`
    - `pop_closed_tracks() -> list[ClosedTrackRecord]`
    - `flush_closed() -> list[ClosedTrackRecord]` (đóng toàn bộ track còn sống khi kết thúc luồng)
    - `reset() -> None`.

### 6.2. `reid/` (Class-Agnostic Primitives + Generic `exact_key` Gallery)
- `quality_gate.py`:
  - `LazyQualityGateConfig` (tiêm `min_area_by_class: dict[str, float]`, `area_ref_by_class: dict[str, float]`, `default_min_area`, `default_area_ref`, `edge_margin_px`, `min_sharpness`, `max_overlap_iou`, `occlusion_threshold`, `viewpoint_shift_deg`, `aspect_shift_ratio`, `refresh_interval_frames`, `exit_rois: list[tuple[str, list[tuple[float, float]]]]`).
  - `KeyframeCandidate(track_id, class_label, frame_idx, ts_ms, xyxy, quality, reason, part_vis, roi_id=None)`.
  - `LazyQualityGate`: hỗ trợ cả luồng 2 pha của P1 (`evaluate(...)` + `commit_keyframe(track_id, frame_idx)` + `on_tracks_closed(track_ids)`) lẫn luồng 1 pha của P2 (`select(...)` với `auto_commit: bool = True`).
- `pooling.py`:
  - `TrackletPrototype(track_id, emb, alt_emb, part_vis, attr_hist, mean_quality, sample_count)`.
  - `WeightedQualityPooler`: hỗ trợ **cả** stateless batch `pool(embeddings, qualities) -> np.ndarray` (P1) **và** stateful dual-prototype per-track `add_observation(...)`, `get_prototype(track_id)`, `prune_stale_tracks(active_ids)` (P2).
  - `part_aware_cosine_sim(q, p, *, part_vis_q=(1.0, 1.0), part_vis_p=(1.0, 1.0), occ_threshold=0.40)`.
- `topology.py`:
  - `CameraCalib(camera_id, image_wh, extrinsic_matrix=None, homography_3x3=None, ground_z0=0.0, cam_origin_xyz=None, max_world_dist_m=80.0, max_meters_per_pixel=0.35)`.
  - `TransitionEdge`, `ZoneTransitionEdge`, `StCheckResult`, `CameraProjector` (canonicalization `H ~ -H` + Jacobian guard), `CameraTopology` (`check_pair`, `world_samples` temporal alignment `|ta - tb| <= max_dt_ms`, nhận injectable `class_compat_groups` & `d_max_by_class` thay vì hard-code).
- `gallery.py`:
  - `GalleryHit(uid, global_id, camera_id, class_label, t_start_ms, t_end_ms, exact_key, sim, part_vis, emb=None, alt_emb=None)`.
  - `VectorGalleryProtocol`, `PythonVectorGallery`, `VectorGallery(..., dim=512, max_entries: int | None = None, backend: Literal["auto", "rust", "python"] = "auto")`:
    - Validate `emb` & `alt_emb`: finite, đúng số chiều, norm `>= 1e-6` (nếu vi phạm raise `AppError("CV_MTMC_001", ...)`).
    - `upsert(uid, global_id, camera_id, class_label, t_start_ms, t_end_ms, emb, *, alt_emb=None, part_vis=(1.0, 1.0), exact_key=None)`
    - `lookup_exact_key(exact_key, *, class_label=None, include_embeddings: bool = False) -> list[GalleryHit]`
    - `search(query_emb, *, top_k=10, class_label=None, allowed_classes: Sequence[str] | None = None, exclude_camera_id=None, exclude_uids: Sequence[str] | None = None, min_t_ms: int | None = None, max_t_ms: int | None = None, min_sim=0.0, part_vis_q=(1.0, 1.0)) -> list[GalleryHit]`
    - `rebind_global_id(old_global_id: str, new_global_id: str) -> int`
    - `delete_by_uids(uids: Sequence[str]) -> int`
    - `evict_older_than(cutoff_ms: int) -> int` và deterministic `max_entries` LRU eviction.
- `qdrant_gallery.py`: `QdrantVectorGallery` (lazy `qdrant_client` + shadow fallback, chỉ kích hoạt khi cài extra `[qdrant]`).

### 6.3. Optional Rust Sub-Crate `crates/cv-edge-sdk-rs` (`PyO3 0.28`)
- `crates/cv-edge-sdk-rs/Cargo.toml`:
  ```toml
  [package]
  name = "cv-edge-sdk-rs"
  version = "0.1.0"
  edition = "2021"

  [lib]
  name = "cv_edge_sdk_rs"
  crate-type = ["cdylib", "rlib"]

  [features]
  extension-module = ["pyo3/extension-module"]

  [dependencies]
  pyo3 = { version = "0.28" }
  ```
- `crates/cv-edge-sdk-rs/pyproject.toml`:
  ```toml
  [build-system]
  requires = ["maturin>=1.7.0,<2.0"]
  build-backend = "maturin"

  [project]
  name = "cv-edge-sdk-rs"
  version = "0.1.0"
  requires-python = ">=3.12,<3.13"

  [tool.maturin]
  features = ["pyo3/extension-module"]
  ```
- Lưu ý thiết kế lõi Rust:
  - Dùng `std::collections::BTreeMap<i64, Vec<Tracklet>>` (thay cho mảng cố định `[Vec<Tracklet>; 6]`) để hỗ trợ **mọi `class_id` tùy ý** mà vẫn giữ thứ tự duyệt tất định cho parity `<= 1e-9`.
  - Hỗ trợ `per-box (beta_a, beta_b)` trong `cbiou.rs`, `flush_closed()` trong `tracker.rs`, và `BTreeMap`/LRU index tất định (không `swap_remove` làm loạn thứ tự LRU) trong `gallery.rs`.
  - Input validation nghiêm ngặt (`PyBool` rejection, `is_finite()`, kiểm tra norm `>= 1e-6`, `degenerate_box_policy`).

---

## 7. Task 6 — Layer 3 Tests & M1 Exit Gate

### 7.1. Ma trận Kiểm thử Bắt buộc
1. **AST Boundary Test (`tests/unit/test_import_boundaries.py`):** Quét toàn bộ AST trong `src/`, `tests/`, `eval/`, `ops/`:
   - `0` import `ultralytics`, `0` call `cv2.imshow` / `from cv2 import imshow` / `getattr(cv2, "imshow")`, `0` dynamic `importlib.import_module` / `__import__` lách luật.
   - `torch`/`torchvision`/`tensorrt` chỉ xuất hiện bên trong thân hàm của `inference/trt.py` và `export/trt_builder.py`.
   - `qdrant_client` chỉ xuất hiện bên trong thân hàm của `reid/qdrant_gallery.py`.
   - Kiểm tra `crates/cv-edge-sdk-rs/Cargo.lock` không chứa `openssl-sys`.
2. **`hypothesis` Property Tests:**
   - `scrub_secrets`: không rò rỉ password trong `rtsp://user:pass@...`, `Bearer ...`, `KGAT_...`, `kaggle_key=...`.
   - `ErrorRegistry`: tính bất biến khi `extend()`, regex mã lỗi hợp lệ, `.meta_in(registry)`.
   - `MotionGate`: bất biến `warmup`, `hold_frames`, `periodic_refresh`, `static_skip`.
   - `cbiou` / `kalman_nsa`: `IoU/BIoU in [0, 1]`, đối xứng, covariance SPD, `CameraProjector` `H ~ -H`.
   - `VectorGallery`: `sim in [-1, 1]`, `sim(a, a) == 1.0`, `evict_older_than` & `rebind_global_id` & `delete_by_uids` giữ index nhất quán.
3. **Real-Fixture Contract Tests:**
   - `onnx.helper` (`ir_version=10`) -> `OnnxTensorRunner` vs `OpenVinoTensorRunner` (`max_abs_diff < 1e-4`), `check_param_budget` raise `CV_MODEL_005` với `param_cap`.
   - Video MP4 thật (`cv2.VideoWriter`) -> `OpenCvVideoSource`, `FFmpegNvdecSource` fallback (`CV_INGEST_002`), `MotionGate`.
   - `SQLiteWalConnection` (cả file WAL đa luồng lẫn `":memory:"`) + `LiveFrameHub` pub/sub concurrency.
   - `evaluate_precision_gate` (`CV_MODEL_004` + `NaN` guard + fallback) và `QdrantVectorGallery` (smoke test với `qdrant-client`).
   - Test GPU (`@pytest.mark.gpu`, tự skip trên CPU CI) cho `TrtTensorRunner` (`infer`, `infer_gpu_tensors`, singleton `_TRT_LOGGER`, `infer_bgr_letterbox`) + `build_trt_engine`.
4. **Rust ↔ Python Parity Tests (chạy khi `cv_edge_sdk_rs` đã cài, bắt buộc trong CI `rust-pyo3`):**
   - `PyRustUnifiedTracker` vs `PythonUnifiedTracker`: `max_abs_bbox_diff <= 1e-9`, `0` track ID mismatch qua cả 2 preset `p1_cmc_preset` (kèm `pop_closed_tracks`/`flush_closed`) và `p2_perspective_preset` (kèm `OC-SORT/ORU`, `cross_class_matching`, `is_stride_skip`, `class_id > 5`).
   - `PyRustVectorGallery` vs `PythonVectorGallery`: `max_abs_diff <= 1e-6`, khớp 100% thứ tự top-K, `allowed_classes`, `min_t_ms`/`max_t_ms`, `exact_key`, `rebind_global_id`, `delete_by_uids`, và deterministic `max_entries` LRU eviction.

### 7.2. M1 Exit Gate
- `./ops/verify.sh` PASS (`0` lỗi format, lint, `TID251`, `mypy --strict`, `pytest tests/unit`).
- `cargo test --manifest-path crates/cv-edge-sdk-rs/Cargo.toml` PASS (`0` `openssl-sys`).
- `eval/bench_sdk_parity.py` chạy thật trên máy đích (`i7-10700` + `RTX 5060` nếu có) tạo artifact JSON và cập nhật số liệu thật vào `STATUS.md`.
- Adversarial Branch Auditor xác nhận `Critical = 0`, toàn bộ `Major` đã vá trước khi đóng `M1`.
