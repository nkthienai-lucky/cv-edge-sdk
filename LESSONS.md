# LESSONS — Kinh nghiệm Kỹ thuật & Nhật ký Sự cố (`cv-edge-sdk`)

> **Quy tắc tách bạch:** Mục 1 (**Pre-Code Research**) ghi các bẫy kỹ thuật đã được kiểm chứng thực tế từ mã nguồn của **Project 1 (`edge-mtmc-tracker`)** và **Project 2 (`smart-traffic-vn`)** trước khi viết code `cv-edge-sdk`. Mục 2 (**Post-Execution Incidents**) chỉ ghi nhận sự cố thực sự xảy ra khi chạy kiểm thử/benchmark trên `cv-edge-sdk` từ `M1` trở đi.

---

## 1. Pre-Code Research (Kế thừa từ kiểm toán mã nguồn P1 & P2)

### `[P1 vs P2 AUDIT]` — Xung đột `ErrorCode` Metadata trên 3 mã lỗi (`CV_MODEL_002`, `CV_MODEL_005`, `CV_API_001`)
- **Phát hiện thực tế:** So sánh trực tiếp `edge-mtmc-tracker/common/errors.py` và `smart-traffic-vn/src/traffic_vn/errors.py` cho thấy không chỉ 2 mà **3 mã trùng tên nhưng khác `ErrorMeta`**:
  - `CV_MODEL_002`: P1 là `("P0", retryable=False, None)` · P2 là `("P0", retryable=True, None)`
  - `CV_MODEL_005`: P1 là `("P2", retryable=True, None)` · P2 là `("P0", retryable=False, None)`
  - `CV_API_001`: P1 là `("P3", retryable=False, 400)` · P2 là `("P2", retryable=True, 503)`
- **Thiết kế phòng ngừa:** Không dùng `StrEnum` + `dict` bất biến đóng kín trong SDK. Thay bằng `ErrorRegistry` bất biến theo instance cho phép mỗi ứng dụng kế thừa bộ mã lõi và mở rộng/ghi đè qua `.extend(...)` mà không làm vỡ test của nhau.

### `[P1 vs P2 AUDIT]` — Phân kỳ `StructuredLogger` (`clock` vs `clock_fn`, trường JSON & Regex Scrubbing)
- **Phát hiện thực tế:** P1 (`common/logging.py`) dùng tham số `clock`, `edge_node_id`, hỗ trợ `trace_id`, nhưng thiếu scrub `_KGAT_RE` (`KGAT_*`) và `kaggle_key`; trong khi P2 (`logging_utils.py`) đổi tên tham số thành `clock_fn`, bỏ `edge_node_id`/`trace_id`, và bổ sung scrub token Kaggle.
- **Thiết kế phòng ngừa:** SDK chuẩn hóa một chữ ký sạch duy nhất (`clock`, `edge_node_id: str | None = None`, `trace_id: str | None = None` ở `_emit`/methods) cùng bộ `scrub_secrets` **superset** của cả P1 + P2. App P2 khi retrofit ở `M2` dùng wrapper mỏng ánh xạ `clock_fn -> clock` để tránh duy trì tham số trùng lặp trong SDK (Layer 1).

### `[P1 vs P2 AUDIT]` — Đảo ngược Class Taxonomy (`0..5`) & Khác biệt Schema `Detection`/`TrackState`
- **Phát hiện thực tế:**
  - P1 (`tracking/types.py`): `0: person, 1: bicycle, 2: car, 3: truck, 4: bus, 5: motorcycle` và dùng vectorized `dataclass` (`xyxy` ndarray, `bbox_xywh`, `ClosedTrackEvent`).
  - P2 (`data_centric/taxonomy.py` & `schemas.py`): `0: motorbike, 1: car, 2: bus, 3: truck, 4: bicycle, 5: person` và dùng Pydantic `_StrictModel` (`xyxy` tuple, `age_frames`, `time_since_update`).
- **Thiết kế phòng ngừa:** `cv-edge-sdk` **tuyệt đối không hard-code bảng ánh xạ `0..5`** (điều này cũng bắt buộc để P3 Open-Vocab và P4 BEV 3D dùng lại được). Lõi tracker, runner và gallery chỉ thao tác trên integer `class_id` / generic `class_label: str`, còn bảng mapping nằm tại app tiêu thụ.

### `[P1 vs P2 AUDIT]` — Bẫy Vòng đời `TrtTensorRunner` (GC Use-After-Free, Lazy Import & `param_cap`)
- **Phát hiện thực tế:** P1 (`common/trt_runtime.py`) giữ `_TRT_LOGGER` làm singleton toàn process (bảo vệ bằng `threading.Lock`) để tránh lỗi TensorRT GC Use-After-Free khi nhiều runner hủy theo thứ tự bất định, đồng thời lazy-import `tensorrt` và `torch`. Ngược lại, P2 (`runtime/trt_backend.py`) tạo local `trt.Logger` trong `__init__`, import `torch`/`tensorrt` ở top-level, và hard-code `hard_cap=3_000_000` + `_CANONICAL_COCO_INDICES=(3, 2, 5, 7, 1, 0)`.
- **Thiết kế phòng ngừa:** Gộp ưu điểm của cả hai: singleton `_TRT_LOGGER` + lazy import + `sha256_file` của P1 kết hợp pinned H2D + zero-sync GPU `batched_nms` của P2, nhưng chuyển `param_cap: int | None = None` và `class_indices: Sequence[int] | None = None` thành tham số cấu hình.

### `[P1 + P2 BUILD]` — Dual-Package Python + Rust PyO3, `extension-module` Feature & `uv run --with maturin`
- **Phát hiện thực tế:**
  1. Một `pyproject.toml` dùng `hatchling` không thể tự kích hoạt `maturin` theo optional extra; đồng thời môi trường CI CPU-only hoặc máy không cài Rust phải `uv sync` được sạch sẽ mà không bắt buộc biên dịch Rust.
  2. Nếu `Cargo.toml` bật mặc định `pyo3/extension-module` với `crate-type = ["cdylib"]`, lệnh `cargo test` trên Linux sẽ lỗi link (`undefined reference to PyExc_*`) vì không link `libpython`.
  3. Kinh nghiệm thực tế từ P2 (`M9`): lệnh `uv run --with maturin maturin develop` biên dịch extension Rust vào môi trường ephemeral trong `/tmp` chứ **không** cài vào `.venv`.
  4. Ngoài ra trên Linux host, `cargo`/`rustc` nằm ở `$HOME/.cargo/bin` có thể không nằm sẵn trong `PATH` của subshell non-login.
- **Thiết kế phòng ngừa:** Tách **2 package trong cùng 1 repo**: root `cv-edge-sdk` thuần Python (`hatchling`) + sub-crate `crates/cv-edge-sdk-rs` (`maturin`, `crate-type = ["cdylib", "rlib"]`, đưa `extension-module = ["pyo3/extension-module"]` vào `[features]` chỉ kích hoạt trong `[tool.maturin]`, và commit `Cargo.lock`). Pure-Python luôn có đủ fallback; khi build Rust luôn dùng `uvx maturin build --release -m crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels && uv pip install --reinstall ...`.

### `[P1 + P2 HARDWARE/TEST]` — Ràng buộc Kỹ thuật đã Xác nhận từ P1 & P2
- **TensorRT `sm_120` (RTX 5060 Blackwell):** Không bật đồng thời `BuilderFlag.INT8` + `BuilderFlag.FP16` khi build pure-INT8 trên TRT `10.16` (gây `MyelinCheckException`); giữ `PrecisionGate` (`CV_MODEL_004`) tự fallback `FP16`.
- **Rust Input Validation & License:** Kế thừa kiểm tra chặn `np.bool_`, `NaN`, `Inf` từ `edge-mtmc-tracker/crates/sct-rs/src/lib.rs`; cấm tuyệt đối `openssl-sys` trong `Cargo.lock` (theo `CONVENTIONS.md`).
- **ONNX Fixtures & OpenVINO `PrePostProcessor`:** Luôn ghim `ir_version=10` khi tạo graph `onnx.helper` trong test để khớp ORT `< 1.27`; chuẩn hóa epsilon parity FP32 khi so OpenVINO `PrePostProcessor` với `cv2.dnn.blobFromImage`.
- **Adaptive Stride `predict_only(is_stride_skip=True)`:** Không tăng `time_since_update` khi skip theo stride để tránh rớt track mới trước khi đạt `min_consecutive_frames`.

---

## 2. Post-Execution Incidents (Từ `M1` trở đi)

- **2026-12-11 [WARNING] `np.divide(..., out=np.zeros_like(...))` trả kiểu `Any` dưới `mypy --strict` & `RuntimeWarning` chia 0 ở `np.where`:** Khi thay `np.where(union > 1e-12, inter / union, 0.0)` để triệt `RuntimeWarning: invalid value encountered in divide` trong `src/cv_edge_sdk/tracking/cbiou.py`, biểu thức `return np.divide(...)` vi phạm `no-any-return` của `mypy --strict`. **Phòng ngừa:** Khởi tạo tường minh `out = np.zeros_like(inter, dtype=np.float64)`, gọi `np.divide(..., out=out, where=...)` rồi `return out`.
- **2026-12-11 [SUCCESS] Hoàn tất `M1` (`cv-edge-sdk` + `cv_edge_sdk_rs`):** `./ops/verify.sh` PASS toàn bộ (`55` file formatted, `ruff` + `TID251` sạch, `mypy --strict` 35 files 0 issues, `31 passed, 1 skipped` GPU test, `cargo test` `3/3` + zero `openssl-sys`), parity Rust↔Python `0.0` bbox diff (`33.62×` P1 / `28.16×` P2) và `<= 2.88e-09` gallery diff (`9.30×`/`8.99×`). Kiểm thử `TRT` GPU thực tế trên `RTX 5060` để mở ở `--extra gpu` (không kéo `torch`/`tensorrt` vào `.venv` CPU).
- **2026-12-13 [SUCCESS] Đồng bộ P1/M3 SDK Compatibility & Parity (`0254a15`):** Sửa 2 lỗi `mypy --strict` (`no-any-return`) khi so sánh `np.ndarray.shape` trong `src/cv_edge_sdk/tracking/cmc.py` bằng `bool(...)`; lưu ý `SQLiteWalConnection.fetchone()` ép kiểu trả về `tuple` trong khi `execute().fetchone()` / `fetchall()` giữ nguyên `row_factory` (`sqlite3.Row`). Sau khi bổ sung test cho mọi nhánh P1/M3 mới, `./ops/verify.sh` PASS 5/5 (`37 passed, 1 skipped` GPU test, `test_rust_parity.py` `6/6 passed`, `cargo test` `3/3` + zero `openssl-sys`).
- **2026-12-13 [WARNING] Hoàn tất M2 (`M2a @ 8dc2563` + Retrofit `smart-traffic-vn @ 32a34a0`) & 4 Bài học Retrofit:** Trong retrofit P2 đã phát hiện và xử lý 4 bẫy tích hợp: (1) dựng worktree + `.venv --extra gpu` trên `/tmp` (`12G` `tmpfs`) gây lỗi `ENOSPC` khi cài `torch-cu128` -> luôn đặt worktree & `.venv` cùng filesystem `/dev/sdd` với `.cache/uv`; (2) `ci.yml` checkout `cv-edge-sdk` vào `.sdk-src/` trong repo consumer làm `ruff check .` quét cả code SDK -> bắt buộc thêm `.sdk-src/` vào `.gitignore` và Ruff `extend-exclude`; (3) `SQLiteWalConnection` dùng `isolation_level=None` (autocommit) khiến `conn.commit()` thủ công thành no-op ở consumer chưa dùng `db.transaction()` -> ghi rõ contract autocommit hoặc khôi phục `isolation_level="DEFERRED"` tại wrapper; (4) `LiveFrameHub.snapshot()` của SDK trả `None` trước `publish()` nên consumer kiểm tra dict rỗng (`{}`) trước WS fallback phải trả `{}` thay vì `{"frame_jpeg_b64": None}`. Kết quả: `smart-traffic-vn` xóa sạch `crates/tracker-rs/`, PASS `./ops/verify.sh` (`125` tests) và `CI/verify`.
- **2026-12-13 [SUCCESS] Hoàn tất M3 (`M3a @ 9ce4811` + Retrofit `edge-mtmc-tracker @ aa2fc02`) & Bài học Retrofit P1:** Retrofit Project 1 (`edge-mtmc-tracker`) thay thế `crates/sct-rs/` (`edge_mtmc_sct_rs`) bằng `cv-edge-sdk` + `cv_edge_sdk_rs` đã PASS toàn bộ `411 passed` unit tests và 4/4 CI checks, ghi nhận 5 bài học kỹ thuật quan trọng: (1) `UnifiedTrackerConfig.p1_cmc_preset(...)` truyền damping qua `lost_vel_damping` (chứ không qua `kalman.coasting_velocity_damping`) và `size_ratio_max=1.0` cần ràng buộc `ge=1.0` thay vì `gt=1.0`; (2) các module lazy-import như `common/trt_runtime.py` bắt buộc đặt `from cv_edge_sdk.inference... import ...` bên trong thân hàm để không kéo `cv2`/`torch`/`tensorrt` khi import module; (3) `WarmDatabase` trên SDK `SQLiteWalConnection` phải khôi phục `isolation_level="DEFERRED"` để `with self._conn:` hoạt động nguyên tử; (4) `ops/Dockerfile.central` cần cài `git` khi pip-install `cv-edge-sdk` từ GitHub SHA và các file Docker/CI phải ghim đồng bộ cùng SHA với `pyproject.toml`/`uv.lock`; (5) khi xóa CI job crate local (`Rust (crates/sct-rs)`), cần gỡ tên status check cũ khỏi GitHub Branch Protection của `main` để PR merge hợp lệ.
- **2026-12-14 [SUCCESS] Phát hành `cv-edge-sdk v0.2.0` (Trích xuất từ Project 3 chuẩn bị cho Project 4 BEV 3D):** Bổ sung thêm các primitive giữ nguyên tương thích ngược `v0.1.0`: `CV_VRAM_001/002` vào `CORE_ERROR_META`, `PrometheusMetricsBuilder` + `escape_prom_label` trong `observability`, `NvmlGpuProbe` (bọc `threading.Lock` khi `nvmlInit()`) + `StaticGpuProbe` + `VramBudgetGovernor` trong `runtime`, và `OnnxMultiTensorRunner` / `TrtMultiTensorRunner` trong `inference/multi_tensor.py` (tránh `__import__()` theo AST boundary và tái sử dụng `get_trt_logger()`). `./ops/verify.sh` PASS 5/5 (`64` formatted, `mypy --strict 39` files, **`50 passed, 1 skipped`**, `cargo test 3/3`).
