# 03 — Error Registry, JSON Logging & Cross-Repo Conventions (`cv-edge-sdk`)

- **Tham chiếu chuẩn:** [`AI-Engineer-CV-Roadmap/CONVENTIONS.md`](https://github.com/nkthienai-lucky/AI-Engineer-CV-Roadmap/blob/main/CONVENTIONS.md)
- **Mục tiêu:** Giải quyết triệt để các điểm xung đột đã phát hiện giữa P1 (`edge-mtmc-tracker`) và P2 (`smart-traffic-vn`) đồng thời duy trì 100% chuẩn `CV_<SUBSYSTEM>_<NNN>`, JSON log 1 dòng, rate-limit `10s`, và che mật khẩu/token.

---

## 1. Giải quyết Xung đột `ErrorCode` bằng `ErrorRegistry`

Kiểm toán mã nguồn thực tế giữa P1 (`common/errors.py`) và P2 (`src/traffic_vn/errors.py`) phát hiện **3 mã lỗi trùng tên nhưng khác metadata**:

| Mã lỗi | Định nghĩa ở P1 (`edge-mtmc-tracker`) | Định nghĩa ở P2 (`smart-traffic-vn`) | Mặc định ở `cv-edge-sdk` (`DEFAULT_ERROR_REGISTRY`) | Cách xử lý khi Retrofit |
|---|---|---|---|---|
| `CV_MODEL_002` | `P0`, `retryable=False`, `http=None` | `P0`, `retryable=True`, `http=None` | `P0`, `retryable=False`, `http=None` | P2 giữ override `retryable=True` trong registry của P2 |
| `CV_MODEL_005` | `P2`, `retryable=True`, `http=None` | `P0`, `retryable=False`, `http=None` | `P1`, `retryable=False`, `http=None` | P1 override `P2/True`, P2 override `P0/False` (chặn All-Nano budget) |
| `CV_API_001` | `P3`, `retryable=False`, `http=400` | `P2`, `retryable=True`, `http=503` | `P2`, `retryable=True`, `http=503` | P1 override `P3/False/400` cho input validation API |

### Hợp đồng `ErrorRegistry` & `AppError`
- `ErrorMeta(severity: Literal["P0", "P1", "P2", "P3"], retryable: bool, http_status: int | None = None)` là `@dataclass(frozen=True, slots=True)`.
- `ErrorRegistry`:
  - Khởi tạo từ mapping `dict[str, ErrorMeta]` (immutable snapshot qua `get(code)` / `require(code)`).
  - Phương thức `extend(overrides: Mapping[str, ErrorMeta]) -> ErrorRegistry` trả về **instance mới** (tránh global mutable state rò rỉ giữa các test hoặc các app), cho phép đăng ký mã mới (`CV_LPR_*`, `CV_CALIB_*`, `CV_BUS_*`, `CV_CLOUD_*`) hoặc ghi đè metadata theo từng app.
  - Validate định dạng mã theo regex chuẩn `^CV_[A-Z0-9]+_[0-9]{3}$`.
- `AppError(code: str, message: str, details: Mapping[str, Any] | None = None, *, registry: ErrorRegistry | None = None)`:
  - Cho phép truyền bất kỳ `StrEnum` nào của P1/P2 (vì `StrEnum` kế thừa `str`); giữ nguyên `.code` gốc và cung cấp `.code_str -> str` (tương thích cả `.code.value` lẫn string).
  - Thuộc tính `.meta` tra cứu qua `require()` trên `registry` (mặc định `DEFAULT_ERROR_REGISTRY`), đồng thời hỗ trợ `meta_in(registry)` và cho phép truyền `registry` vào các SDK factory/validator (`create_tensor_runner`, `check_param_budget`...) để exception mang đúng metadata của app. Không fallback im lặng cho mã chưa đăng ký.

---

## 2. Danh mục Mã lỗi Lõi Mặc định (`CORE_ERROR_META`)

| Code | Severity | Retryable | HTTP | Ý nghĩa dùng chung trong SDK |
|---|---|---|---|---|
| `CV_INGEST_001` | `P1` | `True` | `503` | Không mở được nguồn video / mất kết nối RTSP sau backoff; `ZeroCopyNvdecMultiSource` cũng dùng mã này khi decoder NVDEC không mở được (file hỏng/thiếu/không hỗ trợ, thông điệp đã scrub, không chain exception gốc) |
| `CV_INGEST_002` | `P2` | `True` | `None` | Lỗi decode `FFmpeg`: NVDEC không mở được (tự động fallback sang CPU decode nếu cho phép), hoặc tiến trình FFmpeg của nguồn non-live thoát bất thường giữa luồng (kèm exit code + stderr tail đã scrub). FFmpeg nhận `SIGINT`/`SIGTERM` (kể cả Ctrl-C gửi tới cả process group) thoát với mã `255`, nên cũng ra mã lỗi này trừ khi nguồn đã được `close()` trước |
| `CV_INGEST_003` | `P1` | `True` | `503` | Frame drop / đọc frame rỗng kéo dài từ luồng video; `ZeroCopyNvdecMultiSource` log mức `WARNING` (`nvdec_early_eos`, không raise) khi nguồn non-live kết thúc sớm hơn số frame trong header quá `2` frame (file bị cắt/hỏng) |
| `CV_INGEST_004` | `P1` | `False` | `None` | Sai kích thước/FPS hoặc metadata luồng không hợp lệ; `ZeroCopyNvdecMultiSource`/`FFmpegNvdecSource` cũng dùng mã này ở mức `WARNING` (không raise) khi `color_range="auto"` không xác định được range YUV (không có `ffprobe`, nguồn mạng hoặc metadata thiếu) và quay về `limited` |
| `CV_MODEL_001` | `P0` | `False` | `None` | Không tìm thấy hoặc không nạp được artifact model / engine / meta |
| `CV_MODEL_002` | `P0` | `False` | `None` | Lỗi runtime inference / CUDA / OpenVINO / shape không hợp lệ |
| `CV_MODEL_003` | `P0` | `True` | `None` | Lỗi tạm thời GPU OOM / timeout inference |
| `CV_MODEL_004` | `P1` | `False` | `None` | Rớt **Precision Gate** khi lượng tử hóa (ví dụ `INT8 PTQ`), từ chối/fallback `FP16` |
| `CV_MODEL_005` | `P1` | `False` | `None` | Vượt ngân sách tham số / kích thước model (`param_cap`) |
| `CV_TRACK_001` | `P2` | `False` | `None` | Dữ liệu đầu vào tracker không hợp lệ (`NaN`/`Inf`/`bool`/bbox ngược) |
| `CV_MTMC_001` | `P2` | `False` | `None` | Vector embedding không hợp lệ (sai số chiều, `NaN`/`Inf`, norm dưới ngưỡng) |
| `CV_MTMC_002` | `P1` | `True` | `503` | Lỗi kết nối / thao tác backend Vector Gallery mở rộng (ví dụ `QdrantVectorGallery`) |
| `CV_MTMC_004` | `P1` | `False` | `None` | Cấu hình topology camera / hiệu chuẩn ngoại suy hoặc khoảng cách mặt đất không hợp lệ |
| `CV_REID_001` | `P1` | `False` | `None` | Lỗi nạp hoặc chạy bộ trích xuất đặc trưng Re-ID |
| `CV_API_001` | `P2` | `True` | `503` | Lỗi truy vấn SQLite WAL / timeout WebSocket client |

---

## 3. Chuẩn `StructuredLogger` & Superset Secret Scrubbing

1. **Chữ ký thống nhất:**
   ```python
   StructuredLogger(
       service: str,
       edge_node_id: str | None = None,
       clock: Callable[[], float] = time.monotonic,
       stream: TextIO | None = None,
       *,
       rate_limit_sec: float = 10.0,
   )
   ```
   - `edge_node_id`, `clock`, `stream` cho phép truyền cả positional lẫn keyword để tương thích P1; P2 dùng wrapper mỏng ánh xạ `clock_fn -> clock`.
   - `get_logger(service: str, edge_node_id: str | None = None, clock: Callable[[], float] = time.monotonic, stream: TextIO | None = None, *, rate_limit_sec: float = 10.0) -> StructuredLogger` được gõ kiểu đầy đủ cho `mypy --strict`.
   - Hỗ trợ `info/warning/error/critical(..., cam_id=None, frame_id=None, error_code=None, latency_ms=None, trace_id=None, context=None)`.
   - JSON 1 dòng giữ đủ tất cả trường của P1 & P2 (`ts_iso`, `level`, `service`, `edge_node_id`, `cam_id`, `frame_id`, `trace_id`, `error_code`, `msg`, `latency_ms`, `suppressed_count`, `context`).
2. **Rate-limiting theo `(cam_id, error_code)` trong cửa sổ `10.0s`:** Bảo vệ bằng `threading.Lock`, đếm `suppressed_count` và phát lại khi hết cửa sổ.
3. **Superset `scrub_secrets(value)`:** Che đệ quy qua `str`, `bytes`, `BaseException`, `Mapping`, `list/tuple/set/frozenset`:
   - URI credentials (`rtsp://user:pass@host` -> `rtsp://***:***@host`)
   - `Bearer <token>`, `Basic <token>` (kiểm tra base64/user:secret tránh dương tính giả tiếng Anh thông thường)
   - Token Kaggle (`KGAT_[A-Za-z0-9_-]+`)
   - Các cặp key-value và key nhạy cảm (`password`, `passwd`, `secret`, `token`, `api_key`, `authorization`, `dsn`, `kaggle_key`).
