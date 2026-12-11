# ADR-002 — `ErrorRegistry` Mở rộng được & Hợp đồng Dữ liệu Độc lập Taxonomy

- **Trạng thái:** Accepted
- **Ngày:** `2026-12-11`

## Bối cảnh
Kiểm toán mã nguồn P1 và P2 phát hiện 2 bất đồng cấu trúc cốt lõi:
1. **Xung đột `ErrorCode` metadata:** 3 mã (`CV_MODEL_002`, `CV_MODEL_005`, `CV_API_001`) trùng tên nhưng khác `severity`/`retryable`/`http_status` giữa P1 và P2. Ngoài ra mỗi app có nhóm mã riêng (`CV_BUS_*`/`CV_RULE_*`/`CV_CLOUD_*` ở P1; `CV_LPR_*`/`CV_CALIB_*`/`CV_DATA_*` ở P2).
2. **Đảo ngược Class ID & Schema lệch kiểu:** P1 quy ước `0:person..5:motorcycle` với vectorized `dataclass` (`bbox_xywh`), còn P2 quy ước `0:motorbike..5:person` với Pydantic `_StrictModel` (`xyxy`). Hơn nữa P3 (`open-vocab-video-analytics`) và P4 (`bev-3d-perception`) có tập lớp động/3D khác hoàn toàn `0..5`.

## Quyết định
1. **`ErrorRegistry` bất biến-theo-instance (`extend()`):** SDK cung cấp `CORE_ERROR_META` và `DEFAULT_ERROR_REGISTRY`; `AppError` nhận `code: str` (tương thích mọi `StrEnum`) + tùy chọn `registry`. Từng app gọi `.extend(...)` để đăng ký mã mới hoặc ghi đè metadata đặc thù mà không chạm trạng thái toàn cục.
2. **Hợp đồng `taxonomy-agnostic`:** Mọi API của `cv_edge_sdk.tracking`, `cv_edge_sdk.inference` và `cv_edge_sdk.reid` chỉ nhận/trả `class_id: int` hoặc `class_label: str` trung tính, tuyệt đối **không** chứa dictionary ánh xạ `0..5` hay COCO classes trong lõi SDK. Việc map `class_id <-> class_name` và dựng schema miền (`Pydantic`/`dataclass`) do adapter mỏng ở từng app đảm nhiệm.

## Hệ quả
- P1 và P2 retrofit SDK mà không phải đánh số lại class ID hay phá vỡ contract API hiện hữu.
- P3 và P4 dùng trực tiếp được tracker, inference runner và vector gallery mà không dính ràng buộc giao thông 6 lớp.
