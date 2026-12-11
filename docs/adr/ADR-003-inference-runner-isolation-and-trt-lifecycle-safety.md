# ADR-003 — Cô lập Inference Backend, Singleton `_TRT_LOGGER` & Cấu hình hóa `param_cap`

- **Trạng thái:** Accepted
- **Ngày:** `2026-12-11`

## Bối cảnh
- Trong P2 (`runtime/trt_backend.py`), `torch`, `torchvision` và `tensorrt` bị import ở top-level và `trt.Logger` được tạo cục bộ trong `__init__`. Điều này vừa ngăn import module trên môi trường CPU-only, vừa tiềm ẩn lỗi TensorRT GC Use-After-Free khi nhiều runner hủy theo thứ tự bất định (lỗi đã gặp và xử lý bằng singleton `_TRT_LOGGER` ở P1 `common/trt_runtime.py`).
- Ngoài ra P2 hard-code `hard_cap = 3_000_000` (cho All-Nano) và `_CANONICAL_COCO_INDICES = (3, 2, 5, 7, 1, 0)` ngay trong `TrtTensorRunner`, làm mất khả năng dùng chung với P1 (`YOLO11s`, `ResNet34`) hoặc P3 (`SigLIP`/`SAM2`).

## Quyết định
1. **Cô lập Import Nghiêm ngặt (`TID251` + AST Gate):**
   - `ultralytics` (`AGPL-3.0`) bị cấm hoàn toàn trong toàn bộ `cv-edge-sdk`.
   - `torch`, `torchvision`, `tensorrt` chỉ được import lazy bên trong `cv_edge_sdk.inference.trt` và `cv_edge_sdk.export.trt_builder`.
   - `qdrant_client` chỉ được import lazy bên trong `cv_edge_sdk.reid.qdrant_gallery`.
2. **Vòng đời TensorRT An toàn:** `TrtTensorRunner` dùng process-lifetime singleton `_TRT_LOGGER` bảo vệ bằng `threading.Lock`, kiểm chứng `sha256_file` + sidecar `.meta.json`, và giữ tối ưu pinned H2D + zero-sync GPU `batched_nms` của P2.
3. **Tham số hóa chính sách:** `param_cap: int | None = None` (mặc định không giới hạn; P2 truyền `3_000_000`) và `class_indices: Sequence[int] | None = None` truyền qua cấu hình thay vì hard-code.
4. **Pure-INT8 `sm_120` Safety:** `build_trt_engine` không bật đồng thời `BuilderFlag.FP16` khi build pure-INT8 trên TRT `10.16` (Blackwell `sm_120`), và `evaluate_precision_gate` (`CV_MODEL_004`) luôn giữ cơ chế tự động khuyến nghị fallback `trt_fp16`.

## Hệ quả
- Cài đặt `--extra cpu` chạy sạch hoàn toàn không kéo PyTorch/CUDA.
- P1, P2 và P3 dùng chung một bộ runner an toàn bộ nhớ mà không xung đột giới hạn tham số hay thứ tự lớp.
