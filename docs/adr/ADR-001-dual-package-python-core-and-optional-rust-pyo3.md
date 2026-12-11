# ADR-001 — Kiến trúc Dual-Package (`cv-edge-sdk` Pure Python Core + Optional `crates/cv-edge-sdk-rs` `PyO3`)

- **Trạng thái:** Accepted
- **Ngày:** `2026-12-11`

## Bối cảnh
- Project 1 (`edge-mtmc-tracker`) duy trì `crates/sct-rs` (`edge_mtmc_sct_rs`) và Project 2 (`smart-traffic-vn`) duy trì `crates/tracker-rs` (`traffic_vn_tracker_rs`). Cả hai đều hiện thực `C-BIoU + NSA Kalman + LSAP`, nhưng P1 thêm `CMC` còn P2 thêm `Perspective`, `OC-SORT/ORU`, `is_stride_skip`, và `PyRustVectorGallery` SIMD (`20.35×` speedup).
- Nếu gộp vào một `pyproject.toml` dùng `maturin` bắt buộc ở root, mọi môi trường CPU CI hoặc consumer không có toolchain Rust (`cargo`/`rustc`) sẽ không thể `uv sync` nhẹ nhàng. Ngược lại, nếu bỏ qua Rust (chỉ viết Python thuần), P1/P2 vẫn phải duy trì hai crate Rust trùng lặp và P3 không kế thừa được `PyRustVectorGallery`.

## Quyết định
Áp dụng kiến trúc **Dual-Package trong cùng 1 repository**:
1. **Root Package (`cv-edge-sdk`, `hatchling`):** Pure Python, chứa đầy đủ cài đặt fallback (`PythonUnifiedTracker`, `PythonVectorGallery`) với các extras `[cpu]`, `[gpu]`, `[qdrant]`.
2. **Optional Sub-Crate (`crates/cv-edge-sdk-rs`, `maturin`, module `cv_edge_sdk_rs`):** Hợp nhất `C-BIoU + NSA Kalman + CMC + Perspective + OC-SORT/ORU + VectorGallery SIMD` trong 1 crate Rust thuần (`pyo3 0.28`, zero `openssl-sys`).
3. **Runtime Resolution:** `UnifiedTracker` và `VectorGallery` tự động chọn `cv_edge_sdk_rs` khi `backend="auto"` (nếu đã cài wheel) và fallback minh bạch sang pure Python khi chưa cài hoặc `backend="python"`.
4. **Cơ chế build chuẩn:** Luôn build wheel qua `uvx maturin build --release -m crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels && uv pip install --reinstall ...`, cấm dùng `uv run --with maturin maturin develop` (tránh cài nhầm vào ephemeral env).

## Hệ quả
- CI CPU-only chạy `./ops/verify.sh` cực nhanh (`< 30s`) không cần biên dịch Rust hay kéo CUDA.
- Parity test (`Rust` vs `Python`) bắt buộc đạt `max_abs_bbox_diff <= 1e-9` cho tracker và `<= 1e-6` cho gallery để bảo đảm đổi backend không làm lệch kết quả.
