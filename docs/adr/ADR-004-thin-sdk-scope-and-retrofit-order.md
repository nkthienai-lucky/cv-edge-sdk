# ADR-004 — Ranh giới SDK Mỏng & Trình tự Retrofit (`M1` Độc lập -> `M2` P2 -> `M3` P1)

- **Trạng thái:** Accepted
- **Ngày:** `2026-12-11`

## Bối cảnh
Khi trích xuất thư viện dùng chung từ hai dự án lớn đã hoàn thiện, có hai rủi ro phổ biến:
1. Nhồi quá nhiều logic nghiệp vụ đặc thù hoặc VMS/UI vào SDK khiến SDK phình thành Monolith khó bảo trì.
2. Sửa đồng thời cả SDK lẫn 2 repo P1 và P2 ngay trong M1 khiến bề mặt thay đổi quá lớn, khó cô lập nguyên nhân khi có lỗi parity hoặc test hồi quy.

## Quyết định
1. **Ranh giới SDK Mỏng (No Domain / No VMS / No Web Routes):**
   - SDK chỉ giữ các primitive hạ tầng: `observability`, `inference`, `ingest` (`FFmpegNvdecSource`, `OpenCvVideoSource`, `MotionGate`), `tracking` (`UnifiedTracker`, `SparseFlowCMC`), `reid` (`LazyQualityGate`, `WeightedQualityPooler`, `CameraTopology`, `VectorGallery`), `export` (`PrecisionGate`, TRT/OpenVINO builders), và `runtime` (`SQLiteWalConnection`, `LiveFrameHub`).
   - Giữ lại ở **P2**: toàn bộ LPR 4-corner/2-line/VN Grammar/`AsyncLprWorker`, Homography Speed, Line Counter, Violation FSM, Data-Centric Active Learning, FastAPI routes/HTML.
   - Giữ lại ở **P1**: offline MOT/VisDrone sequence reader, `NATS`, `DualRateMOD`, 4 Anti-FA Central rules, `CloudSyncBridge`, `GrafanaOtlpExporter`, Cloudflare Workers.
2. **Trình tự 3 Milestone Tách biệt:**
   - **M1:** Xây dựng và kiểm chứng `cv-edge-sdk` + `cv_edge_sdk_rs` **độc lập hoàn toàn** (không đụng code P1 hay P2).
   - **M2:** Retrofit `smart-traffic-vn` (P2) sang `cv-edge-sdk`, kiểm chứng toàn bộ `./ops/verify.sh` & benchmark/E2E P2.
   - **M3:** Retrofit `edge-mtmc-tracker` (P1) sang `cv-edge-sdk`, kiểm chứng toàn bộ Python/Rust/E2E P1.

## Hệ quả
- Mỗi milestone gọn, sạch, dễ kiểm toán đối kháng (`Adversarial Audit`) và đảm bảo không phá vỡ bất kỳ benchmark đã chốt nào của P1 và P2.
