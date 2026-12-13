# M2 Design Spec — Retrofit `smart-traffic-vn` (P2) onto `cv-edge-sdk` + `cv_edge_sdk_rs`

- **Ngày lập:** `2026-12-13`
- **Trạng thái:** `Approved (Adversarial Spec Audited — 5 Critical, 6 Major, 6 Minor Resolved)`
- **Phạm vi Milestone:** `M2` — Thực hiện **Phương án A (Thin Retrofit + P2 SDK Prep tối thiểu)** theo [ADR-004](../../adr/ADR-004-thin-sdk-scope-and-retrofit-order.md):
  1. **M2a (`cv-edge-sdk`):** Bổ sung chế độ tương thích P2 (opt-in, không phá hành vi mặc định M1/P1) cho `part_aware_cosine_sim` / `VectorGallery` (`tri_part_256_128_128`), `compute_biou_matrix` (`biou_expand_mode="half"` + overflow guard), `MotionGate` (`blur_ksize`), `AppError` (covariant `@property def code`), và `UnifiedTracker` (`perspective_mode="norm_foot"` + toàn bộ semantics association/ORU/dedup/spawn của P2) kèm parity test Python↔Rust.
  2. **M2b (`smart-traffic-vn`):** Pin `cv-edge-sdk` tại commit `M2A_SHA` trong `pyproject.toml`, cập nhật CI build `crates/cv-edge-sdk-rs` (checkout `.` trước `.sdk-src`), xóa hoàn toàn `smart-traffic-vn/crates/tracker-rs`, và chuyển 7 phân hệ hạ tầng sang dùng `cv-edge-sdk` + `cv_edge_sdk_rs` mà không làm hồi quy `123+` unit/property tests của P2.

---

## 1. Phạm vi, Rollout Order & Ranh giới

### 1.1. Trình tự triển khai
1. **Phase 0 (Spec & Audit):** Hoàn tất tài liệu này và kiểm toán đối kháng (`Adversarial Spec Auditor`) trên mã nguồn thực tế của cả `cv-edge-sdk` và `smart-traffic-vn`; khắc phục toàn bộ 5 Critical, 6 Major, 6 Minor trước khi viết code.
2. **Phase 2A (`M2a` trong worktree `feat/m2-p2-sdk-prep` của `cv-edge-sdk`):**
   - Triển khai theo TDD (`RED -> GREEN -> REFACTOR`) phần mở rộng P2 trên Python + Rust (`crates/cv-edge-sdk-rs`).
   - Build wheel `cv_edge_sdk_rs` bằng `PATH="$HOME/.cargo/bin:$PATH" uvx maturin build --release -m crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels && uv pip install --reinstall /tmp/sdk_wheels/*.whl`.
   - Chạy `./ops/verify.sh` (PASS 5/5), merge vào `main` qua PR và lấy `M2A_SHA`.
3. **Phase 2B (`M2b` trong worktree `feat/m2-cv-edge-sdk-retrofit` của `smart-traffic-vn`):**
   - Bước 1: Pin `cv-edge-sdk` (`rev = "<M2A_SHA>"`) trong `pyproject.toml`, xóa `crates/tracker-rs/`, cập nhật `.github/workflows/ci.yml` và `uv.lock`.
   - Bước 2: Retrofit lần lượt từng nhóm module (`observability` -> `inference` + `budget` -> `ingest` + `MotionGate` -> `reid`/`mtmc` + `tracking` -> `runtime` + `export`), chạy `./ops/verify.sh` sau mỗi nhóm.
4. **Phase 4 (Verify, Whole-Branch Audit & Close):**
   - Chạy `./ops/verify.sh` đầy đủ ở cả `smart-traffic-vn` (`123+` tests) và `cv-edge-sdk` (`37+` tests), xác nhận `0` tham chiếu còn sót tới `traffic_vn_tracker_rs`.
   - Chạy `Post-Milestone Adversarial Whole-Branch Audit`, sửa mọi phát hiện Critical/Major, chạy lại verify, cập nhật `STATUS.md` (chỉ ghi số đo thực tế kèm Git SHA) và `LESSONS.md`, merge về `main` và push.

### 1.2. Non-Goals (Giữ nguyên tại `smart-traffic-vn`)
- **Domain & Business Logic:** LPR (`lpd_*`, `ocr_*`, `rectify.py`, `grammar.py`, `voting.py`, `trigger.py`, `async_worker.py`, `pipeline.py`), `analytics/` (Homography Speed, Line Counter, Violation FSM), `data_centric/` (Active Learning, QA Gate, Teacher Labeler, Training), `api/app.py` (FastAPI routes/WebSocket/HTML — không chỉnh sửa file này), `reid/osnet_model.py`, `reid/embedder.py`, `reid/attributes.py`, `reid/train_reid.py`.
- **P2-specific Re-ID / Topology semantics:**
  - `DualPrototypePooler` trong `src/traffic_vn/reid/pooling.py` (top-K softmax pooling + `attr_hist` Lab color + `alt_proto_cos_thres`).
  - `LazyQualityGate` trong `src/traffic_vn/reid/quality_gate.py` (trigger `TRACK_BIRTH`, `OCCLUSION_RECOVERY`, `VIEWPOINT_SHIFT`, `QUALITY_REFRESH`, `EXIT_ROI` theo heading/sharpness đặc thù P2).
  - `SpatioTemporalGraph` / `ZoneTransitionEdge` / `CameraProjector` trong `src/traffic_vn/mtmc/topology.py`.
- **Offline / Detector adapters & P2 local tracking helpers:** `detectors/yolo_adapter.py`, `detectors/onnx_adapter.py`, `detectors/rtdetr_onnx_adapter.py`, `tracking/baseline_bytetrack.py`, `tracking/kalman_nsa.py` (giữ hoặc bọc hàm batch cho `test_perspective_tracker.py` & `test_m2_properties.py`), `tracking/cbiou.py` (giữ cho `test_m2_properties.py` `scale_exp=1e155`).

---

## 2. Đặc tả Kỹ thuật `M2a` — P2 SDK Prep (`cv-edge-sdk` + `cv_edge_sdk_rs`)

> **Bất biến:** Mọi giá trị mặc định của SDK hiện tại (`part_layout="half_split"`, `perspective_mode="pixel_center"`, `biou_expand_mode="full"`, `blur_ksize=None`, các cờ mặc định của `UnifiedTrackerConfig` và `p1_cmc_preset`) **không được thay đổi hành vi** để bảo toàn 100% các test `M1` và `M3 Prep` (`0254a15`).

### 2.1. `observability/errors.py` — Covariant `AppError.code`
- Chuyển `AppError.code` từ mutable instance attribute (`self.code: str = code`) thành read-only `@property def code(self) -> str: return self._code` (lưu `self._code = code`), giúp subclass `traffic_vn.errors.AppError` override `@property def code(self) -> ErrorCode` hợp lệ dưới `mypy --strict` (covariant return type).

### 2.2. `ingest/motion_gate.py` — Optional Gaussian Blur
- Thêm `blur_ksize: int | None = Field(default=None, ge=3)` (validate là số lẻ nếu khác `None`) vào `MotionGateConfig`.
- Khi `blur_ksize is not None`: áp dụng `cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0.0)` trước khi `cv2.absdiff` (mặc định `None` giữ nguyên hành vi M1).

### 2.3. `reid/pooling.py` & `reid/gallery.py` & `crates/cv-edge-sdk-rs/src/{gallery.rs, lib.rs}` (`tri_part_256_128_128`)
1. **`part_aware_cosine_sim(..., part_layout: Literal["half_split", "tri_part_256_128_128"] = "half_split")`:**
   - Validate `part_layout in {"half_split", "tri_part_256_128_128"}` (nếu sai raise `ValueError`).
   - Khi `part_layout == "half_split"`: giữ nguyên logic hiện tại.
   - Khi `part_layout == "tri_part_256_128_128"`:
     - Với vector `size < 512`: trả về cosine similarity chuẩn (normalized dot product).
     - Với vector `size >= 512`: đặt `v_up = min(float(part_vis_q[0]), float(part_vis_p[0]))` và `v_lo = min(float(part_vis_q[1]), float(part_vis_p[1]))`.
     - Nếu `v_up >= occ_threshold` và `v_lo >= occ_threshold`: trả về `clip(dot(qv, pv), -1.0, 1.0)`.
     - Ngược lại: trọng số `w_g = 1.0`, `w_u = 1.0 if v_up >= occ_threshold else 0.15`, `w_l = 1.0 if v_lo >= occ_threshold else 0.15`. Ghép `q_w = concat(qv[:256]*w_g, qv[256:384]*w_u, qv[384:512]*w_l)` và `p_w` tương ứng (tính ở `float64`), nếu tích norm `<= 1e-12` trả `0.0`, ngược lại trả `clip(dot(q_w, p_w) / (norm(q_w) * norm(p_w)), -1.0, 1.0)`.
2. **`PythonVectorGallery`, `VectorGallery`, `RustVectorGallery`, `PyRustVectorGallery`:**
   - Thêm `part_layout: Literal["half_split", "tri_part_256_128_128"] = "half_split"` vào `__init__` / `new` (Rust validate `part_layout`, trả `PyValueError` nếu không hợp lệ).
   - **Parity:** Test Python vs Rust trên `dim=512`, `part_layout="tri_part_256_128_128"` đạt thứ tự `uid` khớp 100% và `max_abs_sim_diff <= 1e-6`.

### 2.4. `tracking/cbiou.py` & `crates/cv-edge-sdk-rs/src/cbiou.rs` (`biou_expand_mode` + Overflow Guard)
1. Thêm `expand_mode: Literal["full", "half"] = "full"` vào `_expand_boxes` và `compute_biou_matrix(..., expand_mode: Literal["full", "half"] = "full")` (Python) và `expand_box(b, beta, half_expand: bool)` / `compute_biou_matrix(..., half_expand: bool)` (Rust).
   - `"full"` (mặc định M1/P1): `dx = beta * w`, `dy = beta * h` -> tổng chiều rộng `w * (1 + 2 * beta)`.
   - `"half"` (P2): `dx = 0.5 * beta * w`, `dy = 0.5 * beta * h` -> tổng chiều rộng `w * (1 + beta)`.
2. Thêm `_LARGE_SIDE_THRESHOLD = 1e150` trong `cv_edge_sdk/tracking/cbiou.py`: nếu `max(w, h) > 1e150` trên box bất kỳ trong phép tính, chuẩn hóa tọa độ để tránh tràn `float64` thành `inf`/`nan` (tương thích `scale_exp=1e155`).

### 2.5. `tracking/tracker.py` & `crates/cv-edge-sdk-rs/src/{tracker.rs, lib.rs}` (`UnifiedTracker` P2 Compatibility)

Bổ sung các config fields opt-in (giá trị mặc định giữ nguyên 100% hành vi M1/P1) trên cả `UnifiedTrackerConfig` (Python) và `TrackerConfig` / `parse_tracker_config` (Rust):

1. **`biou_expand_mode: Literal["full", "half"] = "full"`:** P2 preset dùng `"half"`.
2. **`perspective_mode: Literal["pixel_center", "norm_foot"] = "pixel_center"`:**
   - Truyền `frame_wh: tuple[int, int] | None` vào `_match_stage` / `match_stage`.
   - Khi `"norm_foot"` và `perspective_enabled`: nếu `frame_wh is None or frame_wh[1] <= 0 or y_near <= y_horizon`, dùng `beta = base_beta`; ngược lại tính `y_norm = min(1.0, max(0.0, y2 / float(frame_wh[1])))`, `s = min(1.25, max(0.25, (y_norm - y_horizon) / (y_near - y_horizon)))`, `beta = base_beta * (0.8 + 0.4 * s)`.
   - Chỉ Stage 2, Stage 3/3a-ext, và Stage 3b dùng perspective `beta`; Stage 1 và Stage 4/4b dùng `beta_1` cố định.
3. **`lost_pos_vel_damping_min_tsu: int | None = None`:**
   - Khi `None` (mặc định M1/P1): giữ logic hiện tại.
   - Khi đặt số nguyên `k` (P2 dùng `3`): trước bước `predict` của frame (khi `time_since_update` chưa cộng 1), nếu `trk.time_since_update >= k`, nhân `state.mean[4] *= lost_vel_damping` và `state.mean[5] *= lost_vel_damping`; đồng thời trong `_predict_all`, **không** ghi đè `kalman.coasting_velocity_damping` bằng `lost_vel_damping` (giữ nguyên `kalman.coasting_velocity_damping = 0.5` để hãm `mean[6:8]`).
4. **Clip predicted boxes & `min_box_size` (`clip_predicted_boxes: bool = False`):**
   - Khi `clip_predicted_boxes=True` (P2): box `trk.xyxy` sau `predict` và trước khi vào `_match_stage` / `_suppress_duplicates` được clip vào `frame_wh` (khi `frame_wh` khác `None`), tuân thủ `min_box_size = cfg.kalman.min_box_size` (`1.0` ở P2).
5. **Pipeline order P2 (`stage_order_mode: Literal["m1_unified", "p2_per_class_deferred"] = "m1_unified"`):**
   - Khi `"m1_unified"`: giữ nguyên hoàn toàn logic `update` hiện tại.
   - Khi `"p2_per_class_deferred"` (P2):
     - Ngưỡng high detection cho matching là `match_high_floor = min(high_conf, activation_thres)` (còn spawn đòi hỏi `det.conf >= activation_thres`).
     - Chạy vòng lặp **theo từng `class_id` tăng dần** (kể cả khi `cross_class_matching=True`):
       - **Stage 1:** `confirmed_active` (`tsu == 1`) vs `cls_high` (`beta_1`, `min_biou_s1`, không direction gate).
       - **Stage 2:** `rem_confirmed_active + confirmed_lost` vs `rem_cls_high` (perspective `b_base`, `min_biou_s2`, có direction gate + OCM).
       - **Stage 3a:** `s2_rem_tracks` có `tsu <= 2` vs `cls_low` (perspective `b_base`, `min_biou_s3`, có direction gate + OCM).
       - **Stage 3a-ext:** `s2_rem_tracks` có `2 < tsu <= stage3_max_tsu` vs `rem_cls_low` (perspective `b_base`, `max(min_biou_s3, 0.25)`, có direction gate + OCM).
       - **Stage 4 (Tentative high):** `tentative_trks` vs `rem_cls_high` (`beta_1`, `min_biou_s1`, không direction gate).
       - **Stage 4b (Tentative low):** `rem_tentative` vs `rem_cls_low` (`beta_1`, `max(min_biou_s3, 0.35)`, `count_hit=False`: không tăng `hits`, không confirm, nhưng reset `tsu=0` và cập nhật Kalman/class vote).
     - **Stage 3b (Deferred Cross-Class):** Toàn bộ `unmatched_confirmed_all` vs `unmatched_high_dets_all` trong cùng `class_compat_groups` (perspective `b_base`, `max(min_biou_s2, cross_class_min_biou)`, có direction gate + OCM).
     - **Prune expired trước dedup/spawn** (`tentative` hết hạn `> tentative_max_miss`, `confirmed` hết hạn `> effective_lost_buffer`).
     - **Dedup BEFORE Spawn & `tsu == 0` only:** Chạy `_suppress_duplicates` trên chỉ các track `confirmed and time_since_update == 0` xếp hạng theo `(hits, age_frames, conf)` trong cùng `class_compat_groups`, sau đó mới chạy Spawn Guard (`iou >= spawn_overlap_iou_max or (iou >= 0.35 and iomin >= 0.80)` trong cùng `class_compat_groups`, cập nhật danh sách guard với track mới spawn).
6. **Direction Gate, OCM, ORU & Class Voting P2 (`direction_mode: Literal["kf_center", "obs_anchor"] = "kf_center"`, `oru_mode: Literal["single_half_conf", "obs_anchor_interp"] = "single_half_conf"`, `class_vote_decay: float = 1.0`):**
   - Khi `direction_mode == "obs_anchor"`:
     - Mỗi tracklet lưu `obs_history` (tối đa 3 điểm `(frame_idx, xc, yc)`), `obs_vel_xy`, `last_obs_xy`, `last_obs_xywh`, `last_obs_state`.
     - Bỏ qua direction gate & OCM nếu `trk.hits < min_consecutive_frames`.
     - Chọn vận tốc `obs_vel_xy` nếu `hypot(obs_vel_xy) >= min_direction_speed_px`, ngược lại fallback `state.mean[4:6]`.
     - Đo dịch chuyển `dx, dy` từ `last_obs_xy` tới `(det_xc, det_yc)` với `w_trk = max(1.0, state.mean[2])`.
     - OCM cost: nếu `ocm_weight > 0` và `disp > 0.35 * w_trk` và `cos_sim < 0.0`, cộng `ocm_weight * (-cos_sim)`.
     - Hard veto: nếu `direction_gate_enabled` và `disp > 0.60 * w_trk` và `speed >= 4.0` và `cos_sim < min(cos_thres, -0.75)`, loại cặp này.
   - Khi `oru_mode == "obs_anchor_interp"` và `enable_oru`:
     - Kích hoạt bất cứ khi nào `gap = frame_idx - last_obs_frame >= 2` (kể cả `time_since_update == 1` sau `stride_skip`!).
     - Nội suy `step_k = 1 .. gap-1` từ `last_obs_state` & `last_obs_xywh` tới measurement mới, mỗi bước gọi `predict(..., is_lost=False)` + `update(..., conf=det.conf)`, rồi dự đoán và cập nhật bước cuối tại `frame_idx`.
   - Khi `class_vote_decay < 1.0` (P2 dùng `0.90`): nhân toàn bộ `votes` với `class_vote_decay` trước khi cộng `conf`, và giữ class hiện tại trừ khi ứng viên vượt `best_score + 1e-12`.
7. **Sửa `predict_only(..., is_stride_skip=True)`:**
   - Truyền `include_coasting = (not is_stride_skip) and self.config.emit_coasting_on_predict_only` vào `_build_outputs` (trên cả Python và Rust) để stride-skip chỉ trả về confirmed tracks có `time_since_update == 0`, khớp 100% với P2 `PerspectiveCBIoUTracker`.
8. **`UnifiedTrackerConfig.p2_perspective_preset`:**
   - Cập nhật thông số mặc định khớp P2 (`high_conf=0.45`, `conf_low=0.16`, `activation_thres=0.55`, `min_consecutive_frames=3`, `instant_confirm_conf=0.90`, `fast_confirm_conf=0.60`, `tentative_max_miss=1`, `stage3_max_tsu=5`, `lost_track_buffer_frames=60`, `frame_rate=30.0`, `beta_1=0.15`, `b_base=0.35`, `min_biou_s1=0.20`, `min_biou_s2=0.15`, `min_biou_s3=0.20`, `cross_class_matching=True`, `cross_class_min_biou=0.25`, `size_ratio_max=2.5`, `spawn_overlap_iou_max=0.45`, `dup_track_iou_thres=0.50`, `dup_track_nested_iou=0.35`, `dup_track_nested_iomin=0.85`, `perspective_enabled=True`, `y_horizon=0.15`, `y_near=0.95`, `ocm_weight=0.18`, `lost_vel_damping=0.90`, `enable_oru=True`, `direction_gate_enabled=True`, `min_direction_speed_px=2.0`, `cos_thres=-0.5`, `kalman=KalmanConfig(nsa_mode="inv_conf_var", nsa_alpha_min=0.15, nsa_alpha_max=4.0, coasting_velocity_damping=0.5, damp_pos_velocity=False, min_box_size=1.0, init_pos_uses_qp=True)`, cùng các cờ P2: `biou_expand_mode="half"`, `perspective_mode="norm_foot"`, `lost_pos_vel_damping_min_tsu=3`, `clip_predicted_boxes=True`, `stage_order_mode="p2_per_class_deferred"`, `direction_mode="obs_anchor"`, `oru_mode="obs_anchor_interp"`, `class_vote_decay=0.90`).
   - Giữ `class_compat_groups=None` ở preset mặc định để các test class bất kỳ (`class_id=77`) của M1 vẫn pass; P2 truyền tường minh `{0: 0, 1: 1, 2: 1, 3: 1, 4: 0, 5: 2}`.

---

## 3. Đặc tả Kỹ thuật `M2b` — Retrofit `smart-traffic-vn` (P2)

### 3.1. Đóng gói, Dependency & CI
- **`smart-traffic-vn/pyproject.toml`:**
  - Thêm `"cv-edge-sdk"` vào `[project.dependencies]`.
  - Thêm `[tool.uv.sources]` -> `cv-edge-sdk = { git = "https://github.com/nkthienai-lucky/cv-edge-sdk.git", rev = "<M2A_SHA>" }`.
  - Xóa `traffic_vn_tracker_rs`, `traffic_vn_tracker_rs.*` khỏi `[tool.mypy.overrides]`, thay bằng `cv_edge_sdk_rs`, `cv_edge_sdk_rs.*`.
- **Xóa `smart-traffic-vn/crates/tracker-rs/`:** `git rm -r crates/tracker-rs`.
- **`smart-traffic-vn/.github/workflows/ci.yml`:**
  - Bước `actions/checkout@v4` cho repo hiện tại chạy trước; **sau đó** mới checkout `nkthienai-lucky/cv-edge-sdk` tại `ref: <M2A_SHA>` vào `path: .sdk-src` (tránh bị `clean: true` xóa).
  - `Swatinem/rust-cache@v2` trỏ `workspaces: .sdk-src/crates/cv-edge-sdk-rs`.
  - Build wheel với `uvx --from 'maturin>=1.7,<2.0' maturin build --release -m .sdk-src/crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/rust_wheels && uv pip install --reinstall /tmp/rust_wheels/*.whl`.

### 3.2. Bảng Ánh xạ Retrofit 7 Phân hệ

| File tại `smart-traffic-vn` | Cách Retrofit với `cv-edge-sdk` | Hợp đồng P2 phải bảo toàn |
|---|---|---|
| `src/traffic_vn/errors.py` | Dùng `ErrorMeta`, `ErrorRegistry`, `DEFAULT_ERROR_REGISTRY`, `AppError as SdkAppError` từ `cv_edge_sdk.observability.errors`; `P2_ERROR_REGISTRY = DEFAULT_ERROR_REGISTRY.extend(...)` | Giữ `ErrorCode(StrEnum)`, `ERROR_META`, `AppError(SdkAppError)` override `@property def code(self) -> ErrorCode`, gắn `P2_ERROR_REGISTRY`; helper `wrap_sdk_error(exc)` ánh xạ `CV_INGEST_003/004 -> CV_INGEST_001`, `CV_MODEL_003 -> CV_MODEL_002` |
| `src/traffic_vn/logging_utils.py` | Re-export `scrub_secrets` từ `cv_edge_sdk.observability.logging`; bọc `SdkStructuredLogger` ánh xạ `clock_fn -> clock` và mặc định `stream=sys.stdout` | Chữ ký `get_logger(service, clock_fn=..., stream=...)`, nhận `msg: Any`, expose thuộc tính `_sdk` cho SDK ingest sources dùng dưới `mypy --strict` |
| `src/traffic_vn/detectors/budget.py` | Ủy quyền `count_onnx_params` và `check_param_budget` sang `cv_edge_sdk.inference.budget` | Giữ `NANO_PARAM_HARD_CAP = 3_000_000`, `NANO_ONNX_MAX_MB = 12.5`, `check_nano_budget`, chuyển `SdkAppError` sang P2 `AppError` |
| `src/traffic_vn/runtime/backends.py` | Tái sử dụng `normalize_tensor_shape`, `read_sidecar_meta`, `count_onnx_params`, `check_param_budget` và lõi `SdkOnnxTensorRunner` / `SdkOpenVinoTensorRunner` cho `infer()` & compile | Giữ 7-member `TensorRunner` Protocol (tương thích `_LockedTensorRunner` ở `multicam.py` và test stubs), 0-arg `_get_ov_core()`, `backend_name` (`onnxruntime:...`, `openvino:...`), `max_onnx_mb=12.5`, `providers`, `device_name`, và `OpenVinoTensorRunner.infer_bgr_letterbox(frame_bgr, imgsz, pad_value) -> (raw, scale, left, top)` |
| `src/traffic_vn/runtime/trt_backend.py` | Tái sử dụng `get_trt_logger()` (singleton `_TRT_LOGGER`), `_is_cuda_oom`, `read_sidecar_meta`, `SdkTrtTensorRunner` cho `infer()` & lazy GPU import | Giữ `hard_cap=3_000_000`, `backend_name = f"tensorrt:{precision}"`, `_CANONICAL_COCO_INDICES = (3,2,5,7,1,0)`, `infer_bgr_letterbox` -> `(raw, scale, left, top)` và `infer_batch_bgr_letterbox` (`imgsz`, `pad_value`, `class_mode`); pass `test_import_boundaries.py` |
| `src/traffic_vn/runtime/motion_gate.py` | Bọc `SdkMotionGate` (`cv_edge_sdk.ingest.motion_gate`) với `blur_ksize=5` | Giữ `MotionGate.step(frame_bgr) -> MotionGateDecision(should_detect, changed_ratio, reason)` ánh xạ `"disabled" -> "gate_disabled"` |
| `src/traffic_vn/runtime/ingest.py` | Ủy quyền `VideoFrame`, `VideoSourceProtocol`, `SdkOpenCvVideoSource`, `SdkFFmpegNvdecSource` sang `cv_edge_sdk.ingest` | Wrapper gọi `.open()` trong `__init__`, ánh xạ `active_kind` (`"opencv" -> "opencv_cpu"`, `"opencv_fallback" -> "opencv_cpu_fallback"`), chuyển `SdkAppError -> AppError`, giữ `use_nvdec=False` & mid-stream RTSP fallback, `probe_video_stream`, `create_video_source`, `process_has_valid_fd` |
| `src/traffic_vn/reid/pooling.py` | Ủy quyền `part_aware_cosine_sim` sang `cv_edge_sdk.reid.pooling.part_aware_cosine_sim(..., part_layout="tri_part_256_128_128")` | Giữ nguyên `DualPrototypePooler` và `TrackletPrototype` tại P2 |
| `src/traffic_vn/mtmc/gallery.py` | Bọc `cv_edge_sdk.reid.gallery.VectorGallery(..., part_layout="tri_part_256_128_128")` cho `StreamingVectorGallery` và `PythonVectorGallery` | Giữ positional `dim=512`, chuẩn hóa `plate_text="" -> None`, ánh xạ `plate_text <-> exact_key`, `update_global_id <-> rebind_global_id`, `uses_rust` (`backend_name == "rust"`), `lookup_by_plate`, `search(exclude_cam=...)` |
| `src/traffic_vn/tracking/perspective_tracker.py` | Bọc `cv_edge_sdk.tracking.UnifiedTracker` với `p2_perspective_preset(...)` + `class_compat_groups={0:0,1:1,2:1,3:1,4:0,5:2}` | Giữ `TrackerProtocol`, `compute_perspective_scale`, `PerspectiveCBIoUTracker(config)`, thuộc tính `_rust_core` (non-None khi Rust active), chuyển `Detection <-> RawDetection` và `TrackOutput -> TrackState`; giữ `cbiou.py` & `kalman_nsa.py` tại P2 cho unit/property tests hiện có |
| `src/traffic_vn/runtime/storage.py` | Dùng `cv_edge_sdk.runtime.SQLiteWalConnection` quản lý kết nối WAL, `RLock`, `busy_timeout`, `row_factory=sqlite3.Row` | Giữ `self._conn = self._db.connection`, chạy query qua `with self._db.lock: self._conn.execute(...)` để giữ nguyên `sqlite3.Error` cho `api/app.py` (HTTP 503), giữ `PRAGMA wal_checkpoint(TRUNCATE);` trong `close()` |
| `src/traffic_vn/runtime/pipeline.py` | Bọc `cv_edge_sdk.runtime.LiveFrameHub` bên trong P2 `LiveFrameHub` | Giữ nguyên chữ ký `publish(*, telemetry, flow_totals, jpeg_bytes, jpeg_b64) -> None`, `snapshot(include_frame=...) -> (seq, dict)` với key `frame_jpeg_b64` và dict mặc định `{"frame_jpeg_b64": None}` trước lần publish đầu, và `wait_for_jpeg` trả `(self._seq, self._latest_jpeg_bytes)` |
| `ops/export_nano.py` | Tái sử dụng `evaluate_precision_gate` (`cv_edge_sdk.export.precision_gate`) và `sha256_file` (`cv_edge_sdk.inference.runner`) | Ánh xạ kết quả về `traffic_vn.schemas.PrecisionGateRecord` với `drop = round(m.drop, 4) if math.isfinite(m.drop) else 999.0` |

---

## 4. Tiêu chí Nghiệm thu (`Exit Gate M2`)

1. **`cv-edge-sdk`:**
   - `./ops/verify.sh` PASS 5/5 (`ruff format`, `ruff check + TID251`, `mypy --strict`, `pytest tests/unit` không skip Rust test, `cargo test` + `0` `openssl-sys`).
   - Parity `part_layout="tri_part_256_128_128"` (`<= 1e-6`) và `p2_perspective_preset` / `norm_foot` (`<= 1e-9`) PASS.
2. **`smart-traffic-vn`:**
   - Thư mục `crates/tracker-rs/` không còn tồn tại; `grep -rn "traffic_vn_tracker_rs" src/ tests/ eval/ ops/ .github/ pyproject.toml` trả về 0 kết quả.
   - `./ops/verify.sh` PASS 100% (`ruff format --check`, `ruff check + TID251`, `mypy --strict`, `pytest tests/unit` `123+` passed, bao gồm `test_reid_and_gallery.py` dùng Rust `cv_edge_sdk_rs`, `test_perspective_tracker.py` parity Python↔Rust, `test_import_boundaries.py`).
   - `uv lock --check` sạch, CI workflow đồng bộ với `cv-edge-sdk@<M2A_SHA>`.
3. **Whole-Branch Audit & Ledgers:**
   - Post-Milestone Adversarial Whole-Branch Audit sạch finding Critical/Major.
   - Cập nhật số đo thực tế kèm Git SHA vào `cv-edge-sdk/STATUS.md`, `cv-edge-sdk/LESSONS.md`, `cv-edge-sdk/README.md`, `smart-traffic-vn/STATUS.md`, `smart-traffic-vn/LESSONS.md`.
