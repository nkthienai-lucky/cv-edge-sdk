"""Zero-copy GPU NV12 Y-plane motion gate with per-camera hysteresis state machine."""

from __future__ import annotations

import importlib.util
from typing import Any

from cv_edge_sdk.ingest.motion_gate import MotionGateConfig, MotionGateDecision

_HAS_TRITON = importlib.util.find_spec("triton") is not None
_MOTION_KERNEL: tuple[Any, Any] | None = None
_MOTION_INIT = False


def _get_gpu_motion_kernel() -> tuple[Any, Any] | None:
    global _MOTION_KERNEL, _MOTION_INIT
    if _MOTION_INIT:
        return _MOTION_KERNEL
    _MOTION_INIT = True
    if not _HAS_TRITON:
        return None
    try:
        import triton
        import triton.language as tl

        @triton.jit  # type: ignore[untyped-decorator]
        def _y_plane_motion_diff_kernel(  # type: ignore[no-untyped-def]
            y_ptrs_ptr,
            prev_y_ptr,
            counts_ptr,
            warmed_ptr,
            src_h,
            src_w,
            src_stride,
            ds_h,
            ds_w,
            ds_hw,
            inv_sx,
            inv_sy,
            diff_thr,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            b_idx = tl.program_id(1)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < ds_hw

            addr = tl.load(y_ptrs_ptr + b_idx)
            is_valid = addr != 0
            pix_mask = mask & is_valid
            safe_addr = tl.where(is_valid, addr, 1)
            src_base = safe_addr.to(tl.pointer_type(tl.uint8))
            dy = offs // ds_w
            dx = offs - dy * ds_w

            # 4-tap neighborhood mean approximation for anti-aliased luma downscale
            cx = (dx.to(tl.float32) + 0.5) * inv_sx
            cy = (dy.to(tl.float32) + 0.5) * inv_sy
            x0 = tl.minimum(tl.maximum((cx - 0.25 * inv_sx).to(tl.int32), 0), src_w - 1)
            x1 = tl.minimum(tl.maximum((cx + 0.25 * inv_sx).to(tl.int32), 0), src_w - 1)
            y0 = tl.minimum(tl.maximum((cy - 0.25 * inv_sy).to(tl.int32), 0), src_h - 1)
            y1 = tl.minimum(tl.maximum((cy + 0.25 * inv_sy).to(tl.int32), 0), src_h - 1)

            p00 = tl.load(src_base + y0 * src_stride + x0, mask=pix_mask, other=0).to(tl.int32)
            p01 = tl.load(src_base + y0 * src_stride + x1, mask=pix_mask, other=0).to(tl.int32)
            p10 = tl.load(src_base + y1 * src_stride + x0, mask=pix_mask, other=0).to(tl.int32)
            p11 = tl.load(src_base + y1 * src_stride + x1, mask=pix_mask, other=0).to(tl.int32)
            cur = ((p00 + p01 + p10 + p11 + 2) >> 2).to(tl.int32)

            prev_off = b_idx * ds_hw + offs
            prev = tl.load(prev_y_ptr + prev_off, mask=pix_mask, other=0).to(tl.int32)
            tl.store(prev_y_ptr + prev_off, cur.to(tl.uint8), mask=pix_mask)

            warmed = tl.load(warmed_ptr + b_idx)
            changed = (warmed != 0) & pix_mask & (tl.abs(cur - prev) >= diff_thr)
            n_changed = tl.sum(changed.to(tl.int32), axis=0)
            if n_changed > 0:
                tl.atomic_add(counts_ptr + b_idx, n_changed)

        _MOTION_KERNEL = (_y_plane_motion_diff_kernel, triton)
    except Exception:
        _MOTION_KERNEL = None
    return _MOTION_KERNEL


class GpuMotionGate:
    """Zero-copy GPU multi-camera motion gate operating directly on NV12 Y-planes."""

    def __init__(
        self,
        num_cams: int,
        config: MotionGateConfig | None = None,
        *,
        device: str | int = 0,
    ) -> None:
        if num_cams <= 0:
            raise ValueError(f"num_cams must be positive, got {num_cams}")
        self.num_cams = int(num_cams)
        self.config = config if config is not None else MotionGateConfig()
        self._device_spec = f"cuda:{device}" if isinstance(device, int) else str(device)

        self._prev_y: Any | None = None
        self._counts_gpu: Any | None = None
        self._warmed_gpu: Any | None = None
        self._warmed_host: list[bool] = [False] * self.num_cams
        self._warmed_dirty: bool = True
        self._hold_remaining: list[int] = [0] * self.num_cams
        self._skipped_streak: list[int] = [0] * self.num_cams

    def reset(self, cam_idx: int | None = None) -> None:
        """Reset motion history and hysteresis counters for one camera or all cameras."""
        if cam_idx is None:
            self._warmed_host = [False] * self.num_cams
            self._warmed_dirty = True
            self._hold_remaining = [0] * self.num_cams
            self._skipped_streak = [0] * self.num_cams
            if self._warmed_gpu is not None:
                self._warmed_gpu.zero_()
            return
        idx = int(cam_idx)
        self._warmed_host[idx] = False
        self._warmed_dirty = True
        self._hold_remaining[idx] = 0
        self._skipped_streak[idx] = 0
        if self._warmed_gpu is not None:
            self._warmed_gpu[idx] = 0

    def _ensure_buffers(self, torch_mod: Any, device: Any) -> None:
        ds_h = self.config.downscale_height
        ds_w = self.config.downscale_width
        if (
            self._prev_y is None
            or self._prev_y.device != device
            or tuple(self._prev_y.shape) != (self.num_cams, ds_h, ds_w)
        ):
            self._prev_y = torch_mod.zeros(
                (self.num_cams, ds_h, ds_w), dtype=torch_mod.uint8, device=device
            )
            self._counts_gpu = torch_mod.zeros(
                (self.num_cams,), dtype=torch_mod.int32, device=device
            )
            self._warmed_gpu = torch_mod.zeros(
                (self.num_cams,), dtype=torch_mod.int32, device=device
            )
            self._warmed_host = [False] * self.num_cams
            self._warmed_dirty = True
            self._hold_remaining = [0] * self.num_cams
            self._skipped_streak = [0] * self.num_cams

    def _step_state(self, cam_idx: int, ratio: float) -> MotionGateDecision:
        if not self._warmed_host[cam_idx]:
            self._warmed_host[cam_idx] = True
            self._hold_remaining[cam_idx] = self.config.hold_frames
            self._skipped_streak[cam_idx] = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=1.0,
                reason="warmup",
                skipped_streak=0,
            )

        if ratio >= self.config.min_changed_ratio:
            self._hold_remaining[cam_idx] = self.config.hold_frames
            self._skipped_streak[cam_idx] = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=ratio,
                reason="motion",
                skipped_streak=0,
            )

        if self._hold_remaining[cam_idx] > 0:
            self._hold_remaining[cam_idx] -= 1
            self._skipped_streak[cam_idx] = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=ratio,
                reason="hysteresis_hold",
                skipped_streak=0,
            )

        if (
            self.config.max_skip_frames > 0
            and self._skipped_streak[cam_idx] >= self.config.max_skip_frames
        ):
            self._skipped_streak[cam_idx] = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=ratio,
                reason="periodic_refresh",
                skipped_streak=0,
            )

        self._skipped_streak[cam_idx] += 1
        return MotionGateDecision(
            should_run_detector=False,
            changed_ratio=ratio,
            reason="static_skip",
            skipped_streak=self._skipped_streak[cam_idx],
        )

    def evaluate_batch(
        self,
        frames: Any,
        *,
        ready_event: Any | None = None,
    ) -> list[MotionGateDecision]:
        """Evaluate motion decisions for ``N`` NV12/RGB frames with tiny ``N*4B`` D2H transfer."""
        n = int(frames.shape[0]) if getattr(frames, "ndim", 0) == 3 else len(frames)
        if n != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} frames, got {n}")
        if not self.config.enabled:
            return [
                MotionGateDecision(
                    should_run_detector=True,
                    changed_ratio=1.0,
                    reason="disabled",
                    skipped_streak=0,
                )
                for _ in range(n)
            ]

        import torch

        is_stacked = getattr(frames, "ndim", 0) == 3
        first_valid = frames[0] if is_stacked else next((f for f in frames if f is not None), None)
        if first_valid is None:
            return [
                MotionGateDecision(
                    should_run_detector=False,
                    changed_ratio=0.0,
                    reason="no_frame",
                    skipped_streak=self._skipped_streak[i],
                )
                for i in range(n)
            ]

        device = getattr(first_valid, "device", self._device_spec)
        if ready_event is not None and getattr(first_valid, "is_cuda", False):
            torch.cuda.current_stream(device).wait_event(ready_event)

        self._ensure_buffers(torch, device)
        assert self._prev_y is not None
        assert self._counts_gpu is not None
        assert self._warmed_gpu is not None

        ds_h = self.config.downscale_height
        ds_w = self.config.downscale_width
        ds_hw = ds_h * ds_w
        thr = self.config.pixel_diff_threshold

        # Detect uniform 2D NV12 CUDA batch -> fused Triton kernel (zero intermediate alloc)
        frame_list: list[Any] = [frames[i] for i in range(n)] if is_stacked else list(frames)
        nv12_shapes = [
            ((int(f.shape[0]) * 2) // 3, int(f.shape[1]), int(f.stride(0)))
            if (
                f is not None
                and f.ndim == 2
                and getattr(f, "is_cuda", False)
                and getattr(f, "device", None) == device
                and int(f.stride(1)) == 1
            )
            else None
            for f in frame_list
        ]
        valid_nv12 = [s for s in nv12_shapes if s is not None]
        tk = _get_gpu_motion_kernel()
        can_use_triton = (
            tk is not None
            and len(valid_nv12) == sum(1 for f in frame_list if f is not None)
            and bool(valid_nv12)
            and all(s == valid_nv12[0] for s in valid_nv12)
        )

        if can_use_triton and tk is not None:
            kernel, triton = tk
            src_h, src_w, src_stride = valid_nv12[0]
            ptrs = [int(f.data_ptr()) if f is not None else 0 for f in frame_list]
            ptrs_t = torch.tensor(ptrs, dtype=torch.int64, device=device)
            self._counts_gpu.zero_()
            if self._warmed_dirty:
                w_flags = torch.tensor(
                    [1 if w else 0 for w in self._warmed_host],
                    dtype=torch.int32,
                    device=device,
                )
                self._warmed_gpu.copy_(w_flags, non_blocking=True)
                self._warmed_dirty = False

            block = 1024
            grid = (triton.cdiv(ds_hw, block), n)
            kernel[grid](
                ptrs_t,
                self._prev_y,
                self._counts_gpu,
                self._warmed_gpu,
                src_h,
                src_w,
                src_stride,
                ds_h,
                ds_w,
                ds_hw,
                float(src_w) / float(ds_w),
                float(src_h) / float(ds_h),
                int(thr),
                BLOCK_SIZE=block,
            )
            counts_host = [int(c) for c in self._counts_gpu.cpu().tolist()]
            out: list[MotionGateDecision] = []
            for i, f in enumerate(frame_list):
                if f is None:
                    out.append(
                        MotionGateDecision(
                            should_run_detector=False,
                            changed_ratio=0.0,
                            reason="no_frame",
                            skipped_streak=self._skipped_streak[i],
                        )
                    )
                else:
                    if not self._warmed_host[i]:
                        self._warmed_dirty = True
                    ratio = float(counts_host[i]) / float(ds_hw)
                    out.append(self._step_state(i, ratio))
            return out

        # Pure-PyTorch fallback (handles RGBP tensors, heterogeneous sizes, or CPU tests)
        import torch.nn.functional as f_mod

        ratios: list[float | None] = [None] * n
        valid_indices: list[int] = []
        luma_ds: list[Any] = []
        for i, f in enumerate(frame_list):
            if f is None:
                continue
            if f.ndim == 2:
                h_src = (int(f.shape[0]) * 2) // 3
                y_2d = f[:h_src, :].to(dtype=torch.float32)
            elif f.ndim == 3 and f.shape[0] == 3:
                # Luma approx from RGB CHW
                y_2d = (
                    0.299 * f[0].to(dtype=torch.float32)
                    + 0.587 * f[1].to(dtype=torch.float32)
                    + 0.114 * f[2].to(dtype=torch.float32)
                )
            else:
                h_src = int(f.shape[0])
                y_2d = f.mean(dim=-1).to(dtype=torch.float32) if f.ndim == 3 else f.float()
            ds = (
                f_mod.interpolate(y_2d.unsqueeze(0).unsqueeze(0), size=(ds_h, ds_w), mode="area")
                .squeeze(0)
                .squeeze(0)
            )
            valid_indices.append(i)
            luma_ds.append(ds.round().clamp(0, 255).to(dtype=torch.uint8))

        if valid_indices:
            cur_stack = torch.stack(luma_ds, dim=0)
            prev_stack = self._prev_y[valid_indices].to(dtype=torch.int16)
            diff = torch.abs(cur_stack.to(dtype=torch.int16) - prev_stack)
            batch_ratios = (
                (diff >= int(thr)).flatten(1).to(dtype=torch.float32).mean(dim=1).cpu().tolist()
            )
            for k, cam_i in enumerate(valid_indices):
                self._prev_y[cam_i].copy_(cur_stack[k])
                ratios[cam_i] = float(batch_ratios[k])

        decisions: list[MotionGateDecision] = []
        for i in range(n):
            r = ratios[i]
            if r is None:
                decisions.append(
                    MotionGateDecision(
                        should_run_detector=False,
                        changed_ratio=0.0,
                        reason="no_frame",
                        skipped_streak=self._skipped_streak[i],
                    )
                )
            else:
                decisions.append(self._step_state(i, r))
        return decisions
