"""GPU Zero-Copy Re-ID crop extraction, Laplacian sharpness, and color descriptor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np

_LAPLACIAN_KERNELS: dict[Any, Any] = {}
_RGB_LUMA_WEIGHTS: dict[Any, Any] = {}
_REID_STREAMS: dict[Any, Any] = {}


class GpuReIdSurvivor(Protocol):
    """Minimal geometric Re-ID survivor contract for GPU crop extraction."""

    ix1: int
    iy1: int
    ix2: int
    iy2: int


class GpuQualityGateProtocol(Protocol):
    """Minimal quality gate contract finalizing sharpness scores for a camera."""

    def finalize_candidates_with_sharpness(
        self,
        survivors: Sequence[Any],
        lap_vars: Sequence[float],
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> list[tuple[int, Any]]: ...


class GpuReIdEmbedderProtocol(Protocol):
    """Minimal GPU-direct Re-ID embedder contract."""

    def predict_batch_cuda_crops(self, crops_rgb_cuda: Any) -> np.ndarray: ...


def _get_reid_stream(torch_mod: Any, device: Any) -> Any:
    st = _REID_STREAMS.get(device)
    if st is None:
        st = torch_mod.cuda.Stream(device=device)
        _REID_STREAMS[device] = st
    return st


def _get_luma_weights(torch_mod: Any, device: Any) -> Any:
    w = _RGB_LUMA_WEIGHTS.get(device)
    if w is None or w.device != device:
        w = torch_mod.tensor([0.299, 0.587, 0.114], dtype=torch_mod.float32, device=device).view(
            1, 3, 1, 1
        )
        _RGB_LUMA_WEIGHTS[device] = w
    return w


def _get_laplacian_kernel(torch_mod: Any, device: Any) -> Any:
    k = _LAPLACIAN_KERNELS.get(device)
    if k is None or k.device != device:
        k = torch_mod.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch_mod.float32,
            device=device,
        ).view(1, 1, 3, 3)
        _LAPLACIAN_KERNELS[device] = k
    return k


def _frame_to_chw_f32(torch_mod: Any, frame: Any) -> Any:
    if frame.ndim == 2:
        from cv_edge_sdk.inference.nv12_triton import nv12_to_rgb_chw

        return nv12_to_rgb_chw(frame, scale=1.0, dtype=torch_mod.float32)
    if frame.ndim == 3 and frame.shape[0] == 3:
        return frame.to(dtype=torch_mod.float32)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame.permute(2, 0, 1).contiguous().to(dtype=torch_mod.float32)
    raise ValueError(f"Unsupported CUDA frame tensor shape: {tuple(frame.shape)}")


def _compute_gpu_color_hist_tensor(torch_mod: Any, f_mod: Any, crops_rgb_f32: Any) -> Any:
    """Compute vectorized 16-d upper/lower luma + opponent color descriptor on GPU (no D2H sync)."""
    m = int(crops_rgb_f32.shape[0])
    if m == 0:
        return torch_mod.empty((0, 16), dtype=torch_mod.float32, device=crops_rgb_f32.device)
    _, _, h, w = crops_rgb_f32.shape
    y1 = int(round(0.20 * h))
    y2 = max(y1 + 2, int(round(0.80 * h)))
    x1 = int(round(0.20 * w))
    x2 = max(x1 + 2, int(round(0.80 * w)))
    inner = f_mod.interpolate(
        crops_rgb_f32[:, :, y1:y2, x1:x2],
        size=(64, 48),
        mode="bilinear",
        align_corners=False,
    )
    r = inner[:, 0, :, :]
    g = inner[:, 1, :, :]
    b = inner[:, 2, :, :]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    l_flat = luma.reshape(m, -1)
    l_min = torch_mod.amin(l_flat, dim=1, keepdim=True)
    l_max = torch_mod.amax(l_flat, dim=1, keepdim=True)
    l_norm = ((l_flat - l_min) / (l_max - l_min).clamp_min(16.0) * 255.0).clamp(0.0, 255.0)
    l_norm = l_norm.reshape(m, 64, 48)

    rg = (r - g) * 0.5 + 128.0
    yb = (0.5 * (r + g) - b) * 0.5 + 128.0

    half_h = 32
    npix = half_h * 48
    out_gpu = torch_mod.empty((m, 16), dtype=torch_mod.float32, device=crops_rgb_f32.device)
    ones_l = torch_mod.ones((m, npix), dtype=torch_mod.float32, device=crops_rgb_f32.device)

    for reg_idx, (sl0, sl1) in enumerate(((0, half_h), (half_h, 64))):
        l_reg = l_norm[:, sl0:sl1, :].reshape(m, npix)
        l_bin = (l_reg * (4.0 / 256.0)).to(dtype=torch_mod.long).clamp_(0, 3)
        l_hist = torch_mod.zeros((m, 4), dtype=torch_mod.float32, device=crops_rgb_f32.device)
        l_hist.scatter_add_(1, l_bin, ones_l)

        a_reg = rg[:, sl0:sl1, :].reshape(m, npix)
        b_reg = yb[:, sl0:sl1, :].reshape(m, npix)
        a_ok = (a_reg >= 64.0) & (a_reg < 192.0) & (b_reg >= 64.0) & (b_reg < 192.0)
        a_bin = (a_reg >= 128.0).to(dtype=torch_mod.long)
        b_bin = (b_reg >= 128.0).to(dtype=torch_mod.long)
        ab_idx = (a_bin * 2 + b_bin).clamp_(0, 3)
        ab_hist = torch_mod.zeros((m, 4), dtype=torch_mod.float32, device=crops_rgb_f32.device)
        ab_hist.scatter_add_(1, ab_idx, a_ok.to(dtype=torch_mod.float32))

        half_vec = torch_mod.cat([l_hist, ab_hist], dim=1)
        denom = half_vec.sum(dim=1, keepdim=True)
        half_vec = torch_mod.where(denom > 1e-6, half_vec / denom.clamp_min(1e-6), 0.125)
        out_gpu[:, reg_idx * 8 : (reg_idx + 1) * 8] = half_vec * 0.5

    total = out_gpu.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return out_gpu / total


def _compute_gpu_color_hist(torch_mod: Any, f_mod: Any, crops_rgb_f32: Any) -> np.ndarray:
    """Compute vectorized 16-d upper/lower luma + opponent color descriptor on GPU."""
    if int(crops_rgb_f32.shape[0]) == 0:
        return np.empty((0, 16), dtype=np.float32)
    return np.asarray(
        _compute_gpu_color_hist_tensor(torch_mod, f_mod, crops_rgb_f32).cpu().numpy(),
        dtype=np.float32,
    )


def extract_reid_batch_gpu(
    frames_by_cam: Mapping[str, Any],
    survivors_by_cam: Mapping[str, Sequence[Any]],
    quality_gates: Mapping[str, Any],
    embedder: Any,
    *,
    frame_idx_by_cam: Mapping[str, int],
    ts_ms_by_cam: Mapping[str, int],
    input_hw: tuple[int, int] = (256, 192),
    max_crops: int | None = None,
    ready_event: Any | None = None,
    full_range_by_cam: Mapping[str, bool] | None = None,
) -> list[tuple[str, Any, np.ndarray, np.ndarray]]:
    """Run direct NV12 ROI crop + Laplacian sharpness + color hist + TRT Re-ID with minimal sync.

    ``full_range_by_cam`` marks cameras whose NV12 is full range (JPEG range); default limited.
    """
    active_cids = [cid for cid, survs in survivors_by_cam.items() if survs]
    if not active_cids:
        return []

    import torch
    import torch.nn.functional as f_mod

    first_frame = next(
        (
            frames_by_cam[c]
            for c in active_cids
            if bool(getattr(frames_by_cam[c], "is_cuda", False))
        ),
        None,
    )
    if first_frame is None:
        return []

    dev0 = first_frame.device
    reid_stream = _get_reid_stream(torch, dev0)
    caller_stream = torch.cuda.current_stream(dev0)

    cam_meta: list[tuple[str, Sequence[Any], int, int]] = []
    nv12_frames: list[Any] = []
    nv12_full_flags: list[bool] = []
    nv12_roi_rows: list[list[float]] = []
    nv12_frame_idx: list[int] = []
    nv12_global_pos: list[int] = []

    rgb_frames: list[Any] = []
    rgb_roi_rows: list[list[float]] = []
    rgb_global_pos: list[int] = []
    total_rois = 0

    out_h, out_w = int(input_hw[0]), int(input_hw[1])

    with torch.cuda.stream(reid_stream):
        if ready_event is not None:
            reid_stream.wait_event(ready_event)
        if reid_stream != caller_stream:
            reid_stream.wait_stream(caller_stream)

        for cid in active_cids:
            fr = frames_by_cam[cid]
            if not bool(getattr(fr, "is_cuda", False)):
                continue
            if getattr(fr, "device", dev0) != dev0:
                fr = fr.to(device=dev0)
            if hasattr(fr, "record_stream"):
                fr.record_stream(reid_stream)

            survs = survivors_by_cam[cid]
            start_i = total_rois
            end_i = start_i + len(survs)
            cam_meta.append((cid, survs, start_i, end_i))
            total_rois = end_i

            if int(fr.ndim) == 2:
                nv12_i = len(nv12_frames)
                nv12_frames.append(fr)
                nv12_full_flags.append(bool((full_range_by_cam or {}).get(cid, False)))
                for s in survs:
                    nv12_global_pos.append(len(nv12_global_pos) + len(rgb_global_pos))
                    nv12_roi_rows.append([float(s.ix1), float(s.iy1), float(s.ix2), float(s.iy2)])
                    nv12_frame_idx.append(nv12_i)
            else:
                chw = _frame_to_chw_f32(torch, fr)
                rgb_i = len(rgb_frames)
                rgb_frames.append(chw)
                for s in survs:
                    rgb_global_pos.append(len(nv12_global_pos) + len(rgb_global_pos))
                    rgb_roi_rows.append(
                        [float(rgb_i), float(s.ix1), float(s.iy1), float(s.ix2), float(s.iy2)]
                    )

        if total_rois == 0:
            return []

        from cv_edge_sdk.inference.nv12_triton import nv12_roi_crop_norm_gpu, nv12_unify_range

        nv12_frames, nv12_full = nv12_unify_range(nv12_frames, nv12_full_flags)
        device = dev0
        if nv12_frames and not rgb_frames:
            crops_rgb = nv12_roi_crop_norm_gpu(
                nv12_frames,
                nv12_roi_rows,
                nv12_frame_idx,
                out_h,
                out_w,
                scale=1.0,
                dtype=torch.float32,
                full_range=nv12_full,
            )
        else:
            from torchvision.ops import roi_align

            crops_rgb = torch.empty(
                (total_rois, 3, out_h, out_w), dtype=torch.float32, device=device
            )
            if nv12_frames:
                nv12_crops = nv12_roi_crop_norm_gpu(
                    nv12_frames,
                    nv12_roi_rows,
                    nv12_frame_idx,
                    out_h,
                    out_w,
                    scale=1.0,
                    dtype=torch.float32,
                    full_range=nv12_full,
                )
                pos_t = torch.tensor(nv12_global_pos, dtype=torch.long, device=device)
                crops_rgb[pos_t] = nv12_crops
            if rgb_frames:
                hw_buckets: dict[tuple[int, int], list[int]] = {}
                for cam_i, chw in enumerate(rgb_frames):
                    hw_key = (int(chw.shape[1]), int(chw.shape[2]))
                    hw_buckets.setdefault(hw_key, []).append(cam_i)
                for cam_indices_in_bucket in hw_buckets.values():
                    local_cam_idx = {
                        orig_i: loc_i for loc_i, orig_i in enumerate(cam_indices_in_bucket)
                    }
                    bucket_stacked = torch.stack(
                        [rgb_frames[i] for i in cam_indices_in_bucket], dim=0
                    )
                    bucket_rois: list[list[float]] = []
                    bucket_global_roi_indices: list[int] = []
                    for local_i, row in enumerate(rgb_roi_rows):
                        orig_cam_i = int(row[0])
                        if orig_cam_i in local_cam_idx:
                            bucket_rois.append(
                                [float(local_cam_idx[orig_cam_i]), row[1], row[2], row[3], row[4]]
                            )
                            bucket_global_roi_indices.append(rgb_global_pos[local_i])
                    if not bucket_rois:
                        continue
                    b_crops = roi_align(
                        bucket_stacked,
                        torch.tensor(bucket_rois, dtype=torch.float32, device=device),
                        output_size=(out_h, out_w),
                        spatial_scale=1.0,
                        sampling_ratio=-1,
                        aligned=True,
                    )
                    g_idx_t = torch.tensor(
                        bucket_global_roi_indices, dtype=torch.long, device=device
                    )
                    crops_rgb[g_idx_t] = b_crops

        luma_w = _get_luma_weights(torch, device)
        lap_k = _get_laplacian_kernel(torch, device)
        luma_crops = (crops_rgb * luma_w).sum(dim=1, keepdim=True)
        patches_96 = f_mod.interpolate(luma_crops, size=(96, 96), mode="area")
        lap_out = f_mod.conv2d(patches_96, lap_k, padding=1)
        lap_vars_gpu = lap_out.var(dim=(1, 2, 3), unbiased=False)
        lap_vars = [float(v) for v in lap_vars_gpu.cpu().tolist()]

        finalized: list[tuple[str, int, Any]] = []
        for cid, survs, start_i, end_i in cam_meta:
            cam_laps = lap_vars[start_i:end_i]
            cands = quality_gates[cid].finalize_candidates_with_sharpness(
                survs,
                cam_laps,
                frame_idx=frame_idx_by_cam[cid],
                ts_ms=ts_ms_by_cam[cid],
            )
            for local_i, cand in cands:
                finalized.append((cid, start_i + local_i, cand))

        if not finalized:
            return []
        if max_crops is not None:
            if int(max_crops) <= 0:
                return []
            if len(finalized) > max_crops:
                finalized.sort(
                    key=lambda item: float(getattr(item[2], "quality", 0.0)), reverse=True
                )
                finalized = finalized[:max_crops]

        kept_idx = torch.tensor([item[1] for item in finalized], dtype=torch.long, device=device)
        kept_crops = crops_rgb.index_select(0, kept_idx).contiguous()

        attrs_gpu = _compute_gpu_color_hist_tensor(torch, f_mod, kept_crops)
        gpu_emb_fn = getattr(embedder, "predict_batch_cuda_crops_gpu", None)
        if callable(gpu_emb_fn):
            embs_gpu = gpu_emb_fn(kept_crops).to(dtype=torch.float32)
            emb_dim = int(embs_gpu.shape[1])
            packed_gpu = torch.cat([embs_gpu, attrs_gpu], dim=1)
            packed_cpu = packed_gpu.cpu().numpy().astype(np.float32, copy=False)
            embs = packed_cpu[:, :emb_dim].copy()
            attrs = packed_cpu[:, emb_dim:].copy()
        else:
            embs = embedder.predict_batch_cuda_crops(kept_crops)
            attrs = np.asarray(attrs_gpu.cpu().numpy(), dtype=np.float32)

    results: list[tuple[str, Any, np.ndarray, np.ndarray]] = []
    for i, (cid, _, cand) in enumerate(finalized):
        results.append((cid, cand, embs[i], attrs[i]))
    return results
