"""Fused Triton NV12 -> CHW RGB GPU preprocessing kernels with lazy torch imports."""

from __future__ import annotations

import importlib.util
from typing import Any

_HAS_TRITON = importlib.util.find_spec("triton") is not None
_TRITON_KERNELS: tuple[Any, ...] | None = None
_TRITON_INIT_ATTEMPTED = False


def is_triton_nv12_available() -> bool:
    """Return True when Triton NV12 kernel compilation is supported on CUDA."""
    if not _HAS_TRITON or importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _get_nv12_triton_kernels() -> tuple[Any, ...] | None:
    global _TRITON_KERNELS, _TRITON_INIT_ATTEMPTED
    if _TRITON_INIT_ATTEMPTED:
        return _TRITON_KERNELS
    _TRITON_INIT_ATTEMPTED = True
    if not _HAS_TRITON:
        return None
    try:
        import triton
        import triton.language as tl

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_yuv_to_rgb(  # type: ignore[no-untyped-def]
            y_raw,
            u_raw,
            v_raw,
            FULL_RANGE: tl.constexpr,
        ):
            """BT.601 YUV -> clamped RGB in [0, 255]; limited (16-235) or full (0-255) range."""
            uf = u_raw - 128.0
            vf = v_raw - 128.0
            if FULL_RANGE:
                r = y_raw + 1.402 * vf
                g = y_raw - 0.344136 * uf - 0.714136 * vf
                b = y_raw + 1.772 * uf
            else:
                yf = y_raw - 16.0
                r = 1.164383 * yf + 1.596027 * vf
                g = 1.164383 * yf - 0.391762 * uf - 0.812968 * vf
                b = 1.164383 * yf + 2.017232 * uf
            r = tl.minimum(tl.maximum(r, 0.0), 255.0)
            g = tl.minimum(tl.maximum(g, 0.0), 255.0)
            b = tl.minimum(tl.maximum(b, 0.0), 255.0)
            return r, g, b

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_to_rgb_chw_kernel(  # type: ignore[no-untyped-def]
            nv12_ptr,
            out_ptr,
            width,
            hw,
            scale,
            BLOCK_SIZE: tl.constexpr,
            FULL_RANGE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < hw
            row = offs // width
            col = offs - row * width
            uv_offs = hw + (row >> 1) * width + (col & ~1)

            y_u8 = tl.load(nv12_ptr + offs, mask=mask, other=0).to(tl.float32)
            u_u8 = tl.load(nv12_ptr + uv_offs, mask=mask, other=128).to(tl.float32)
            v_u8 = tl.load(nv12_ptr + uv_offs + 1, mask=mask, other=128).to(tl.float32)

            r, g, b = _nv12_yuv_to_rgb(y_u8, u_u8, v_u8, FULL_RANGE)
            r = r * scale
            g = g * scale
            b = b * scale

            tl.store(out_ptr + offs, r, mask=mask)
            tl.store(out_ptr + hw + offs, g, mask=mask)
            tl.store(out_ptr + 2 * hw + offs, b, mask=mask)

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_batch_to_rgb_chw_kernel(  # type: ignore[no-untyped-def]
            nv12_ptr,
            out_ptr,
            width,
            hw,
            src_batch_stride,
            scale,
            BLOCK_SIZE: tl.constexpr,
            FULL_RANGE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            b_idx = tl.program_id(1)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < hw
            row = offs // width
            col = offs - row * width
            uv_offs = hw + (row >> 1) * width + (col & ~1)

            base_in = nv12_ptr + b_idx * src_batch_stride
            y_u8 = tl.load(base_in + offs, mask=mask, other=0).to(tl.float32)
            u_u8 = tl.load(base_in + uv_offs, mask=mask, other=128).to(tl.float32)
            v_u8 = tl.load(base_in + uv_offs + 1, mask=mask, other=128).to(tl.float32)

            r, g, b = _nv12_yuv_to_rgb(y_u8, u_u8, v_u8, FULL_RANGE)
            r = r * scale
            g = g * scale
            b = b * scale

            base_out = out_ptr + b_idx * (3 * hw)
            tl.store(base_out + offs, r, mask=mask)
            tl.store(base_out + hw + offs, g, mask=mask)
            tl.store(base_out + 2 * hw + offs, b, mask=mask)

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_sample_and_store_rgb_device(  # type: ignore[no-untyped-def]
            src_base,
            src_h,
            src_w,
            src_stride,
            dst_hw,
            offs,
            dx,
            dy,
            in_roi,
            mask,
            inv_sx,
            inv_sy,
            pad_x,
            pad_y,
            pad_scaled,
            scale,
            out_ptr,
            b_idx,
            FULL_RANGE: tl.constexpr,
        ):
            sx = (dx.to(tl.float32) - pad_x + 0.5) * inv_sx - 0.5
            sy = (dy.to(tl.float32) - pad_y + 0.5) * inv_sy - 0.5
            sx = tl.minimum(tl.maximum(sx, 0.0), (src_w - 1).to(tl.float32))
            sy = tl.minimum(tl.maximum(sy, 0.0), (src_h - 1).to(tl.float32))

            x0 = sx.to(tl.int32)
            y0 = sy.to(tl.int32)
            x1 = tl.minimum(x0 + 1, src_w - 1)
            y1 = tl.minimum(y0 + 1, src_h - 1)
            wx = sx - x0.to(tl.float32)
            wy = sy - y0.to(tl.float32)

            y00 = tl.load(src_base + y0 * src_stride + x0, mask=in_roi, other=0).to(tl.float32)
            y01 = tl.load(src_base + y0 * src_stride + x1, mask=in_roi, other=0).to(tl.float32)
            y10 = tl.load(src_base + y1 * src_stride + x0, mask=in_roi, other=0).to(tl.float32)
            y11 = tl.load(src_base + y1 * src_stride + x1, mask=in_roi, other=0).to(tl.float32)
            y_val = (1.0 - wy) * ((1.0 - wx) * y00 + wx * y01) + wy * ((1.0 - wx) * y10 + wx * y11)

            half_w = src_w >> 1
            half_h = src_h >> 1
            uvx = tl.minimum(tl.maximum((sx + 0.5) * 0.5 - 0.5, 0.0), (half_w - 1).to(tl.float32))
            uvy = tl.minimum(tl.maximum((sy + 0.5) * 0.5 - 0.5, 0.0), (half_h - 1).to(tl.float32))
            ux0 = uvx.to(tl.int32)
            uy0 = uvy.to(tl.int32)
            ux1 = tl.minimum(ux0 + 1, half_w - 1)
            uy1 = tl.minimum(uy0 + 1, half_h - 1)
            uwx = uvx - ux0.to(tl.float32)
            uwy = uvy - uy0.to(tl.float32)

            uv_base = src_h * src_stride
            off00 = uv_base + uy0 * src_stride + (ux0 << 1)
            off01 = uv_base + uy0 * src_stride + (ux1 << 1)
            off10 = uv_base + uy1 * src_stride + (ux0 << 1)
            off11 = uv_base + uy1 * src_stride + (ux1 << 1)

            u00 = tl.load(src_base + off00, mask=in_roi, other=128).to(tl.float32)
            u01 = tl.load(src_base + off01, mask=in_roi, other=128).to(tl.float32)
            u10 = tl.load(src_base + off10, mask=in_roi, other=128).to(tl.float32)
            u11 = tl.load(src_base + off11, mask=in_roi, other=128).to(tl.float32)
            u_val = (1.0 - uwy) * ((1.0 - uwx) * u00 + uwx * u01) + uwy * (
                (1.0 - uwx) * u10 + uwx * u11
            )

            v00 = tl.load(src_base + off00 + 1, mask=in_roi, other=128).to(tl.float32)
            v01 = tl.load(src_base + off01 + 1, mask=in_roi, other=128).to(tl.float32)
            v10 = tl.load(src_base + off10 + 1, mask=in_roi, other=128).to(tl.float32)
            v11 = tl.load(src_base + off11 + 1, mask=in_roi, other=128).to(tl.float32)
            v_val = (1.0 - uwy) * ((1.0 - uwx) * v00 + uwx * v01) + uwy * (
                (1.0 - uwx) * v10 + uwx * v11
            )

            r, g, b = _nv12_yuv_to_rgb(y_val, u_val, v_val, FULL_RANGE)
            r = r * scale
            g = g * scale
            b = b * scale

            r_out = tl.where(in_roi, r, pad_scaled)
            g_out = tl.where(in_roi, g, pad_scaled)
            b_out = tl.where(in_roi, b, pad_scaled)

            base_out = out_ptr + b_idx * (3 * dst_hw)
            tl.store(base_out + offs, r_out, mask=mask)
            tl.store(base_out + dst_hw + offs, g_out, mask=mask)
            tl.store(base_out + 2 * dst_hw + offs, b_out, mask=mask)

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_batch_letterbox_chw_stacked_kernel(  # type: ignore[no-untyped-def]
            base_nv12_ptr,
            src_h,
            src_w,
            src_stride,
            src_batch_stride,
            dst_w,
            dst_hw,
            inv_sx,
            inv_sy,
            pad_x,
            pad_y,
            nw,
            nh,
            pad_scaled,
            scale,
            out_ptr,
            BLOCK_SIZE: tl.constexpr,
            FULL_RANGE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            b_idx = tl.program_id(1)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < dst_hw
            dy = offs // dst_w
            dx = offs - dy * dst_w
            in_roi = mask & (dx >= pad_x) & (dx < pad_x + nw) & (dy >= pad_y) & (dy < pad_y + nh)
            src_base = base_nv12_ptr + b_idx * src_batch_stride
            _nv12_sample_and_store_rgb_device(
                src_base,
                src_h,
                src_w,
                src_stride,
                dst_hw,
                offs,
                dx,
                dy,
                in_roi,
                mask,
                inv_sx,
                inv_sy,
                pad_x,
                pad_y,
                pad_scaled,
                scale,
                out_ptr,
                b_idx,
                FULL_RANGE,
            )

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_batch_letterbox_chw_uniform_kernel(  # type: ignore[no-untyped-def]
            ptrs_ptr,
            src_h,
            src_w,
            src_stride,
            dst_w,
            dst_hw,
            inv_sx,
            inv_sy,
            pad_x,
            pad_y,
            nw,
            nh,
            pad_scaled,
            scale,
            out_ptr,
            BLOCK_SIZE: tl.constexpr,
            FULL_RANGE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            b_idx = tl.program_id(1)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < dst_hw
            dy = offs // dst_w
            dx = offs - dy * dst_w
            in_roi = mask & (dx >= pad_x) & (dx < pad_x + nw) & (dy >= pad_y) & (dy < pad_y + nh)
            addr = tl.load(ptrs_ptr + b_idx)
            src_base = addr.to(tl.pointer_type(tl.uint8))
            _nv12_sample_and_store_rgb_device(
                src_base,
                src_h,
                src_w,
                src_stride,
                dst_hw,
                offs,
                dx,
                dy,
                in_roi,
                mask,
                inv_sx,
                inv_sy,
                pad_x,
                pad_y,
                pad_scaled,
                scale,
                out_ptr,
                b_idx,
                FULL_RANGE,
            )

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_batch_letterbox_chw_hetero_kernel(  # type: ignore[no-untyped-def]
            ptrs_ptr,
            meta_i32_ptr,
            meta_f32_ptr,
            dst_w,
            dst_hw,
            pad_scaled,
            scale,
            out_ptr,
            BLOCK_SIZE: tl.constexpr,
            FULL_RANGE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            b_idx = tl.program_id(1)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < dst_hw

            addr = tl.load(ptrs_ptr + b_idx)
            src_base = addr.to(tl.pointer_type(tl.uint8))

            i_base = b_idx * 7
            src_h = tl.load(meta_i32_ptr + i_base + 0)
            src_w = tl.load(meta_i32_ptr + i_base + 1)
            src_stride = tl.load(meta_i32_ptr + i_base + 2)
            pad_x = tl.load(meta_i32_ptr + i_base + 3)
            pad_y = tl.load(meta_i32_ptr + i_base + 4)
            nw = tl.load(meta_i32_ptr + i_base + 5)
            nh = tl.load(meta_i32_ptr + i_base + 6)

            f_base = b_idx * 2
            inv_sx = tl.load(meta_f32_ptr + f_base + 0)
            inv_sy = tl.load(meta_f32_ptr + f_base + 1)

            dy = offs // dst_w
            dx = offs - dy * dst_w
            in_roi = mask & (dx >= pad_x) & (dx < pad_x + nw) & (dy >= pad_y) & (dy < pad_y + nh)
            _nv12_sample_and_store_rgb_device(
                src_base,
                src_h,
                src_w,
                src_stride,
                dst_hw,
                offs,
                dx,
                dy,
                in_roi,
                mask,
                inv_sx,
                inv_sy,
                pad_x,
                pad_y,
                pad_scaled,
                scale,
                out_ptr,
                b_idx,
                FULL_RANGE,
            )

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_resize_kernel(  # type: ignore[no-untyped-def]
            src_ptr,
            dst_ptr,
            src_h,
            src_w,
            src_stride,
            dst_h,
            dst_w,
            dst_stride,
            dst_hw,
            inv_sx,
            inv_sy,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

            # Y plane bilinear resize
            y_mask = offs < dst_hw
            dy = offs // dst_w
            dx = offs - dy * dst_w
            sx = (dx.to(tl.float32) + 0.5) * inv_sx - 0.5
            sy = (dy.to(tl.float32) + 0.5) * inv_sy - 0.5
            sx = tl.minimum(tl.maximum(sx, 0.0), (src_w - 1).to(tl.float32))
            sy = tl.minimum(tl.maximum(sy, 0.0), (src_h - 1).to(tl.float32))
            x0 = sx.to(tl.int32)
            y0 = sy.to(tl.int32)
            x1 = tl.minimum(x0 + 1, src_w - 1)
            y1 = tl.minimum(y0 + 1, src_h - 1)
            wx = sx - x0.to(tl.float32)
            wy = sy - y0.to(tl.float32)

            y00 = tl.load(src_ptr + y0 * src_stride + x0, mask=y_mask, other=0).to(tl.float32)
            y01 = tl.load(src_ptr + y0 * src_stride + x1, mask=y_mask, other=0).to(tl.float32)
            y10 = tl.load(src_ptr + y1 * src_stride + x0, mask=y_mask, other=0).to(tl.float32)
            y11 = tl.load(src_ptr + y1 * src_stride + x1, mask=y_mask, other=0).to(tl.float32)
            y_val = (1.0 - wy) * ((1.0 - wx) * y00 + wx * y01) + wy * ((1.0 - wx) * y10 + wx * y11)
            y_u8 = tl.minimum(tl.maximum(y_val + 0.5, 0.0), 255.0).to(tl.uint8)
            tl.store(dst_ptr + dy * dst_stride + dx, y_u8, mask=y_mask)

            # UV interleaved plane bilinear resize (1/4 pixels)
            dst_uv_hw = dst_hw >> 2
            uv_mask = offs < dst_uv_hw
            half_dw = dst_w >> 1
            half_sw = src_w >> 1
            half_sh = src_h >> 1
            ud_y = offs // half_dw
            ud_x = offs - ud_y * half_dw

            usx = (ud_x.to(tl.float32) + 0.5) * inv_sx - 0.5
            usy = (ud_y.to(tl.float32) + 0.5) * inv_sy - 0.5
            usx = tl.minimum(tl.maximum(usx, 0.0), (half_sw - 1).to(tl.float32))
            usy = tl.minimum(tl.maximum(usy, 0.0), (half_sh - 1).to(tl.float32))
            ux0 = usx.to(tl.int32)
            uy0 = usy.to(tl.int32)
            ux1 = tl.minimum(ux0 + 1, half_sw - 1)
            uy1 = tl.minimum(uy0 + 1, half_sh - 1)
            uwx = usx - ux0.to(tl.float32)
            uwy = usy - uy0.to(tl.float32)

            uv_base = src_h * src_stride
            o00 = uv_base + uy0 * src_stride + (ux0 << 1)
            o01 = uv_base + uy0 * src_stride + (ux1 << 1)
            o10 = uv_base + uy1 * src_stride + (ux0 << 1)
            o11 = uv_base + uy1 * src_stride + (ux1 << 1)

            u00 = tl.load(src_ptr + o00, mask=uv_mask, other=128).to(tl.float32)
            u01 = tl.load(src_ptr + o01, mask=uv_mask, other=128).to(tl.float32)
            u10 = tl.load(src_ptr + o10, mask=uv_mask, other=128).to(tl.float32)
            u11 = tl.load(src_ptr + o11, mask=uv_mask, other=128).to(tl.float32)
            u_val = (1.0 - uwy) * ((1.0 - uwx) * u00 + uwx * u01) + uwy * (
                (1.0 - uwx) * u10 + uwx * u11
            )

            v00 = tl.load(src_ptr + o00 + 1, mask=uv_mask, other=128).to(tl.float32)
            v01 = tl.load(src_ptr + o01 + 1, mask=uv_mask, other=128).to(tl.float32)
            v10 = tl.load(src_ptr + o10 + 1, mask=uv_mask, other=128).to(tl.float32)
            v11 = tl.load(src_ptr + o11 + 1, mask=uv_mask, other=128).to(tl.float32)
            v_val = (1.0 - uwy) * ((1.0 - uwx) * v00 + uwx * v01) + uwy * (
                (1.0 - uwx) * v10 + uwx * v11
            )

            dst_uv_off = dst_h * dst_stride + ud_y * dst_stride + (ud_x << 1)
            u_u8 = tl.minimum(tl.maximum(u_val + 0.5, 0.0), 255.0).to(tl.uint8)
            v_u8 = tl.minimum(tl.maximum(v_val + 0.5, 0.0), 255.0).to(tl.uint8)
            tl.store(dst_ptr + dst_uv_off, u_u8, mask=uv_mask)
            tl.store(dst_ptr + dst_uv_off + 1, v_u8, mask=uv_mask)

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_roi_crop_norm_kernel(  # type: ignore[no-untyped-def]
            ptrs_ptr,
            meta_i32_ptr,
            rois_ptr,
            frame_idx_ptr,
            n_frames,
            dst_w,
            inv_dst_w,
            inv_dst_h,
            dst_hw,
            scale,
            mean_r,
            mean_g,
            mean_b,
            inv_std_r,
            inv_std_g,
            inv_std_b,
            out_ptr,
            BLOCK_SIZE: tl.constexpr,
            FULL_RANGE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            m_idx = tl.program_id(1)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < dst_hw

            src_idx = tl.load(frame_idx_ptr + m_idx)
            valid_frame = (src_idx >= 0) & (src_idx < n_frames)
            safe_idx = tl.minimum(tl.maximum(src_idx, 0), n_frames - 1)
            op_mask = mask & valid_frame
            src_base = tl.load(ptrs_ptr + safe_idx).to(tl.pointer_type(tl.uint8))
            meta_off = safe_idx * 3
            src_h = tl.load(meta_i32_ptr + meta_off)
            src_w = tl.load(meta_i32_ptr + meta_off + 1)
            src_stride = tl.load(meta_i32_ptr + meta_off + 2)

            roi_off = m_idx * 4
            rx1 = tl.load(rois_ptr + roi_off)
            ry1 = tl.load(rois_ptr + roi_off + 1)
            rx2 = tl.load(rois_ptr + roi_off + 2)
            ry2 = tl.load(rois_ptr + roi_off + 3)

            roi_w = tl.maximum(rx2 - rx1, 1e-3)
            roi_h = tl.maximum(ry2 - ry1, 1e-3)
            inv_sx = roi_w * inv_dst_w
            inv_sy = roi_h * inv_dst_h

            dy = offs // dst_w
            dx = offs - dy * dst_w
            sx = rx1 + (dx.to(tl.float32) + 0.5) * inv_sx - 0.5
            sy = ry1 + (dy.to(tl.float32) + 0.5) * inv_sy - 0.5
            sx = tl.minimum(tl.maximum(sx, 0.0), (src_w - 1).to(tl.float32))
            sy = tl.minimum(tl.maximum(sy, 0.0), (src_h - 1).to(tl.float32))

            x0 = sx.to(tl.int32)
            y0 = sy.to(tl.int32)
            x1 = tl.minimum(x0 + 1, src_w - 1)
            y1 = tl.minimum(y0 + 1, src_h - 1)
            wx = sx - x0.to(tl.float32)
            wy = sy - y0.to(tl.float32)

            y00 = tl.load(src_base + y0 * src_stride + x0, mask=op_mask, other=0).to(tl.float32)
            y01 = tl.load(src_base + y0 * src_stride + x1, mask=op_mask, other=0).to(tl.float32)
            y10 = tl.load(src_base + y1 * src_stride + x0, mask=op_mask, other=0).to(tl.float32)
            y11 = tl.load(src_base + y1 * src_stride + x1, mask=op_mask, other=0).to(tl.float32)
            y_val = (1.0 - wy) * ((1.0 - wx) * y00 + wx * y01) + wy * ((1.0 - wx) * y10 + wx * y11)

            half_w = src_w >> 1
            half_h = src_h >> 1
            uvx = tl.minimum(tl.maximum((sx + 0.5) * 0.5 - 0.5, 0.0), (half_w - 1).to(tl.float32))
            uvy = tl.minimum(tl.maximum((sy + 0.5) * 0.5 - 0.5, 0.0), (half_h - 1).to(tl.float32))
            ux0 = uvx.to(tl.int32)
            uy0 = uvy.to(tl.int32)
            ux1 = tl.minimum(ux0 + 1, half_w - 1)
            uy1 = tl.minimum(uy0 + 1, half_h - 1)
            uwx = uvx - ux0.to(tl.float32)
            uwy = uvy - uy0.to(tl.float32)

            uv_base = src_h * src_stride
            off00 = uv_base + uy0 * src_stride + (ux0 << 1)
            off01 = uv_base + uy0 * src_stride + (ux1 << 1)
            off10 = uv_base + uy1 * src_stride + (ux0 << 1)
            off11 = uv_base + uy1 * src_stride + (ux1 << 1)

            u00 = tl.load(src_base + off00, mask=op_mask, other=128).to(tl.float32)
            u01 = tl.load(src_base + off01, mask=op_mask, other=128).to(tl.float32)
            u10 = tl.load(src_base + off10, mask=op_mask, other=128).to(tl.float32)
            u11 = tl.load(src_base + off11, mask=op_mask, other=128).to(tl.float32)
            u_val = (1.0 - uwy) * ((1.0 - uwx) * u00 + uwx * u01) + uwy * (
                (1.0 - uwx) * u10 + uwx * u11
            )

            v00 = tl.load(src_base + off00 + 1, mask=op_mask, other=128).to(tl.float32)
            v01 = tl.load(src_base + off01 + 1, mask=op_mask, other=128).to(tl.float32)
            v10 = tl.load(src_base + off10 + 1, mask=op_mask, other=128).to(tl.float32)
            v11 = tl.load(src_base + off11 + 1, mask=op_mask, other=128).to(tl.float32)
            v_val = (1.0 - uwy) * ((1.0 - uwx) * v00 + uwx * v01) + uwy * (
                (1.0 - uwx) * v10 + uwx * v11
            )

            r, g, b = _nv12_yuv_to_rgb(y_val, u_val, v_val, FULL_RANGE)
            r = (r * scale - mean_r) * inv_std_r
            g = (g * scale - mean_g) * inv_std_g
            b = (b * scale - mean_b) * inv_std_b

            base_out = out_ptr + m_idx * (3 * dst_hw)
            tl.store(base_out + offs, r, mask=op_mask)
            tl.store(base_out + dst_hw + offs, g, mask=op_mask)
            tl.store(base_out + 2 * dst_hw + offs, b, mask=op_mask)

        _TRITON_KERNELS = (
            _nv12_to_rgb_chw_kernel,
            _nv12_batch_to_rgb_chw_kernel,
            _nv12_batch_letterbox_chw_uniform_kernel,
            _nv12_batch_letterbox_chw_hetero_kernel,
            _nv12_batch_letterbox_chw_stacked_kernel,
            _nv12_resize_kernel,
            _nv12_roi_crop_norm_kernel,
            triton,
        )
    except Exception:
        _TRITON_KERNELS = None
    return _TRITON_KERNELS


def _get_nv12_triton_kernel() -> tuple[Any, Any] | None:
    tk = _get_nv12_triton_kernels()
    if tk is None:
        return None
    return (tk[0], tk[-1])


def _validate_nv12_dims(tensor: Any) -> tuple[int, int]:
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D NV12 tensor (H*3//2, W), got {tuple(tensor.shape)}")
    w = int(tensor.shape[1])
    total_h = int(tensor.shape[0])
    if w <= 0 or w % 2 != 0:
        raise ValueError(f"Invalid NV12 width {w} (must be positive and even)")
    if total_h <= 0 or (total_h * 2) % 3 != 0:
        raise ValueError(f"Invalid NV12 height {total_h} (must be positive and satisfy H*3//2)")
    h = (total_h * 2) // 3
    if h <= 0 or h % 2 != 0:
        raise ValueError(f"Invalid decoded Y height {h} (must be positive and even for NV12)")
    return h, w


def _nv12_to_rgb_torch(
    nv12_u8: Any, *, scale: float, out: Any, torch_mod: Any, full_range: bool = False
) -> None:
    """Pure-PyTorch NV12 -> CHW RGB fallback writing into preallocated ``out`` ``(3, H, W)``."""
    w = int(nv12_u8.shape[1])
    h = (int(nv12_u8.shape[0]) * 2) // 3
    y = nv12_u8[:h, :].to(dtype=torch_mod.float32)
    uv = nv12_u8[h:, :].reshape(h // 2, w // 2, 2).to(dtype=torch_mod.float32)
    u = uv[:, :, 0].repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) - 128.0
    v = uv[:, :, 1].repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) - 128.0
    s = float(scale)
    if full_range:
        out[0].copy_((y + 1.402 * v).clamp_(0.0, 255.0).mul_(s))
        out[1].copy_((y - 0.344136 * u - 0.714136 * v).clamp_(0.0, 255.0).mul_(s))
        out[2].copy_((y + 1.772 * u).clamp_(0.0, 255.0).mul_(s))
        return
    y = y - 16.0
    out[0].copy_((1.164383 * y + 1.596027 * v).clamp_(0.0, 255.0).mul_(s))
    out[1].copy_((1.164383 * y - 0.391762 * u - 0.812968 * v).clamp_(0.0, 255.0).mul_(s))
    out[2].copy_((1.164383 * y + 2.017232 * u).clamp_(0.0, 255.0).mul_(s))


def nv12_to_rgb_chw(
    nv12_u8: Any,
    *,
    out: Any | None = None,
    scale: float = 1.0,
    dtype: Any | None = None,
    full_range: bool = False,
) -> Any:
    """Convert contiguous ``(H*3//2, W)`` uint8 NV12 tensor into ``(3, H, W)`` RGB.

    BT.601, limited range (studio swing, 16-235) by default. Pass ``full_range=True`` for
    full-range sources (``yuvj420p`` / ``color_range=pc``): NVDEC returns raw samples without
    range metadata, so decoding full-range content with the limited-range matrix stretches
    contrast (measured mean |diff| 5-11 vs OpenCV on four full-range demo clips, 0.47 once
    ``full_range=True``; see ``eval/smoke_nvdec.py``). Every NV12->RGB entry point in this
    module (``nv12_batch_to_rgb_scaled``, ``nv12_batch_letterbox_chw``,
    ``nv12_roi_crop_norm_gpu``) takes the same ``full_range`` flag; use
    ``ZeroCopyNvdecMultiSource.full_range_by_cam`` to know which cameras need it.
    """
    h, w = _validate_nv12_dims(nv12_u8)
    import torch

    src = nv12_u8.contiguous() if not nv12_u8.is_contiguous() else nv12_u8
    target_dtype = dtype or (out.dtype if out is not None else torch.float32)
    if out is not None and tuple(out.shape) != (3, h, w):
        raise ValueError(f"Expected out buffer shape {(3, h, w)}, got {tuple(out.shape)}")
    if out is None:
        out = torch.empty((3, h, w), dtype=target_dtype, device=src.device)

    tk = _get_nv12_triton_kernel() if getattr(src, "is_cuda", False) else None
    if tk is not None:
        kernel, triton = tk
        hw = h * w
        block = 1024
        grid = (triton.cdiv(hw, block),)
        kernel[grid](src, out, w, hw, float(scale), BLOCK_SIZE=block, FULL_RANGE=bool(full_range))
        return out

    _nv12_to_rgb_torch(src, scale=scale, out=out, torch_mod=torch, full_range=full_range)
    return out


def nv12_full_to_limited(nv12_u8: Any) -> Any:
    """Return a limited-range copy of a full-range ``(H*3//2, W)`` NV12 tensor.

    Y -> 16 + Y*219/255, U/V -> 128 + (U/V-128)*224/255. Used to put frames of mixed range in
    one batch on a common footing; the result is quantised to 8 bit, so prefer the
    ``full_range`` kernel flag when every frame in a batch has the same range.
    """
    import torch

    h, _ = _validate_nv12_dims(nv12_u8)
    src = nv12_u8.to(dtype=torch.float32)
    out = torch.empty_like(nv12_u8)
    out[:h] = (src[:h] * (219.0 / 255.0) + 16.5).clamp_(0.0, 255.0).to(dtype=nv12_u8.dtype)
    out[h:] = (
        ((src[h:] - 128.0) * (224.0 / 255.0) + 128.5).clamp_(0.0, 255.0).to(dtype=nv12_u8.dtype)
    )
    return out


def normalize_full_range_flags(full_range_flags: Any, n: int) -> list[bool]:
    """Expand ``bool`` / ``np.bool_`` / per-frame sequence of flags into ``n`` plain bools."""
    import numpy as np

    if isinstance(full_range_flags, bool | np.bool_):
        return [bool(full_range_flags)] * n
    flags = [bool(f) for f in full_range_flags]
    if len(flags) != n:
        raise ValueError(f"expected {n} full_range flags, got {len(flags)}")
    return flags


def nv12_unify_range(frames: Any, full_range_flags: Any) -> tuple[list[Any], bool]:
    """Return ``(frames, full_range)`` so one kernel flag is valid for every frame.

    ``full_range_flags`` is a bool (same for all frames) or one bool per frame. When the flags
    are mixed, full-range frames are converted to limited-range copies (``nv12_full_to_limited``)
    and the returned flag is False.
    """
    frames_l = list(frames)
    flags = normalize_full_range_flags(full_range_flags, len(frames_l))
    if all(flags):
        return frames_l, bool(frames_l)
    if not any(flags):
        return frames_l, False
    return [nv12_full_to_limited(f) if fl else f for f, fl in zip(frames_l, flags, strict=True)], (
        False
    )


def nv12_batch_to_rgb_scaled(
    nv12_frames: Any,
    out_batch: Any,
    *,
    scale: float = 1.0 / 255.0,
    full_range: bool = False,
) -> Any:
    """Write N NV12 ``(H*3//2, W)`` frames directly into preallocated ``(N, 3, H, W)`` buffer."""
    frames_any: Any = nv12_frames
    n = len(frames_any)
    if n == 0:
        return out_batch

    import torch

    tk = _get_nv12_triton_kernels()
    is_stacked = hasattr(frames_any, "ndim") and int(frames_any.ndim) == 3
    if is_stacked and tk is not None and getattr(frames_any, "is_cuda", False):
        if getattr(out_batch, "is_cuda", False) and frames_any.device != out_batch.device:
            raise ValueError(f"Expected NV12 frames on {out_batch.device}, got {frames_any.device}")
        h, w = _validate_nv12_dims(frames_any[0])
        src = frames_any if frames_any.is_contiguous() else frames_any.contiguous()
        hw = h * w
        src_batch_stride = int(src.stride(0))
        block = 1024
        triton = tk[-1]
        grid = (triton.cdiv(hw, block), n)
        tk[1][grid](
            src,
            out_batch,
            w,
            hw,
            src_batch_stride,
            float(scale),
            BLOCK_SIZE=block,
            FULL_RANGE=bool(full_range),
        )
        return out_batch

    if tk is not None and getattr(out_batch, "is_cuda", False):
        for fr in frames_any:
            if not getattr(fr, "is_cuda", False) or fr.device != out_batch.device:
                raise ValueError(
                    f"Expected all NV12 tensors on CUDA device {out_batch.device}, "
                    f"got {getattr(fr, 'device', 'unknown')}"
                )
        # Single batched launch when all frames share identical dimensions
        dims = [_validate_nv12_dims(fr) for fr in frames_any]
        if all(d == dims[0] for d in dims):
            h, w = dims[0]
            if tuple(out_batch.shape) == (n, 3, h, w):
                srcs = [fr if fr.is_contiguous() else fr.contiguous() for fr in frames_any]
                ptrs_t = torch.tensor(
                    [int(fr.data_ptr()) for fr in srcs],
                    dtype=torch.int64,
                    device=out_batch.device,
                )
                hw = h * w
                block = 1024
                triton = tk[-1]
                grid = (triton.cdiv(hw, block), n)
                tk[2][grid](
                    ptrs_t,
                    h,
                    w,
                    w,
                    w,
                    hw,
                    1.0,
                    1.0,
                    0,
                    0,
                    w,
                    h,
                    0.0,
                    float(scale),
                    out_batch,
                    BLOCK_SIZE=block,
                    FULL_RANGE=bool(full_range),
                )
                return out_batch

    for b_idx, fr in enumerate(frames_any):
        nv12_to_rgb_chw(
            fr, out=out_batch[b_idx], scale=scale, dtype=out_batch.dtype, full_range=full_range
        )
    return out_batch


def nv12_batch_letterbox_chw(
    nv12_batch: Any,
    dst_h: int,
    dst_w: int,
    *,
    out: Any | None = None,
    pad_value: float = 114.0,
    scale: float = 1.0 / 255.0,
    dtype: Any | None = None,
    full_range: bool = False,
) -> Any:
    """Fused 1-pass batched NV12 resize + letterbox + BT.601 YUV->RGB + normalize into ``out``.

    ``full_range=True`` decodes full-range (JPEG-range) sources; default is limited range.
    """
    import torch

    batch_any: Any = nv12_batch
    is_stacked = hasattr(batch_any, "ndim") and int(batch_any.ndim) == 3
    n = int(batch_any.shape[0]) if is_stacked else len(batch_any)
    target_h = int(dst_h)
    target_w = int(dst_w)
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Invalid target letterbox dimensions: {(target_h, target_w)}")
    if n == 0:
        target_dtype = dtype or (out.dtype if out is not None else torch.float32)
        if out is not None:
            return out
        return torch.empty((0, 3, target_h, target_w), dtype=target_dtype)

    first_frame = batch_any[0]
    default_device = out.device if out is not None else getattr(first_frame, "device", "cpu")
    target_dtype = dtype or (out.dtype if out is not None else torch.float32)
    if out is not None and tuple(out.shape) != (n, 3, target_h, target_w):
        raise ValueError(
            f"Expected out buffer shape {(n, 3, target_h, target_w)}, got {tuple(out.shape)}"
        )
    if out is None:
        out = torch.empty((n, 3, target_h, target_w), dtype=target_dtype, device=default_device)

    pad_scaled = float(pad_value) * float(scale)

    if is_stacked:
        h0, w0 = _validate_nv12_dims(first_frame)
        hw_list = [(h0, w0)] * n
        srcs: list[Any] = [batch_any]
    else:
        hw_list = [_validate_nv12_dims(fr) for fr in batch_any]
        srcs = [fr if fr.is_contiguous() else fr.contiguous() for fr in batch_any]

    all_same_hw = all(hw == hw_list[0] for hw in hw_list)
    tk = _get_nv12_triton_kernels() if getattr(out, "is_cuda", False) else None
    if tk is not None:
        if is_stacked:
            if not getattr(batch_any, "is_cuda", False) or batch_any.device != out.device:
                raise ValueError(
                    f"Expected stacked NV12 batch on CUDA device {out.device}, "
                    f"got {getattr(batch_any, 'device', 'unknown')}"
                )
        else:
            for fr in srcs:
                if not getattr(fr, "is_cuda", False) or fr.device != out.device:
                    raise ValueError(
                        f"Expected all NV12 tensors on CUDA device {out.device}, "
                        f"got {getattr(fr, 'device', 'unknown')}"
                    )
        triton = tk[-1]
        dst_hw = target_h * target_w
        block = 1024
        grid = (triton.cdiv(dst_hw, block), n)
        if all_same_hw:
            src_h, src_w = hw_list[0]
            lb_scale = min(target_h / src_h, target_w / src_w)
            nw = max(1, round(src_w * lb_scale))
            nh = max(1, round(src_h * lb_scale))
            left = round(((target_w - nw) / 2.0) - 0.1)
            top = round(((target_h - nh) / 2.0) - 0.1)
            inv_sx = float(src_w) / float(nw)
            inv_sy = float(src_h) / float(nh)

            if is_stacked:
                src_s = batch_any if batch_any.is_contiguous() else batch_any.contiguous()
                tk[4][grid](
                    src_s,
                    src_h,
                    src_w,
                    int(src_s.stride(1)),
                    int(src_s.stride(0)),
                    target_w,
                    dst_hw,
                    inv_sx,
                    inv_sy,
                    left,
                    top,
                    nw,
                    nh,
                    pad_scaled,
                    float(scale),
                    out,
                    BLOCK_SIZE=block,
                    FULL_RANGE=bool(full_range),
                )
            else:
                ptrs_t = torch.tensor(
                    [int(fr.data_ptr()) for fr in srcs],
                    dtype=torch.int64,
                    device=out.device,
                )
                tk[2][grid](
                    ptrs_t,
                    src_h,
                    src_w,
                    src_w,
                    target_w,
                    dst_hw,
                    inv_sx,
                    inv_sy,
                    left,
                    top,
                    nw,
                    nh,
                    pad_scaled,
                    float(scale),
                    out,
                    BLOCK_SIZE=block,
                    FULL_RANGE=bool(full_range),
                )
            return out

        meta_i32_host: list[int] = []
        meta_f32_host: list[float] = []
        for src_h, src_w in hw_list:
            lb_scale = min(target_h / src_h, target_w / src_w)
            nw = max(1, round(src_w * lb_scale))
            nh = max(1, round(src_h * lb_scale))
            left = round(((target_w - nw) / 2.0) - 0.1)
            top = round(((target_h - nh) / 2.0) - 0.1)
            meta_i32_host.extend([src_h, src_w, src_w, left, top, nw, nh])
            meta_f32_host.extend([float(src_w) / float(nw), float(src_h) / float(nh)])

        ptrs_t = torch.tensor(
            [int(fr.data_ptr()) for fr in srcs],
            dtype=torch.int64,
            device=out.device,
        )
        meta_i32_t = torch.tensor(meta_i32_host, dtype=torch.int32, device=out.device)
        meta_f32_t = torch.tensor(meta_f32_host, dtype=torch.float32, device=out.device)
        tk[3][grid](
            ptrs_t,
            meta_i32_t,
            meta_f32_t,
            target_w,
            dst_hw,
            pad_scaled,
            float(scale),
            out,
            BLOCK_SIZE=block,
            FULL_RANGE=bool(full_range),
        )
        return out

    # Pure-PyTorch fallback (CPU or Triton unavailable)
    import torch.nn.functional as f_mod

    out.fill_(pad_scaled)
    for b_idx in range(n):
        fr = nv12_batch[b_idx]
        src_h, src_w = hw_list[b_idx]
        rgb = torch.empty((3, src_h, src_w), dtype=torch.float32, device=out.device)
        _nv12_to_rgb_torch(fr, scale=scale, out=rgb, torch_mod=torch, full_range=full_range)
        lb_scale = min(target_h / src_h, target_w / src_w)
        nw = max(1, round(src_w * lb_scale))
        nh = max(1, round(src_h * lb_scale))
        left = round(((target_w - nw) / 2.0) - 0.1)
        top = round(((target_h - nh) / 2.0) - 0.1)
        if (src_h, src_w) != (nh, nw):
            rgb = f_mod.interpolate(
                rgb.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False
            ).squeeze(0)
        out[b_idx, :, top : top + nh, left : left + nw].copy_(rgb.to(dtype=out.dtype))
    return out


def nv12_resize_gpu(
    src_nv12: Any,
    dst_nv12: Any,
) -> Any:
    """Resize uint8 NV12 ``(Hs*3//2, Ws)`` directly into uint8 NV12 ``(Hd*3//2, Wd)``."""
    src_h, src_w = _validate_nv12_dims(src_nv12)
    dst_h, dst_w = _validate_nv12_dims(dst_nv12)
    src_dev = getattr(src_nv12, "device", None)
    dst_dev = getattr(dst_nv12, "device", None)
    if src_dev != dst_dev:
        raise ValueError(f"src_nv12 and dst_nv12 must share device, got {src_dev} vs {dst_dev}")
    if (src_h, src_w) == (dst_h, dst_w):
        dst_nv12.copy_(src_nv12, non_blocking=True)
        return dst_nv12

    src = src_nv12 if src_nv12.is_contiguous() else src_nv12.contiguous()
    if not dst_nv12.is_contiguous():
        raise ValueError("dst_nv12 must be contiguous for nv12_resize_gpu")

    import torch

    tk = (
        _get_nv12_triton_kernels()
        if (getattr(src, "is_cuda", False) and getattr(dst_nv12, "is_cuda", False))
        else None
    )
    if tk is not None:
        triton = tk[-1]
        dst_hw = dst_h * dst_w
        block = 1024
        grid = (triton.cdiv(dst_hw, block),)
        tk[5][grid](
            src,
            dst_nv12,
            src_h,
            src_w,
            int(src.stride(0)),
            dst_h,
            dst_w,
            int(dst_nv12.stride(0)),
            dst_hw,
            float(src_w) / float(dst_w),
            float(src_h) / float(dst_h),
            BLOCK_SIZE=block,
        )
        return dst_nv12

    # Pure-PyTorch fallback (CPU or Triton unavailable)
    import torch.nn.functional as f_mod

    y_f = src[:src_h, :].to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    y_res = f_mod.interpolate(y_f, size=(dst_h, dst_w), mode="bilinear", align_corners=False)
    dst_nv12[:dst_h, :].copy_(y_res.squeeze(0).squeeze(0).clamp(0.0, 255.0).round().to(torch.uint8))

    uv_f = (
        src[src_h:, :]
        .reshape(src_h // 2, src_w // 2, 2)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(dtype=torch.float32)
    )
    uv_res = f_mod.interpolate(
        uv_f, size=(dst_h // 2, dst_w // 2), mode="bilinear", align_corners=False
    )
    uv_u8 = uv_res.squeeze(0).permute(1, 2, 0).clamp(0.0, 255.0).round().to(torch.uint8)
    dst_nv12[dst_h:, :].copy_(uv_u8.reshape(dst_h // 2, dst_w))
    return dst_nv12


def nv12_roi_crop_norm_gpu(
    nv12_frames: Any,
    rois_xyxy: Any,
    frame_indices: Any,
    dst_h: int,
    dst_w: int,
    *,
    out: Any | None = None,
    scale: float = 1.0,
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0),
    std: tuple[float, float, float] = (1.0, 1.0, 1.0),
    dtype: Any | None = None,
    full_range: bool = False,
) -> Any:
    """Extract and normalize ``M`` CHW RGB crops from raw NV12 frames without full RGB decode.

    ``full_range=True`` decodes full-range (JPEG-range) sources; default is limited range.
    """
    import torch

    target_h = int(dst_h)
    target_w = int(dst_w)
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Invalid target crop dimensions: {(target_h, target_w)}")
    if any(float(s) <= 0.0 for s in std):
        raise ValueError(f"std values must be positive, got {std}")

    is_stacked = hasattr(nv12_frames, "ndim") and int(nv12_frames.ndim) == 3
    frames_list = (
        [nv12_frames[i] for i in range(int(nv12_frames.shape[0]))]
        if is_stacked
        else list(nv12_frames)
    )
    rois_t = (
        rois_xyxy
        if hasattr(rois_xyxy, "is_cuda")
        else torch.as_tensor(rois_xyxy, dtype=torch.float32)
    )
    fidx_t = (
        frame_indices
        if hasattr(frame_indices, "is_cuda")
        else torch.as_tensor(frame_indices, dtype=torch.int32)
    )
    if rois_t.ndim != 2 or int(rois_t.shape[1]) != 4:
        raise ValueError(f"rois_xyxy must have shape (M, 4), got {tuple(rois_t.shape)}")
    m = int(rois_t.shape[0])
    if fidx_t.ndim != 1 or int(fidx_t.shape[0]) != m:
        raise ValueError(f"frame_indices must have shape ({m},), got {tuple(fidx_t.shape)}")
    if m > 0 and not frames_list:
        raise ValueError("nv12_frames cannot be empty when ROIs are provided")

    default_device = (
        out.device
        if out is not None
        else (
            getattr(frames_list[0], "device", "cpu")
            if frames_list
            else getattr(rois_t, "device", "cpu")
        )
    )
    target_dtype = dtype or (out.dtype if out is not None else torch.float32)
    if out is not None and tuple(out.shape) != (m, 3, target_h, target_w):
        raise ValueError(
            f"Expected out buffer shape {(m, 3, target_h, target_w)}, got {tuple(out.shape)}"
        )
    if out is None:
        out = torch.empty((m, 3, target_h, target_w), dtype=target_dtype, device=default_device)
    if m == 0:
        return out

    hw_list = [_validate_nv12_dims(fr) for fr in frames_list]
    n_frames = len(frames_list)
    fidx_cpu_or_i32 = fidx_t.to(dtype=torch.int32)
    if not getattr(fidx_cpu_or_i32, "is_cuda", False) and (
        int(fidx_cpu_or_i32.min().item()) < 0 or int(fidx_cpu_or_i32.max().item()) >= n_frames
    ):
        raise ValueError(f"frame_indices out of bounds for {n_frames} frames")

    inv_std = (1.0 / float(std[0]), 1.0 / float(std[1]), 1.0 / float(std[2]))
    tk = _get_nv12_triton_kernels() if getattr(out, "is_cuda", False) else None
    if tk is not None:
        srcs: list[Any] = []
        meta_i32_host: list[int] = []
        for (src_h, src_w), fr in zip(hw_list, frames_list, strict=True):
            if not getattr(fr, "is_cuda", False) or fr.device != out.device:
                fr_dev = getattr(fr, "device", "unknown")
                raise ValueError(
                    f"Expected all NV12 tensors on CUDA device {out.device}, got {fr_dev}"
                )
            src_c = fr if fr.is_contiguous() else fr.contiguous()
            srcs.append(src_c)
            meta_i32_host.extend([src_h, src_w, int(src_c.stride(0))])

        ptrs_t = torch.tensor(
            [int(fr.data_ptr()) for fr in srcs], dtype=torch.int64, device=out.device
        )
        meta_i32_t = torch.tensor(meta_i32_host, dtype=torch.int32, device=out.device)
        rois_dev = rois_t.to(device=out.device, dtype=torch.float32).contiguous()
        fidx_dev = fidx_cpu_or_i32.to(device=out.device).contiguous()
        dst_hw = target_h * target_w
        block = 512
        triton = tk[-1]
        grid = (triton.cdiv(dst_hw, block), m)
        tk[6][grid](
            ptrs_t,
            meta_i32_t,
            rois_dev,
            fidx_dev,
            n_frames,
            target_w,
            1.0 / float(target_w),
            1.0 / float(target_h),
            dst_hw,
            float(scale),
            float(mean[0]),
            float(mean[1]),
            float(mean[2]),
            inv_std[0],
            inv_std[1],
            inv_std[2],
            out,
            BLOCK_SIZE=block,
            FULL_RANGE=bool(full_range),
        )
        return out

    # Pure-PyTorch fallback (CPU or Triton unavailable)
    import torch.nn.functional as f_mod

    mean_t = torch.tensor(mean, dtype=torch.float32, device=out.device).view(3, 1, 1)
    inv_std_t = torch.tensor(inv_std, dtype=torch.float32, device=out.device).view(3, 1, 1)
    rgb_cache: dict[int, Any] = {}
    rois_list = rois_t.detach().cpu().tolist()
    fidx_list = [int(x) for x in fidx_cpu_or_i32.detach().cpu().tolist()]
    for m_i, (src_i, (rx1, ry1, rx2, ry2)) in enumerate(zip(fidx_list, rois_list, strict=True)):
        if src_i < 0 or src_i >= n_frames:
            raise ValueError(f"frame_indices[{m_i}]={src_i} out of bounds for {n_frames} frames")
        src_h, src_w = hw_list[src_i]
        rgb = rgb_cache.get(src_i)
        if rgb is None:
            rgb = torch.empty((3, src_h, src_w), dtype=torch.float32, device=out.device)
            _nv12_to_rgb_torch(
                frames_list[src_i].to(device=out.device),
                scale=1.0,
                out=rgb,
                torch_mod=torch,
                full_range=full_range,
            )
            rgb_cache[src_i] = rgb
        x1 = max(0, min(src_w - 1, int(round(min(rx1, rx2)))))
        y1 = max(0, min(src_h - 1, int(round(min(ry1, ry2)))))
        x2 = max(x1 + 1, min(src_w, int(round(max(rx1, rx2)))))
        y2 = max(y1 + 1, min(src_h, int(round(max(ry1, ry2)))))
        crop = rgb[:, y1:y2, x1:x2].unsqueeze(0)
        resized = f_mod.interpolate(
            crop, size=(target_h, target_w), mode="bilinear", align_corners=False
        ).squeeze(0)
        normed = (resized * float(scale) - mean_t) * inv_std_t
        out[m_i].copy_(normed.to(dtype=out.dtype))
    return out
