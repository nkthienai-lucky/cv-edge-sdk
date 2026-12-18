"""NV12 -> RGB kernels honour ``full_range`` (GPU-marked) plus CPU torch fallback checks."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_edge_sdk.inference import nv12_triton as nv  # noqa: E402

_H, _W = 64, 96


@pytest.fixture(autouse=True)
def _restore_triton_kernel_cache() -> Iterator[None]:
    """Other tests stub ``triton``/``torch`` and must not find kernels compiled here."""
    saved = (nv._TRITON_KERNELS, nv._TRITON_INIT_ATTEMPTED)
    yield
    nv._TRITON_KERNELS, nv._TRITON_INIT_ATTEMPTED = saved


def _smooth_rgb() -> np.ndarray:
    """Smooth gradients so 2x2 chroma subsampling costs almost nothing."""
    yy, xx = np.mgrid[0:_H, 0:_W].astype(np.float32)
    r = 20 + 215 * xx / (_W - 1)
    g = 20 + 215 * yy / (_H - 1)
    b = 20 + 215 * (xx + yy) / (_H + _W - 2)
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def _nv12_from_rgb(rgb: np.ndarray, *, full_range: bool) -> np.ndarray:
    """BT.601 RGB -> NV12 with limited (16-235) or full (0-255) range, 2x2 averaged chroma."""
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    if full_range:
        y = 0.299 * r + 0.587 * g + 0.114 * b
        u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
        v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    else:
        y = 16.0 + 0.256788 * r + 0.504129 * g + 0.097906 * b
        u = 128.0 - 0.148223 * r - 0.290993 * g + 0.439216 * b
        v = 128.0 + 0.439216 * r - 0.367788 * g - 0.071427 * b
    u2 = u.reshape(_H // 2, 2, _W // 2, 2).mean(axis=(1, 3))
    v2 = v.reshape(_H // 2, 2, _W // 2, 2).mean(axis=(1, 3))
    uv = np.empty((_H // 2, _W), dtype=np.float32)
    uv[:, 0::2], uv[:, 1::2] = u2, v2
    return np.clip(np.rint(np.vstack([y, uv])), 0, 255).astype(np.uint8)


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def test_torch_fallback_full_vs_limited_reproduces_source_rgb() -> None:
    rgb = _smooth_rgb()
    for full in (False, True):
        nv12 = torch.from_numpy(_nv12_from_rgb(rgb, full_range=full))
        out = torch.empty((3, _H, _W), dtype=torch.float32)
        nv._nv12_to_rgb_torch(nv12, scale=1.0, out=out, torch_mod=torch, full_range=full)
        assert _mad(out.permute(1, 2, 0).numpy(), rgb) < 3.0
        wrong = torch.empty_like(out)
        nv._nv12_to_rgb_torch(nv12, scale=1.0, out=wrong, torch_mod=torch, full_range=not full)
        assert _mad(wrong.permute(1, 2, 0).numpy(), rgb) > 5.0


def test_full_to_limited_matches_a_limited_encode_of_the_same_picture() -> None:
    rgb = _smooth_rgb()
    full = torch.from_numpy(_nv12_from_rgb(rgb, full_range=True))
    limited = nv.nv12_full_to_limited(full).numpy()
    assert _mad(limited, _nv12_from_rgb(rgb, full_range=False)) < 2.0


def test_unify_range_uniform_keeps_frames_and_mixed_converts_full_ones() -> None:
    a = torch.from_numpy(_nv12_from_rgb(_smooth_rgb(), full_range=True))
    b = torch.from_numpy(_nv12_from_rgb(_smooth_rgb(), full_range=False))
    frames, flag = nv.nv12_unify_range([a, b], True)
    assert flag is True and frames[0] is a
    frames, flag = nv.nv12_unify_range([a, a], [True, True])
    assert flag is True
    frames, flag = nv.nv12_unify_range([a, b], [False, False])
    assert flag is False and frames[0] is a
    frames, flag = nv.nv12_unify_range([a, b], [True, False])
    assert flag is False and frames[1] is b and not torch.equal(frames[0], a)
    with pytest.raises(ValueError, match="flags"):
        nv.nv12_unify_range([a, b], [True])


@pytest.mark.gpu
@pytest.mark.parametrize("full", [False, True])
def test_every_triton_kernel_honours_full_range(full: bool) -> None:
    if not torch.cuda.is_available() or nv._get_nv12_triton_kernels() is None:
        pytest.skip("CUDA + Triton required")
    rgb = _smooth_rgb()
    nv12 = torch.from_numpy(_nv12_from_rgb(rgb, full_range=full)).cuda()
    stacked = torch.stack([nv12, nv12])

    def check(out_chw: torch.Tensor, name: str, *, flag: bool = full) -> None:
        got = out_chw.float().clamp(0, 255).permute(1, 2, 0).cpu().numpy()
        err = _mad(got, rgb)
        assert err < 3.0, f"{name}: full_range={flag} mean abs err {err:.2f}"

    check(nv.nv12_to_rgb_chw(nv12, scale=1.0, dtype=torch.float32, full_range=full), "chw")
    batch = torch.empty((2, 3, _H, _W), device="cuda")
    nv.nv12_batch_to_rgb_scaled(stacked, batch, scale=1.0, full_range=full)
    check(batch[1], "batch stacked")
    batch.zero_()
    nv.nv12_batch_to_rgb_scaled([nv12, nv12], batch, scale=1.0, full_range=full)
    check(batch[1], "batch uniform")
    lb = torch.empty((2, 3, _H, _W), device="cuda")
    nv.nv12_batch_letterbox_chw(stacked, _H, _W, out=lb, scale=1.0, full_range=full)
    check(lb[1], "letterbox stacked")
    lb.zero_()
    nv.nv12_batch_letterbox_chw([nv12, nv12], _H, _W, out=lb, scale=1.0, full_range=full)
    check(lb[1], "letterbox uniform")
    hetero_small = nv.nv12_resize_gpu(
        nv12, torch.empty((_H * 3 // 4, _W // 2), dtype=torch.uint8, device="cuda")
    )
    lb_h = torch.empty((2, 3, _H, _W), device="cuda")
    nv.nv12_batch_letterbox_chw([nv12, hetero_small], _H, _W, out=lb_h, scale=1.0, full_range=full)
    check(lb_h[0], "letterbox hetero")
    roi = nv.nv12_roi_crop_norm_gpu(
        [nv12], [[0.0, 0.0, float(_W), float(_H)]], [0], _H, _W, scale=1.0, full_range=full
    )
    check(roi[0], "roi crop")
    # The wrong flag must visibly fail, i.e. the test is able to detect a missing range switch.
    wrong = nv.nv12_to_rgb_chw(nv12, scale=1.0, dtype=torch.float32, full_range=not full)
    assert _mad(wrong.permute(1, 2, 0).cpu().numpy(), rgb) > 5.0


@pytest.mark.gpu
def test_default_is_limited_range_and_unchanged() -> None:
    if not torch.cuda.is_available() or nv._get_nv12_triton_kernels() is None:
        pytest.skip("CUDA + Triton required")
    nv12 = torch.from_numpy(_nv12_from_rgb(_smooth_rgb(), full_range=False)).cuda()
    default = nv.nv12_to_rgb_chw(nv12, scale=1.0, dtype=torch.float32)
    explicit = nv.nv12_to_rgb_chw(nv12, scale=1.0, dtype=torch.float32, full_range=False)
    assert torch.equal(default, explicit)
    host = cv2.cvtColor(nv12.cpu().numpy(), cv2.COLOR_YUV2RGB_NV12)
    assert _mad(default.permute(1, 2, 0).cpu().numpy(), host) < 1.5


def test_normalize_full_range_flags_accepts_bool_numpy_bool_and_sequences() -> None:
    f = nv.normalize_full_range_flags
    assert f(True, 3) == [True, True, True]
    assert f(np.bool_(False), 2) == [False, False]
    assert f(np.array([True, False]), 2) == [True, False]
    assert f([True, False, True], 3) == [True, False, True]
    assert all(type(x) is bool for x in f(np.array([True, False]), 2))
    with pytest.raises(ValueError, match="flags"):
        f([True], 2)
    nv12 = torch.from_numpy(_nv12_from_rgb(_smooth_rgb(), full_range=True))
    _frames, flag = nv.nv12_unify_range([nv12, nv12], np.bool_(True))
    assert flag is True
