"""CPU-only tests for NVDEC colour-range selection (no torch, no GPU)."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from cv_edge_sdk.ingest import color_range as cr


class _Log:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def warning(self, msg: str, **kw: Any) -> bool:
        self.events.append((msg, kw))
        return True


@pytest.mark.parametrize(
    ("pix_fmt", "rng", "expected"),
    [
        ("yuvj420p", "pc", "full"),
        ("yuvj420p", "", "full"),
        ("yuv420p", "pc", "full"),
        ("yuv420p", "tv", "limited"),
        ("yuv420p", "", "limited"),
        ("", "tv", "limited"),
        ("", "", None),
        (" YUVJ420P ", "", "full"),
    ],
)
def test_classify_color_range(pix_fmt: str, rng: str, expected: str | None) -> None:
    assert cr.classify_color_range(pix_fmt, rng) == expected


def test_normalize_spec_global_and_mapping() -> None:
    assert cr.normalize_color_range_spec("full", ["a", "b"]) == ["full", "full"]
    assert cr.normalize_color_range_spec({"b": "auto"}, ["a", "b"]) == ["limited", "auto"]


@pytest.mark.parametrize("bad", ["rgb", "", "FULL"])
def test_normalize_spec_rejects_unknown_global(bad: str) -> None:
    with pytest.raises(ValueError, match="color_range"):
        cr.normalize_color_range_spec(bad, ["a"])  # type: ignore[arg-type]


def test_normalize_spec_rejects_unknown_camera_and_bad_value() -> None:
    with pytest.raises(ValueError, match="unknown camera"):
        cr.normalize_color_range_spec({"zzz": "full"}, ["a"])
    with pytest.raises(ValueError, match="color_range"):
        cr.normalize_color_range_spec({"a": "pc"}, ["a"])  # type: ignore[dict-item]


def test_explicit_settings_never_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("probe must not run")

    monkeypatch.setattr(cr, "probe_color_range", boom)
    log = _Log()
    assert cr.resolve_full_range("limited", "a.mp4", cam_id="c", logger=log) is False  # type: ignore[arg-type]
    assert cr.resolve_full_range("full", "a.mp4", cam_id="c", logger=log) is True  # type: ignore[arg-type]
    assert log.events == []


@pytest.mark.parametrize(("probed", "expected"), [("full", True), ("limited", False)])
def test_auto_uses_probe_result(
    monkeypatch: pytest.MonkeyPatch, probed: str, expected: bool
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cr, "probe_color_range", lambda p, **_k: seen.append(p) or probed)
    log = _Log()
    assert cr.resolve_full_range("auto", "file:///v/a.mp4", cam_id="c", logger=log) is expected  # type: ignore[arg-type]
    assert seen == ["/v/a.mp4"]
    assert log.events == []


def test_auto_unknown_falls_back_to_limited_with_cv_ingest_004_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cr, "probe_color_range", lambda *_a, **_k: None)
    log = _Log()
    assert cr.resolve_full_range("auto", "a.mp4", cam_id="front", logger=log) is False  # type: ignore[arg-type]
    ((msg, kw),) = log.events
    assert msg == "nvdec_color_range_unknown_using_limited"
    assert kw["error_code"] == "CV_INGEST_004"
    assert kw["cam_id"] == "front"


def test_auto_never_probes_network_uri_and_never_logs_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("network URIs must not be passed to ffprobe")

    monkeypatch.setattr(cr, "probe_color_range", boom)
    log = _Log()
    uri = "rtsp://user:s3cret@cam.example:554/s?key=abc"
    assert cr.resolve_full_range("auto", uri, cam_id="c", logger=log) is False  # type: ignore[arg-type]
    ((_, kw),) = log.events
    assert "s3cret" not in repr(kw) and "key=abc" not in repr(kw)
    assert kw["error_code"] == "CV_INGEST_004"


def test_probe_color_range_parses_ffprobe_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cr.shutil, "which", lambda _b: "/usr/bin/ffprobe")

    def fake_run(cmd: list[str], **_k: Any) -> Any:
        assert cmd[-1] == "x.mp4"
        return subprocess.CompletedProcess(cmd, 0, stdout="pix_fmt=yuv420p\ncolor_range=pc\n")

    monkeypatch.setattr(cr.subprocess, "run", fake_run)
    assert cr.probe_color_range("x.mp4") == "full"


def test_probe_color_range_missing_binary_or_failure_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cr.shutil, "which", lambda _b: None)
    assert cr.probe_color_range("x.mp4") is None
    monkeypatch.setattr(cr.shutil, "which", lambda _b: "/usr/bin/ffprobe")

    def boom(*_a: Any, **_k: Any) -> Any:
        raise subprocess.TimeoutExpired("ffprobe", 10)

    monkeypatch.setattr(cr.subprocess, "run", boom)
    assert cr.probe_color_range("x.mp4") is None


def test_nv12_full_to_limited_np_maps_extremes_and_keeps_neutral_chroma() -> None:
    import numpy as np

    h, w = 4, 4
    nv12 = np.zeros((h * 3 // 2, w), dtype=np.uint8)
    nv12[:h] = np.array([0, 255, 128, 64])[None, :].repeat(h, axis=0)
    nv12[h:] = 128
    out = cr.nv12_full_to_limited_np(nv12)
    assert out[0].tolist() == [16, 235, 126, 71]
    assert (out[h:] == 128).all()
    nv12[h:, 0::2] = 0
    nv12[h:, 1::2] = 255
    out = cr.nv12_full_to_limited_np(nv12)
    assert out[h, 0] == 16 and out[h, 1] == 240


def test_ffmpeg_nvdec_source_range_defaults_and_validation() -> None:
    from cv_edge_sdk.ingest import FFmpegNvdecSource

    assert FFmpegNvdecSource("a.mp4").full_range is False
    with pytest.raises(ValueError, match="color_range"):
        FFmpegNvdecSource("a.mp4", color_range="pc")  # type: ignore[arg-type]


def test_probe_never_lets_a_leading_dash_file_name_become_an_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cr.shutil, "which", lambda _b: "/usr/bin/ffprobe")
    seen: list[str] = []

    def fake_run(cmd: list[str], **_k: Any) -> Any:
        seen.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="pix_fmt=yuv420p\n")

    monkeypatch.setattr(cr.subprocess, "run", fake_run)
    assert cr.probe_color_range("-dash.mp4") == "limited"
    assert seen == ["./-dash.mp4"]


def test_nv12_lut_remap_equals_the_float_formula() -> None:
    import numpy as np

    rng = np.random.default_rng(3)
    nv12 = rng.integers(0, 256, (6 * 3 // 2 * 4, 8), dtype=np.uint8)
    h = nv12.shape[0] * 2 // 3
    f = nv12.astype(np.float32)
    ref = np.empty_like(nv12)
    ref[:h] = np.clip(f[:h] * (219.0 / 255.0) + 16.5, 0, 255).astype(np.uint8)
    ref[h:] = np.clip((f[h:] - 128.0) * (224.0 / 255.0) + 128.5, 0, 255).astype(np.uint8)
    assert np.array_equal(cr.nv12_full_to_limited_np(nv12), ref)
