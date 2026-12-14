"""Unit and property tests for cv-edge-sdk v0.2.0 primitives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from onnx import TensorProto, helper

from cv_edge_sdk import __version__
from cv_edge_sdk.inference import (
    OnnxMultiTensorRunner,
    create_multi_tensor_runner,
    sha256_file,
    write_sidecar_meta,
)
from cv_edge_sdk.observability import (
    DEFAULT_ERROR_REGISTRY,
    AppError,
    PrometheusMetricsBuilder,
    escape_prom_label,
    format_prom_metric,
)
from cv_edge_sdk.runtime import (
    NvmlGpuProbe,
    StaticGpuProbe,
    VramBudgetConfig,
    VramBudgetGovernor,
)


def _build_two_in_two_out_onnx(onnx_path: Path) -> None:
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3])
    out_sum = helper.make_tensor_value_info("sum", TensorProto.FLOAT, [2, 3])
    out_diff = helper.make_tensor_value_info("diff", TensorProto.FLOAT, [2, 3])
    n1 = helper.make_node("Add", ["a", "b"], ["sum"])
    n2 = helper.make_node("Sub", ["a", "b"], ["diff"])
    graph = helper.make_graph([n1, n2], "two_in_two_out", [a, b], [out_sum, out_diff])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(onnx_path))


def test_version_and_core_vram_error_codes() -> None:
    assert __version__ == "0.2.0"
    assert "CV_VRAM_001" in DEFAULT_ERROR_REGISTRY
    assert "CV_VRAM_002" in DEFAULT_ERROR_REGISTRY
    assert DEFAULT_ERROR_REGISTRY.require("CV_VRAM_001").http_status == 503
    assert DEFAULT_ERROR_REGISTRY.require("CV_VRAM_002").severity == "P0"


def test_gpu_probes_and_nvml_fallback() -> None:
    static = StaticGpuProbe(total_mb=8151, used_mb=600)
    assert static.used_vram_mb() == 600
    assert static.total_vram_mb() == 8151
    static.set_used_mb(1234)
    assert static.used_vram_mb() == 1234

    with pytest.raises(ValueError):
        StaticGpuProbe(total_mb=True)  # type: ignore[arg-type]

    # Device index that does not exist falls back cleanly even if pynvml isn't installed.
    nvml = NvmlGpuProbe(device_index=99, fallback_total_mb=8151)
    assert nvml.used_vram_mb() >= 0
    assert nvml.total_vram_mb() > 0


def test_vram_governor_shedding_and_cooldown() -> None:
    now = [100.0]
    probe = StaticGpuProbe(total_mb=8151, used_mb=500)
    cfg = VramBudgetConfig(
        physical_vram_mb=8151,
        hard_ceiling_mb=6656,
        driver_safety_margin_mb=512,
        hot_tier_mb=2200,
        mask_tier_mb=1800,
        vlm_tier_mb=3500,
        shed_cooldown_sec=5.0,
    )
    gov = VramBudgetGovernor(cfg, probe=probe, clock=lambda: now[0])

    mask_shed_calls = 0

    def _shed_mask() -> None:
        nonlocal mask_shed_calls
        mask_shed_calls += 1

    gov.register_shed_handler("mask", _shed_mask)

    with gov.acquire_tier("hot"):
        assert gov.state == "HOT_ONLY"
        with gov.acquire_tier("mask"):
            assert gov.state == "MASK_ACTIVE"
        assert gov.resident_mb_for("mask") == 1800

        # Requesting VLM burst (2200 + 1800 + 3500 = 7500 > 6656) auto-sheds idle mask!
        with gov.acquire_tier("vlm"):
            assert mask_shed_calls == 1
            assert gov.resident_mb_for("mask") == 0
            assert gov.state == "VLM_BURST"

    # Physical probe near ceiling rejects mask request cleanly with CV_VRAM_001
    gov.evict_tier("vlm")
    probe.set_used_mb(7200)
    with pytest.raises(AppError) as exc_info, gov.acquire_tier("mask"):
        pass
    assert exc_info.value.code_str == "CV_VRAM_001"

    # OOM triggers SHEDDING cooldown and recovers after cooldown expires
    probe.set_used_mb(500)
    gov.record_oom_shedding(RuntimeError("CUDA out of memory"))
    assert gov.state == "SHEDDING"
    with pytest.raises(AppError) as shed_err, gov.acquire_tier("vlm"):
        pass
    assert shed_err.value.code_str == "CV_VRAM_001"

    now[0] += 6.0
    assert gov.state == "HOT_ONLY"


@settings(max_examples=40, deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["hot", "mask", "vlm"]),
            st.integers(min_value=100, max_value=4500),
            st.booleans(),
        ),
        min_size=1,
        max_size=20,
    )
)
def test_vram_governor_never_negative_or_exceeds_ceiling(
    ops: list[tuple[Any, int, bool]],
) -> None:
    probe = StaticGpuProbe(total_mb=8151, used_mb=500)
    gov = VramBudgetGovernor(VramBudgetConfig(), probe=probe)
    for tier in ("hot", "mask", "vlm"):
        gov.register_shed_handler(tier, lambda: None)

    for tier, req_mb, trigger_oom in ops:
        try:
            with gov.acquire_tier(tier, estimated_mb=req_mb):
                assert gov.total_managed_mb <= gov.config.hard_ceiling_mb
                if trigger_oom:
                    gov.record_oom_shedding(RuntimeError("oom"))
        except AppError as exc:
            assert exc.code_str == "CV_VRAM_001"
        assert gov.resident_mb_for("hot") >= 0
        assert gov.resident_mb_for("mask") >= 0
        assert gov.resident_mb_for("vlm") >= 0
        assert gov.total_managed_mb <= gov.config.hard_ceiling_mb


def test_onnx_multi_tensor_runner_roundtrip_and_sha_gate(tmp_path: Path) -> None:
    onnx_path = tmp_path / "two_io.onnx"
    _build_two_in_two_out_onnx(onnx_path)
    write_sidecar_meta(
        onnx_path,
        {
            "onnx_sha256": sha256_file(onnx_path),
        },
    )

    runner = create_multi_tensor_runner(onnx_path, "onnx_cpu", verify_sha256=True, strict_meta=True)
    assert isinstance(runner, OnnxMultiTensorRunner)
    assert runner.backend_name == "onnx_cpu"
    assert runner.input_names == ("a", "b")
    assert runner.output_names == ("sum", "diff")

    a = np.array([[1.5, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([[0.5, 1.0, -1.0], [2.0, 0.5, 1.5]], dtype=np.float32)
    res = runner.infer({"a": a, "b": b})
    assert np.allclose(res["sum"], a + b)
    assert np.allclose(res["diff"], a - b)

    with pytest.raises(AppError) as bad_keys:
        runner.infer({"a": a})
    assert bad_keys.value.code_str == "CV_MODEL_002"

    nan_arr = a.copy()
    nan_arr[0, 0] = np.nan
    with pytest.raises(AppError) as bad_nan:
        runner.infer({"a": nan_arr, "b": b})
    assert bad_nan.value.code_str == "CV_MODEL_002"

    runner.close()
    with pytest.raises(AppError) as closed_err:
        runner.infer({"a": a, "b": b})
    assert closed_err.value.code_str == "CV_MODEL_002"

    # Tampered model artifact fails SHA-256 verification
    onnx_path.write_bytes(onnx_path.read_bytes() + b"\x00")
    with pytest.raises(AppError) as sha_err:
        create_multi_tensor_runner(onnx_path, "onnx_cpu", verify_sha256=True, strict_meta=True)
    assert sha_err.value.code_str == "CV_MODEL_001"


def test_prometheus_metrics_builder_and_escaping() -> None:
    escaped = escape_prom_label('cam\\1-"north"\nfloor')
    assert escaped == r"cam\\1-\"north\"\nfloor"

    single = format_prom_metric("cv_fps", "gauge", 29.123456, labels={"cam_id": 'c"1'})
    assert single == [
        "# TYPE cv_fps gauge",
        'cv_fps{cam_id="c\\"1"} 29.1235',
    ]

    builder = PrometheusMetricsBuilder()
    builder.add_gauge("cv_vram_used_mb", 1200, labels={"cam_id": "c1"})
    builder.add_gauge("cv_vram_used_mb", 1400, labels={"cam_id": "c2"})
    builder.add_counter("cv_frames_total", 900, labels={"cam_id": "c1"})
    builder.add_gauge("cv_ratio", float("nan"))
    rendered = builder.render()

    assert rendered.count("# TYPE cv_vram_used_mb gauge") == 1
    assert 'cv_vram_used_mb{cam_id="c1"} 1200' in rendered
    assert 'cv_vram_used_mb{cam_id="c2"} 1400' in rendered
    assert 'cv_frames_total{cam_id="c1"} 900' in rendered
    assert "cv_ratio NaN" in rendered

    with pytest.raises(ValueError, match="already registered"):
        builder.add_counter("cv_vram_used_mb", 1)
