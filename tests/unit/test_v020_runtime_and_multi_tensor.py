"""Unit and property tests for cv-edge-sdk v0.2.0 primitives."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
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
    TrtMultiTensorRunner,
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
    get_logger,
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


class _FakeCudaOomError(RuntimeError):
    pass


class _FakeTensor:
    def __init__(self, arr: np.ndarray, *, dtype: Any) -> None:
        self.arr = np.asarray(arr)
        self.dtype = dtype

    def to(self, *, dtype: Any) -> _FakeTensor:
        return _FakeTensor(self.arr, dtype=dtype)

    def data_ptr(self) -> int:
        return int(self.arr.ctypes.data)

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return _FakeTensor(self.arr.astype(np.float32), dtype="f32")

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.arr


class _FakeStream:
    cuda_stream = 12345

    def synchronize(self) -> None:
        return None


class _FakeCudaNamespace:
    OutOfMemoryError = _FakeCudaOomError

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.empty_cache_calls = 0

    def is_available(self) -> bool:
        return self._available

    def get_device_capability(self, _device: str) -> tuple[int, int]:
        return (12, 0)

    def current_stream(self, _device: str) -> _FakeStream:
        return _FakeStream()

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1


class _FakeTorch:
    float32 = "f32"
    float16 = "f16"
    int32 = "i32"
    int8 = "i8"
    bool = "bool"
    int64 = "i64"
    uint8 = "u8"
    bfloat16 = "bf16"

    def __init__(self, *, cuda_available: bool = True) -> None:
        self.cuda = _FakeCudaNamespace(available=cuda_available)

    def as_tensor(self, arr: np.ndarray, *, device: str) -> _FakeTensor:
        return _FakeTensor(np.array(arr, copy=True), dtype="f32")

    def empty(self, shape: tuple[int, ...], *, dtype: Any, device: str) -> _FakeTensor:
        return _FakeTensor(np.zeros(shape, dtype=np.float32), dtype=dtype)


class _FakeTrtContext:
    def __init__(self, *, raise_oom: bool = False) -> None:
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._ptrs: dict[str, int] = {}
        self._raise_oom = raise_oom

    def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
        self._shapes[name] = shape
        return True

    def get_tensor_shape(self, _name: str) -> tuple[int, ...]:
        return (2, 3)

    def set_tensor_address(self, name: str, ptr: int) -> None:
        self._ptrs[name] = ptr

    def execute_async_v3(self, _stream_ptr: int) -> bool:
        if self._raise_oom:
            raise _FakeCudaOomError("fake OOM")
        a_view = _FakeTrtEngine.last_inputs["a"]
        b_view = _FakeTrtEngine.last_inputs["b"]
        out_sum = a_view + b_view
        out_diff = a_view - b_view
        # Populate destination pointers by re-wrapping ctypes buffers
        import ctypes

        for name, vals in (("sum", out_sum), ("diff", out_diff)):
            buf = (ctypes.c_float * vals.size).from_address(self._ptrs[name])
            np.ctypeslib.as_array(buf).reshape(vals.shape)[:] = vals
        return True


class _FakeTrtEngine:
    last_inputs: dict[str, np.ndarray] = {}

    def __init__(self, *, raise_oom_exec: bool = False) -> None:
        self.num_io_tensors = 4
        self._raise_oom_exec = raise_oom_exec
        self._names = ("a", "b", "sum", "diff")

    def get_tensor_name(self, idx: int) -> str:
        return self._names[idx]

    def get_tensor_mode(self, name: str) -> str:
        return "IN" if name in ("a", "b") else "OUT"

    def get_tensor_dtype(self, name: str) -> str:
        return "BF16" if name == "diff" else "FLOAT"

    def create_execution_context(self) -> _FakeTrtContext:
        return _FakeTrtContext(raise_oom=self._raise_oom_exec)


class _FakeTrtMod:
    __version__ = "10.16.1.11"

    class DataType:
        FLOAT = "FLOAT"
        HALF = "HALF"
        INT32 = "INT32"
        INT8 = "INT8"
        BOOL = "BOOL"
        INT64 = "INT64"
        UINT8 = "UINT8"
        BF16 = "BF16"

    class TensorIOMode:
        INPUT = "IN"
        OUTPUT = "OUT"

    class Logger:
        WARNING = 2

        def __init__(self, _sev: int) -> None:
            pass

    def __init__(self, *, raise_oom_load: bool = False, raise_oom_exec: bool = False) -> None:
        self._raise_oom_load = raise_oom_load
        self._raise_oom_exec = raise_oom_exec

    def Runtime(self, _logger: Any) -> Any:
        outer = self

        class _Rt:
            def deserialize_cuda_engine(self, _raw: bytes) -> _FakeTrtEngine:
                if outer._raise_oom_load:
                    raise _FakeCudaOomError("CUDA out of memory loading engine")
                return _FakeTrtEngine(raise_oom_exec=outer._raise_oom_exec)

        return _Rt()


def test_version_and_core_vram_error_codes() -> None:
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 3, 0)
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
    with pytest.raises(ValueError):
        StaticGpuProbe(used_mb=1.5)  # type: ignore[arg-type]

    nvml = NvmlGpuProbe(device_index=99, fallback_total_mb=8151)
    assert nvml.used_vram_mb() >= 0
    assert nvml.total_vram_mb() > 0


def test_vram_governor_shedding_race_deferred_and_cooldown() -> None:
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
    logger = get_logger("test_gov")
    gov = VramBudgetGovernor(cfg, probe=probe, logger=logger, clock=lambda: now[0])

    mask_shed_calls = 0

    def _shed_mask() -> None:
        nonlocal mask_shed_calls
        mask_shed_calls += 1

    gov.register_shed_handler("mask", _shed_mask)

    with gov.acquire_tier("hot"):
        assert gov.state == "HOT_ONLY"
        with gov.acquire_tier("mask"):
            assert gov.state == "MASK_ACTIVE"
            assert gov.evict_tier("mask") is False  # active lease cannot be evicted
        assert gov.resident_mb_for("mask") == 1800

        # Incremental shedding stops cleanly without over-shedding unrelated tiers
        with gov.acquire_tier("vlm"):
            assert mask_shed_calls == 1
            assert gov.resident_mb_for("mask") == 0
            assert gov.state == "VLM_BURST"

    # When shedding hot (2200) against resident mask (1800) + vlm (3500),
    # shedding vlm alone brings resident down from 5300 -> 4000 <= 6656, so mask stays!
    gov2 = VramBudgetGovernor(cfg, probe=probe, logger=logger)
    vlm_shed_count = 0
    mask_shed2_count = 0

    def _inc_vlm() -> None:
        nonlocal vlm_shed_count
        vlm_shed_count += 1

    def _inc_mask() -> None:
        nonlocal mask_shed2_count
        mask_shed2_count += 1

    gov2.register_shed_handler("vlm", _inc_vlm)
    gov2.register_shed_handler("mask", _inc_mask)
    with gov2.acquire_tier("mask", estimated_mb=1500):
        pass
    with gov2.acquire_tier("vlm", estimated_mb=4000):
        pass
    assert gov2.resident_mb_for("vlm") == 4000
    assert gov2.resident_mb_for("mask") == 1500
    assert mask_shed2_count == 0
    # 1500 + 4000 + 2000 = 7500 > 6656; shedding vlm alone suffices -> mask stays!
    with gov2.acquire_tier("hot", estimated_mb=2000):
        pass
    assert vlm_shed_count == 1
    assert mask_shed2_count == 0
    assert gov2.resident_mb_for("mask") == 1500

    # Concurrent shed-vs-acquire rejection: reject acquire while target tier is actively shedding
    shed_started = threading.Event()
    release_shed = threading.Event()
    race_errors: list[str] = []

    def _slow_shed() -> None:
        shed_started.set()
        release_shed.wait(timeout=2.0)

    gov3 = VramBudgetGovernor(cfg, probe=probe, logger=logger)
    gov3.register_shed_handler("mask", _slow_shed)
    with gov3.acquire_tier("mask"):
        pass

    t_evict = threading.Thread(target=lambda: gov3.evict_tier("mask"))
    t_evict.start()
    assert shed_started.wait(timeout=1.0)
    assert gov3.state == "SHEDDING"
    try:
        with gov3.acquire_tier("mask"):
            pass
    except AppError as exc:
        race_errors.append(exc.code_str)
    finally:
        release_shed.set()
        t_evict.join(timeout=2.0)
    assert race_errors == ["CV_VRAM_001"]

    # Deferred shed cleanly clears resident VRAM after active lease exits
    ok_shed_count = 0

    def _ok_shed() -> None:
        nonlocal ok_shed_count
        ok_shed_count += 1

    gov4 = VramBudgetGovernor(cfg, probe=probe, logger=logger, clock=lambda: now[0])
    gov4.register_shed_handler("vlm", _ok_shed)
    with gov4.acquire_tier("vlm"):
        gov4.record_oom_shedding(RuntimeError("CUDA out of memory"))
        assert gov4.resident_mb_for("vlm") == 3500  # still active lease -> deferred
    assert ok_shed_count == 1
    assert gov4.active_leases_for("vlm") == 0
    assert gov4.resident_mb_for("vlm") == 0
    with pytest.raises(AppError) as shed_err, gov4.acquire_tier("vlm"):
        pass
    assert shed_err.value.code_str == "CV_VRAM_001"
    now[0] += 6.0
    assert gov4.state == "HOT_ONLY"

    # Failing shed handler resilience: logs CV_VRAM_002 cleanly & leaves accounting safe
    def _boom_shed() -> None:
        raise RuntimeError("unload failed")

    gov5 = VramBudgetGovernor(cfg, probe=probe, logger=logger, clock=lambda: now[0])
    gov5.register_shed_handler("vlm", _boom_shed)
    with gov5.acquire_tier("vlm"):
        pass
    gov5.record_oom_shedding(RuntimeError("CUDA out of memory"))
    assert gov5.active_leases_for("vlm") == 0
    assert gov5.resident_mb_for("vlm") == 3500
    assert gov5.state == "SHEDDING"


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


def test_onnx_multi_tensor_runner_roundtrip_and_multithreaded(tmp_path: Path) -> None:
    onnx_path = tmp_path / "two_io.onnx"
    _build_two_in_two_out_onnx(onnx_path)
    write_sidecar_meta(
        onnx_path,
        {
            "onnx_sha256": sha256_file(onnx_path),
        },
    )

    with pytest.raises(AppError) as cpu_req_cuda:
        create_multi_tensor_runner(onnx_path, "onnx_cpu", require_cuda=True)
    assert cpu_req_cuda.value.code_str == "CV_MODEL_002"

    with pytest.raises(AppError) as bad_backend:
        create_multi_tensor_runner(onnx_path, "invalid")  # type: ignore[arg-type]
    assert bad_backend.value.code_str == "CV_MODEL_001"

    runner = create_multi_tensor_runner(onnx_path, "onnx_cpu", verify_sha256=True, strict_meta=True)
    assert isinstance(runner, OnnxMultiTensorRunner)
    assert runner.backend_name == "onnx_cpu"
    assert runner.input_names == ("a", "b")
    assert runner.output_names == ("sum", "diff")

    a = np.array([[1.5, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([[0.5, 1.0, -1.0], [2.0, 0.5, 1.5]], dtype=np.float32)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: runner.infer({"a": a, "b": b}), range(8)))
    for res in results:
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


def test_trt_multi_tensor_runner_di_strict_meta_oom_and_lifecycle(tmp_path: Path) -> None:
    engine_path = tmp_path / "dummy.engine"
    engine_path.write_bytes(b"TRT_ENGINE_BYTES")
    sha = sha256_file(engine_path)
    write_sidecar_meta(
        engine_path,
        {
            "engine_sha256": sha,
            "trt_version": "10.16.1.11",
            "sm_capability": "12.0",
        },
    )

    # No CUDA available -> CV_MODEL_002
    with pytest.raises(AppError) as no_cuda_err:
        TrtMultiTensorRunner(
            engine_path,
            trt_mod=_FakeTrtMod(),
            torch_mod=_FakeTorch(cuda_available=False),
        )
    assert no_cuda_err.value.code_str == "CV_MODEL_002"

    # Load-time OOM -> empty_cache + CV_MODEL_003
    oom_torch = _FakeTorch(cuda_available=True)
    with pytest.raises(AppError) as load_oom:
        TrtMultiTensorRunner(
            engine_path,
            strict_meta=True,
            trt_mod=_FakeTrtMod(raise_oom_load=True),
            torch_mod=oom_torch,
        )
    assert load_oom.value.code_str == "CV_MODEL_003"
    assert oom_torch.cuda.empty_cache_calls == 1

    # Valid run with dotted "12.0" capability & BF16 output conversion
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]], dtype=np.float32)
    _FakeTrtEngine.last_inputs = {"a": a, "b": b}

    runner = TrtMultiTensorRunner(
        engine_path,
        strict_meta=True,
        trt_mod=_FakeTrtMod(),
        torch_mod=_FakeTorch(cuda_available=True),
    )
    assert runner.input_names == ("a", "b")
    assert runner.output_names == ("sum", "diff")
    out = runner.infer({"a": a, "b": b})
    assert np.allclose(out["sum"], a + b)
    assert np.allclose(out["diff"], a - b)

    runner.close()
    assert runner._context is None and runner._engine is None and runner._runtime is None
    with pytest.raises(AppError) as closed_err:
        runner.infer({"a": a, "b": b})
    assert closed_err.value.code_str == "CV_MODEL_002"

    # Execution-time CUDA OOM -> CV_MODEL_003
    oom_exec_runner = TrtMultiTensorRunner(
        engine_path,
        strict_meta=True,
        trt_mod=_FakeTrtMod(raise_oom_exec=True),
        torch_mod=_FakeTorch(cuda_available=True),
    )
    with pytest.raises(AppError) as exec_oom:
        oom_exec_runner.infer({"a": a, "b": b})
    assert exec_oom.value.code_str == "CV_MODEL_003"

    # SM capability mismatch -> CV_MODEL_001
    write_sidecar_meta(
        engine_path,
        {
            "engine_sha256": sha,
            "trt_version": "10.16.1.11",
            "sm_capability": "sm_89",
        },
    )
    with pytest.raises(AppError) as sm_err:
        TrtMultiTensorRunner(
            engine_path,
            strict_meta=True,
            trt_mod=_FakeTrtMod(),
            torch_mod=_FakeTorch(cuda_available=True),
        )
    assert sm_err.value.code_str == "CV_MODEL_001"


def test_prometheus_metrics_builder_validation_and_escaping() -> None:
    escaped = escape_prom_label('cam\\1-"north"\nfloor')
    assert escaped == r"cam\\1-\"north\"\nfloor"

    single = format_prom_metric("cv_fps", "gauge", 29.123456, labels={"cam_id": 'c"1'})
    assert single == [
        "# TYPE cv_fps gauge",
        'cv_fps{cam_id="c\\"1"} 29.1235',
    ]

    builder = PrometheusMetricsBuilder()
    # Invalid label/name fails BEFORE poisoning _seen_types, and rejects trailing newline (\Z).
    with pytest.raises(ValueError, match="Invalid Prometheus metric name"):
        builder.add_gauge("cv_metric\n", 1)
    with pytest.raises(ValueError, match="Invalid Prometheus label name"):
        builder.add_gauge("cv_vram_used_mb", 1000, labels={"bad-key": "x"})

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
