"""Multi-input / multi-output ONNX Runtime and TensorRT 10.x execution runners."""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from cv_edge_sdk.inference.runner import read_sidecar_meta, sha256_file
from cv_edge_sdk.observability.errors import DEFAULT_ERROR_REGISTRY, AppError, ErrorRegistry

_logger = logging.getLogger(__name__)

MultiBackendName = Literal["onnx_cpu", "onnx_cuda", "trt_fp16", "trt_int8"]

_ORT_TYPE_TO_DTYPE: dict[str, np.dtype[Any]] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(int8)": np.dtype(np.int8),
    "tensor(bool)": np.dtype(np.bool_),
}


@runtime_checkable
class MultiTensorRunner(Protocol):
    """Contract for multi-input/multi-output ONNX/TensorRT edge inference runners."""

    @property
    def backend_name(self) -> str: ...

    @property
    def input_names(self) -> tuple[str, ...]: ...

    @property
    def output_names(self) -> tuple[str, ...]: ...

    def infer(
        self, inputs: Mapping[str, np.ndarray], *, check_finite: bool = True
    ) -> dict[str, np.ndarray]: ...

    def close(self) -> None: ...


def _is_cuda_oom(exc: BaseException, torch_mod: Any | None = None) -> bool:
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _validate_inputs_mapping(
    inputs: Mapping[str, np.ndarray],
    expected_names: tuple[str, ...],
    *,
    registry: ErrorRegistry = DEFAULT_ERROR_REGISTRY,
    check_finite: bool = True,
) -> None:
    actual_keys = set(inputs.keys())
    expected_set = set(expected_names)
    if actual_keys != expected_set:
        missing = sorted(expected_set - actual_keys)
        extra = sorted(actual_keys - expected_set)
        raise AppError(
            "CV_MODEL_002",
            f"Input mismatch: missing={missing}, extra={extra}, expected={list(expected_names)}",
            registry=registry,
        )
    for name in expected_names:
        arr = inputs[name]
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            raise AppError(
                "CV_MODEL_002",
                f"Input '{name}' must be a non-empty numpy.ndarray",
                registry=registry,
            )
        if check_finite and np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise AppError(
                "CV_MODEL_002",
                f"Input '{name}' contains NaN or Inf values",
                registry=registry,
            )


def verify_sidecar_sha256(
    model_path: Path,
    *,
    sha_key: str,
    verify_sha256: bool,
    strict_meta: bool,
    registry: ErrorRegistry = DEFAULT_ERROR_REGISTRY,
) -> dict[str, Any]:
    """Validate artifact existence, sidecar JSON integrity, and optional SHA-256 digest."""
    if not model_path.is_file():
        raise AppError("CV_MODEL_001", f"Model artifact not found: {model_path}", registry=registry)
    if not verify_sha256 and not strict_meta:
        return {}
    try:
        meta = read_sidecar_meta(model_path)
    except (ValueError, OSError) as exc:
        raise AppError(
            "CV_MODEL_001",
            f"Corrupt or unreadable sidecar metadata for {model_path.name}: {exc}",
            registry=registry,
        ) from exc
    if strict_meta and not meta:
        raise AppError(
            "CV_MODEL_001",
            f"Missing required sidecar metadata for {model_path}",
            registry=registry,
        )
    if verify_sha256:
        expected_sha = meta.get(sha_key)
        if expected_sha is None:
            if strict_meta:
                raise AppError(
                    "CV_MODEL_001",
                    f"Missing '{sha_key}' in metadata for {model_path}",
                    registry=registry,
                )
        else:
            try:
                actual_sha = sha256_file(model_path)
            except OSError as exc:
                raise AppError(
                    "CV_MODEL_001",
                    f"Failed hashing artifact {model_path.name}: {exc}",
                    registry=registry,
                ) from exc
            if str(expected_sha).lower() != actual_sha.lower():
                raise AppError(
                    "CV_MODEL_001",
                    f"SHA-256 mismatch for {model_path.name}: "
                    f"expected={expected_sha}, actual={actual_sha}",
                    registry=registry,
                )
    return meta


class OnnxMultiTensorRunner:
    """Multi-tensor ONNX Runtime CPU/CUDA runner with sidecar SHA-256 verification."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        use_cuda: bool = False,
        require_cuda: bool = False,
        verify_sha256: bool = True,
        strict_meta: bool = False,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        ort_mod: Any | None = None,
        registry: ErrorRegistry = DEFAULT_ERROR_REGISTRY,
    ) -> None:
        self._model_path = Path(model_path)
        self._use_cuda = bool(use_cuda)
        self._require_cuda = bool(require_cuda)
        self._registry = registry
        self._lock = threading.RLock()
        self._meta = verify_sidecar_sha256(
            self._model_path,
            sha_key="onnx_sha256",
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
            registry=registry,
        )

        try:
            if ort_mod is not None:
                ort: Any = ort_mod
            else:
                import onnxruntime as _ort_mod

                ort = _ort_mod
            if self._use_cuda and hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception as exc:
                    _logger.warning("onnxruntime.preload_dlls warning: %s", exc)

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self._use_cuda
                else ["CPUExecutionProvider"]
            )
            sess_opts = ort.SessionOptions() if hasattr(ort, "SessionOptions") else None
            kwargs: dict[str, Any] = {"providers": providers}
            if sess_opts is not None:
                if hasattr(ort, "GraphOptimizationLevel"):
                    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if intra_op_num_threads is not None and intra_op_num_threads > 0:
                    sess_opts.intra_op_num_threads = int(intra_op_num_threads)
                if inter_op_num_threads is not None and inter_op_num_threads > 0:
                    sess_opts.inter_op_num_threads = int(inter_op_num_threads)
                kwargs["sess_options"] = sess_opts
            session = ort.InferenceSession(os.fspath(self._model_path), **kwargs)
            active_providers = (
                list(session.get_providers()) if hasattr(session, "get_providers") else providers
            )
            if self._require_cuda and "CUDAExecutionProvider" not in active_providers:
                raise AppError(
                    "CV_MODEL_002",
                    f"CUDAExecutionProvider unavailable for {self._model_path.name}: "
                    f"{active_providers}",
                    registry=self._registry,
                )
            self._backend_name = (
                "onnx_cuda" if "CUDAExecutionProvider" in active_providers else "onnx_cpu"
            )
            self._session: Any = session
            meta_inputs = list(session.get_inputs())
            meta_outputs = list(session.get_outputs())
            if not meta_inputs or not meta_outputs:
                raise AppError(
                    "CV_MODEL_001",
                    f"ONNX model {self._model_path.name} must expose >=1 input and >=1 output",
                    registry=self._registry,
                )
            self._input_names = tuple(str(inp.name) for inp in meta_inputs)
            self._output_names = tuple(str(out.name) for out in meta_outputs)
            input_dtypes: dict[str, np.dtype[Any]] = {}
            for inp in meta_inputs:
                inp_type = str(inp.type)
                if inp_type not in _ORT_TYPE_TO_DTYPE:
                    raise AppError(
                        "CV_MODEL_002",
                        f"Unsupported ONNX input dtype '{inp_type}' for '{inp.name}'",
                        registry=self._registry,
                    )
                input_dtypes[str(inp.name)] = _ORT_TYPE_TO_DTYPE[inp_type]
            self._input_dtypes = input_dtypes
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                "CV_MODEL_001",
                f"Failed to initialize OnnxMultiTensorRunner: {exc}",
                registry=self._registry,
            ) from exc

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        return self._output_names

    def infer(
        self, inputs: Mapping[str, np.ndarray], *, check_finite: bool = True
    ) -> dict[str, np.ndarray]:
        """Run synchronous multi-input inference over ONNX Runtime."""
        with self._lock:
            if self._session is None:
                raise AppError(
                    "CV_MODEL_002", "OnnxMultiTensorRunner is closed", registry=self._registry
                )
            _validate_inputs_mapping(
                inputs,
                self._input_names,
                registry=self._registry,
                check_finite=check_finite,
            )
            try:
                feed: dict[str, np.ndarray] = {
                    name: np.ascontiguousarray(inputs[name], dtype=self._input_dtypes[name])
                    for name in self._input_names
                }
                raw_outputs = self._session.run(list(self._output_names), feed)
            except Exception as exc:
                if _is_cuda_oom(exc):
                    raise AppError(
                        "CV_MODEL_003",
                        f"CUDA OOM during ONNXRuntime infer: {exc}",
                        registry=self._registry,
                    ) from exc
                raise AppError(
                    "CV_MODEL_002",
                    f"ONNXRuntime infer failed: {exc}",
                    registry=self._registry,
                ) from exc
            return {
                name: np.asarray(val)
                for name, val in zip(self._output_names, raw_outputs, strict=True)
            }

    def close(self) -> None:
        with self._lock:
            self._session = None


def _trt_dtype_to_torch(
    trt_mod: Any,
    torch_mod: Any,
    trt_dtype: Any,
    *,
    registry: ErrorRegistry = DEFAULT_ERROR_REGISTRY,
) -> Any:
    mapping = {
        trt_mod.DataType.FLOAT: torch_mod.float32,
        trt_mod.DataType.HALF: torch_mod.float16,
        trt_mod.DataType.INT32: torch_mod.int32,
        trt_mod.DataType.INT8: torch_mod.int8,
        trt_mod.DataType.BOOL: torch_mod.bool,
    }
    for opt_trt, opt_torch in (
        ("INT64", "int64"),
        ("UINT8", "uint8"),
        ("BF16", "bfloat16"),
    ):
        t_dt = getattr(trt_mod.DataType, opt_trt, None)
        pt_dt = getattr(torch_mod, opt_torch, None)
        if t_dt is not None and pt_dt is not None:
            mapping[t_dt] = pt_dt

    if trt_dtype not in mapping:
        raise AppError(
            "CV_MODEL_002", f"Unsupported TensorRT dtype: {trt_dtype!r}", registry=registry
        )
    return mapping[trt_dtype]


class TrtMultiTensorRunner:
    """Multi-tensor TensorRT execution engine using execute_async_v3."""

    def __init__(
        self,
        engine_path: Path | str,
        *,
        backend_name: str = "trt_fp16",
        device: str = "cuda:0",
        verify_sha256: bool = True,
        strict_meta: bool = False,
        trt_mod: Any | None = None,
        torch_mod: Any | None = None,
        trt_logger: Any | None = None,
        registry: ErrorRegistry = DEFAULT_ERROR_REGISTRY,
    ) -> None:
        if not isinstance(device, str) or not device.strip():
            raise AppError("CV_MODEL_001", "device must be non-blank string", registry=registry)
        self._engine_path = Path(engine_path)
        self._backend_name = backend_name
        self._device = device
        self._registry = registry
        self._lock = threading.RLock()
        self._meta = verify_sidecar_sha256(
            self._engine_path,
            sha_key="engine_sha256",
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
            registry=registry,
        )

        self._trt_logger: Any = None
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._output_buffers: dict[tuple[str, tuple[int, ...], Any], Any] = {}
        self._input_names: tuple[str, ...] = ()
        self._output_names: tuple[str, ...] = ()
        self._input_dtypes: dict[str, Any] = {}
        self._output_dtypes: dict[str, Any] = {}
        self._last_input_shapes: dict[str, tuple[int, ...]] = {}
        self._cached_out_shapes: dict[
            tuple[tuple[str, tuple[int, ...]], ...], dict[str, tuple[int, ...]]
        ] = {}
        self._host_in_bufs: dict[tuple[str, tuple[int, ...], Any], Any] = {}
        self._host_out_bufs: dict[tuple[str, tuple[int, ...], Any], Any] = {}
        self._trt_graphs: dict[
            tuple[tuple[str, tuple[int, ...]], ...],
            tuple[Any, dict[str, Any], dict[str, Any]],
        ] = {}
        self._use_cuda_graphs: bool = False

        try:
            if trt_mod is not None:
                trt: Any = trt_mod
            else:
                import tensorrt as _trt_mod

                trt = _trt_mod
            if torch_mod is not None:
                torch: Any = torch_mod
            else:
                import torch as _torch_mod

                torch = _torch_mod
            self._trt = trt
            self._torch = torch

            if not hasattr(torch, "cuda") or not torch.cuda.is_available():
                raise AppError(
                    "CV_MODEL_002",
                    f"CUDA is required for TrtMultiTensorRunner ({self._engine_path.name})",
                    registry=self._registry,
                )

            if trt_logger is not None:
                logger_obj = trt_logger
            elif trt_mod is not None and hasattr(trt_mod, "Logger"):
                severity = getattr(trt_mod.Logger, "WARNING", 2)
                logger_obj = trt_mod.Logger(severity)
            else:
                from cv_edge_sdk.inference.trt import get_trt_logger

                logger_obj = get_trt_logger()
            self._trt_logger = logger_obj

            if strict_meta:
                meta_ver = self._meta.get("trt_version")
                cur_major = str(getattr(trt, "__version__", "")).split(".", 1)[0]
                if meta_ver and cur_major and str(meta_ver).split(".", 1)[0] != cur_major:
                    raise AppError(
                        "CV_MODEL_001",
                        f"TensorRT version mismatch: engine={meta_ver}, runtime={trt.__version__}",
                        registry=self._registry,
                    )
                meta_sm = self._meta.get("sm_capability")
                if meta_sm and torch.cuda.is_available():
                    major, minor = torch.cuda.get_device_capability(self._device)
                    actual_sm = f"sm_{major}{minor}"
                    if str(meta_sm) not in {actual_sm, f"{major}.{minor}"}:
                        raise AppError(
                            "CV_MODEL_001",
                            f"SM capability mismatch: engine={meta_sm}, device={actual_sm}",
                            registry=self._registry,
                        )

            self._runtime = trt.Runtime(logger_obj)
            engine = self._runtime.deserialize_cuda_engine(self._engine_path.read_bytes())
            if engine is None:
                raise AppError(
                    "CV_MODEL_001",
                    f"Failed to deserialize TRT engine {self._engine_path}",
                    registry=self._registry,
                )
            self._engine = engine
            context = self._engine.create_execution_context()
            if context is None:
                raise AppError(
                    "CV_MODEL_001",
                    "Failed to create TRT execution context",
                    registry=self._registry,
                )
            self._context = context

            in_names: list[str] = []
            out_names: list[str] = []
            for idx in range(int(self._engine.num_io_tensors)):
                t_name = str(self._engine.get_tensor_name(idx))
                mode = self._engine.get_tensor_mode(t_name)
                if mode == trt.TensorIOMode.INPUT:
                    in_names.append(t_name)
                elif mode == trt.TensorIOMode.OUTPUT:
                    out_names.append(t_name)
            if not in_names or not out_names:
                raise AppError(
                    "CV_MODEL_001",
                    f"TRT engine {self._engine_path.name} must expose >=1 input and >=1 output",
                    registry=self._registry,
                )

            self._input_names = tuple(in_names)
            self._output_names = tuple(out_names)
            self._input_dtypes = {
                name: _trt_dtype_to_torch(
                    self._trt,
                    self._torch,
                    self._engine.get_tensor_dtype(name),
                    registry=self._registry,
                )
                for name in self._input_names
            }
            self._output_dtypes = {
                name: _trt_dtype_to_torch(
                    self._trt,
                    self._torch,
                    self._engine.get_tensor_dtype(name),
                    registry=self._registry,
                )
                for name in self._output_names
            }
            self._use_cuda_graphs = hasattr(self._torch.cuda, "CUDAGraph")
            if hasattr(self._torch.cuda, "Stream"):
                self._stream = self._torch.cuda.Stream(device=self._device)
        except AppError:
            self.close()
            raise
        except Exception as exc:
            torch_ref = getattr(self, "_torch", None)
            self.close()
            if _is_cuda_oom(exc, torch_ref):
                if torch_ref is not None and hasattr(torch_ref.cuda, "empty_cache"):
                    torch_ref.cuda.empty_cache()
                raise AppError(
                    "CV_MODEL_003",
                    f"CUDA OOM while loading TRT engine {self._engine_path.name}: {exc}",
                    registry=self._registry,
                ) from exc
            raise AppError(
                "CV_MODEL_001",
                f"Failed to initialize TrtMultiTensorRunner: {exc}",
                registry=self._registry,
            ) from exc

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        return self._output_names

    def _resolve_exec_stream(self) -> Any:
        if self._stream is not None:
            caller_stream = self._torch.cuda.current_stream(self._device)
            if hasattr(self._stream, "wait_stream") and caller_stream != self._stream:
                self._stream.wait_stream(caller_stream)
            return self._stream
        return self._torch.cuda.current_stream(self._device)

    def _stream_ctx(self, stream: Any) -> Any:
        if hasattr(self._torch.cuda, "stream"):
            return self._torch.cuda.stream(stream)
        return contextlib.nullcontext()

    def _get_or_alloc_output(self, out_name: str, out_shape: tuple[int, ...], out_pt: Any) -> Any:
        key = (out_name, out_shape, out_pt)
        buf = self._output_buffers.get(key)
        if buf is None:
            if len(self._output_buffers) >= 64:
                self._output_buffers.clear()
            buf = self._torch.empty(out_shape, dtype=out_pt, device=self._device)
            self._output_buffers[key] = buf
        return buf

    def _set_input_shape_cached(self, name: str, shape: tuple[int, ...]) -> None:
        if self._last_input_shapes.get(name) == shape:
            return
        ok_shape = self._context.set_input_shape(name, shape)
        if ok_shape is False:
            raise AppError(
                "CV_MODEL_002",
                f"Failed to set TRT input shape {shape} for '{name}'",
                registry=self._registry,
            )
        self._last_input_shapes[name] = shape

    def _resolve_out_shapes_locked(
        self,
        profile_key: tuple[tuple[str, tuple[int, ...]], ...],
    ) -> dict[str, tuple[int, ...]]:
        cached = self._cached_out_shapes.get(profile_key)
        if cached is not None:
            return cached
        resolved: dict[str, tuple[int, ...]] = {}
        for out_name in self._output_names:
            out_shape = tuple(int(d) for d in self._context.get_tensor_shape(out_name))
            if not out_shape or any(dim < 0 for dim in out_shape):
                raise AppError(
                    "CV_MODEL_002",
                    f"Unresolved TRT output shape {out_shape} for '{out_name}'",
                    registry=self._registry,
                )
            resolved[out_name] = out_shape
        if len(self._cached_out_shapes) >= 64:
            self._cached_out_shapes.clear()
        self._cached_out_shapes[profile_key] = resolved
        return resolved

    def warmup_cuda_graphs(
        self,
        shape_profiles: Sequence[Mapping[str, tuple[int, ...]]],
    ) -> None:
        """Capture TRT CUDA graphs single-threaded for multi-tensor shape profiles."""
        if not self._use_cuda_graphs or not shape_profiles or self._stream is None:
            return
        torch = self._torch
        with self._lock:
            if self._context is None or self._engine is None:
                return
            exec_stream = self._stream
            runtime_base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
            lock_dir = Path(runtime_base) / f"cv_edge_sdk_{os.getuid()}"
            lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            lock_path = lock_dir / "trt_cg_warmup.lock"
            with open(lock_path, "a", encoding="utf-8") as lock_f:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    torch.cuda.synchronize(self._device)
                    for profile in shape_profiles:
                        if set(profile.keys()) != set(self._input_names):
                            continue
                        profile_key = tuple(
                            (n, tuple(int(d) for d in profile[n])) for n in self._input_names
                        )
                        if profile_key in self._trt_graphs:
                            continue
                        try:
                            with self._stream_ctx(exec_stream):
                                for n, shp in profile_key:
                                    self._set_input_shape_cached(n, shp)
                                out_shapes = self._resolve_out_shapes_locked(profile_key)
                                in_bufs = {
                                    n: torch.zeros(
                                        shp, dtype=self._input_dtypes[n], device=self._device
                                    )
                                    for n, shp in profile_key
                                }
                                out_bufs = {
                                    n: torch.empty(
                                        out_shapes[n],
                                        dtype=self._output_dtypes[n],
                                        device=self._device,
                                    )
                                    for n in self._output_names
                                }
                                for n, t in in_bufs.items():
                                    self._context.set_tensor_address(n, int(t.data_ptr()))
                                for n, t in out_bufs.items():
                                    self._context.set_tensor_address(n, int(t.data_ptr()))
                                for _ in range(2):
                                    if (
                                        self._context.execute_async_v3(int(exec_stream.cuda_stream))
                                        is False
                                    ):
                                        raise RuntimeError(
                                            "TRT multi warmup execute_async_v3 failed"
                                        )
                                exec_stream.synchronize()

                                g = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(
                                    g,
                                    stream=exec_stream,
                                    capture_error_mode="thread_local",
                                ):
                                    for n, t in in_bufs.items():
                                        self._context.set_tensor_address(n, int(t.data_ptr()))
                                    for n, t in out_bufs.items():
                                        self._context.set_tensor_address(n, int(t.data_ptr()))
                                    if (
                                        self._context.execute_async_v3(int(exec_stream.cuda_stream))
                                        is False
                                    ):
                                        raise RuntimeError("TRT multi CUDAGraph capture failed")
                                self._trt_graphs[profile_key] = (g, in_bufs, out_bufs)
                        except Exception as exc:
                            _logger.warning(
                                "trt_multi_cuda_graph_disabled: profile=%s err=%s",
                                profile_key,
                                exc,
                            )
                            self._trt_graphs.pop(profile_key, None)
                            self._use_cuda_graphs = False
                            with contextlib.suppress(Exception):
                                torch.cuda.synchronize(self._device)
                            break
                finally:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def infer(
        self,
        inputs: Mapping[str, np.ndarray],
        *,
        check_finite: bool = True,
    ) -> dict[str, np.ndarray]:
        """Run synchronous multi-input TensorRT inference returning NumPy arrays."""
        with self._lock:
            if self._context is None or self._engine is None:
                raise AppError(
                    "CV_MODEL_002", "TrtMultiTensorRunner is closed", registry=self._registry
                )
            _validate_inputs_mapping(
                inputs,
                self._input_names,
                registry=self._registry,
                check_finite=check_finite,
            )

            try:
                has_real_torch = hasattr(self._torch, "Tensor")
                stream = self._resolve_exec_stream()
                bf16 = getattr(self._torch, "bfloat16", None)
                profile_key = tuple(
                    (name, tuple(int(d) for d in inputs[name].shape)) for name in self._input_names
                )
                graph_entry = self._trt_graphs.get(profile_key)

                with self._stream_ctx(stream):
                    if graph_entry is not None:
                        graph_obj, static_ins, static_outs = graph_entry
                        for name in self._input_names:
                            arr = np.ascontiguousarray(inputs[name])
                            dst_t = static_ins[name]
                            if has_real_torch:
                                np_dtype = arr.dtype
                                key_h = (name, tuple(arr.shape), np_dtype)
                                host_buf = self._host_in_bufs.get(key_h)
                                if host_buf is None:
                                    if len(self._host_in_bufs) >= 64:
                                        self._host_in_bufs.clear()
                                    pt_src = self._torch.from_numpy(arr).dtype
                                    host_buf = self._torch.empty(
                                        arr.shape, dtype=pt_src, pin_memory=True
                                    )
                                    self._host_in_bufs[key_h] = host_buf
                                np.copyto(host_buf.numpy(), arr)
                                src_t = host_buf
                                if dst_t.dtype != src_t.dtype:
                                    dst_t.copy_(
                                        src_t.to(device=self._device, non_blocking=True).to(
                                            dtype=dst_t.dtype
                                        )
                                    )
                                else:
                                    dst_t.copy_(src_t, non_blocking=True)
                            else:
                                t_dev = self._torch.as_tensor(arr, device=self._device).to(
                                    dtype=dst_t.dtype
                                )
                                dst_t.copy_(t_dev)
                        graph_obj.replay()
                        out_tensors = static_outs
                    else:
                        device_tensors: dict[str, Any] = {}
                        for name, shape in profile_key:
                            arr = np.ascontiguousarray(inputs[name])
                            target_pt = self._input_dtypes[name]
                            if has_real_torch:
                                key_h = (name, shape, arr.dtype)
                                host_buf = self._host_in_bufs.get(key_h)
                                if host_buf is None:
                                    if len(self._host_in_bufs) >= 64:
                                        self._host_in_bufs.clear()
                                    pt_src = self._torch.from_numpy(arr).dtype
                                    host_buf = self._torch.empty(
                                        shape, dtype=pt_src, pin_memory=True
                                    )
                                    self._host_in_bufs[key_h] = host_buf
                                np.copyto(host_buf.numpy(), arr)
                                t_dev = host_buf.to(device=self._device, non_blocking=True)
                                if t_dev.dtype != target_pt:
                                    t_dev = t_dev.to(dtype=target_pt)
                                if hasattr(t_dev, "record_stream"):
                                    t_dev.record_stream(stream)
                            else:
                                t_dev = self._torch.as_tensor(arr, device=self._device).to(
                                    dtype=target_pt
                                )
                            device_tensors[name] = t_dev
                            self._set_input_shape_cached(name, shape)
                            self._context.set_tensor_address(name, int(t_dev.data_ptr()))

                        out_shapes = self._resolve_out_shapes_locked(profile_key)
                        out_tensors = {}
                        for out_name in self._output_names:
                            out_pt = self._output_dtypes[out_name]
                            out_dev = self._get_or_alloc_output(
                                out_name, out_shapes[out_name], out_pt
                            )
                            out_tensors[out_name] = out_dev
                            self._context.set_tensor_address(out_name, int(out_dev.data_ptr()))

                        ok_exec = self._context.execute_async_v3(int(stream.cuda_stream))
                        if ok_exec is False:
                            raise AppError(
                                "CV_MODEL_002",
                                "TensorRT execute_async_v3 returned False",
                                registry=self._registry,
                            )

                    if has_real_torch:
                        host_outs: dict[str, Any] = {}
                        for name, tensor in out_tensors.items():
                            t_out = tensor.detach()
                            if bf16 is not None and getattr(t_out, "dtype", None) == bf16:
                                t_out = t_out.float()
                            out_shape = tuple(int(d) for d in t_out.shape)
                            key_o = (name, out_shape, t_out.dtype)
                            host_out = self._host_out_bufs.get(key_o)
                            if host_out is None:
                                if len(self._host_out_bufs) >= 64:
                                    self._host_out_bufs.clear()
                                host_out = self._torch.empty(
                                    out_shape, dtype=t_out.dtype, pin_memory=True
                                )
                                self._host_out_bufs[key_o] = host_out
                            host_out.copy_(t_out, non_blocking=True)
                            host_outs[name] = host_out
                        stream.synchronize()
                        return {
                            name: np.array(hb.numpy(), copy=True) for name, hb in host_outs.items()
                        }

                    stream.synchronize()
                    results: dict[str, np.ndarray] = {}
                    for name, tensor in out_tensors.items():
                        t_out = tensor.detach()
                        if bf16 is not None and getattr(t_out, "dtype", None) == bf16:
                            t_out = t_out.float()
                        results[name] = np.asarray(t_out.cpu().numpy())
                    return results
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, self._torch):
                    raise AppError(
                        "CV_MODEL_003", f"CUDA OOM in TRT infer: {exc}", registry=self._registry
                    ) from exc
                raise AppError(
                    "CV_MODEL_002", f"TRT infer failed: {exc}", registry=self._registry
                ) from exc

    def infer_gpu_tensors(
        self,
        inputs: Mapping[str, Any],
        *,
        reuse_outputs: bool = False,
    ) -> dict[str, Any]:
        """Run multi-input TRT inference directly over already-resident GPU tensors."""
        with self._lock:
            if self._context is None or self._engine is None:
                raise AppError(
                    "CV_MODEL_002", "TrtMultiTensorRunner is closed", registry=self._registry
                )
            if set(inputs.keys()) != set(self._input_names):
                raise AppError(
                    "CV_MODEL_002",
                    f"Input keys {sorted(inputs)} != expected {list(self._input_names)}",
                    registry=self._registry,
                )

            try:
                target_device = (
                    self._torch.device(self._device)
                    if hasattr(self._torch, "device")
                    else self._device
                )
                stream = self._resolve_exec_stream()
                prepared: dict[str, Any] = {}
                profile_items: list[tuple[str, tuple[int, ...]]] = []

                with self._stream_ctx(stream):
                    for name in self._input_names:
                        t_in = inputs[name]
                        target_pt = self._input_dtypes[name]
                        t_device = getattr(t_in, "device", None)
                        need_device_move = t_device is None or (
                            t_device != target_device and str(t_device) != str(self._device)
                        )
                        if need_device_move and hasattr(t_in, "to"):
                            t_in = t_in.to(device=self._device)
                        if getattr(t_in, "dtype", None) != target_pt and hasattr(t_in, "to"):
                            t_in = t_in.to(dtype=target_pt)
                        if hasattr(t_in, "is_contiguous") and not t_in.is_contiguous():
                            t_in = t_in.contiguous()
                        if hasattr(t_in, "record_stream"):
                            t_in.record_stream(stream)
                        shape = tuple(int(d) for d in t_in.shape)
                        prepared[name] = t_in
                        profile_items.append((name, shape))

                    profile_key = tuple(profile_items)
                    graph_entry = self._trt_graphs.get(profile_key)
                    if graph_entry is not None:
                        graph_obj, static_ins, static_outs = graph_entry
                        for name in self._input_names:
                            static_ins[name].copy_(prepared[name], non_blocking=True)
                        graph_obj.replay()
                        if reuse_outputs:
                            stream.synchronize()
                            return dict(static_outs)
                        cloned_outs = {name: t.detach().clone() for name, t in static_outs.items()}
                        stream.synchronize()
                        return cloned_outs

                    for name, shape in profile_key:
                        self._set_input_shape_cached(name, shape)
                        self._context.set_tensor_address(name, int(prepared[name].data_ptr()))

                    out_shapes = self._resolve_out_shapes_locked(profile_key)
                    out_tensors: dict[str, Any] = {}
                    for out_name in self._output_names:
                        out_pt = self._output_dtypes[out_name]
                        out_dev = self._get_or_alloc_output(out_name, out_shapes[out_name], out_pt)
                        out_tensors[out_name] = out_dev
                        self._context.set_tensor_address(out_name, int(out_dev.data_ptr()))

                    ok_exec = self._context.execute_async_v3(int(stream.cuda_stream))
                    if ok_exec is False:
                        raise AppError(
                            "CV_MODEL_002",
                            "TensorRT execute_async_v3 returned False",
                            registry=self._registry,
                        )
                    if reuse_outputs:
                        stream.synchronize()
                        return out_tensors
                    cloned = {
                        name: (t.detach().clone() if hasattr(t, "clone") else t)
                        for name, t in out_tensors.items()
                    }
                    stream.synchronize()
                    return cloned
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, self._torch):
                    raise AppError(
                        "CV_MODEL_003", f"CUDA OOM in TRT infer: {exc}", registry=self._registry
                    ) from exc
                raise AppError(
                    "CV_MODEL_002", f"TRT infer_gpu_tensors failed: {exc}", registry=self._registry
                ) from exc

    def close(self) -> None:
        with self._lock:
            self._output_buffers.clear()
            self._host_in_bufs.clear()
            self._host_out_bufs.clear()
            self._cached_out_shapes.clear()
            self._last_input_shapes.clear()
            self._trt_graphs.clear()
            self._stream = None
            self._context = None
            self._engine = None
            self._runtime = None
            self._trt_logger = None


def create_multi_tensor_runner(
    model_path: Path | str,
    backend: MultiBackendName,
    *,
    device: str = "cuda:0",
    require_cuda: bool = False,
    verify_sha256: bool = True,
    strict_meta: bool = False,
    registry: ErrorRegistry = DEFAULT_ERROR_REGISTRY,
) -> MultiTensorRunner:
    """Create a multi-input/output ONNX or TensorRT runner."""
    if backend == "onnx_cpu":
        return OnnxMultiTensorRunner(
            model_path,
            use_cuda=False,
            require_cuda=require_cuda,
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
            registry=registry,
        )
    if backend == "onnx_cuda":
        return OnnxMultiTensorRunner(
            model_path,
            use_cuda=True,
            require_cuda=require_cuda,
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
            registry=registry,
        )
    if backend in ("trt_fp16", "trt_int8"):
        return TrtMultiTensorRunner(
            model_path,
            backend_name=backend,
            device=device,
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
            registry=registry,
        )
    raise AppError(
        "CV_MODEL_001", f"Unsupported multi-tensor backend: {backend!r}", registry=registry
    )
