"""TensorRT TensorRunner with singleton _TRT_LOGGER, lazy GPU imports, and pinned H2D."""

from __future__ import annotations

import contextlib
import fcntl
import os
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cv_edge_sdk.inference.budget import check_param_budget
from cv_edge_sdk.inference.runner import normalize_tensor_shape, read_sidecar_meta, sha256_file
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.observability.logging import StructuredLogger

_TRT_LOGGER: Any | None = None
_TRT_LOGGER_LOCK = threading.Lock()
_LOGGER = StructuredLogger("trt_runner")


def _is_cuda_oom(exc: BaseException, torch_mod: Any) -> bool:
    """Detect CUDA out-of-memory exceptions across PyTorch and TensorRT layers."""
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def get_trt_logger() -> Any:
    """Return process-lifetime TensorRT logger singleton preventing GC UAF."""
    global _TRT_LOGGER
    with _TRT_LOGGER_LOCK:
        if _TRT_LOGGER is None:
            import tensorrt as trt

            _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        return _TRT_LOGGER


@dataclass(frozen=True, slots=True)
class EngineMeta:
    """Normalized metadata view for a TensorRT plan engine."""

    schema_version: int
    precision: str | None
    trt_version: str | None
    sm_capability: str | None
    onnx_sha256: str | None
    engine_sha256: str | None
    param_count: int | None
    imgsz_hw: tuple[int, int] | None
    input_name: str
    output_names: tuple[str, ...]
    input_shapes: dict[str, tuple[int, ...]] | None
    created_at_iso: str | None


class TrtTensorRunner:
    """CUDA/TensorRT inference runner supporting zero-copy GPU tensors and pinned H2D NMS."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        backend_name: str = "trt_fp16",
        device: str = "cuda:0",
        param_cap: int | None = None,
        verify_sha256: bool = True,
        strict_meta: bool = False,
        use_current_stream: bool = False,
        trt_mod: Any | None = None,
        torch_mod: Any | None = None,
        trt_logger: Any | None = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._path = Path(model_path)
        self._backend_name = backend_name
        self._use_current_stream = bool(use_current_stream)
        self._registry = registry
        if not self._path.is_file():
            raise AppError(
                "CV_MODEL_001",
                f"TensorRT engine not found: {self._path}",
                details={"model_path": str(self._path)},
                registry=registry,
            )

        try:
            if trt_mod is None:
                import tensorrt as trt
            else:
                trt = trt_mod
            if torch_mod is None:
                import torch
            else:
                torch = torch_mod
        except Exception as exc:
            raise AppError(
                "CV_MODEL_002",
                f"CUDA/TensorRT runtime unavailable: {exc}",
                registry=registry,
            ) from exc

        if not torch.cuda.is_available():
            raise AppError(
                "CV_MODEL_002",
                "CUDA device unavailable for TrtTensorRunner",
                registry=registry,
            )

        self._trt = trt
        self._torch = torch
        self._device = torch.device(device) if hasattr(torch, "device") else device

        raw_meta = read_sidecar_meta(self._path)
        if strict_meta and not raw_meta:
            raise AppError(
                "CV_MODEL_001",
                f"Missing required sidecar metadata for {self._path}",
                registry=registry,
            )

        expected_sha = raw_meta.get("engine_sha256")
        if verify_sha256 and isinstance(expected_sha, str) and expected_sha:
            actual_sha = sha256_file(self._path)
            if actual_sha != expected_sha:
                raise AppError(
                    "CV_MODEL_001",
                    f"Engine SHA-256 mismatch for {self._path}",
                    details={"expected": expected_sha, "actual": actual_sha},
                    registry=registry,
                )

        if strict_meta:
            meta_trt = raw_meta.get("trt_version")
            cur_major = str(trt.__version__).split(".", 1)[0]
            if isinstance(meta_trt, str) and meta_trt.split(".", 1)[0] != cur_major:
                raise AppError(
                    "CV_MODEL_001",
                    (
                        f"TensorRT major version mismatch: meta={meta_trt} "
                        f"vs runtime={trt.__version__}"
                    ),
                    registry=registry,
                )
            meta_sm = raw_meta.get("sm_capability")
            try:
                cap = torch.cuda.get_device_capability(self._device)
            except Exception as exc:
                raise AppError(
                    "CV_MODEL_001",
                    f"Failed to query CUDA device capability for {self._device}: {exc}",
                    registry=registry,
                ) from exc
            cur_sm = f"sm_{cap[0]}{cap[1]}"
            cur_sm_dotted = f"{cap[0]}.{cap[1]}"
            if isinstance(meta_sm, str) and meta_sm not in (cur_sm, cur_sm_dotted):
                raise AppError(
                    "CV_MODEL_001",
                    f"SM capability mismatch: meta={meta_sm} vs device={cur_sm}",
                    registry=registry,
                )

        meta_params = raw_meta.get("param_count")
        self._param_count: int | None = int(meta_params) if isinstance(meta_params, int) else None
        if self._param_count is not None:
            check_param_budget(
                self._param_count,
                param_cap=param_cap,
                registry=registry,
            )

        logger = trt_logger if trt_logger is not None else get_trt_logger()
        plan_bytes = self._path.read_bytes()
        try:
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(plan_bytes)
            if engine is None:
                raise AppError(
                    "CV_MODEL_001",
                    f"Failed to deserialize TensorRT engine: {self._path}",
                    registry=registry,
                )
            context = engine.create_execution_context()
            if context is None:
                raise AppError(
                    "CV_MODEL_002",
                    f"Failed to create TensorRT execution context: {self._path}",
                    registry=registry,
                )
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc, torch):
                if hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()
                raise AppError(
                    "CV_MODEL_003",
                    f"CUDA out of memory loading TensorRT engine {self._path}: {exc}",
                    registry=registry,
                ) from exc
            raise AppError(
                "CV_MODEL_002",
                f"Failed to initialize TensorRT runner for {self._path}: {exc}",
                registry=registry,
            ) from exc

        self._runtime = runtime
        self._engine = engine
        self._context = context
        self._lock = threading.Lock()
        cuda_mod: Any = torch.cuda
        self._stream: Any | None = (
            None if self._use_current_stream else cuda_mod.Stream(device=self._device)
        )

        input_names: list[str] = []
        output_names: list[str] = []
        if hasattr(engine, "num_io_tensors"):
            for idx in range(engine.num_io_tensors):
                name = str(engine.get_tensor_name(idx))
                mode = engine.get_tensor_mode(name)
                if mode == trt.TensorIOMode.INPUT:
                    input_names.append(name)
                else:
                    output_names.append(name)
        else:
            raw_in = raw_meta.get("input_name")
            if isinstance(raw_in, str) and raw_in:
                input_names.append(raw_in)
            raw_outs = raw_meta.get("output_names")
            if isinstance(raw_outs, (list, tuple)):
                output_names.extend(str(name) for name in raw_outs)

        if not input_names or not output_names:
            raise AppError(
                "CV_MODEL_002",
                f"Invalid TensorRT I/O tensors in {self._path}",
                registry=registry,
            )

        self._input_name = input_names[0]
        self._output_names = tuple(output_names)
        self._output_name = self._output_names[0]
        if hasattr(engine, "get_tensor_shape"):
            self._input_shape = normalize_tensor_shape(engine.get_tensor_shape(self._input_name))
            self._output_shape = normalize_tensor_shape(engine.get_tensor_shape(self._output_name))
        else:
            raw_shapes_map = raw_meta.get("input_shapes")
            opt_dims = raw_shapes_map.get("opt") if isinstance(raw_shapes_map, dict) else None
            self._input_shape = (
                normalize_tensor_shape(opt_dims) if isinstance(opt_dims, (list, tuple)) else ()
            )
            self._output_shape = ()

        raw_imgsz = raw_meta.get("imgsz_hw")
        if isinstance(raw_imgsz, list) and len(raw_imgsz) == 2:
            self._imgsz_hw: tuple[int, int] | None = (int(raw_imgsz[0]), int(raw_imgsz[1]))
        elif (
            len(self._input_shape) == 4
            and self._input_shape[2] is not None
            and self._input_shape[3] is not None
        ):
            self._imgsz_hw = (self._input_shape[2], self._input_shape[3])
        else:
            self._imgsz_hw = None

        raw_shapes = raw_meta.get("input_shapes")
        parsed_shapes: dict[str, tuple[int, ...]] | None = None
        if isinstance(raw_shapes, dict):
            parsed_shapes = {
                str(k): tuple(-1 if v is None else int(v) for v in vals)
                for k, vals in raw_shapes.items()
                if isinstance(vals, (list, tuple))
            }

        raw_schema = raw_meta.get("schema_version", 1)
        try:
            schema_version = int(float(raw_schema)) if raw_schema is not None else 1
        except (TypeError, ValueError):
            schema_version = 1

        self._meta = EngineMeta(
            schema_version=schema_version,
            precision=raw_meta.get("precision"),
            trt_version=raw_meta.get("trt_version"),
            sm_capability=raw_meta.get("sm_capability"),
            onnx_sha256=raw_meta.get("onnx_sha256"),
            engine_sha256=raw_meta.get("engine_sha256"),
            param_count=self._param_count,
            imgsz_hw=self._imgsz_hw,
            input_name=self._input_name,
            output_names=self._output_names,
            input_shapes=parsed_shapes,
            created_at_iso=raw_meta.get("created_at_iso"),
        )
        self._closed = False
        self._buffers: dict[str, Any] = {}
        self._host_in: Any | None = None
        self._host_out: Any | None = None
        self._host_u8: Any | None = None
        self._gpu_u8: Any | None = None
        self._host_batch_u8: Any | None = None
        self._gpu_batch_u8: Any | None = None
        self._det_select_cache: dict[tuple[Any, ...], tuple[Any, Any | None]] = {}
        self._letterbox_canvas: Any | None = None
        self._letterbox_key: tuple[int, ...] | None = None
        self._last_dynamic_shape: tuple[int, ...] | None = None
        self._cached_out_shapes: dict[tuple[int, ...], tuple[int, ...]] = {}
        self._trt_graphs: dict[tuple[int, ...], tuple[Any, Any, Any]] = {}
        self._trt_graph_bufs: dict[tuple[int, ...], tuple[Any, Any]] = {}
        self._use_cuda_graphs: bool = hasattr(torch.cuda, "CUDAGraph")
        if hasattr(engine, "get_tensor_dtype"):
            self._input_dtype: Any = self._trt_dtype_to_torch(
                torch, trt, engine.get_tensor_dtype(self._input_name)
            )
            self._output_dtype: Any = self._trt_dtype_to_torch(
                torch, trt, engine.get_tensor_dtype(self._output_name)
            )
            self._output_dtypes: dict[str, Any] = {
                name: self._trt_dtype_to_torch(torch, trt, engine.get_tensor_dtype(name))
                for name in self._output_names
            }
        else:
            self._input_dtype = torch.float32
            self._output_dtype = torch.float32
            self._output_dtypes = {name: torch.float32 for name in self._output_names}

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def input_name(self) -> str:
        return self._input_name

    @property
    def output_name(self) -> str:
        return self._output_name

    @property
    def output_names(self) -> tuple[str, ...]:
        return self._output_names

    @property
    def input_shape(self) -> tuple[int | None, ...]:
        return self._input_shape

    @property
    def output_shape(self) -> tuple[int | None, ...]:
        return self._output_shape

    @property
    def param_count(self) -> int | None:
        return self._param_count

    @property
    def imgsz_hw(self) -> tuple[int, int] | None:
        return self._imgsz_hw

    @property
    def meta(self) -> EngineMeta:
        return self._meta

    @staticmethod
    def _trt_dtype_to_torch(torch: Any, trt: Any, dtype: Any) -> Any:
        mapping = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT8: torch.int8,
            trt.DataType.BOOL: torch.bool,
        }
        if hasattr(trt.DataType, "INT64"):
            mapping[trt.DataType.INT64] = torch.int64
        if hasattr(trt.DataType, "UINT8"):
            mapping[trt.DataType.UINT8] = torch.uint8
        return mapping.get(dtype, torch.float32)

    def to_device_tensor(self, array: np.ndarray) -> Any:
        """Copy host NumPy array to a contiguous GPU tensor on this runner's device."""
        torch = self._torch
        arr = np.ascontiguousarray(array, dtype=np.float32)
        return torch.from_numpy(arr).to(device=self._device)

    @staticmethod
    def to_numpy(tensor: Any) -> np.ndarray:
        """Copy GPU tensor back to host float32 NumPy array."""
        return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float32)

    def _run_on_stream(self, tensor: Any, stream: Any) -> dict[str, Any]:
        torch = self._torch
        in_shape = tuple(int(d) for d in tensor.shape)
        self._set_dynamic_input_shape(in_shape, use_cache=True)
        self._context.set_tensor_address(self._input_name, int(tensor.data_ptr()))

        outputs: dict[str, Any] = {}
        for out_name in self._output_names:
            out_shape = tuple(int(d) for d in self._context.get_tensor_shape(out_name))
            out_dtype = self._output_dtypes.get(out_name, self._output_dtype)
            out_buf = self._buffers.get(out_name)
            if out_buf is None or tuple(out_buf.shape) != out_shape or out_buf.dtype != out_dtype:
                out_buf = torch.empty(out_shape, dtype=out_dtype, device=self._device)
                self._buffers[out_name] = out_buf
            self._context.set_tensor_address(out_name, int(out_buf.data_ptr()))
            outputs[out_name] = out_buf

        ok = self._context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        if not ok:
            raise AppError(
                "CV_MODEL_002",
                f"TensorRT execute_async_v3 failed for {self._path}",
                registry=self._registry,
            )
        cloned = {k: (v.detach().clone() if hasattr(v, "clone") else v) for k, v in outputs.items()}
        stream.synchronize()
        return cloned

    def infer_gpu_tensors(self, input_tensor: Any) -> dict[str, Any]:
        """Execute TensorRT inference directly on GPU tensors with zero D2H copy."""
        torch = self._torch
        try:
            tensor = input_tensor
            tensor_device = getattr(tensor, "device", None)
            if tensor_device is None or tensor_device != self._device:
                tensor = tensor.to(device=self._device)
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()

            caller_stream = torch.cuda.current_stream(self._device)
            target_dtype = self._input_dtype
            if self._use_current_stream or self._stream is None:
                with self._lock:
                    self._ensure_open()
                    if tensor.dtype != target_dtype:
                        tensor = tensor.to(dtype=target_dtype)
                    if hasattr(tensor, "record_stream"):
                        tensor.record_stream(caller_stream)
                    return self._run_on_stream(tensor, caller_stream)

            with self._lock:
                self._ensure_open()
                with torch.cuda.stream(self._stream):
                    if caller_stream != self._stream:
                        self._stream.wait_stream(caller_stream)
                    if tensor.dtype != target_dtype:
                        tensor = tensor.to(dtype=target_dtype)
                    if hasattr(tensor, "record_stream"):
                        tensor.record_stream(self._stream)
                    return self._run_on_stream(tensor, self._stream)
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc, torch):
                with self._lock:
                    self._release_gpu_buffers()
                if hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()
                raise AppError(
                    "CV_MODEL_003",
                    f"CUDA out of memory during TensorRT inference: {exc}",
                    registry=self._registry,
                ) from exc
            raise

    def infer(self, batch: np.ndarray, *, check_finite: bool = True) -> np.ndarray:
        arr = np.ascontiguousarray(batch, dtype=np.float32)
        if check_finite and not np.isfinite(arr).all():
            raise AppError(
                "CV_MODEL_002",
                "Non-finite values in TensorRT inference batch",
                registry=self._registry,
            )
        torch = self._torch
        if not hasattr(torch, "Tensor"):
            pinned = torch.from_numpy(arr).pin_memory()
            gpu_in = pinned.to(device=self._device, non_blocking=True)
            outputs = self.infer_gpu_tensors(gpu_in)
            return np.asarray(
                outputs[self._output_name].detach().float().cpu().numpy(), dtype=np.float32
            )
        with self._lock:
            self._ensure_open()
            try:
                exec_stream = (
                    torch.cuda.current_stream(self._device)
                    if (self._use_current_stream or self._stream is None)
                    else self._stream
                )
                with torch.cuda.stream(exec_stream):
                    if self._host_in is None or tuple(self._host_in.shape) != arr.shape:
                        self._host_in = torch.empty(arr.shape, dtype=torch.float32, pin_memory=True)
                    np.copyto(self._host_in.numpy(), arr)
                    gpu_in = self._host_in.to(
                        device=self._device, dtype=self._input_dtype, non_blocking=True
                    )
                    if hasattr(gpu_in, "record_stream"):
                        gpu_in.record_stream(exec_stream)
                    out_buf = self._exec_cuda_tensor_locked(gpu_in, exec_stream)
                    out_shape = tuple(int(d) for d in out_buf.shape)
                    if self._host_out is None or tuple(self._host_out.shape) != out_shape:
                        self._host_out = torch.empty(
                            out_shape, dtype=torch.float32, pin_memory=True
                        )
                    out_src = (
                        out_buf
                        if out_buf.dtype == torch.float32
                        else out_buf.to(dtype=torch.float32)
                    )
                    self._host_out.copy_(out_src, non_blocking=True)
                    exec_stream.synchronize()
                    return np.array(self._host_out.numpy(), dtype=np.float32, copy=True)
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, torch):
                    self._release_gpu_buffers()
                    if hasattr(torch.cuda, "empty_cache"):
                        torch.cuda.empty_cache()
                    raise AppError(
                        "CV_MODEL_003",
                        f"CUDA out of memory during TensorRT inference: {exc}",
                        registry=self._registry,
                    ) from exc
                raise AppError(
                    "CV_MODEL_002",
                    f"TensorRT inference error: {exc}",
                    registry=self._registry,
                ) from exc

    def warmup(self, iters: int = 2) -> None:
        """Run dummy forward passes to warm up CUDA kernels and engine allocator."""
        shape = [d if d is not None else 1 for d in self._input_shape]
        if len(shape) == 4 and self._imgsz_hw is not None:
            shape[2], shape[3] = self._imgsz_hw
        dummy = self._torch.zeros(tuple(shape), dtype=self._torch.float32, device=self._device)
        for _ in range(max(1, iters)):
            self.infer_gpu_tensors(dummy)

    def _ensure_open(self) -> None:
        if self._closed or self._context is None:
            raise AppError(
                "CV_MODEL_002",
                "TrtTensorRunner is closed",
                details={"engine_path": str(self._path)},
                registry=self._registry,
            )

    def _set_dynamic_input_shape(
        self, in_shape: tuple[int, ...], *, use_cache: bool = False
    ) -> None:
        if any(d is None for d in self._input_shape) and (
            not use_cache or self._last_dynamic_shape != in_shape
        ):
            ok = self._context.set_input_shape(self._input_name, in_shape)
            if ok is False:
                raise AppError(
                    "CV_MODEL_002",
                    f"TensorRT set_input_shape failed for {self._input_name}={in_shape}",
                    registry=self._registry,
                )
            self._last_dynamic_shape = in_shape

    def _release_gpu_buffers(self) -> None:
        self._buffers.clear()
        self._host_in = None
        self._host_out = None
        self._host_u8 = None
        self._gpu_u8 = None
        self._host_batch_u8 = None
        self._gpu_batch_u8 = None
        self._det_select_cache.clear()
        self._letterbox_canvas = None
        self._letterbox_key = None
        self._cached_out_shapes.clear()
        self._trt_graphs.clear()
        self._trt_graph_bufs.clear()

    def close(self) -> None:
        """Release TensorRT engine/context and cached CUDA buffers idempotently."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._release_gpu_buffers()
            self._context = None
            self._engine = None
            self._runtime = None
            if hasattr(self._torch, "cuda") and hasattr(self._torch.cuda, "empty_cache"):
                self._torch.cuda.empty_cache()

    def _prepare_cuda_tensor(self, tensor_cuda: Any) -> tuple[Any, tuple[int, ...]]:
        if not bool(getattr(tensor_cuda, "is_cuda", False)):
            raise AppError(
                "CV_MODEL_002",
                "infer_cuda_tensor requires a CUDA tensor",
                registry=self._registry,
            )
        t_in = tensor_cuda
        if getattr(t_in, "device", self._device) != self._device:
            t_in = t_in.to(device=self._device)
        if not t_in.is_contiguous():
            t_in = t_in.contiguous()
        if t_in.dtype != self._input_dtype:
            t_in = t_in.to(dtype=self._input_dtype)
        in_shape = tuple(int(d) for d in t_in.shape)
        for idx, exp in enumerate(self._input_shape):
            if exp is not None and (idx >= len(in_shape) or in_shape[idx] != exp):
                raise AppError(
                    "CV_MODEL_002",
                    f"Input shape {in_shape} mismatches TRT engine shape {self._input_shape}",
                    registry=self._registry,
                )
        return t_in, in_shape

    def _exec_cuda_tensor_locked(self, t_in: Any, exec_stream: Any) -> Any:
        torch = self._torch
        in_shape = tuple(int(d) for d in t_in.shape)
        self._set_dynamic_input_shape(in_shape, use_cache=True)
        out_shape = self._cached_out_shapes.get(in_shape)
        if out_shape is None:
            out_shape = tuple(int(d) for d in self._context.get_tensor_shape(self._output_name))
            self._cached_out_shapes[in_shape] = out_shape
        out_buf = self._buffers.get(self._output_name)
        if (
            out_buf is None
            or tuple(out_buf.shape) != out_shape
            or out_buf.dtype != self._output_dtype
        ):
            self._buffers.pop(self._output_name, None)
            out_buf = torch.empty(out_shape, dtype=self._output_dtype, device=self._device)
            self._buffers[self._output_name] = out_buf

        self._context.set_tensor_address(self._input_name, int(t_in.data_ptr()))
        self._context.set_tensor_address(self._output_name, int(out_buf.data_ptr()))
        ok = self._context.execute_async_v3(stream_handle=int(exec_stream.cuda_stream))
        if not ok:
            raise AppError(
                "CV_MODEL_002",
                f"TensorRT execute_async_v3 failed for {self._path}",
                registry=self._registry,
            )
        return out_buf

    def infer_cuda_tensor_gpu(
        self,
        tensor_cuda: Any,
        *,
        ready_event: Any | None = None,
    ) -> Any:
        """Run TensorRT on CUDA tensor leaving output GPU-resident without host sync."""
        t_in, _ = self._prepare_cuda_tensor(tensor_cuda)
        torch = self._torch
        with self._lock:
            self._ensure_open()
            try:
                caller_stream = torch.cuda.current_stream(self._device)
                exec_stream = (
                    caller_stream
                    if (self._use_current_stream or self._stream is None)
                    else self._stream
                )
                with torch.cuda.stream(exec_stream):
                    if ready_event is not None:
                        exec_stream.wait_event(ready_event)
                    if exec_stream != caller_stream:
                        exec_stream.wait_stream(caller_stream)
                    if hasattr(t_in, "record_stream"):
                        t_in.record_stream(exec_stream)
                    out_buf = self._exec_cuda_tensor_locked(t_in, exec_stream)
                    out_res = out_buf.detach().clone()
                    if exec_stream != caller_stream:
                        caller_stream.wait_stream(exec_stream)
                        if hasattr(out_res, "record_stream"):
                            out_res.record_stream(caller_stream)
                    return out_res
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, torch):
                    self._release_gpu_buffers()
                    if hasattr(torch.cuda, "empty_cache"):
                        torch.cuda.empty_cache()
                    raise AppError(
                        "CV_MODEL_003",
                        f"CUDA out of memory during TensorRT inference: {exc}",
                        registry=self._registry,
                    ) from exc
                raise AppError(
                    "CV_MODEL_002",
                    f"TensorRT CUDA tensor GPU inference error: {exc}",
                    registry=self._registry,
                ) from exc

    def infer_cuda_tensor(
        self,
        tensor_cuda: Any,
        *,
        ready_event: Any | None = None,
    ) -> np.ndarray:
        """Run TensorRT directly on a contiguous CUDA tensor already formatted as engine input."""
        t_in, _ = self._prepare_cuda_tensor(tensor_cuda)
        torch = self._torch
        with self._lock:
            self._ensure_open()
            try:
                caller_stream = torch.cuda.current_stream(self._device)
                exec_stream = (
                    caller_stream
                    if (self._use_current_stream or self._stream is None)
                    else self._stream
                )
                with torch.cuda.stream(exec_stream):
                    if ready_event is not None:
                        exec_stream.wait_event(ready_event)
                    if exec_stream != caller_stream:
                        exec_stream.wait_stream(caller_stream)
                    if hasattr(t_in, "record_stream"):
                        t_in.record_stream(exec_stream)
                    out_buf = self._exec_cuda_tensor_locked(t_in, exec_stream)
                    out_shape = tuple(int(d) for d in out_buf.shape)
                    out_src = (
                        out_buf.detach()
                        if self._output_dtype == torch.float32
                        else out_buf.detach().to(dtype=torch.float32)
                    )
                    if hasattr(torch, "Tensor"):
                        if self._host_out is None or tuple(self._host_out.shape) != out_shape:
                            self._host_out = torch.empty(
                                out_shape, dtype=torch.float32, pin_memory=True
                            )
                        self._host_out.copy_(out_src, non_blocking=True)
                        exec_stream.synchronize()
                        return np.array(self._host_out.numpy(), dtype=np.float32, copy=True)
                    exec_stream.synchronize()
                    return np.asarray(out_src.cpu().numpy(), dtype=np.float32)
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, torch):
                    self._release_gpu_buffers()
                    if hasattr(torch.cuda, "empty_cache"):
                        torch.cuda.empty_cache()
                    raise AppError(
                        "CV_MODEL_003",
                        f"CUDA out of memory during TensorRT inference: {exc}",
                        registry=self._registry,
                    ) from exc
                raise AppError(
                    "CV_MODEL_002",
                    f"TensorRT CUDA tensor inference error: {exc}",
                    registry=self._registry,
                ) from exc

    def warmup_cuda_graphs(
        self,
        batch_sizes: Sequence[int],
        *,
        imgsz_hw: tuple[int, int] | None = None,
    ) -> None:
        """Capture TRT CUDA graphs single-threaded at startup before worker threads run."""
        if (
            not self._use_cuda_graphs
            or not batch_sizes
            or self._use_current_stream
            or self._stream is None
        ):
            return
        torch = self._torch
        with self._lock:
            self._ensure_open()
            h_opt = self._input_shape[2] if len(self._input_shape) >= 4 else None
            w_opt = self._input_shape[3] if len(self._input_shape) >= 4 else None
            resolved_hw = imgsz_hw or self._imgsz_hw
            if resolved_hw is not None:
                target_h, target_w = int(resolved_hw[0]), int(resolved_hw[1])
            elif h_opt is not None and w_opt is not None:
                target_h, target_w = int(h_opt), int(w_opt)
            else:
                try:
                    opt_shape = self._engine.get_tensor_profile_shape(self._input_name, 0)[1]
                    target_h, target_w = int(opt_shape[2]), int(opt_shape[3])
                except Exception:
                    return
            if h_opt is not None and int(h_opt) != target_h:
                return
            if w_opt is not None and int(w_opt) != target_w:
                return

            static_b = self._input_shape[0] if self._input_shape else None
            if static_b is not None:
                max_b = int(static_b)
            else:
                try:
                    max_b = int(self._engine.get_tensor_profile_shape(self._input_name, 0)[2][0])
                except Exception:
                    max_b = max(int(b) for b in batch_sizes if int(b) > 0)

            valid_bs = sorted({int(b) for b in batch_sizes if 0 < int(b) <= max_b})
            if not valid_bs:
                return
            if static_b is not None:
                valid_bs = [b for b in valid_bs if b == int(static_b)]
                if not valid_bs:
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
                    for b in valid_bs:
                        in_shape = (b, 3, target_h, target_w)
                        if in_shape in self._trt_graphs:
                            continue
                        try:
                            with torch.cuda.stream(exec_stream):
                                self._set_dynamic_input_shape(in_shape, use_cache=True)
                                out_shape = self._cached_out_shapes.get(in_shape)
                                if out_shape is None:
                                    out_shape = tuple(
                                        int(d)
                                        for d in self._context.get_tensor_shape(self._output_name)
                                    )
                                    self._cached_out_shapes[in_shape] = out_shape
                                buf_pair = self._trt_graph_bufs.get(in_shape)
                                if (
                                    buf_pair is None
                                    or tuple(buf_pair[0].shape) != in_shape
                                    or buf_pair[0].dtype != self._input_dtype
                                    or tuple(buf_pair[1].shape) != out_shape
                                    or buf_pair[1].dtype != self._output_dtype
                                ):
                                    in_buf = torch.zeros(
                                        in_shape, dtype=self._input_dtype, device=self._device
                                    )
                                    out_buf = torch.empty(
                                        out_shape, dtype=self._output_dtype, device=self._device
                                    )
                                    self._trt_graph_bufs[in_shape] = (in_buf, out_buf)
                                else:
                                    in_buf, out_buf = buf_pair

                                self._context.set_tensor_address(
                                    self._input_name, int(in_buf.data_ptr())
                                )
                                self._context.set_tensor_address(
                                    self._output_name, int(out_buf.data_ptr())
                                )
                                for _ in range(2):
                                    if not self._context.execute_async_v3(
                                        stream_handle=int(exec_stream.cuda_stream)
                                    ):
                                        raise RuntimeError(
                                            "TRT warmup execute_async_v3 returned False"
                                        )
                                exec_stream.synchronize()

                                g = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(
                                    g,
                                    stream=exec_stream,
                                    capture_error_mode="thread_local",
                                ):
                                    self._context.set_tensor_address(
                                        self._input_name, int(in_buf.data_ptr())
                                    )
                                    self._context.set_tensor_address(
                                        self._output_name, int(out_buf.data_ptr())
                                    )
                                    if not self._context.execute_async_v3(
                                        stream_handle=int(exec_stream.cuda_stream)
                                    ):
                                        raise RuntimeError("TRT CUDAGraph capture returned False")
                                self._trt_graphs[in_shape] = (g, in_buf, out_buf)
                        except Exception as exc:
                            _LOGGER.warning(
                                "trt_cuda_graph_disabled",
                                context={"in_shape": str(in_shape), "error": str(exc)},
                            )
                            self._trt_graphs.pop(in_shape, None)
                            self._use_cuda_graphs = False
                            with contextlib.suppress(Exception):
                                torch.cuda.synchronize(self._device)
                            break
                finally:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def _get_det_select_tensors(
        self,
        class_indices: Sequence[int] | None,
        remap_class_ids: bool,
        device: Any,
    ) -> tuple[Any | None, Any | None]:
        selected = tuple(int(c) for c in class_indices) if class_indices is not None else None
        key = (selected, bool(remap_class_ids), str(device))
        cached = self._det_select_cache.get(key)
        if cached is not None:
            return cached
        torch = self._torch
        if selected is None:
            res = (None, None)
        else:
            sel_t = torch.tensor(list(selected), dtype=torch.int64, device=device)
            remap_lut = None
            if remap_class_ids and selected and min(selected) >= 0:
                max_id = max(selected)
                lut = torch.full((max_id + 1,), -1, dtype=torch.int64, device=device)
                for pos, cid in enumerate(selected):
                    lut[cid] = pos
                remap_lut = lut
            res = (sel_t, remap_lut)
        self._det_select_cache[key] = res
        return res

    @staticmethod
    def _empty_det_batch(n_batch: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return [
            (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
            for _ in range(n_batch)
        ]

    @staticmethod
    def _unletterbox_and_pack(
        boxes_np: np.ndarray,
        confs_np: np.ndarray,
        cls_np: np.ndarray,
        info: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if boxes_np.shape[0] > 0:
            if info.scale != 1.0 or info.pad_x != 0.0 or info.pad_y != 0.0:
                inv_sc = 1.0 / float(info.scale)
                boxes_np[:, [0, 2]] = (boxes_np[:, [0, 2]] - float(info.pad_x)) * inv_sc
                boxes_np[:, [1, 3]] = (boxes_np[:, [1, 3]] - float(info.pad_y)) * inv_sc
            boxes_np[:, [0, 2]] = np.clip(boxes_np[:, [0, 2]], 0.0, float(info.src_hw[1]))
            boxes_np[:, [1, 3]] = np.clip(boxes_np[:, [1, 3]], 0.0, float(info.src_hw[0]))
        return boxes_np, confs_np, cls_np

    def _decode_det_batch(
        self,
        raw: Any,
        *,
        infos: Sequence[Any],
        conf_thres: float,
        iou_thres: float,
        max_det: int,
        agnostic_nms: bool,
        class_indices: Sequence[int] | None,
        remap_class_ids: bool,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Vectorized single-sync cross-batch GPU NMS + unletterbox decode."""
        n_batch = len(infos)
        if n_batch == 0:
            return []
        torch = self._torch
        from torchvision.ops import batched_nms

        if raw.ndim == 2:
            raw = raw.unsqueeze(0)
        if raw.ndim != 3 or raw.shape[0] < n_batch or raw.shape[1] == 0 or raw.shape[2] == 0:
            return self._empty_det_batch(n_batch)
        raw = raw[:n_batch].float()

        selected_tensor, remap_lut = self._get_det_select_tensors(
            class_indices, remap_class_ids, raw.device
        )

        # End-to-end NMS head: (B, N, 6) = [x1, y1, x2, y2, conf, cls]
        if raw.shape[2] == 6 and raw.shape[1] != 6:
            e2e_mask = raw[:, :, 4] >= conf_thres
            b_idx, a_idx = torch.nonzero(e2e_mask, as_tuple=True)
            if b_idx.numel() == 0:
                return self._empty_det_batch(n_batch)
            sel = raw[b_idx, a_idx]
            boxes = sel[:, :4]
            confs_f = sel[:, 4]
            cls_f = sel[:, 5].to(torch.int64)
            if selected_tensor is not None:
                if remap_lut is not None:
                    in_bounds = (cls_f >= 0) & (cls_f < remap_lut.numel())
                    safe_idx = cls_f.clamp(0, remap_lut.numel() - 1)
                    mapped = torch.where(in_bounds, remap_lut[safe_idx], torch.full_like(cls_f, -1))
                    keep_cls = mapped >= 0
                    cls_f = mapped[keep_cls]
                else:
                    keep_cls = torch.isin(cls_f, selected_tensor)
                    cls_f = cls_f[keep_cls]
                b_idx = b_idx[keep_cls]
                boxes = boxes[keep_cls]
                confs_f = confs_f[keep_cls]
                if b_idx.numel() == 0:
                    return self._empty_det_batch(n_batch)
            packed_gpu = torch.cat(
                [
                    b_idx.to(dtype=torch.float32).unsqueeze(1),
                    boxes,
                    confs_f.unsqueeze(1),
                    cls_f.to(dtype=torch.float32).unsqueeze(1),
                ],
                dim=1,
            )
            packed_cpu = packed_gpu.detach().cpu().numpy()
            b_col = packed_cpu[:, 0].astype(np.int64)
            out_e2e: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for b_i, info in enumerate(infos):
                rows = packed_cpu[b_col == b_i]
                if len(rows) == 0:
                    out_e2e.append(
                        (
                            np.zeros((0, 4), dtype=np.float32),
                            np.zeros((0,), dtype=np.float32),
                            np.zeros((0,), dtype=np.int64),
                        )
                    )
                    continue
                if len(rows) > 1:
                    order = np.argsort(-rows[:, 5], kind="mergesort")[:max_det]
                    rows = rows[order]
                else:
                    rows = rows[:max_det]
                out_e2e.append(
                    self._unletterbox_and_pack(
                        np.ascontiguousarray(rows[:, 1:5], dtype=np.float32),
                        rows[:, 5].astype(np.float32, copy=True),
                        rows[:, 6].astype(np.int64),
                        info,
                    )
                )
            return out_e2e

        # Standard YOLO head: normalize (B, 4+C, N) -> (B, N, 4+C)
        if (raw.shape[2] < 5 and raw.shape[1] >= 5) or (raw.shape[1] < raw.shape[2]):
            preds = raw.transpose(1, 2)
        else:
            preds = raw
        if preds.shape[2] < 5:
            return self._empty_det_batch(n_batch)

        cls_scores = preds[:, :, 4:]
        num_classes = int(cls_scores.shape[2])
        if selected_tensor is not None:
            if not class_indices:
                return self._empty_det_batch(n_batch)
            sub = cls_scores[:, :, selected_tensor]
            confs, local_cls = torch.max(sub, dim=2)
            cids = local_cls if remap_class_ids else selected_tensor[local_cls]
            max_sel = max((int(c) for c in class_indices), default=0) + 1
            class_stride = max(num_classes, max_sel, 16)
        else:
            confs, cids = torch.max(cls_scores, dim=2)
            class_stride = max(num_classes, 16)

        b_idx, a_idx = torch.nonzero(confs >= conf_thres, as_tuple=True)
        if b_idx.numel() == 0:
            return self._empty_det_batch(n_batch)

        sel_boxes = preds[b_idx, a_idx, :4]
        sel_confs = confs[b_idx, a_idx]
        sel_cids = cids[b_idx, a_idx]

        cx = sel_boxes[:, 0]
        cy = sel_boxes[:, 1]
        hw = 0.5 * sel_boxes[:, 2]
        hh = 0.5 * sel_boxes[:, 3]
        xyxy_lb = torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], dim=1)
        nms_keys = b_idx if agnostic_nms else (b_idx * class_stride + sel_cids)
        keep_nms = batched_nms(xyxy_lb, sel_confs, nms_keys, float(iou_thres))

        packed_gpu = torch.cat(
            [
                b_idx[keep_nms].to(dtype=torch.float32).unsqueeze(1),
                xyxy_lb[keep_nms],
                sel_confs[keep_nms].unsqueeze(1),
                sel_cids[keep_nms].to(dtype=torch.float32).unsqueeze(1),
            ],
            dim=1,
        )
        packed_cpu = packed_gpu.detach().cpu().numpy()

        out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        b_col = packed_cpu[:, 0].astype(np.int64)
        for b_i, info in enumerate(infos):
            rows = packed_cpu[b_col == b_i]
            if len(rows) > max_det:
                rows = rows[:max_det]
            if len(rows) == 0:
                out.append(
                    (
                        np.zeros((0, 4), dtype=np.float32),
                        np.zeros((0,), dtype=np.float32),
                        np.zeros((0,), dtype=np.int64),
                    )
                )
                continue
            out.append(
                self._unletterbox_and_pack(
                    np.ascontiguousarray(rows[:, 1:5], dtype=np.float32),
                    rows[:, 5].astype(np.float32, copy=True),
                    rows[:, 6].astype(np.int64),
                    info,
                )
            )
        return out

    def infer_batch_cuda_rgb_letterbox(
        self,
        frames_cuda: Sequence[Any],
        *,
        imgsz_hw: tuple[int, int] | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        agnostic_nms: bool = False,
        class_indices: Sequence[int] | None = None,
        remap_class_ids: bool = False,
        pad_value: int = 114,
        ready_event: Any | None = None,
        nv12_full_range: bool | Sequence[bool] = False,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """True zero-copy GPU batched letterbox/inference from CUDA NV12 or RGB tensors.

        ``nv12_full_range`` marks full-range (JPEG-range) NV12 inputs: one bool for all frames
        or one per frame (``ZeroCopyNvdecMultiSource.full_range_by_cam``). Default is limited.
        """
        n_frames = len(frames_cuda)
        if n_frames == 0:
            return []
        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided when TensorRT input shape is dynamic",
                registry=self._registry,
            )
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
        in_shape = (n_frames, 3, target_h, target_w)
        if (
            self._input_shape
            and self._input_shape[0] is not None
            and self._input_shape[0] != n_frames
        ):
            raise AppError(
                "CV_MODEL_002",
                f"Batch {n_frames} mismatches static TRT batch {self._input_shape}",
                registry=self._registry,
            )

        from cv_edge_sdk.inference._preprocess import LetterboxInfo

        torch = self._torch
        nv12_tensors: list[Any] = []
        chw_tensors: list[Any] = []
        infos: list[LetterboxInfo] = []
        new_dims: list[tuple[int, int, int, int]] = []
        hw_list: list[tuple[int, int]] = []
        all_nv12 = all(tensor.ndim == 2 for tensor in frames_cuda)

        for tensor in frames_cuda:
            if tensor.ndim == 2:
                total_h = int(tensor.shape[0])
                orig_w = int(tensor.shape[1])
                if (total_h * 2) % 3 != 0:
                    raise AppError(
                        "CV_MODEL_002",
                        f"Expected 2D NV12 CUDA tensor (H*3//2, W), got {tuple(tensor.shape)}",
                        registry=self._registry,
                    )
                orig_h = (total_h * 2) // 3
                nv12_tensors.append(tensor)
            elif tensor.ndim == 3:
                if tensor.shape[0] == 3:
                    t_chw = tensor
                    orig_h, orig_w = int(tensor.shape[1]), int(tensor.shape[2])
                elif tensor.shape[2] == 3:
                    t_chw = tensor.permute(2, 0, 1)
                    orig_h, orig_w = int(tensor.shape[0]), int(tensor.shape[1])
                else:
                    raise AppError(
                        "CV_MODEL_002",
                        f"Expected CHW/HWC CUDA tensor, got {tuple(tensor.shape)}",
                        registry=self._registry,
                    )
                chw_tensors.append(t_chw)
            else:
                raise AppError(
                    "CV_MODEL_002",
                    f"Expected 2D NV12 or 3D RGB CUDA tensor, got shape {tuple(tensor.shape)}",
                    registry=self._registry,
                )

            scale = min(target_h / orig_h, target_w / orig_w)
            new_unpad_w = round(orig_w * scale)
            new_unpad_h = round(orig_h * scale)
            left = round(((target_w - new_unpad_w) / 2.0) - 0.1)
            top = round(((target_h - new_unpad_h) / 2.0) - 0.1)
            hw_list.append((orig_h, orig_w))
            new_dims.append((new_unpad_w, new_unpad_h, left, top))
            infos.append(
                LetterboxInfo(
                    scale=scale,
                    pad_x=float(left),
                    pad_y=float(top),
                    src_hw=(orig_h, orig_w),
                    dst_hw=(target_h, target_w),
                )
            )

        with self._lock:
            self._ensure_open()
            try:
                caller_stream = torch.cuda.current_stream(self._device)
                exec_stream = (
                    caller_stream
                    if (self._use_current_stream or self._stream is None)
                    else self._stream
                )
                with torch.cuda.stream(exec_stream):
                    if ready_event is not None:
                        exec_stream.wait_event(ready_event)
                    if exec_stream != caller_stream:
                        exec_stream.wait_stream(caller_stream)

                    norm_frames: list[Any] = []
                    for tensor in frames_cuda:
                        t_dev = (
                            tensor
                            if getattr(tensor, "device", self._device) == self._device
                            else tensor.to(device=self._device)
                        )
                        if hasattr(t_dev, "record_stream"):
                            t_dev.record_stream(exec_stream)
                        norm_frames.append(t_dev)
                    if isinstance(nv12_full_range, bool):
                        per_frame_full = [nv12_full_range] * len(norm_frames)
                    else:
                        per_frame_full = [bool(f) for f in nv12_full_range]
                        if len(per_frame_full) != len(norm_frames):
                            raise ValueError(
                                f"nv12_full_range has {len(per_frame_full)} flags for "
                                f"{len(norm_frames)} frames"
                            )
                    batch_full = False
                    if all_nv12:
                        from cv_edge_sdk.inference.nv12_triton import nv12_unify_range

                        nv12_tensors, batch_full = nv12_unify_range(norm_frames, per_frame_full)
                    elif nv12_tensors:
                        from cv_edge_sdk.inference.nv12_triton import nv12_to_rgb_chw

                        chw_tensors = [
                            nv12_to_rgb_chw(t, scale=1.0, dtype=torch.uint8, full_range=fl)
                            if t.ndim == 2
                            else (t if t.shape[0] == 3 else t.permute(2, 0, 1))
                            for t, fl in zip(norm_frames, per_frame_full, strict=True)
                        ]
                    else:
                        chw_tensors = [
                            t if t.shape[0] == 3 else t.permute(2, 0, 1) for t in norm_frames
                        ]

                    self._set_dynamic_input_shape(in_shape, use_cache=True)
                    out_shape = self._cached_out_shapes.get(in_shape)
                    if out_shape is None:
                        out_shape = tuple(
                            int(d) for d in self._context.get_tensor_shape(self._output_name)
                        )
                        self._cached_out_shapes[in_shape] = out_shape

                    all_same_hw = all(hw == hw_list[0] for hw in hw_list)
                    exact_match = (
                        all_same_hw
                        and new_dims[0][0] == target_w
                        and new_dims[0][1] == target_h
                        and hw_list[0] == (target_h, target_w)
                        and new_dims[0][2] == 0
                        and new_dims[0][3] == 0
                    )

                    graph_entry = self._trt_graphs.get(in_shape)
                    if graph_entry is not None:
                        _, trt_in, out_buf = graph_entry
                    elif exact_match:
                        buf_pair = self._trt_graph_bufs.get(in_shape)
                        if (
                            buf_pair is None
                            or tuple(buf_pair[0].shape) != in_shape
                            or buf_pair[0].dtype != self._input_dtype
                            or tuple(buf_pair[1].shape) != out_shape
                            or buf_pair[1].dtype != self._output_dtype
                        ):
                            in_buf = torch.empty(
                                in_shape, dtype=self._input_dtype, device=self._device
                            )
                            out_buf = torch.empty(
                                out_shape, dtype=self._output_dtype, device=self._device
                            )
                            self._trt_graph_bufs[in_shape] = (in_buf, out_buf)
                        else:
                            in_buf, out_buf = buf_pair
                        trt_in = in_buf
                    else:
                        trt_in = None
                        cached_out = self._buffers.get(self._output_name)
                        if (
                            cached_out is None
                            or tuple(cached_out.shape) != out_shape
                            or cached_out.dtype != self._output_dtype
                        ):
                            self._buffers.pop(self._output_name, None)
                            out_buf = torch.empty(
                                out_shape, dtype=self._output_dtype, device=self._device
                            )
                            self._buffers[self._output_name] = out_buf
                        else:
                            out_buf = cached_out

                    if exact_match:
                        if all_nv12:
                            from cv_edge_sdk.inference.nv12_triton import nv12_batch_to_rgb_scaled

                            nv12_batch_to_rgb_scaled(
                                nv12_tensors, trt_in, scale=1.0 / 255.0, full_range=batch_full
                            )
                        else:
                            stacked = torch.stack(chw_tensors, dim=0)
                            trt_in.copy_(stacked)
                            trt_in.mul_(1.0 / 255.0)
                        self._letterbox_key = None
                    elif all_nv12:
                        from cv_edge_sdk.inference.nv12_triton import nv12_batch_letterbox_chw

                        if trt_in is None:
                            if (
                                self._letterbox_canvas is None
                                or tuple(self._letterbox_canvas.shape) != in_shape
                                or self._letterbox_canvas.dtype != self._input_dtype
                            ):
                                self._letterbox_canvas = torch.empty(
                                    in_shape, dtype=self._input_dtype, device=self._device
                                )
                            trt_in = self._letterbox_canvas
                        nv12_batch_letterbox_chw(
                            nv12_tensors,
                            target_h,
                            target_w,
                            out=trt_in,
                            pad_value=float(pad_value),
                            scale=1.0 / 255.0,
                            dtype=self._input_dtype,
                            full_range=batch_full,
                        )
                        self._letterbox_key = None
                    else:
                        all_same = all(nd == new_dims[0] for nd in new_dims)
                        key = (
                            n_frames,
                            target_h,
                            target_w,
                            new_dims[0][0],
                            new_dims[0][1],
                            new_dims[0][2],
                            new_dims[0][3],
                            int(pad_value),
                            1 if trt_in is not None else 0,
                        )
                        if trt_in is None:
                            if (
                                self._letterbox_canvas is None
                                or tuple(self._letterbox_canvas.shape) != in_shape
                                or not all_same
                                or self._letterbox_key != key
                            ):
                                self._letterbox_canvas = torch.full(
                                    in_shape,
                                    float(pad_value) / 255.0,
                                    dtype=self._input_dtype,
                                    device=self._device,
                                )
                                self._letterbox_key = key if all_same else None
                            trt_in = self._letterbox_canvas
                        elif self._letterbox_key != key or not all_same:
                            trt_in.fill_(float(pad_value) / 255.0)
                            self._letterbox_key = key if all_same else None

                        if all_same_hw:
                            nw, nh, left, top = new_dims[0]
                            batch_f = torch.stack(chw_tensors, dim=0).to(dtype=self._input_dtype)
                            batch_f.mul_(1.0 / 255.0)
                            if (hw_list[0][0], hw_list[0][1]) != (nh, nw):
                                import torch.nn.functional as f_mod

                                batch_f = f_mod.interpolate(
                                    batch_f.float(),
                                    size=(nh, nw),
                                    mode="bilinear",
                                    align_corners=False,
                                ).to(dtype=self._input_dtype)
                            trt_in[:, :, top : top + nh, left : left + nw] = batch_f
                        else:
                            for b_i, (t_chw, (oh, ow), (nw, nh, left, top)) in enumerate(
                                zip(chw_tensors, hw_list, new_dims, strict=True)
                            ):
                                tf = t_chw.to(dtype=self._input_dtype) * (1.0 / 255.0)
                                if (oh, ow) != (nh, nw):
                                    import torch.nn.functional as f_mod

                                    tf = (
                                        f_mod.interpolate(
                                            tf.unsqueeze(0).float(),
                                            size=(nh, nw),
                                            mode="bilinear",
                                            align_corners=False,
                                        )
                                        .squeeze(0)
                                        .to(dtype=self._input_dtype)
                                    )
                                trt_in[b_i, :, top : top + nh, left : left + nw] = tf

                    if graph_entry is not None:
                        graph_entry[0].replay()
                    else:
                        self._context.set_tensor_address(self._input_name, int(trt_in.data_ptr()))
                        self._context.set_tensor_address(self._output_name, int(out_buf.data_ptr()))
                        ok = self._context.execute_async_v3(
                            stream_handle=int(exec_stream.cuda_stream)
                        )
                        if not ok:
                            raise AppError(
                                "CV_MODEL_002",
                                f"TensorRT execute_async_v3 failed for {self._path}",
                                registry=self._registry,
                            )

                    out_decoded = self._decode_det_batch(
                        out_buf,
                        infos=infos,
                        conf_thres=conf_thres,
                        iou_thres=iou_thres,
                        max_det=max_det,
                        agnostic_nms=agnostic_nms,
                        class_indices=class_indices,
                        remap_class_ids=remap_class_ids,
                    )
                    exec_stream.synchronize()
                    return out_decoded
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, torch):
                    self._release_gpu_buffers()
                    if hasattr(torch.cuda, "empty_cache"):
                        torch.cuda.empty_cache()
                    raise AppError(
                        "CV_MODEL_003",
                        f"CUDA out of memory during TensorRT inference: {exc}",
                        registry=self._registry,
                    ) from exc
                raise AppError(
                    "CV_MODEL_002",
                    f"TensorRT zero-copy CUDA inference error: {exc}",
                    registry=self._registry,
                ) from exc

    def infer_bgr_raw_letterbox(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz_hw: tuple[int, int] | None = None,
        pad_value: int = 114,
    ) -> tuple[np.ndarray, float, float, float]:
        """Letterbox single BGR frame on GPU and return (raw_output_np, scale, left, top)."""
        import cv2

        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided when TensorRT input shape is dynamic",
                registry=self._registry,
            )
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
        orig_h, orig_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        scale = min(target_h / orig_h, target_w / orig_w)
        nw = round(orig_w * scale)
        nh = round(orig_h * scale)
        left = round(((target_w - nw) / 2.0) - 0.1)
        top = round(((target_h - nh) / 2.0) - 0.1)
        resized = (
            cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            if (orig_w, orig_h) != (nw, nh)
            else frame_bgr
        )
        torch = self._torch
        with self._lock:
            self._ensure_open()
            try:
                exec_stream = (
                    torch.cuda.current_stream(self._device)
                    if (self._use_current_stream or self._stream is None)
                    else self._stream
                )
                with torch.cuda.stream(exec_stream):
                    in_shape = (1, 3, target_h, target_w)
                    self._set_dynamic_input_shape(in_shape, use_cache=True)
                    key = (1, target_h, target_w, nw, nh, left, top, int(pad_value), 0)
                    if (
                        self._letterbox_canvas is None
                        or tuple(self._letterbox_canvas.shape) != in_shape
                        or self._letterbox_key != key
                    ):
                        self._letterbox_canvas = torch.full(
                            in_shape,
                            float(pad_value) / 255.0,
                            dtype=self._input_dtype,
                            device=self._device,
                        )
                        self._letterbox_key = key

                    u8_shape = (nh, nw, 3)
                    if self._host_u8 is None or tuple(self._host_u8.shape) != u8_shape:
                        self._host_u8 = torch.empty(u8_shape, dtype=torch.uint8, pin_memory=True)
                        self._gpu_u8 = torch.empty(u8_shape, dtype=torch.uint8, device=self._device)
                    assert self._gpu_u8 is not None
                    np.copyto(self._host_u8.numpy(), np.ascontiguousarray(resized, dtype=np.uint8))
                    self._gpu_u8.copy_(self._host_u8, non_blocking=True)
                    roi = (
                        self._gpu_u8.flip(-1)
                        .permute(2, 0, 1)
                        .to(dtype=self._input_dtype)
                        .mul_(1.0 / 255.0)
                    )
                    self._letterbox_canvas[0, :, top : top + nh, left : left + nw] = roi

                    out_buf = self._exec_cuda_tensor_locked(self._letterbox_canvas, exec_stream)
                    out_shape = tuple(int(d) for d in out_buf.shape)
                    if self._host_out is None or tuple(self._host_out.shape) != out_shape:
                        self._host_out = torch.empty(
                            out_shape, dtype=torch.float32, pin_memory=True
                        )
                    out_src = (
                        out_buf
                        if out_buf.dtype == torch.float32
                        else out_buf.to(dtype=torch.float32)
                    )
                    self._host_out.copy_(out_src, non_blocking=True)
                    exec_stream.synchronize()
                    return (
                        np.array(self._host_out.numpy(), dtype=np.float32, copy=True),
                        scale,
                        float(left),
                        float(top),
                    )
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, torch):
                    self._release_gpu_buffers()
                    if hasattr(torch.cuda, "empty_cache"):
                        torch.cuda.empty_cache()
                    raise AppError(
                        "CV_MODEL_003",
                        f"CUDA out of memory during TensorRT inference: {exc}",
                        registry=self._registry,
                    ) from exc
                raise AppError(
                    "CV_MODEL_002",
                    f"TensorRT BGR letterbox inference error: {exc}",
                    registry=self._registry,
                ) from exc

    def infer_bgr_letterbox(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz_hw: tuple[int, int] | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        agnostic_nms: bool = False,
        class_indices: Sequence[int] | None = None,
        remap_class_ids: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        results = self.infer_batch_bgr_letterbox(
            [frame_bgr],
            imgsz_hw=imgsz_hw,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            class_indices=class_indices,
            remap_class_ids=remap_class_ids,
        )
        return results[0]

    def infer_batch_bgr_letterbox(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        imgsz_hw: tuple[int, int] | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        agnostic_nms: bool = False,
        class_indices: Sequence[int] | None = None,
        remap_class_ids: bool = False,
        pad_value: int = 114,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Run batched pooled pinned H2D + GPU letterbox + single-sync GPU batched_nms."""
        n_frames = len(frames_bgr)
        if n_frames == 0:
            return []
        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided when TensorRT input shape is dynamic",
                registry=self._registry,
            )
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
        in_shape = (n_frames, 3, target_h, target_w)
        if (
            self._input_shape
            and self._input_shape[0] is not None
            and int(self._input_shape[0]) != n_frames
        ):
            raise AppError(
                "CV_MODEL_002",
                f"Batch {n_frames} mismatches static TRT batch {self._input_shape}",
                registry=self._registry,
            )

        import cv2

        from cv_edge_sdk.inference._preprocess import LetterboxInfo

        resized_list: list[np.ndarray] = []
        dims: list[tuple[int, int, int, int]] = []
        infos: list[LetterboxInfo] = []
        for frame in frames_bgr:
            orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])
            scale = min(target_h / orig_h, target_w / orig_w)
            nw = round(orig_w * scale)
            nh = round(orig_h * scale)
            left = round(((target_w - nw) / 2.0) - 0.1)
            top = round(((target_h - nh) / 2.0) - 0.1)
            res = (
                cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                if (orig_w, orig_h) != (nw, nh)
                else frame
            )
            resized_list.append(np.ascontiguousarray(res, dtype=np.uint8))
            dims.append((nw, nh, left, top))
            infos.append(
                LetterboxInfo(
                    scale=scale,
                    pad_x=float(left),
                    pad_y=float(top),
                    src_hw=(orig_h, orig_w),
                    dst_hw=(target_h, target_w),
                )
            )

        torch = self._torch
        with self._lock:
            self._ensure_open()
            try:
                exec_stream = (
                    torch.cuda.current_stream(self._device)
                    if (self._use_current_stream or self._stream is None)
                    else self._stream
                )
                with torch.cuda.stream(exec_stream):
                    self._set_dynamic_input_shape(in_shape, use_cache=True)
                    out_shape = self._cached_out_shapes.get(in_shape)
                    if out_shape is None:
                        out_shape = tuple(
                            int(d) for d in self._context.get_tensor_shape(self._output_name)
                        )
                        self._cached_out_shapes[in_shape] = out_shape

                    graph_entry = self._trt_graphs.get(in_shape)
                    if graph_entry is not None:
                        _, trt_in, out_buf = graph_entry
                    else:
                        trt_in = None
                        cached_out = self._buffers.get(self._output_name)
                        if (
                            cached_out is None
                            or tuple(cached_out.shape) != out_shape
                            or cached_out.dtype != self._output_dtype
                        ):
                            self._buffers.pop(self._output_name, None)
                            out_buf = torch.empty(
                                out_shape, dtype=self._output_dtype, device=self._device
                            )
                            self._buffers[self._output_name] = out_buf
                        else:
                            out_buf = cached_out

                    all_same = all(d == dims[0] for d in dims)
                    key = (
                        n_frames,
                        target_h,
                        target_w,
                        dims[0][0],
                        dims[0][1],
                        dims[0][2],
                        dims[0][3],
                        int(pad_value),
                        1 if trt_in is not None else 0,
                    )
                    if trt_in is None:
                        if (
                            self._letterbox_canvas is None
                            or tuple(self._letterbox_canvas.shape) != in_shape
                            or not all_same
                            or self._letterbox_key != key
                        ):
                            self._letterbox_canvas = torch.full(
                                in_shape,
                                float(pad_value) / 255.0,
                                dtype=self._input_dtype,
                                device=self._device,
                            )
                            self._letterbox_key = key if all_same else None
                        trt_in = self._letterbox_canvas
                    elif self._letterbox_key != key or not all_same:
                        trt_in.fill_(float(pad_value) / 255.0)
                        self._letterbox_key = key if all_same else None

                    if all_same:
                        nw, nh, left, top = dims[0]
                        b_shape = (n_frames, nh, nw, 3)
                        if (
                            self._host_batch_u8 is None
                            or tuple(self._host_batch_u8.shape) != b_shape
                        ):
                            self._host_batch_u8 = torch.empty(
                                b_shape, dtype=torch.uint8, pin_memory=True
                            )
                            self._gpu_batch_u8 = torch.empty(
                                b_shape, dtype=torch.uint8, device=self._device
                            )
                        assert self._gpu_batch_u8 is not None
                        host_np = self._host_batch_u8.numpy()
                        for b_i, res_arr in enumerate(resized_list):
                            host_np[b_i] = res_arr
                        self._gpu_batch_u8.copy_(self._host_batch_u8, non_blocking=True)
                        roi_b = (
                            self._gpu_batch_u8.flip(-1)
                            .permute(0, 3, 1, 2)
                            .to(dtype=self._input_dtype)
                            .mul_(1.0 / 255.0)
                        )
                        trt_in[:, :, top : top + nh, left : left + nw] = roi_b
                    else:
                        for b_i, (res_arr, (nw, nh, left, top)) in enumerate(
                            zip(resized_list, dims, strict=True)
                        ):
                            u8_shape = (nh, nw, 3)
                            if self._host_u8 is None or tuple(self._host_u8.shape) != u8_shape:
                                self._host_u8 = torch.empty(
                                    u8_shape, dtype=torch.uint8, pin_memory=True
                                )
                                self._gpu_u8 = torch.empty(
                                    u8_shape, dtype=torch.uint8, device=self._device
                                )
                            assert self._gpu_u8 is not None
                            np.copyto(self._host_u8.numpy(), res_arr)
                            self._gpu_u8.copy_(self._host_u8, non_blocking=False)
                            roi = (
                                self._gpu_u8.flip(-1)
                                .permute(2, 0, 1)
                                .to(dtype=self._input_dtype)
                                .mul_(1.0 / 255.0)
                            )
                            trt_in[b_i, :, top : top + nh, left : left + nw] = roi

                    if graph_entry is not None:
                        graph_entry[0].replay()
                    else:
                        self._context.set_tensor_address(self._input_name, int(trt_in.data_ptr()))
                        self._context.set_tensor_address(self._output_name, int(out_buf.data_ptr()))
                        ok = self._context.execute_async_v3(
                            stream_handle=int(exec_stream.cuda_stream)
                        )
                        if not ok:
                            raise AppError(
                                "CV_MODEL_002",
                                f"TensorRT execute_async_v3 failed for {self._path}",
                                registry=self._registry,
                            )

                    out_decoded = self._decode_det_batch(
                        out_buf,
                        infos=infos,
                        conf_thres=conf_thres,
                        iou_thres=iou_thres,
                        max_det=max_det,
                        agnostic_nms=agnostic_nms,
                        class_indices=class_indices,
                        remap_class_ids=remap_class_ids,
                    )
                    exec_stream.synchronize()
                    return out_decoded
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc, torch):
                    self._release_gpu_buffers()
                    if hasattr(torch.cuda, "empty_cache"):
                        torch.cuda.empty_cache()
                    raise AppError(
                        "CV_MODEL_003",
                        f"CUDA out of memory during TensorRT inference: {exc}",
                        registry=self._registry,
                    ) from exc
                raise AppError(
                    "CV_MODEL_002",
                    f"TensorRT batched BGR inference error: {exc}",
                    registry=self._registry,
                ) from exc
