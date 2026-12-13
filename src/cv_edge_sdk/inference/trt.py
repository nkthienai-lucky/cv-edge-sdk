"""TensorRT TensorRunner with singleton _TRT_LOGGER, lazy GPU imports, and pinned H2D."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cv_edge_sdk.inference.budget import check_param_budget
from cv_edge_sdk.inference.runner import normalize_tensor_shape, read_sidecar_meta, sha256_file
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry

_TRT_LOGGER: Any | None = None
_TRT_LOGGER_LOCK = threading.Lock()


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
                str(k): tuple(int(v) for v in vals)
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
        trt = self._trt
        ok_shape = self._context.set_input_shape(self._input_name, tuple(tensor.shape))
        if ok_shape is False:
            raise ValueError(
                f"Failed to set input shape {tuple(tensor.shape)} on tensor {self._input_name!r}"
            )
        self._context.set_tensor_address(self._input_name, int(tensor.data_ptr()))

        outputs: dict[str, Any] = {}
        for out_name in self._output_names:
            out_shape = tuple(int(d) for d in self._context.get_tensor_shape(out_name))
            out_dtype = self._trt_dtype_to_torch(
                torch, trt, self._engine.get_tensor_dtype(out_name)
            )
            out_buf = torch.empty(out_shape, dtype=out_dtype, device=self._device)
            self._context.set_tensor_address(out_name, int(out_buf.data_ptr()))
            outputs[out_name] = out_buf

        ok = self._context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        if not ok:
            raise AppError(
                "CV_MODEL_002",
                f"TensorRT execute_async_v3 failed for {self._path}",
                registry=self._registry,
            )
        stream.synchronize()
        return outputs

    def infer_gpu_tensors(self, input_tensor: Any) -> dict[str, Any]:
        """Execute TensorRT inference directly on GPU tensors with zero D2H copy."""
        torch = self._torch
        trt = self._trt
        try:
            tensor = input_tensor
            tensor_device = getattr(tensor, "device", None)
            if tensor_device is None or tensor_device != self._device:
                tensor = tensor.to(device=self._device)
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()

            target_dtype = self._trt_dtype_to_torch(
                torch, trt, self._engine.get_tensor_dtype(self._input_name)
            )
            if tensor.dtype != target_dtype:
                tensor = tensor.to(dtype=target_dtype)

            caller_stream = torch.cuda.current_stream(self._device)
            if self._use_current_stream or self._stream is None:
                with self._lock:
                    return self._run_on_stream(tensor, caller_stream)

            with self._lock, torch.cuda.stream(self._stream):
                if caller_stream != self._stream:
                    self._stream.wait_stream(caller_stream)
                return self._run_on_stream(tensor, self._stream)
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc, torch):
                if hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()
                raise AppError(
                    "CV_MODEL_003",
                    f"CUDA out of memory during TensorRT inference: {exc}",
                    registry=self._registry,
                ) from exc
            raise

    def infer(self, batch: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(batch, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise AppError(
                "CV_MODEL_002",
                "Non-finite values in TensorRT inference batch",
                registry=self._registry,
            )
        torch = self._torch
        pinned = torch.from_numpy(arr).pin_memory()
        gpu_in = pinned.to(device=self._device, non_blocking=True)
        outputs = self.infer_gpu_tensors(gpu_in)
        return np.asarray(
            outputs[self._output_name].detach().float().cpu().numpy(), dtype=np.float32
        )

    def warmup(self, iters: int = 2) -> None:
        """Run dummy forward passes to warm up CUDA kernels and engine allocator."""
        shape = [d if d is not None else 1 for d in self._input_shape]
        if len(shape) == 4 and self._imgsz_hw is not None:
            shape[2], shape[3] = self._imgsz_hw
        dummy = self._torch.zeros(tuple(shape), dtype=self._torch.float32, device=self._device)
        for _ in range(max(1, iters)):
            self.infer_gpu_tensors(dummy)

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
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Run batched pinned H2D + GPU preprocess + GPU batched_nms over BGR frames."""
        if not frames_bgr:
            return []
        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided when TensorRT input shape is dynamic",
                registry=self._registry,
            )

        torch = self._torch
        from torchvision.ops import batched_nms

        from cv_edge_sdk.inference._preprocess import LetterboxInfo, letterbox_bgr

        padded_list: list[np.ndarray] = []
        infos: list[LetterboxInfo] = []
        for frame in frames_bgr:
            padded, info = letterbox_bgr(frame, target_hw)
            padded_list.append(padded)
            infos.append(info)

        host_u8 = np.ascontiguousarray(np.stack(padded_list, axis=0), dtype=np.uint8)
        pinned_u8 = torch.from_numpy(host_u8).pin_memory()
        gpu_u8 = pinned_u8.to(device=self._device, non_blocking=True)
        # NHWC BGR u8 -> NCHW RGB f32 / 255.0
        gpu_rgb = gpu_u8[..., [2, 1, 0]].permute(0, 3, 1, 2).contiguous().to(torch.float32)
        gpu_rgb.mul_(1.0 / 255.0)

        raw = self.infer_gpu_tensors(gpu_rgb)[self._output_name].float()
        if raw.ndim == 2:
            raw = raw.unsqueeze(0)

        out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        selected = list(class_indices) if class_indices is not None else None
        selected_tensor = (
            torch.tensor(selected, dtype=torch.int64, device=self._device)
            if selected is not None
            else None
        )

        for b_idx, info in enumerate(infos):
            pred = raw[b_idx]
            if pred.shape[1] == 6 and pred.shape[0] != 6:
                e2e_mask = pred[:, 4] >= conf_thres
                filtered = pred[e2e_mask]
                if filtered.shape[0] == 0:
                    out.append(
                        (
                            np.zeros((0, 4), dtype=np.float32),
                            np.zeros((0,), dtype=np.float32),
                            np.zeros((0,), dtype=np.int64),
                        )
                    )
                    continue
                boxes = filtered[:, :4]
                confs_f = filtered[:, 4]
                cls_f = filtered[:, 5].to(torch.int64)
                if selected_tensor is not None:
                    keep_cls = torch.isin(cls_f, selected_tensor)
                    boxes = boxes[keep_cls]
                    confs_f = confs_f[keep_cls]
                    cls_f = cls_f[keep_cls]
                    if remap_class_ids:
                        idx_map = {int(c): pos for pos, c in enumerate(selected or [])}
                        cls_f = torch.tensor(
                            [idx_map[int(c)] for c in cls_f.tolist()],
                            dtype=torch.int64,
                            device=self._device,
                        )
                order = torch.argsort(confs_f, descending=True)[:max_det]
                boxes_np = boxes[order].detach().cpu().numpy().astype(np.float32)
                confs_np = confs_f[order].detach().cpu().numpy().astype(np.float32)
                cls_np = cls_f[order].detach().cpu().numpy().astype(np.int64)
                if boxes_np.shape[0] > 0:
                    boxes_np[:, [0, 2]] = np.clip(
                        (boxes_np[:, [0, 2]] - info.pad_x) / info.scale, 0.0, float(info.src_hw[1])
                    )
                    boxes_np[:, [1, 3]] = np.clip(
                        (boxes_np[:, [1, 3]] - info.pad_y) / info.scale, 0.0, float(info.src_hw[0])
                    )
                out.append((boxes_np, confs_np, cls_np))
                continue

            if (pred.shape[1] < 5 and pred.shape[0] >= 5) or (pred.shape[0] < pred.shape[1]):
                pred = pred.T

            xywh = pred[:, :4]
            cls_scores = pred[:, 4:]
            if selected_tensor is not None:
                sub = cls_scores[:, selected_tensor]
                confs, local_cls = torch.max(sub, dim=1)
                cls_ids = local_cls if remap_class_ids else selected_tensor[local_cls]
            else:
                confs, cls_ids = torch.max(cls_scores, dim=1)

            mask = confs >= conf_thres
            if not bool(mask.any().item()):
                out.append(
                    (
                        np.zeros((0, 4), dtype=np.float32),
                        np.zeros((0,), dtype=np.float32),
                        np.zeros((0,), dtype=np.int64),
                    )
                )
                continue

            xywh_f = xywh[mask]
            confs_f = confs[mask]
            cls_f = cls_ids[mask]

            cx, cy, bw, bh = xywh_f[:, 0], xywh_f[:, 1], xywh_f[:, 2], xywh_f[:, 3]
            boxes = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=1)
            nms_cls = torch.zeros_like(cls_f) if agnostic_nms else cls_f
            keep = batched_nms(boxes, confs_f, nms_cls, iou_thres)[:max_det]

            boxes_np = boxes[keep].detach().cpu().numpy().astype(np.float32)
            confs_np = confs_f[keep].detach().cpu().numpy().astype(np.float32)
            cls_np = cls_f[keep].detach().cpu().numpy().astype(np.int64)

            boxes_np[:, [0, 2]] = np.clip(
                (boxes_np[:, [0, 2]] - info.pad_x) / info.scale, 0.0, float(info.src_hw[1])
            )
            boxes_np[:, [1, 3]] = np.clip(
                (boxes_np[:, [1, 3]] - info.pad_y) / info.scale, 0.0, float(info.src_hw[0])
            )
            out.append((boxes_np, confs_np, cls_np))

        return out
