"""ONNX Runtime TensorRunner (CPU and CUDA Execution Providers)."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cv_edge_sdk.inference._preprocess import decode_yolo_outputs, letterbox_to_nchw_f32
from cv_edge_sdk.inference.budget import check_param_budget, count_onnx_params
from cv_edge_sdk.inference.runner import normalize_tensor_shape, read_sidecar_meta
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


class OnnxTensorRunner:
    """Inference runner backed by onnxruntime.InferenceSession."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        use_cuda: bool = False,
        require_cuda: bool = False,
        param_cap: int | None = None,
        max_onnx_mb: float | None = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._path = Path(model_path)
        self._registry = registry
        if not self._path.is_file():
            raise AppError(
                "CV_MODEL_001",
                f"ONNX model not found: {self._path}",
                details={"model_path": str(self._path)},
                registry=registry,
            )

        meta = read_sidecar_meta(self._path)
        meta_params = meta.get("param_count")
        self._param_count: int | None = (
            int(meta_params)
            if isinstance(meta_params, int)
            else count_onnx_params(self._path, registry=registry)
        )
        if self._param_count is not None:
            check_param_budget(
                self._param_count,
                self._path,
                param_cap=param_cap,
                max_onnx_mb=max_onnx_mb,
                registry=registry,
            )

        try:
            import onnxruntime as ort

            if use_cuda and hasattr(ort, "preload_dlls"):
                with contextlib.suppress(Exception):
                    ort.preload_dlls()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if use_cuda
                else ["CPUExecutionProvider"]
            )
            self._session: Any = ort.InferenceSession(str(self._path), providers=providers)
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                "CV_MODEL_002",
                f"Failed to create ONNX Runtime session for {self._path}: {exc}",
                details={"model_path": str(self._path)},
                registry=registry,
            ) from exc

        active_providers = list(self._session.get_providers())
        if require_cuda and "CUDAExecutionProvider" not in active_providers:
            raise AppError(
                "CV_MODEL_002",
                f"CUDAExecutionProvider unavailable; active providers={active_providers}",
                details={"providers": active_providers},
                registry=registry,
            )

        self._backend_name = (
            "onnx_cuda"
            if (use_cuda and "CUDAExecutionProvider" in active_providers)
            else "onnx_cpu"
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise AppError(
                "CV_MODEL_002",
                f"Invalid ONNX model I/O count for {self._path}",
                registry=registry,
            )

        self._input_name = str(inputs[0].name)
        self._output_names = tuple(str(o.name) for o in outputs)
        self._output_name = self._output_names[0]
        self._input_shape = normalize_tensor_shape(inputs[0].shape)
        self._output_shape = normalize_tensor_shape(outputs[0].shape)

        raw_imgsz = meta.get("imgsz_hw")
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

    def infer(self, batch: np.ndarray) -> np.ndarray:
        arr = np.asarray(batch, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise AppError(
                "CV_MODEL_002",
                "Non-finite values in ONNX inference batch",
                registry=self._registry,
            )
        try:
            outputs = self._session.run([self._output_name], {self._input_name: arr})
            return np.asarray(outputs[0], dtype=np.float32)
        except Exception as exc:
            raise AppError(
                "CV_MODEL_002",
                f"ONNX inference failed: {exc}",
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
        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided when model input shape is dynamic",
                registry=self._registry,
            )
        blob, info = letterbox_to_nchw_f32(frame_bgr, target_hw)
        raw = self.infer(blob)
        return decode_yolo_outputs(
            raw,
            info,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            class_indices=class_indices,
            remap_class_ids=remap_class_ids,
        )
