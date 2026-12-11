"""OpenVINO TensorRunner with isolated per-cache_dir Core and optional PrePostProcessor."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cv_edge_sdk.inference._preprocess import decode_yolo_outputs, letterbox_bgr
from cv_edge_sdk.inference.budget import check_param_budget, count_onnx_params
from cv_edge_sdk.inference.runner import normalize_tensor_shape, read_sidecar_meta
from cv_edge_sdk.observability.errors import AppError, ErrorRegistry

_OV_CORES: dict[str, Any] = {}
_OV_CORES_LOCK = threading.Lock()

OvInferencePrecision = Literal["f32", "bf16", "f16"]


def _get_ov_core(ov: Any, cache_dir: Path | str | None) -> Any:
    key = str(Path(cache_dir).resolve()) if cache_dir is not None else "__default__"
    with _OV_CORES_LOCK:
        core = _OV_CORES.get(key)
        if core is None:
            core = ov.Core()
            if cache_dir is not None:
                resolved = Path(cache_dir).resolve()
                resolved.mkdir(parents=True, exist_ok=True)
                core.set_property({"CACHE_DIR": str(resolved)})
            _OV_CORES[key] = core
        return core


class OpenVinoTensorRunner:
    """OpenVINO CPU TensorRunner supporting float32 NCHW and u8 NHWC PrePostProcessor."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        cache_dir: Path | str | None = None,
        param_cap: int | None = None,
        max_onnx_mb: float | None = None,
        inference_precision: OvInferencePrecision | None = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        """Compile `model_path` for the OpenVINO CPU plugin.

        `inference_precision` maps to OpenVINO's `INFERENCE_PRECISION_HINT`. When None, the
        plugin default applies: bf16 on x86 CPUs with AVX512-BF16/AMX, f16 on ARM, f32
        elsewhere; pass "f32" where bit-level parity with an fp32 reference is required.
        """
        self._path = Path(model_path)
        self._registry = registry
        self._cache_dir = cache_dir
        self._compile_config: dict[str, str] = (
            {"INFERENCE_PRECISION_HINT": inference_precision}
            if inference_precision is not None
            else {}
        )
        if not self._path.is_file():
            raise AppError(
                "CV_MODEL_001",
                f"OpenVINO model not found: {self._path}",
                details={"model_path": str(self._path)},
                registry=registry,
            )

        meta = read_sidecar_meta(self._path)
        meta_params = meta.get("param_count")
        self._param_count: int | None = int(meta_params) if isinstance(meta_params, int) else None
        if self._param_count is None and self._path.suffix.lower() == ".onnx":
            self._param_count = count_onnx_params(self._path, registry=registry)
        if self._param_count is not None:
            check_param_budget(
                self._param_count,
                self._path if self._path.suffix.lower() == ".onnx" else None,
                param_cap=param_cap,
                max_onnx_mb=max_onnx_mb,
                registry=registry,
            )

        try:
            import openvino as ov

            self._ov = ov
            self._core = _get_ov_core(ov, cache_dir)
            self._model = self._core.read_model(str(self._path))
            self._compiled = self._core.compile_model(self._model, "CPU", self._compile_config)
            self._infer_request = self._compiled.create_infer_request()
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                "CV_MODEL_002",
                f"Failed to compile OpenVINO model {self._path}: {exc}",
                details={"model_path": str(self._path)},
                registry=registry,
            ) from exc

        self._lock = threading.Lock()
        self._ppp_requests: dict[tuple[int, int], Any] = {}

        inputs = self._compiled.inputs
        outputs = self._compiled.outputs
        if not inputs or not outputs:
            raise AppError(
                "CV_MODEL_002",
                f"Invalid OpenVINO I/O count for {self._path}",
                registry=registry,
            )

        self._input_name = str(inputs[0].any_name)
        self._output_names = tuple(str(o.any_name) for o in outputs)
        self._output_name = self._output_names[0]
        self._input_shape = normalize_tensor_shape(inputs[0].partial_shape)
        self._output_shape = normalize_tensor_shape(outputs[0].partial_shape)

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
        return "openvino_cpu"

    @property
    def inference_precision(self) -> str:
        """Effective CPU inference precision of the compiled model (e.g. "f32", "bf16")."""
        return str(self._compiled.get_property("INFERENCE_PRECISION_HINT").get_type_name())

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
        arr = np.ascontiguousarray(batch, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise AppError(
                "CV_MODEL_002",
                "Non-finite values in OpenVINO inference batch",
                registry=self._registry,
            )
        try:
            with self._lock:
                results = self._infer_request.infer({self._input_name: arr})
                out_tensor = next(iter(results.values()))
                return np.asarray(out_tensor, dtype=np.float32).copy()
        except Exception as exc:
            raise AppError(
                "CV_MODEL_002",
                f"OpenVINO inference failed: {exc}",
                registry=self._registry,
            ) from exc

    def _get_ppp_request(self, imgsz_hw: tuple[int, int]) -> Any:
        req = self._ppp_requests.get(imgsz_hw)
        if req is not None:
            return req

        ov = self._ov
        ppp = ov.preprocess.PrePostProcessor(self._model)
        inp = ppp.input()
        inp.tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(
            ov.preprocess.ColorFormat.BGR
        ).set_shape([1, imgsz_hw[0], imgsz_hw[1], 3])
        inp.preprocess().convert_color(ov.preprocess.ColorFormat.RGB).convert_element_type(
            ov.Type.f32
        ).scale(255.0)
        inp.model().set_layout(ov.Layout("NCHW"))

        ppp_model = ppp.build()
        compiled_ppp = self._core.compile_model(ppp_model, "CPU", self._compile_config)
        req = compiled_ppp.create_infer_request()
        self._ppp_requests[imgsz_hw] = req
        return req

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
        padded_bgr, info = letterbox_bgr(frame_bgr, target_hw)
        nhwc_u8 = np.ascontiguousarray(padded_bgr[np.newaxis, ...], dtype=np.uint8)
        with self._lock:
            req = self._get_ppp_request(target_hw)
            results = req.infer({0: nhwc_u8})
            raw = np.asarray(next(iter(results.values())), dtype=np.float32).copy()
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
