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
OvPerformanceHint = Literal["LATENCY", "THROUGHPUT"]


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
    """OpenVINO TensorRunner supporting float32 NCHW, u8 BGR NHWC, NV12 PPP, and AsyncInferQueue."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "CPU",
        cache_dir: Path | str | None = None,
        param_cap: int | None = None,
        max_onnx_mb: float | None = None,
        inference_precision: OvInferencePrecision | None = None,
        performance_hint: OvPerformanceHint | None = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        """Compile `model_path` for the requested OpenVINO device (default `"CPU"`).

        `inference_precision` maps to OpenVINO's `INFERENCE_PRECISION_HINT`. When None, the
        plugin default applies: bf16 on x86 CPUs with AVX512-BF16/AMX, f16 on ARM, f32
        elsewhere; pass "f32" where bit-level parity with an fp32 reference is required.
        """
        self._path = Path(model_path)
        self._device_name = str(device).strip() or "CPU"
        self._registry = registry
        self._cache_dir = cache_dir
        self._compile_config: dict[str, str] = {}
        if inference_precision is not None:
            self._compile_config["INFERENCE_PRECISION_HINT"] = inference_precision
        if performance_hint is not None:
            self._compile_config["PERFORMANCE_HINT"] = performance_hint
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
            self._compiled = self._core.compile_model(
                self._model, self._device_name, self._compile_config
            )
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
        self._nv12_ppp_requests: dict[tuple[int, int], Any] = {}
        self._ppp_compiled: dict[tuple[str, int, int], Any] = {}
        self._ppp_queues: dict[tuple[str, int, int], Any] = {}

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
        return (
            "openvino_cpu"
            if self._device_name.upper() == "CPU"
            else f"openvino_{self._device_name.lower()}"
        )

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def inference_precision(self) -> str:
        """Effective inference precision of the compiled model (e.g. "f32", "bf16")."""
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

    def infer(self, batch: np.ndarray, *, check_finite: bool = True) -> np.ndarray:
        arr = np.ascontiguousarray(batch, dtype=np.float32)
        if check_finite and not np.isfinite(arr).all():
            raise AppError(
                "CV_MODEL_002",
                "Non-finite values in OpenVINO inference batch",
                registry=self._registry,
            )
        try:
            ov_tensor = self._ov.Tensor(arr, shared_memory=True)
            with self._lock:
                self._infer_request.set_input_tensor(ov_tensor)
                self._infer_request.infer()
                out_tensor = self._infer_request.get_output_tensor(0).data
                return np.asarray(out_tensor, dtype=np.float32).copy()
        except Exception as exc:
            raise AppError(
                "CV_MODEL_002",
                f"OpenVINO inference failed: {exc}",
                registry=self._registry,
            ) from exc

    def _get_ppp_compiled(
        self,
        imgsz_hw: tuple[int, int],
        *,
        color_fmt: Literal["BGR", "NV12_SINGLE_PLANE"] = "BGR",
    ) -> Any:
        key = (color_fmt, int(imgsz_hw[0]), int(imgsz_hw[1]))
        compiled = self._ppp_compiled.get(key)
        if compiled is not None:
            return compiled

        ov = self._ov
        model_for_ppp = self._model.clone() if hasattr(self._model, "clone") else self._model
        ppp = ov.preprocess.PrePostProcessor(model_for_ppp)
        inp = ppp.input()
        if color_fmt == "NV12_SINGLE_PLANE":
            h, w = int(imgsz_hw[0]), int(imgsz_hw[1])
            inp.tensor().set_color_format(
                ov.preprocess.ColorFormat.NV12_SINGLE_PLANE
            ).set_element_type(ov.Type.u8).set_spatial_static_shape(h, w)
            inp.preprocess().convert_color(ov.preprocess.ColorFormat.RGB).convert_element_type(
                ov.Type.f32
            ).scale(255.0)
        else:
            inp.tensor().set_element_type(ov.Type.u8).set_layout(
                ov.Layout("NHWC")
            ).set_color_format(ov.preprocess.ColorFormat.BGR).set_shape(
                [1, imgsz_hw[0], imgsz_hw[1], 3]
            )
            inp.preprocess().convert_color(ov.preprocess.ColorFormat.RGB).convert_element_type(
                ov.Type.f32
            ).scale(255.0)
        inp.model().set_layout(ov.Layout("NCHW"))

        ppp_model = ppp.build()
        compiled = self._core.compile_model(ppp_model, self._device_name, self._compile_config)
        self._ppp_compiled[key] = compiled
        return compiled

    def _get_ppp_request(
        self,
        imgsz_hw: tuple[int, int],
        *,
        color_fmt: Literal["BGR", "NV12_SINGLE_PLANE"] = "BGR",
    ) -> Any:
        hw_key = (int(imgsz_hw[0]), int(imgsz_hw[1]))
        cache = self._nv12_ppp_requests if color_fmt == "NV12_SINGLE_PLANE" else self._ppp_requests
        req = cache.get(hw_key)
        if req is not None:
            return req
        compiled = self._get_ppp_compiled(hw_key, color_fmt=color_fmt)
        req = compiled.create_infer_request()
        cache[hw_key] = req
        return req

    def _get_ppp_async_queue(
        self,
        imgsz_hw: tuple[int, int],
        *,
        color_fmt: Literal["BGR", "NV12_SINGLE_PLANE"] = "BGR",
    ) -> Any:
        key = (color_fmt, int(imgsz_hw[0]), int(imgsz_hw[1]))
        queue = self._ppp_queues.get(key)
        if queue is not None:
            return queue
        compiled = self._get_ppp_compiled(imgsz_hw, color_fmt=color_fmt)
        try:
            opt_jobs = int(compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
        except Exception:
            opt_jobs = 4
        queue = self._ov.AsyncInferQueue(compiled, max(1, opt_jobs))
        self._ppp_queues[key] = queue
        return queue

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
        ov_tensor = self._ov.Tensor(nhwc_u8, shared_memory=True)
        with self._lock:
            req = self._get_ppp_request(target_hw, color_fmt="BGR")
            req.set_input_tensor(ov_tensor)
            req.infer()
            raw = np.asarray(req.get_output_tensor(0).data, dtype=np.float32).copy()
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
        """Run pipelined OpenVINO inference across BGR frames using AsyncInferQueue."""
        n_frames = len(frames_bgr)
        if n_frames == 0:
            return []
        if n_frames == 1:
            return [
                self.infer_bgr_letterbox(
                    frames_bgr[0],
                    imgsz_hw=imgsz_hw,
                    conf_thres=conf_thres,
                    iou_thres=iou_thres,
                    max_det=max_det,
                    agnostic_nms=agnostic_nms,
                    class_indices=class_indices,
                    remap_class_ids=remap_class_ids,
                )
            ]
        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided when model input shape is dynamic",
                registry=self._registry,
            )
        prepared_inputs: list[tuple[np.ndarray, Any]] = []
        infos: list[Any] = []
        for frame_bgr in frames_bgr:
            padded_bgr, info = letterbox_bgr(frame_bgr, target_hw)
            infos.append(info)
            nhwc_u8 = np.ascontiguousarray(padded_bgr[np.newaxis, ...], dtype=np.uint8)
            prepared_inputs.append((nhwc_u8, self._ov.Tensor(nhwc_u8, shared_memory=True)))

        raw_outputs: list[np.ndarray | None] = [None] * n_frames

        with self._lock:
            try:
                queue = self._get_ppp_async_queue(target_hw, color_fmt="BGR")

                def _on_complete(request: Any, idx: Any) -> None:
                    raw_outputs[int(idx)] = np.asarray(
                        request.get_output_tensor(0).data, dtype=np.float32
                    ).copy()

                queue.set_callback(_on_complete)
                try:
                    for idx, (_arr, ov_tensor) in enumerate(prepared_inputs):
                        queue.start_async({0: ov_tensor}, userdata=idx)
                finally:
                    queue.wait_all()
            except Exception as exc:
                raise AppError(
                    "CV_MODEL_002",
                    f"OpenVINO batched inference failed: {exc}",
                    registry=self._registry,
                ) from exc

        return [
            decode_yolo_outputs(
                raw_outputs[i],  # type: ignore[arg-type]
                infos[i],
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                max_det=max_det,
                agnostic_nms=agnostic_nms,
                class_indices=class_indices,
                remap_class_ids=remap_class_ids,
            )
            for i in range(n_frames)
        ]

    def infer_nv12(
        self,
        nv12_single_plane: np.ndarray,
        *,
        imgsz_hw: tuple[int, int] | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        agnostic_nms: bool = False,
        class_indices: Sequence[int] | None = None,
        remap_class_ids: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run zero-copy NV12 single-plane inference via OpenVINO NV12_SINGLE_PLANE PPP."""
        from cv_edge_sdk.inference._preprocess import LetterboxInfo

        arr = np.ascontiguousarray(nv12_single_plane, dtype=np.uint8)
        if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
            total_h, w = int(arr.shape[0]), int(arr.shape[1])
            arr = arr.reshape(1, total_h, w, 1)
        elif arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[3] == 1:
            total_h, w = int(arr.shape[1]), int(arr.shape[2])
        else:
            raise AppError(
                "CV_MODEL_002",
                f"Expected NV12 shape (H*3//2, W) or (1, H*3//2, W, 1), got {arr.shape}",
                registry=self._registry,
            )
        if total_h <= 0 or w <= 0 or w % 2 != 0 or (total_h * 2) % 3 != 0:
            raise AppError(
                "CV_MODEL_002",
                f"Invalid NV12 dimensions total_h={total_h}, w={w}",
                registry=self._registry,
            )
        h = (total_h * 2) // 3
        if h <= 0 or h % 2 != 0:
            raise AppError(
                "CV_MODEL_002",
                f"Invalid NV12 Y-plane height {h} (must be positive and even)",
                registry=self._registry,
            )
        target_hw = imgsz_hw or self._imgsz_hw or (h, w)
        if tuple(target_hw) != (h, w):
            raise AppError(
                "CV_MODEL_002",
                f"NV12 resolution {(h, w)} must match target_hw {target_hw}",
                registry=self._registry,
            )
        try:
            ov_tensor = self._ov.Tensor(arr, shared_memory=True)
            with self._lock:
                req = self._get_ppp_request((h, w), color_fmt="NV12_SINGLE_PLANE")
                req.set_input_tensor(ov_tensor)
                req.infer()
                raw = np.asarray(req.get_output_tensor(0).data, dtype=np.float32).copy()
        except Exception as exc:
            raise AppError(
                "CV_MODEL_002",
                f"OpenVINO NV12 inference failed: {exc}",
                registry=self._registry,
            ) from exc
        info = LetterboxInfo(scale=1.0, pad_x=0.0, pad_y=0.0, src_hw=(h, w), dst_hw=(h, w))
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
