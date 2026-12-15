"""OpenVINO TensorRunner with isolated per-cache_dir Core and optional PrePostProcessor."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cv_edge_sdk.inference._preprocess import (
    LetterboxInfo,
    decode_yolo_batch_packed,
    decode_yolo_outputs,
    letterbox_bgr,
    letterbox_bgr_into,
)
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
        num_streams: int | str | None = None,
        num_threads: int | None = None,
        enable_hyper_threading: bool | None = None,
        lazy_base_compile: bool = False,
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
        if num_streams is not None:
            self._compile_config["NUM_STREAMS"] = str(num_streams)
        if num_threads is not None and int(num_threads) > 0:
            self._compile_config["INFERENCE_NUM_THREADS"] = str(int(num_threads))
        if enable_hyper_threading is not None:
            self._compile_config["ENABLE_HYPER_THREADING"] = (
                "YES" if enable_hyper_threading else "NO"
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
            if lazy_base_compile:
                self._compiled: Any = None
                self._infer_request: Any = None
                inputs = self._model.inputs
                outputs = self._model.outputs
            else:
                self._compiled = self._core.compile_model(
                    self._model, self._device_name, self._compile_config
                )
                self._infer_request = self._compiled.create_infer_request()
                inputs = self._compiled.inputs
                outputs = self._compiled.outputs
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
        self._ppp_compiled: dict[tuple[Any, ...], Any] = {}
        self._ppp_pools: dict[tuple[Any, ...], list[tuple[Any, np.ndarray, Any]]] = {}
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

    def _ensure_base_compiled(self) -> tuple[Any, Any]:
        if self._compiled is None or self._infer_request is None:
            self._compiled = self._core.compile_model(
                self._model, self._device_name, self._compile_config
            )
            self._infer_request = self._compiled.create_infer_request()
        return self._compiled, self._infer_request

    @property
    def inference_precision(self) -> str:
        """Effective inference precision of the compiled model (e.g. "f32", "bf16")."""
        with self._lock:
            compiled, _ = self._ensure_base_compiled()
            return str(compiled.get_property("INFERENCE_PRECISION_HINT").get_type_name())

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
                _, req = self._ensure_base_compiled()
                req.set_input_tensor(ov_tensor)
                req.infer()
                out_tensor = req.get_output_tensor(0).data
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
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ) -> Any:
        mean_key = tuple(float(v) for v in mean) if mean is not None else None
        std_key = tuple(float(v) for v in std) if std is not None else None
        key: tuple[Any, ...] = (
            color_fmt,
            int(imgsz_hw[0]),
            int(imgsz_hw[1]),
            mean_key,
            std_key,
        )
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
            prep = (
                inp.preprocess()
                .convert_color(ov.preprocess.ColorFormat.RGB)
                .convert_element_type(ov.Type.f32)
            )
        else:
            inp.tensor().set_element_type(ov.Type.u8).set_layout(
                ov.Layout("NHWC")
            ).set_color_format(ov.preprocess.ColorFormat.BGR).set_shape(
                [1, imgsz_hw[0], imgsz_hw[1], 3]
            )
            prep = (
                inp.preprocess()
                .convert_color(ov.preprocess.ColorFormat.RGB)
                .convert_element_type(ov.Type.f32)
            )
        if mean is not None and std is not None:
            m_255 = [float(mean[0]) * 255.0, float(mean[1]) * 255.0, float(mean[2]) * 255.0]
            s_255 = [float(std[0]) * 255.0, float(std[1]) * 255.0, float(std[2]) * 255.0]
            prep.mean(m_255).scale(s_255)
        else:
            prep.scale(255.0)
        inp.model().set_layout(ov.Layout("NCHW"))

        ppp_model = ppp.build()
        compiled = self._core.compile_model(ppp_model, self._device_name, self._compile_config)
        self._ppp_compiled[key] = compiled
        return compiled

    def _get_ppp_request_pool(
        self,
        imgsz_hw: tuple[int, int],
        *,
        color_fmt: Literal["BGR", "NV12_SINGLE_PLANE"] = "BGR",
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ) -> list[tuple[Any, np.ndarray, Any]]:
        mean_key = tuple(float(v) for v in mean) if mean is not None else None
        std_key = tuple(float(v) for v in std) if std is not None else None
        key: tuple[Any, ...] = (color_fmt, int(imgsz_hw[0]), int(imgsz_hw[1]), mean_key, std_key)
        pool = self._ppp_pools.get(key)
        if pool is not None:
            return pool
        compiled = self._get_ppp_compiled(imgsz_hw, color_fmt=color_fmt, mean=mean_key, std=std_key)
        try:
            opt_jobs = int(compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
        except Exception:
            opt_jobs = 4
        n_slots = max(2, opt_jobs)
        h, w = int(imgsz_hw[0]), int(imgsz_hw[1])
        c_shape = (1, (h * 3) // 2, w, 1) if color_fmt == "NV12_SINGLE_PLANE" else (1, h, w, 3)
        pool = []
        for _ in range(n_slots):
            req = compiled.create_infer_request()
            canvas = np.empty(c_shape, dtype=np.uint8)
            ov_t = self._ov.Tensor(canvas, shared_memory=True)
            req.set_input_tensor(ov_t)
            pool.append((req, canvas, ov_t))
        self._ppp_pools[key] = pool
        return pool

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

    def _run_batch_bgr_raw(
        self,
        frames_bgr: Sequence[np.ndarray],
        target_hw: tuple[int, int],
    ) -> tuple[list[np.ndarray], list[LetterboxInfo]]:
        n_frames = len(frames_bgr)
        raw_outputs: list[np.ndarray] = [None] * n_frames  # type: ignore[list-item]
        infos: list[LetterboxInfo] = []
        with self._lock:
            pool = self._get_ppp_request_pool(target_hw, color_fmt="BGR")
            n_slots = len(pool)
            try:
                for idx, frame_bgr in enumerate(frames_bgr):
                    slot = idx % n_slots
                    req, canvas, _ = pool[slot]
                    if idx >= n_slots:
                        req.wait()
                        raw_outputs[idx - n_slots] = np.asarray(
                            req.get_output_tensor(0).data, dtype=np.float32
                        ).copy()
                    infos.append(letterbox_bgr_into(frame_bgr, canvas[0], target_hw))
                    req.start_async()
                for fin_idx in range(max(0, n_frames - n_slots), n_frames):
                    req, _, _ = pool[fin_idx % n_slots]
                    req.wait()
                    raw_outputs[fin_idx] = np.asarray(
                        req.get_output_tensor(0).data, dtype=np.float32
                    ).copy()
            except Exception as exc:
                for req, _, _ in pool:
                    with contextlib.suppress(Exception):
                        req.wait()
                raise AppError(
                    "CV_MODEL_002",
                    f"OpenVINO overlapped batched inference failed: {exc}",
                    registry=self._registry,
                ) from exc
        return raw_outputs, infos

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
        """Run pipelined OpenVINO inference across BGR frames using overlapped async pool."""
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
        raw_outputs, infos = self._run_batch_bgr_raw(frames_bgr, target_hw)
        return [
            decode_yolo_outputs(
                raw_outputs[i],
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

    def infer_batch_bgr_letterbox_packed(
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
        conf_by_class: Sequence[float] | None = None,
        rules: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Run overlapped OpenVINO inference + Rust batched YOLO decode/NMS."""
        n_frames = len(frames_bgr)
        if n_frames == 0:
            return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64), [0]
        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided when model input shape is dynamic",
                registry=self._registry,
            )
        raw_outputs, infos = self._run_batch_bgr_raw(frames_bgr, target_hw)
        return decode_yolo_batch_packed(
            raw_outputs,
            infos,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            class_indices=class_indices,
            remap_class_ids=remap_class_ids,
            conf_by_class=conf_by_class,
            rules=rules,
        )

    def infer_batch_u8_nhwc(
        self,
        crops_bgr: Sequence[np.ndarray],
        *,
        imgsz_hw: tuple[int, int] | None = None,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> np.ndarray:
        """Run fused uint8 BGR NHWC PPP -> normalized NCHW batch inference via async pool."""
        import cv2

        n = len(crops_bgr)
        target_hw = imgsz_hw or self._imgsz_hw
        if target_hw is None:
            raise AppError(
                "CV_MODEL_002",
                "imgsz_hw must be provided for infer_batch_u8_nhwc",
                registry=self._registry,
            )
        if n == 0:
            dim = (
                self._output_shape[1]
                if len(self._output_shape) >= 2 and self._output_shape[1]
                else 0
            )
            return np.empty((0, int(dim)), dtype=np.float32)

        h, w = int(target_hw[0]), int(target_hw[1])
        outs: list[np.ndarray] = [None] * n  # type: ignore[list-item]
        with self._lock:
            pool = self._get_ppp_request_pool(target_hw, color_fmt="BGR", mean=mean, std=std)
            n_slots = len(pool)
            try:
                for idx, crop in enumerate(crops_bgr):
                    if crop.ndim != 3 or crop.shape[2] != 3:
                        raise AppError(
                            "CV_MODEL_002",
                            f"Expected 3-channel BGR crop, got shape {crop.shape}",
                            registry=self._registry,
                        )
                    slot = idx % n_slots
                    req, canvas, _ = pool[slot]
                    if idx >= n_slots:
                        req.wait()
                        outs[idx - n_slots] = (
                            np.asarray(req.get_output_tensor(0).data, dtype=np.float32)
                            .reshape(-1)
                            .copy()
                        )
                    if crop.shape[:2] == (h, w):
                        np.copyto(canvas[0], crop)
                    else:
                        cv2.resize(crop, (w, h), dst=canvas[0], interpolation=cv2.INTER_LINEAR)
                    req.start_async()
                for fin_idx in range(max(0, n - n_slots), n):
                    req, _, _ = pool[fin_idx % n_slots]
                    req.wait()
                    outs[fin_idx] = (
                        np.asarray(req.get_output_tensor(0).data, dtype=np.float32)
                        .reshape(-1)
                        .copy()
                    )
            except Exception as exc:
                for req, _, _ in pool:
                    with contextlib.suppress(Exception):
                        req.wait()
                raise AppError(
                    "CV_MODEL_002",
                    f"OpenVINO batched u8 NHWC inference failed: {exc}",
                    registry=self._registry,
                ) from exc
        return np.ascontiguousarray(np.vstack(outs), dtype=np.float32)

    def _parse_nv12_array(self, nv12_single_plane: np.ndarray) -> tuple[np.ndarray, int, int]:
        """Validate NV12 single-plane array and return ``((1, total_h, w, 1), h, w)``."""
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
        return arr, h, w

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

        arr, h, w = self._parse_nv12_array(nv12_single_plane)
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

    def infer_batch_nv12_packed(
        self,
        nv12_frames: Sequence[np.ndarray],
        *,
        imgsz_hw: tuple[int, int] | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        agnostic_nms: bool = False,
        class_indices: Sequence[int] | None = None,
        remap_class_ids: bool = False,
        conf_by_class: Sequence[float] | None = None,
        rules: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Run batched NV12_SINGLE_PLANE OpenVINO PPP async pool + Rust decode/NMS."""
        n_frames = len(nv12_frames)
        if n_frames == 0:
            return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64), [0]

        _, h, w = self._parse_nv12_array(nv12_frames[0])
        target_hw = imgsz_hw or self._imgsz_hw or (h, w)
        if tuple(target_hw) != (h, w):
            raise AppError(
                "CV_MODEL_002",
                f"NV12 resolution {(h, w)} must match target_hw {target_hw}",
                registry=self._registry,
            )
        raw_outputs: list[np.ndarray] = [None] * n_frames  # type: ignore[list-item]
        infos = [
            LetterboxInfo(scale=1.0, pad_x=0.0, pad_y=0.0, src_hw=(h, w), dst_hw=(h, w))
        ] * n_frames
        with self._lock:
            pool = self._get_ppp_request_pool(target_hw, color_fmt="NV12_SINGLE_PLANE")
            n_slots = len(pool)
            try:
                for idx, nv12_fr in enumerate(nv12_frames):
                    arr, fh, fw = self._parse_nv12_array(nv12_fr)
                    if (fh, fw) != (h, w):
                        raise AppError(
                            "CV_MODEL_002",
                            f"Heterogeneous NV12 resolution {(fh, fw)} != {(h, w)}",
                            registry=self._registry,
                        )
                    slot = idx % n_slots
                    req, canvas, _ = pool[slot]
                    if idx >= n_slots:
                        req.wait()
                        raw_outputs[idx - n_slots] = np.asarray(
                            req.get_output_tensor(0).data, dtype=np.float32
                        ).copy()
                    np.copyto(canvas[0], arr[0])
                    req.start_async()
                for fin_idx in range(max(0, n_frames - n_slots), n_frames):
                    req, _, _ = pool[fin_idx % n_slots]
                    req.wait()
                    raw_outputs[fin_idx] = np.asarray(
                        req.get_output_tensor(0).data, dtype=np.float32
                    ).copy()
            except Exception as exc:
                for req, _, _ in pool:
                    with contextlib.suppress(Exception):
                        req.wait()
                if isinstance(exc, AppError):
                    raise
                raise AppError(
                    "CV_MODEL_002",
                    f"OpenVINO NV12 batched inference failed: {exc}",
                    registry=self._registry,
                ) from exc
        return decode_yolo_batch_packed(
            raw_outputs,
            infos,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            class_indices=class_indices,
            remap_class_ids=remap_class_ids,
            conf_by_class=conf_by_class,
            rules=rules,
        )
