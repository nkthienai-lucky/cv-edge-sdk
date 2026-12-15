"""Shared CPU NumPy/OpenCV preprocessing and YOLO detection decoding helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    """Affine scale and padding metadata mapping resized canvas back to source pixels."""

    scale: float
    pad_x: float
    pad_y: float
    src_hw: tuple[int, int]
    dst_hw: tuple[int, int]


def letterbox_bgr(
    frame_bgr: np.ndarray,
    imgsz_hw: tuple[int, int],
    *,
    pad_value: int = 114,
) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize BGR image preserving aspect ratio with symmetric padding."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"Expected HWC BGR image, got shape {frame_bgr.shape}")

    src_h, src_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    dst_h, dst_w = int(imgsz_hw[0]), int(imgsz_hw[1])
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        raise ValueError(f"Invalid image/target dimensions: {(src_h, src_w)} -> {(dst_h, dst_w)}")

    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))

    resized = (
        cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (src_w, src_h)
        else frame_bgr
    )

    dw = (dst_w - new_w) / 2.0
    dh = (dst_h - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    if padded.shape[0] != dst_h or padded.shape[1] != dst_w:
        padded = cv2.resize(padded, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        left = int(round(dw))
        top = int(round(dh))

    info = LetterboxInfo(
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        src_hw=(src_h, src_w),
        dst_hw=(dst_h, dst_w),
    )
    return np.ascontiguousarray(padded, dtype=np.uint8), info


def letterbox_to_nchw_f32(
    frame_bgr: np.ndarray,
    imgsz_hw: tuple[int, int],
) -> tuple[np.ndarray, LetterboxInfo]:
    """Letterbox BGR image and convert to float32 RGB NCHW in [0, 1]."""
    padded_bgr, info = letterbox_bgr(frame_bgr, imgsz_hw)
    blob = cv2.dnn.blobFromImage(
        padded_bgr,
        scalefactor=1.0 / 255.0,
        size=(info.dst_hw[1], info.dst_hw[0]),
        mean=(0.0, 0.0, 0.0),
        swapRB=True,
        crop=False,
    )
    return np.ascontiguousarray(blob, dtype=np.float32), info


def numpy_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_thres: float,
) -> list[int]:
    """Greedy class-agnostic NMS over xyxy boxes."""
    if boxes_xyxy.shape[0] == 0:
        return []

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="mergesort")

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_thres]
    return keep


def decode_yolo_outputs(
    raw_output: np.ndarray,
    info: LetterboxInfo,
    *,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 300,
    agnostic_nms: bool = False,
    class_indices: Sequence[int] | None = None,
    remap_class_ids: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode YOLO raw tensor (1, 4+C, N) or (1, N, 4+C) into xyxy, conf, class_id."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    # Support end-to-end NMS output (N, 6): [x1, y1, x2, y2, conf, class_id]
    if arr.shape[1] == 6 and arr.shape[0] != 6:
        mask = arr[:, 4] >= conf_thres
        filtered = arr[mask]
        if filtered.shape[0] == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        boxes = filtered[:, :4].copy()
        confs = filtered[:, 4].astype(np.float32, copy=False)
        cls_ids = filtered[:, 5].astype(np.int64, copy=False)
        if class_indices is not None:
            allowed = list(class_indices)
            idx_map = {cid: pos for pos, cid in enumerate(allowed)}
            keep_mask = np.isin(cls_ids, allowed)
            boxes = boxes[keep_mask]
            confs = confs[keep_mask]
            cls_ids = cls_ids[keep_mask]
            if remap_class_ids:
                cls_ids = np.asarray([idx_map[int(c)] for c in cls_ids], dtype=np.int64)
        return _unletterbox_and_clip(boxes, confs, cls_ids, info, max_det)

    # Standard YOLOv8/YOLO11 head: (4+C, N) -> transpose to (N, 4+C)
    if arr.shape[1] < 5 and arr.shape[0] >= 5:
        preds = arr.T
    else:
        preds = arr.T if arr.shape[0] < arr.shape[1] else arr
    if preds.shape[1] < 5:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    if class_indices is not None:
        selected = list(class_indices)
        if not selected:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        sub_scores = cls_scores[:, selected]
        local_cls = np.argmax(sub_scores, axis=1)
        confs = sub_scores[np.arange(sub_scores.shape[0]), local_cls]
        cls_ids = (
            local_cls.astype(np.int64)
            if remap_class_ids
            else np.asarray(selected, dtype=np.int64)[local_cls]
        )
    else:
        cls_ids = np.argmax(cls_scores, axis=1).astype(np.int64)
        confs = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]

    mask = confs >= conf_thres
    if not np.any(mask):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    xywh = xywh[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
    boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)

    if agnostic_nms:
        if hasattr(cv2.dnn, "NMSBoxes"):
            xywh_tl = np.column_stack((cx - bw * 0.5, cy - bh * 0.5, bw, bh))
            raw_keep = cv2.dnn.NMSBoxes(xywh_tl.tolist(), confs.tolist(), 0.0, float(iou_thres))
            keep = [int(i) for i in np.asarray(raw_keep).reshape(-1)]
            keep.sort(key=lambda idx: float(confs[idx]), reverse=True)
        else:
            keep = numpy_nms(boxes, confs, iou_thres)
    elif hasattr(cv2.dnn, "NMSBoxesBatched"):
        xywh_tl = np.column_stack((cx - bw * 0.5, cy - bh * 0.5, bw, bh))
        raw_keep = cv2.dnn.NMSBoxesBatched(
            xywh_tl.tolist(),
            confs.tolist(),
            cls_ids.tolist(),
            0.0,
            float(iou_thres),
        )
        keep = [int(i) for i in np.asarray(raw_keep).reshape(-1)]
        keep.sort(key=lambda idx: float(confs[idx]), reverse=True)
    else:
        keep_indices: list[int] = []
        for cid in np.unique(cls_ids):
            cls_mask = np.where(cls_ids == cid)[0]
            cls_keep = numpy_nms(boxes[cls_mask], confs[cls_mask], iou_thres)
            keep_indices.extend(int(cls_mask[k]) for k in cls_keep)
        keep_indices.sort(key=lambda idx: float(confs[idx]), reverse=True)
        keep = keep_indices

    keep = keep[:max_det]
    return _unletterbox_and_clip(
        boxes[keep],
        confs[keep].astype(np.float32),
        cls_ids[keep].astype(np.int64),
        info,
        max_det,
        already_sorted=True,
    )


def _unletterbox_and_clip(
    boxes: np.ndarray,
    confs: np.ndarray,
    cls_ids: np.ndarray,
    info: LetterboxInfo,
    max_det: int,
    *,
    already_sorted: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if boxes.shape[0] == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    out_boxes = boxes.astype(np.float32, copy=True)
    out_boxes[:, [0, 2]] = (out_boxes[:, [0, 2]] - info.pad_x) / info.scale
    out_boxes[:, [1, 3]] = (out_boxes[:, [1, 3]] - info.pad_y) / info.scale

    src_h, src_w = info.src_hw
    out_boxes[:, [0, 2]] = np.clip(out_boxes[:, [0, 2]], 0.0, float(src_w))
    out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]], 0.0, float(src_h))

    if already_sorted:
        return out_boxes[:max_det], confs[:max_det], cls_ids[:max_det]
    order = np.argsort(-confs, kind="mergesort")[:max_det]
    return out_boxes[order], confs[order], cls_ids[order]
