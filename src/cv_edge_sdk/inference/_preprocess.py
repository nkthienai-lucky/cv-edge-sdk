"""Shared CPU NumPy/OpenCV preprocessing and YOLO detection decoding helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def _load_rust_yolo_post() -> tuple[Any, Any] | None:
    try:
        import cv_edge_sdk_rs

        dec = getattr(cv_edge_sdk_rs, "decode_yolo_batch_packed", None)
        post = getattr(cv_edge_sdk_rs, "postprocess_boxes_packed", None)
        if callable(dec) and callable(post):
            return dec, post
    except ImportError:
        pass
    return None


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


def letterbox_bgr_into(
    frame_bgr: np.ndarray,
    dst_canvas: np.ndarray,
    imgsz_hw: tuple[int, int],
    *,
    pad_value: int = 114,
) -> LetterboxInfo:
    """Write letterboxed uint8 BGR directly into a pre-allocated ``(dst_h, dst_w, 3)`` buffer."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"Expected HWC BGR image, got shape {frame_bgr.shape}")

    src_h, src_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    dst_h, dst_w = int(imgsz_hw[0]), int(imgsz_hw[1])
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        raise ValueError(f"Invalid image/target dimensions: {(src_h, src_w)} -> {(dst_h, dst_w)}")
    if dst_canvas.shape != (dst_h, dst_w, 3) or dst_canvas.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 dst_canvas {(dst_h, dst_w, 3)}, "
            f"got {dst_canvas.shape} {dst_canvas.dtype}"
        )

    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))
    dw = (dst_w - new_w) / 2.0
    dh = (dst_h - new_h) / 2.0
    top = int(round(dh - 0.1))
    left = int(round(dw - 0.1))

    if top + new_h > dst_h or left + new_w > dst_w or top < 0 or left < 0:
        padded, info = letterbox_bgr(frame_bgr, imgsz_hw, pad_value=pad_value)
        np.copyto(dst_canvas, padded)
        return info

    if new_w != dst_w or new_h != dst_h:
        dst_canvas.fill(int(pad_value) & 0xFF)
    roi = dst_canvas[top : top + new_h, left : left + new_w]
    if (new_w, new_h) == (src_w, src_h):
        np.copyto(roi, frame_bgr)
    else:
        cv2.resize(frame_bgr, (new_w, new_h), dst=roi, interpolation=cv2.INTER_LINEAR)

    return LetterboxInfo(
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        src_hw=(src_h, src_w),
        dst_hw=(dst_h, dst_w),
    )


def decode_yolo_batch_packed(
    raw_batch: Sequence[np.ndarray] | np.ndarray,
    infos: Sequence[LetterboxInfo],
    *,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 300,
    agnostic_nms: bool = False,
    class_indices: Sequence[int] | None = None,
    remap_class_ids: bool = False,
    conf_by_class: Sequence[float] | None = None,
    rules: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Decode batch raw YOLO tensors into ``(boxes_f32 [N,5], cids_i64 [N], offsets)``."""
    n = len(infos)
    if n == 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64), [0]

    rust_fns = _load_rust_yolo_post()
    if rust_fns is not None:
        arr = (
            np.ascontiguousarray(raw_batch, dtype=np.float32)
            if isinstance(raw_batch, np.ndarray)
            else np.ascontiguousarray(np.stack(raw_batch, axis=0), dtype=np.float32)
        )
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0, :, :]
        if arr.ndim == 3 and int(arr.shape[0]) == n:
            scales = [float(i.scale) for i in infos]
            pad_xs = [float(i.pad_x) for i in infos]
            pad_ys = [float(i.pad_y) for i in infos]
            src_hs = [int(i.src_hw[0]) for i in infos]
            src_ws = [int(i.src_hw[1]) for i in infos]
            boxes_arr, cids_arr, offsets = rust_fns[0](
                arr,
                scales,
                pad_xs,
                pad_ys,
                src_hs,
                src_ws,
                float(conf_thres),
                float(iou_thres),
                int(max_det),
                bool(agnostic_nms),
                list(class_indices) if class_indices is not None else None,
                bool(remap_class_ids),
                list(conf_by_class) if conf_by_class is not None else None,
                dict(rules) if rules is not None else None,
            )
            return (
                np.asarray(boxes_arr, dtype=np.float32),
                np.asarray(cids_arr, dtype=np.int64),
                [int(o) for o in offsets],
            )

    box_chunks: list[np.ndarray] = []
    cid_chunks: list[np.ndarray] = []
    offsets_py = [0]
    total = 0
    for idx, info in enumerate(infos):
        raw = raw_batch[idx]
        b, cf, cd = decode_yolo_outputs(
            raw,
            info,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            class_indices=class_indices,
            remap_class_ids=remap_class_ids,
        )
        if len(b) > 0 and (conf_by_class is not None or rules is not None):
            packed_b, packed_c = _postprocess_boxes_py(
                b,
                cf,
                cd,
                info.src_hw[1],
                info.src_hw[0],
                conf_by_class=conf_by_class,
                default_conf=float(conf_thres),
                rules=rules,
                max_det=max_det,
                agnostic_nms=agnostic_nms,
            )
            if len(packed_b) > 0:
                box_chunks.append(packed_b)
                cid_chunks.append(packed_c)
                total += len(packed_b)
        elif len(b) > 0:
            box_chunks.append(np.column_stack((b, cf)).astype(np.float32, copy=False))
            cid_chunks.append(cd.astype(np.int64, copy=False))
            total += len(b)
        offsets_py.append(total)
    if not box_chunks:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64), offsets_py
    return (
        np.ascontiguousarray(np.vstack(box_chunks), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(cid_chunks), dtype=np.int64),
        offsets_py,
    )


def _pair_iou_iomin(
    a: tuple[float, float, float, float, float, int],
    b: tuple[float, float, float, float, float, int],
) -> tuple[float, float]:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    union = max(1e-6, area_a + area_b - inter)
    return inter / union, inter / max(1e-6, min(area_a, area_b))


def _postprocess_boxes_py(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    cids: np.ndarray,
    src_w: int,
    src_h: int,
    *,
    conf_by_class: Sequence[float] | None = None,
    default_conf: float = 0.0,
    rules: Mapping[str, Any] | None = None,
    max_det: int = 300,
    agnostic_nms: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python fallback matching Rust ``postprocess_boxes_packed`` semantics."""
    n = len(confs)
    if n == 0 or max_det <= 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64)
    cbc = [float(v) for v in conf_by_class] if conf_by_class is not None else None
    cands: list[tuple[float, float, float, float, float, int]] = []
    max_w, max_h = float(src_w), float(src_h)
    for i in range(n):
        cf = float(confs[i])
        cid = int(cids[i])
        if not np.isfinite(cf) or cf < 0.0 or cf > 1.0 or cid < 0:
            continue
        thr = cbc[cid] if (cbc is not None and cid < len(cbc)) else float(default_conf)
        if not np.isfinite(thr) or cf < thr:
            continue
        row = boxes_xyxy[i]
        if not np.all(np.isfinite(row[:4])):
            continue
        x1 = float(np.clip(row[0], 0.0, max_w))
        y1 = float(np.clip(row[1], 0.0, max_h))
        x2 = float(np.clip(row[2], 0.0, max_w))
        y2 = float(np.clip(row[3], 0.0, max_h))
        if x2 > x1 and y2 > y1:
            cands.append((x1, y1, x2, y2, cf, cid))
    if not cands:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64)
    cands.sort(key=lambda item: item[4], reverse=True)
    r = dict(rules) if rules is not None else {}
    same_iou = float(r.get("same_class_iou_thres", 0.45))
    nested_iou = float(r.get("nested_iou_thres", 0.0))
    nested_iomin = float(r.get("nested_iomin_thres", 0.0))
    compat_group = {int(c) for c in (r.get("compat_group") or ())}
    cross_iou = float(r.get("cross_group_iou_thres", 1.0))
    cross_nested_iou = float(r.get("cross_group_nested_iou", 1.0))
    cross_nested_iomin = float(r.get("cross_group_nested_iomin", 1.0))
    carrier_cids = {int(c) for c in (r.get("carrier_cids") or ())}
    child_cid = r.get("child_cid")
    child_cid_int = int(child_cid) if child_cid is not None else None
    carrier_min_conf = float(r.get("carrier_min_conf", 0.25))

    kept: list[tuple[float, float, float, float, float, int]] = []
    for cand in cands:
        suppressed = False
        c_in_compat = bool(compat_group) and cand[5] in compat_group
        for prev in kept:
            if rules is None:
                if (agnostic_nms or cand[5] == prev[5]) and _pair_iou_iomin(cand, prev)[
                    0
                ] > same_iou:
                    suppressed = True
                    break
                continue
            iou, iomin = _pair_iou_iomin(cand, prev)
            if iou == 0.0:
                continue
            if cand[5] == prev[5] or agnostic_nms:
                if iou >= same_iou or (
                    nested_iou > 0.0 and iou >= nested_iou and iomin >= nested_iomin
                ):
                    suppressed = True
                    break
            elif (
                c_in_compat
                and prev[5] in compat_group
                and (
                    iou >= cross_iou
                    or (
                        cross_nested_iou > 0.0
                        and iou >= cross_nested_iou
                        and iomin >= cross_nested_iomin
                    )
                )
            ):
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
            if rules is None and len(kept) >= max_det:
                break

    if rules is not None and child_cid_int is not None and carrier_cids:
        carriers = [b for b in kept if b[5] in carrier_cids and b[4] >= carrier_min_conf]
        if carriers:
            filtered: list[tuple[float, float, float, float, float, int]] = []
            for cand in kept:
                if cand[5] != child_cid_int:
                    filtered.append(cand)
                    continue
                p_cx = 0.5 * (cand[0] + cand[2])
                p_w = max(1.0, cand[2] - cand[0])
                p_y2 = cand[3]
                drop = False
                for bike in carriers:
                    iou, iomin = _pair_iou_iomin(cand, bike)
                    if iou < 0.20 and iomin < 0.45:
                        continue
                    m_cx = 0.5 * (bike[0] + bike[2])
                    m_w = max(1.0, bike[2] - bike[0])
                    m_h = max(1.0, bike[3] - bike[1])
                    if abs(p_cx - m_cx) <= 0.60 * max(m_w, p_w) and p_y2 <= bike[3] + 0.15 * m_h:
                        drop = True
                        break
                if not drop:
                    filtered.append(cand)
            kept = filtered

    kept = kept[:max_det]
    if not kept:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64)
    out_b = np.array([[b[0], b[1], b[2], b[3], b[4]] for b in kept], dtype=np.float32)
    out_c = np.array([b[5] for b in kept], dtype=np.int64)
    return out_b, out_c


def postprocess_boxes_packed(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    cids: np.ndarray,
    src_w: int,
    src_h: int,
    *,
    conf_by_class: Sequence[float] | None = None,
    default_conf: float = 0.0,
    rules: Mapping[str, Any] | None = None,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Sanitize and suppress pre-NMS boxes via Rust SIMD/Rayon path when available."""
    if len(confs) == 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64)
    rust_fns = _load_rust_yolo_post()
    if rust_fns is not None:
        b_arr = np.ascontiguousarray(boxes_xyxy, dtype=np.float32)
        cf_arr = np.ascontiguousarray(confs, dtype=np.float32).reshape(-1)
        cd_arr = np.ascontiguousarray(cids, dtype=np.int64).reshape(-1)
        out_b, out_c = rust_fns[1](
            b_arr,
            cf_arr,
            cd_arr,
            int(src_w),
            int(src_h),
            list(conf_by_class) if conf_by_class is not None else None,
            float(default_conf),
            dict(rules) if rules is not None else None,
            int(max_det),
        )
        return np.asarray(out_b, dtype=np.float32), np.asarray(out_c, dtype=np.int64)
    return _postprocess_boxes_py(
        np.asarray(boxes_xyxy, dtype=np.float32),
        np.asarray(confs, dtype=np.float32).reshape(-1),
        np.asarray(cids, dtype=np.int64).reshape(-1),
        int(src_w),
        int(src_h),
        conf_by_class=conf_by_class,
        default_conf=float(default_conf),
        rules=rules,
        max_det=int(max_det),
    )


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
