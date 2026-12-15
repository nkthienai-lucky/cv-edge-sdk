"""Quality-weighted Re-ID feature pooling and part-aware cosine similarity."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry

PartLayout = Literal["half_split", "tri_part_256_128_128"]
_VALID_PART_LAYOUTS = frozenset({"half_split", "tri_part_256_128_128"})


def validate_part_layout(part_layout: str) -> PartLayout:
    """Validate part_aware_cosine_sim layout selector."""
    if part_layout not in _VALID_PART_LAYOUTS:
        raise ValueError(
            f"Unsupported part_layout {part_layout!r}; "
            "expected 'half_split' or 'tri_part_256_128_128'"
        )
    return part_layout  # type: ignore[return-value]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not math.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return np.asarray(arr / norm, dtype=np.float32)


def part_aware_cosine_sim(
    q: np.ndarray | Sequence[float],
    p: np.ndarray | Sequence[float],
    *,
    part_vis_q: tuple[float, float] = (1.0, 1.0),
    part_vis_p: tuple[float, float] = (1.0, 1.0),
    occ_threshold: float = 0.40,
    part_layout: PartLayout = "half_split",
) -> float:
    """Compute part-aware cosine similarity handling upper/lower occlusion identically to Rust."""
    layout = validate_part_layout(part_layout)
    qv = _l2_normalize(np.asarray(q, dtype=np.float32))
    pv = _l2_normalize(np.asarray(p, dtype=np.float32))
    if qv.shape != pv.shape or qv.size == 0:
        return 0.0

    full_dot = float(np.dot(qv.astype(np.float64), pv.astype(np.float64)))
    if min(part_vis_q) >= occ_threshold and min(part_vis_p) >= occ_threshold:
        return max(-1.0, min(1.0, full_dot))

    if layout == "tri_part_256_128_128":
        if qv.size < 512:
            return max(-1.0, min(1.0, full_dot))
        v_up = min(float(part_vis_q[0]), float(part_vis_p[0]))
        v_lo = min(float(part_vis_q[1]), float(part_vis_p[1]))
        w_u = 1.0 if v_up >= occ_threshold else 0.15
        w_l = 1.0 if v_lo >= occ_threshold else 0.15
        qf = qv.astype(np.float64)
        pf = pv.astype(np.float64)
        q_w = np.concatenate([qf[:256], qf[256:384] * w_u, qf[384:512] * w_l])
        p_w = np.concatenate([pf[:256], pf[256:384] * w_u, pf[384:512] * w_l])
        denom = float(np.linalg.norm(q_w) * np.linalg.norm(p_w))
        if denom <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, float(np.dot(q_w, p_w) / denom)))

    mid = qv.size // 2
    if mid == 0:
        return max(-1.0, min(1.0, full_dot))

    q_top, p_top = qv[:mid].astype(np.float64), pv[:mid].astype(np.float64)
    q_bot, p_bot = qv[mid:].astype(np.float64), pv[mid:].astype(np.float64)

    nt_q, nt_p = float(np.linalg.norm(q_top)), float(np.linalg.norm(p_top))
    nb_q, nb_p = float(np.linalg.norm(q_bot)), float(np.linalg.norm(p_bot))
    sim_top = float(np.dot(q_top, p_top) / (nt_q * nt_p)) if (nt_q > 1e-6 and nt_p > 1e-6) else 0.0
    sim_bot = float(np.dot(q_bot, p_bot) / (nb_q * nb_p)) if (nb_q > 1e-6 and nb_p > 1e-6) else 0.0

    raw_top = max(0.0, min(float(part_vis_q[0]), float(part_vis_p[0])))
    raw_bot = max(0.0, min(float(part_vis_q[1]), float(part_vis_p[1])))
    w_top = raw_top if raw_top >= occ_threshold else 0.0
    w_bot = raw_bot if raw_bot >= occ_threshold else 0.0
    denom = w_top + w_bot
    if denom <= 1e-6:
        return max(-1.0, min(1.0, full_dot))
    combined = (w_top * sim_top + w_bot * sim_bot) / denom
    return max(-1.0, min(1.0, combined))


@dataclass(slots=True)
class TrackletPrototype:
    """Dual-prototype Re-ID summary accumulated across frames for a track."""

    track_id: int
    emb: np.ndarray
    alt_emb: np.ndarray | None
    part_vis: tuple[float, float]
    attr_hist: dict[str, dict[str, float]] = field(default_factory=dict)
    mean_quality: float = 0.0
    sample_count: int = 0


class WeightedQualityPooler:
    """Supports both stateless batch pooling (P1) and stateful dual prototypes (P2)."""

    def __init__(self, *, alt_cos_threshold: float = 0.72) -> None:
        self._alt_cos_threshold = float(alt_cos_threshold)
        self._tracks: dict[int, TrackletPrototype] = {}
        self._weight_sums: dict[int, float] = {}

    @staticmethod
    def pool(
        embeddings: Sequence[np.ndarray] | np.ndarray,
        qualities: Sequence[float] | np.ndarray,
        *,
        mode: Literal["linear", "softmax", "quality_weighted", "uniform_mean"] = "linear",
        gamma: float = 3.0,
        expected_dim: int | None = None,
        max_samples: int | None = None,
        registry: ErrorRegistry | None = None,
    ) -> np.ndarray:
        """Stateless L2-normalized pooling (linear, quality-weighted softmax, or uniform mean)."""
        if mode == "linear":
            embs = np.asarray(embeddings, dtype=np.float32)
            if embs.ndim != 2 or embs.shape[0] == 0:
                raise ValueError(f"Expected 2D non-empty embeddings, got shape {embs.shape}")
            weights = np.asarray(qualities, dtype=np.float64).reshape(-1)
            if weights.shape[0] != embs.shape[0]:
                raise ValueError("qualities length must match embeddings rows")
            weights = np.maximum(1e-6, weights)
            embs_f32 = np.ascontiguousarray(embs, dtype=np.float32)
            norms = np.linalg.norm(embs_f32, axis=1, keepdims=True)
            valid = (norms > 1e-12) & np.isfinite(norms)
            safe_norms = np.where(valid, norms, 1.0)
            norm_embs = np.where(valid, embs_f32 / safe_norms, 0.0).astype(np.float64, copy=False)
            pooled = weights @ norm_embs
            return _l2_normalize(pooled.astype(np.float32))

        if mode not in ("softmax", "quality_weighted", "uniform_mean"):
            raise ValueError(f"Unsupported pooling mode: {mode!r}")

        if isinstance(embeddings, np.ndarray):
            if embeddings.dtype == bool or embeddings.ndim != 2:
                raise AppError(
                    "CV_MTMC_001",
                    f"Expected 2D numeric embeddings, got shape {embeddings.shape}",
                    registry=registry,
                )
            emb_arr = embeddings.astype(np.float64, copy=False)
        else:
            if len(embeddings) == 0:
                raise AppError(
                    "CV_MTMC_001",
                    "Cannot pool an empty sequence of embeddings.",
                    registry=registry,
                )
            rows: list[np.ndarray] = []
            for idx, item in enumerate(embeddings):
                arr = np.asarray(item)
                if (
                    arr.dtype == bool
                    or arr.ndim != 1
                    or (expected_dim is not None and arr.shape[0] != expected_dim)
                ):
                    raise AppError(
                        "CV_MTMC_001",
                        f"Embedding at index {idx} has invalid shape {arr.shape}",
                        registry=registry,
                    )
                rows.append(arr.astype(np.float64, copy=False))
            emb_arr = np.stack(rows, axis=0)

        n_samples = emb_arr.shape[0]
        if n_samples == 0 or (expected_dim is not None and emb_arr.shape[1] != expected_dim):
            raise AppError(
                "CV_MTMC_001",
                f"Expected embeddings of shape (N>=1, {expected_dim}), got {emb_arr.shape}",
                registry=registry,
            )

        if isinstance(qualities, np.ndarray):
            qual_raw = qualities
        elif isinstance(qualities, Sequence) and not isinstance(qualities, (str, bytes)):
            if any(isinstance(q, (bool, np.bool_)) for q in qualities):
                raise AppError(
                    "CV_MTMC_001",
                    "Qualities must not contain bool values.",
                    registry=registry,
                )
            qual_raw = np.asarray(qualities)
        else:
            raise AppError(
                "CV_MTMC_001",
                f"Qualities must be a sequence or ndarray, got {type(qualities).__name__}",
                registry=registry,
            )
        if qual_raw.dtype == bool or not np.issubdtype(qual_raw.dtype, np.number):
            raise AppError(
                "CV_MTMC_001",
                f"Qualities must be numeric, got dtype {qual_raw.dtype}",
                registry=registry,
            )
        qual_arr = qual_raw.astype(np.float64, copy=False)
        if qual_arr.ndim != 1 or qual_arr.shape[0] != n_samples:
            raise AppError(
                "CV_MTMC_001",
                f"Expected {n_samples} scalar quality scores, got shape {qual_arr.shape}",
                registry=registry,
            )
        if not np.isfinite(emb_arr).all():
            raise AppError(
                "CV_MTMC_001",
                "Embeddings contain NaN or Inf values.",
                registry=registry,
            )
        if not np.isfinite(qual_arr).all():
            raise AppError(
                "CV_MTMC_001",
                "Quality scores contain NaN or Inf values.",
                registry=registry,
            )

        if max_samples is not None and emb_arr.shape[0] > max_samples:
            if mode in ("softmax", "quality_weighted"):
                keep_idx = np.argsort(qual_arr, kind="stable")[-max_samples:]
                emb_arr = emb_arr[keep_idx]
                qual_arr = qual_arr[keep_idx]
            else:
                emb_arr = emb_arr[-max_samples:]
                qual_arr = qual_arr[-max_samples:]

        if mode == "uniform_mean":
            pooled_raw = np.mean(emb_arr, axis=0)
        else:
            q_max = float(np.max(qual_arr))
            exp_weights = np.exp(float(gamma) * (qual_arr - q_max))
            denom = float(np.sum(exp_weights))
            if not math.isfinite(denom) or denom <= 0.0:
                raise AppError(
                    "CV_MTMC_001",
                    f"Invalid softmax denominator {denom!r} during embedding pooling.",
                    registry=registry,
                )
            weights_sm = exp_weights / denom
            pooled_raw = weights_sm @ emb_arr

        if not np.isfinite(pooled_raw).all():
            raise AppError(
                "CV_MTMC_001",
                "Pooled embedding contains NaN or Inf.",
                registry=registry,
            )
        norm = float(np.linalg.norm(pooled_raw))
        if not math.isfinite(norm) or norm < 1e-6:
            raise AppError(
                "CV_MTMC_001",
                f"Pooled embedding norm {norm!r} is below 1e-6 (zero/canceling vectors).",
                registry=registry,
            )
        unit = (pooled_raw / norm).astype(np.float32)
        if not np.isfinite(unit).all():
            raise AppError(
                "CV_MTMC_001",
                "Normalized float32 embedding is non-finite.",
                registry=registry,
            )
        return unit

    def add_observation(
        self,
        track_id: int,
        emb: np.ndarray,
        quality: float,
        *,
        part_vis: tuple[float, float] = (1.0, 1.0),
        attrs: Mapping[str, str] | None = None,
    ) -> TrackletPrototype:
        """Accumulate a quality-weighted observation into track_id's prototype."""
        unit = _l2_normalize(emb)
        w = max(1e-4, float(quality))
        proto = self._tracks.get(track_id)

        if proto is None:
            attr_hist: dict[str, dict[str, float]] = {}
            if attrs:
                for k, v in attrs.items():
                    attr_hist[str(k)] = {str(v): w}
            proto = TrackletPrototype(
                track_id=track_id,
                emb=unit,
                alt_emb=None,
                part_vis=part_vis,
                attr_hist=attr_hist,
                mean_quality=float(quality),
                sample_count=1,
            )
            self._tracks[track_id] = proto
            self._weight_sums[track_id] = w
            return proto

        prev_w = self._weight_sums[track_id]
        new_w = prev_w + w
        cos_sim = float(np.dot(proto.emb, unit))
        if cos_sim < self._alt_cos_threshold:
            # Divergent appearance / pose updates secondary prototype
            if proto.alt_emb is None:
                proto.alt_emb = unit
            else:
                proto.alt_emb = _l2_normalize(0.5 * proto.alt_emb + 0.5 * unit)
        else:
            blended = (proto.emb.astype(np.float64) * prev_w + unit.astype(np.float64) * w) / new_w
            proto.emb = _l2_normalize(blended.astype(np.float32))
            self._weight_sums[track_id] = new_w

        proto.part_vis = (
            max(proto.part_vis[0], float(part_vis[0])),
            max(proto.part_vis[1], float(part_vis[1])),
        )
        n = proto.sample_count
        proto.mean_quality = (proto.mean_quality * n + float(quality)) / float(n + 1)
        proto.sample_count = n + 1

        if attrs:
            for k, v in attrs.items():
                bucket = proto.attr_hist.setdefault(str(k), {})
                bucket[str(v)] = bucket.get(str(v), 0.0) + w

        return proto

    def get_prototype(self, track_id: int) -> TrackletPrototype | None:
        return self._tracks.get(track_id)

    def prune_stale_tracks(self, active_ids: Sequence[int]) -> int:
        active = set(int(tid) for tid in active_ids)
        stale = [tid for tid in self._tracks if tid not in active]
        for tid in stale:
            self._tracks.pop(tid, None)
            self._weight_sums.pop(tid, None)
        return len(stale)

    def clear(self) -> None:
        self._tracks.clear()
        self._weight_sums.clear()
