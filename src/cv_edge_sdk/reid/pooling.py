"""Quality-weighted Re-ID feature pooling and part-aware cosine similarity."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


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
) -> float:
    """Compute part-aware cosine similarity handling upper/lower occlusion identically to Rust."""
    qv = _l2_normalize(np.asarray(q, dtype=np.float32))
    pv = _l2_normalize(np.asarray(p, dtype=np.float32))
    if qv.shape != pv.shape or qv.size == 0:
        return 0.0

    full_dot = float(np.dot(qv.astype(np.float64), pv.astype(np.float64)))
    if min(part_vis_q) >= occ_threshold and min(part_vis_p) >= occ_threshold:
        return max(-1.0, min(1.0, full_dot))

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
        embeddings: np.ndarray,
        qualities: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Stateless quality-weighted L2-normalized mean pooling across observations."""
        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim != 2 or embs.shape[0] == 0:
            raise ValueError(f"Expected 2D non-empty embeddings, got shape {embs.shape}")
        weights = np.asarray(qualities, dtype=np.float64).reshape(-1)
        if weights.shape[0] != embs.shape[0]:
            raise ValueError("qualities length must match embeddings rows")
        weights = np.maximum(1e-6, weights)
        norm_embs = np.array([_l2_normalize(row) for row in embs], dtype=np.float64)
        pooled = np.sum(norm_embs * weights[:, None], axis=0)
        return _l2_normalize(pooled.astype(np.float32))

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
