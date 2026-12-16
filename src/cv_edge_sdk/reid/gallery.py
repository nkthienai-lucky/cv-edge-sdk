"""Class-agnostic VectorGallery with O(1) exact_key index, deterministic LRU, and Rust auto."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.reid.pooling import PartLayout, part_aware_cosine_sim, validate_part_layout


@dataclass(frozen=True, slots=True)
class GalleryHit:
    """Result record returned by VectorGallery.search() and lookup_exact_key()."""

    uid: str
    global_id: str
    camera_id: str
    class_label: str
    t_start_ms: int
    t_end_ms: int
    exact_key: str | None
    sim: float
    part_vis: tuple[float, float]
    emb: np.ndarray | None = None
    alt_emb: np.ndarray | None = None


@runtime_checkable
class VectorGalleryProtocol(Protocol):
    """Unified vector gallery contract across Python, Rust SIMD, and Qdrant backends."""

    @property
    def dim(self) -> int: ...

    def __len__(self) -> int: ...

    def upsert(
        self,
        uid: str,
        global_id: str,
        camera_id: str,
        class_label: str,
        t_start_ms: int,
        t_end_ms: int,
        emb: np.ndarray | Sequence[float],
        *,
        alt_emb: np.ndarray | Sequence[float] | None = None,
        part_vis: tuple[float, float] = (1.0, 1.0),
        exact_key: str | None = None,
    ) -> None: ...

    def lookup_exact_key(
        self,
        exact_key: str,
        *,
        class_label: str | None = None,
        include_embeddings: bool = False,
    ) -> list[GalleryHit]: ...

    def search(
        self,
        query_emb: np.ndarray | Sequence[float],
        *,
        top_k: int = 10,
        class_label: str | None = None,
        allowed_classes: Sequence[str] | None = None,
        allowed_camera_ids: Sequence[str] | None = None,
        exclude_camera_id: str | None = None,
        exclude_uids: Sequence[str] | None = None,
        min_t_ms: int | None = None,
        max_t_ms: int | None = None,
        min_sim: float = 0.0,
        part_vis_q: tuple[float, float] = (1.0, 1.0),
    ) -> list[GalleryHit]: ...

    def rebind_global_id(self, old_global_id: str, new_global_id: str) -> int: ...

    def delete_by_uids(self, uids: Sequence[str]) -> int: ...

    def evict_older_than(self, cutoff_ms: int) -> int: ...

    def clear(self) -> None: ...


def _prepare_batch_query_array(
    query_embs: np.ndarray | Sequence[np.ndarray] | Sequence[Sequence[float]],
    dim: int,
    *,
    registry: ErrorRegistry | None = None,
) -> np.ndarray:
    """Validate and convert batch query embeddings to contiguous float32 (Q, dim)."""
    if not isinstance(query_embs, np.ndarray):
        for row in query_embs:
            if isinstance(row, np.ndarray):
                if row.dtype == np.bool_:
                    raise AppError(
                        "CV_MTMC_001", "query_embs must not be boolean", registry=registry
                    )
            else:
                for val in row:
                    if isinstance(val, (bool, np.bool_)):
                        raise AppError(
                            "CV_MTMC_001", "query_embs must not be boolean", registry=registry
                        )
    try:
        raw = np.asarray(query_embs)
        if raw.dtype == np.bool_:
            raise AppError("CV_MTMC_001", "query_embs must not be boolean", registry=registry)
        arr = np.ascontiguousarray(raw, dtype=np.float32)
    except AppError:
        raise
    except (TypeError, ValueError) as exc:
        raise AppError("CV_MTMC_001", f"Invalid query_embs: {exc}", registry=registry) from exc
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise AppError(
            "CV_MTMC_001",
            f"Expected query_embs of shape (Q, {dim}), got {arr.shape}",
            registry=registry,
        )
    return arr


def _normalize_batch_part_vis(
    n_q: int,
    part_vis_q: tuple[float, float] | Sequence[tuple[float, float]] | np.ndarray,
    *,
    registry: ErrorRegistry | None = None,
) -> list[tuple[float, float]]:
    """Expand scalar or sequence part_vis_q into per-query tuples."""
    if isinstance(part_vis_q, np.ndarray):
        if part_vis_q.ndim == 2:
            pv_list = [(float(p[0]), float(p[1])) for p in part_vis_q]
        elif part_vis_q.ndim == 1 and part_vis_q.size == 2:
            p0 = (float(part_vis_q[0]), float(part_vis_q[1]))
            pv_list = [p0] * n_q
        else:
            raise AppError(
                "CV_MTMC_001",
                f"Expected part_vis_q of shape ({n_q}, 2) or (2,), got {part_vis_q.shape}",
                registry=registry,
            )
    elif len(part_vis_q) == 0:
        raise AppError(
            "CV_MTMC_001",
            f"Expected {n_q} part_vis entries, got 0",
            registry=registry,
        )
    elif isinstance(part_vis_q[0], (tuple, list, np.ndarray)):
        pv_list = [(float(p[0]), float(p[1])) for p in part_vis_q]  # type: ignore[index]
    else:
        p0 = (float(part_vis_q[0]), float(part_vis_q[1]))  # type: ignore[arg-type]
        pv_list = [p0] * n_q
    if len(pv_list) != n_q:
        raise AppError(
            "CV_MTMC_001",
            f"Expected {n_q} part_vis entries, got {len(pv_list)}",
            registry=registry,
        )
    return pv_list


def validate_and_normalize_embedding(
    emb: np.ndarray | Sequence[float],
    dim: int,
    *,
    name: str = "emb",
    registry: ErrorRegistry | None = None,
) -> np.ndarray:
    """Validate embedding dtype/dimension/finiteness/norm and L2-normalize to float32."""
    if isinstance(emb, np.ndarray):
        if emb.dtype == np.bool_:
            raise AppError(
                "CV_MTMC_001",
                f"Embedding '{name}' must not be boolean",
                registry=registry,
            )
    else:
        for val in emb:
            if isinstance(val, bool):
                raise AppError(
                    "CV_MTMC_001",
                    f"Embedding '{name}' contains boolean element",
                    registry=registry,
                )

    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != dim:
        raise AppError(
            "CV_MTMC_001",
            f"Embedding '{name}' shape {arr.shape} does not match expected ({dim},)",
            registry=registry,
        )
    if not np.isfinite(arr).all():
        raise AppError(
            "CV_MTMC_001",
            f"Embedding '{name}' contains NaN or Inf",
            registry=registry,
        )
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not math.isfinite(norm) or norm < 1e-6:
        raise AppError(
            "CV_MTMC_001",
            f"Embedding '{name}' norm {norm:.3e} below 1e-6",
            registry=registry,
        )
    return np.asarray(arr.astype(np.float64) / norm, dtype=np.float32)


@dataclass(slots=True)
class _GalleryEntry:
    uid: str
    global_id: str
    camera_id: str
    class_label: str
    t_start_ms: int
    t_end_ms: int
    exact_key: str | None
    emb: np.ndarray
    alt_emb: np.ndarray | None
    part_vis: tuple[float, float]


class PythonVectorGallery:
    """Pure-Python in-memory VectorGallery with O(1) exact_key index and OrderedDict LRU."""

    def __init__(
        self,
        *,
        dim: int = 512,
        max_entries: int | None = None,
        part_layout: PartLayout = "half_split",
        registry: ErrorRegistry | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if max_entries is not None and max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self._dim = int(dim)
        self._max_entries = int(max_entries) if max_entries is not None else None
        self._part_layout: PartLayout = validate_part_layout(part_layout)
        self._registry = registry
        self._entries: OrderedDict[str, _GalleryEntry] = OrderedDict()
        self._exact_index: dict[str, set[str]] = {}

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return len(self._entries)

    def _remove_entry(self, uid: str) -> bool:
        entry = self._entries.pop(uid, None)
        if entry is None:
            return False
        if entry.exact_key is not None:
            bucket = self._exact_index.get(entry.exact_key)
            if bucket is not None:
                bucket.discard(uid)
                if not bucket:
                    self._exact_index.pop(entry.exact_key, None)
        return True

    def upsert(
        self,
        uid: str,
        global_id: str,
        camera_id: str,
        class_label: str,
        t_start_ms: int,
        t_end_ms: int,
        emb: np.ndarray | Sequence[float],
        *,
        alt_emb: np.ndarray | Sequence[float] | None = None,
        part_vis: tuple[float, float] = (1.0, 1.0),
        exact_key: str | None = None,
    ) -> None:
        norm_emb = validate_and_normalize_embedding(
            emb, self._dim, name="emb", registry=self._registry
        )
        norm_alt = (
            validate_and_normalize_embedding(
                alt_emb, self._dim, name="alt_emb", registry=self._registry
            )
            if alt_emb is not None
            else None
        )

        # Remove previous entry index if overwriting existing uid
        self._remove_entry(uid)
        entry = _GalleryEntry(
            uid=uid,
            global_id=global_id,
            camera_id=camera_id,
            class_label=class_label,
            t_start_ms=int(t_start_ms),
            t_end_ms=int(t_end_ms),
            exact_key=exact_key,
            emb=norm_emb,
            alt_emb=norm_alt,
            part_vis=(float(part_vis[0]), float(part_vis[1])),
        )
        self._entries[uid] = entry
        if exact_key is not None:
            self._exact_index.setdefault(exact_key, set()).add(uid)

        while self._max_entries is not None and len(self._entries) > self._max_entries:
            oldest_uid, _ = next(iter(self._entries.items()))
            self._remove_entry(oldest_uid)

    def lookup_exact_key(
        self,
        exact_key: str,
        *,
        class_label: str | None = None,
        include_embeddings: bool = False,
    ) -> list[GalleryHit]:
        uids = sorted(self._exact_index.get(exact_key, ()))
        hits: list[GalleryHit] = []
        for uid in uids:
            entry = self._entries[uid]
            if class_label is not None and entry.class_label != class_label:
                continue
            hits.append(
                GalleryHit(
                    uid=entry.uid,
                    global_id=entry.global_id,
                    camera_id=entry.camera_id,
                    class_label=entry.class_label,
                    t_start_ms=entry.t_start_ms,
                    t_end_ms=entry.t_end_ms,
                    exact_key=entry.exact_key,
                    sim=1.0,
                    part_vis=entry.part_vis,
                    emb=entry.emb.copy() if include_embeddings else None,
                    alt_emb=(
                        entry.alt_emb.copy()
                        if (include_embeddings and entry.alt_emb is not None)
                        else None
                    ),
                )
            )
        return hits

    def search(
        self,
        query_emb: np.ndarray | Sequence[float],
        *,
        top_k: int = 10,
        class_label: str | None = None,
        allowed_classes: Sequence[str] | None = None,
        allowed_camera_ids: Sequence[str] | None = None,
        exclude_camera_id: str | None = None,
        exclude_uids: Sequence[str] | None = None,
        min_t_ms: int | None = None,
        max_t_ms: int | None = None,
        min_sim: float = 0.0,
        part_vis_q: tuple[float, float] = (1.0, 1.0),
    ) -> list[GalleryHit]:
        q_norm = validate_and_normalize_embedding(
            query_emb, self._dim, name="query_emb", registry=self._registry
        )
        if top_k <= 0 or not self._entries:
            return []

        allowed_set = set(allowed_classes) if allowed_classes is not None else None
        allowed_cam_set = set(allowed_camera_ids) if allowed_camera_ids is not None else None
        excluded_uid_set = set(exclude_uids) if exclude_uids is not None else set()

        hits: list[GalleryHit] = []
        for entry in self._entries.values():
            if entry.uid in excluded_uid_set:
                continue
            if allowed_cam_set is not None and entry.camera_id not in allowed_cam_set:
                continue
            if exclude_camera_id is not None and entry.camera_id == exclude_camera_id:
                continue
            if class_label is not None and entry.class_label != class_label:
                continue
            if allowed_set is not None and entry.class_label not in allowed_set:
                continue
            if min_t_ms is not None and entry.t_end_ms < min_t_ms:
                continue
            if max_t_ms is not None and entry.t_start_ms > max_t_ms:
                continue

            sim = part_aware_cosine_sim(
                q_norm,
                entry.emb,
                part_vis_q=part_vis_q,
                part_vis_p=entry.part_vis,
                part_layout=self._part_layout,
            )
            if entry.alt_emb is not None:
                alt_sim = part_aware_cosine_sim(
                    q_norm,
                    entry.alt_emb,
                    part_vis_q=part_vis_q,
                    part_vis_p=entry.part_vis,
                    part_layout=self._part_layout,
                )
                if alt_sim > sim:
                    sim = alt_sim

            if sim < min_sim:
                continue

            hits.append(
                GalleryHit(
                    uid=entry.uid,
                    global_id=entry.global_id,
                    camera_id=entry.camera_id,
                    class_label=entry.class_label,
                    t_start_ms=entry.t_start_ms,
                    t_end_ms=entry.t_end_ms,
                    exact_key=entry.exact_key,
                    sim=float(sim),
                    part_vis=entry.part_vis,
                )
            )

        hits.sort(key=lambda h: (-h.sim, h.uid))
        return hits[:top_k]

    def search_batch(
        self,
        query_embs: np.ndarray | Sequence[np.ndarray] | Sequence[Sequence[float]],
        *,
        top_k: int = 10,
        class_label: str | None = None,
        allowed_classes: Sequence[str] | None = None,
        allowed_camera_ids: Sequence[str] | None = None,
        exclude_camera_id: str | None = None,
        exclude_uids: Sequence[str] | None = None,
        min_t_ms: int | None = None,
        max_t_ms: int | None = None,
        min_sim: float = 0.0,
        part_vis_q: tuple[float, float] | Sequence[tuple[float, float]] = (1.0, 1.0),
    ) -> list[list[GalleryHit]]:
        arr = _prepare_batch_query_array(query_embs, self._dim, registry=self._registry)
        n_q = int(arr.shape[0])
        if n_q == 0:
            return []
        if not np.isfinite(arr).all():
            raise AppError(
                "CV_MTMC_001",
                "Embedding 'query_embs' contains NaN or Inf",
                registry=self._registry,
            )
        norms = np.linalg.norm(arr.astype(np.float64), axis=1)
        if not np.all(np.isfinite(norms)) or bool((norms < 1e-6).any()):
            raise AppError(
                "CV_MTMC_001",
                "Embedding 'query_embs' norm below 1e-6",
                registry=self._registry,
            )
        q_norm = np.asarray(arr.astype(np.float64) / norms[:, None], dtype=np.float32)
        pv_list = _normalize_batch_part_vis(n_q, part_vis_q, registry=self._registry)
        top_k_int = int(top_k)
        if top_k_int <= 0 or not self._entries:
            return [[] for _ in range(n_q)]

        allowed_set = set(allowed_classes) if allowed_classes is not None else None
        allowed_cam_set = set(allowed_camera_ids) if allowed_camera_ids is not None else None
        excluded_uid_set = set(exclude_uids) if exclude_uids is not None else set()

        cands: list[_GalleryEntry] = []
        for entry in self._entries.values():
            if entry.uid in excluded_uid_set:
                continue
            if allowed_cam_set is not None and entry.camera_id not in allowed_cam_set:
                continue
            if exclude_camera_id is not None and entry.camera_id == exclude_camera_id:
                continue
            if class_label is not None and entry.class_label != class_label:
                continue
            if allowed_set is not None and entry.class_label not in allowed_set:
                continue
            if min_t_ms is not None and entry.t_end_ms < min_t_ms:
                continue
            if max_t_ms is not None and entry.t_start_ms > max_t_ms:
                continue
            cands.append(entry)

        if not cands:
            return [[] for _ in range(n_q)]

        q_f64 = q_norm.astype(np.float64)
        g_mat = np.vstack([e.emb for e in cands]).astype(np.float64)
        sims = np.clip(q_f64 @ g_mat.T, -1.0, 1.0)

        alt_pairs = [(j, e.alt_emb) for j, e in enumerate(cands) if e.alt_emb is not None]
        if alt_pairs:
            alt_idx = [j for j, _ in alt_pairs]
            g_alt = np.vstack([ae for _, ae in alt_pairs])
            alt_sims = np.clip(q_f64 @ g_alt.astype(np.float64).T, -1.0, 1.0)
            sims[:, alt_idx] = np.maximum(sims[:, alt_idx], alt_sims)

        occ_threshold = 0.40
        occ_cand_idx = [j for j, e in enumerate(cands) if min(e.part_vis) < occ_threshold]
        min_sim_f = float(min_sim)

        results: list[list[GalleryHit]] = []
        for qi in range(n_q):
            pv_q = pv_list[qi]
            row_sims = sims[qi]
            if min(pv_q) < occ_threshold:
                qv = q_norm[qi]
                row_sims = row_sims.copy()
                for j, entry in enumerate(cands):
                    s = part_aware_cosine_sim(
                        qv,
                        entry.emb,
                        part_vis_q=pv_q,
                        part_vis_p=entry.part_vis,
                        part_layout=self._part_layout,
                    )
                    if entry.alt_emb is not None:
                        s_alt = part_aware_cosine_sim(
                            qv,
                            entry.alt_emb,
                            part_vis_q=pv_q,
                            part_vis_p=entry.part_vis,
                            part_layout=self._part_layout,
                        )
                        if s_alt > s:
                            s = s_alt
                    row_sims[j] = s
            elif occ_cand_idx:
                qv = q_norm[qi]
                row_sims = row_sims.copy()
                for j in occ_cand_idx:
                    entry = cands[j]
                    s = part_aware_cosine_sim(
                        qv,
                        entry.emb,
                        part_vis_q=pv_q,
                        part_vis_p=entry.part_vis,
                        part_layout=self._part_layout,
                    )
                    if entry.alt_emb is not None:
                        s_alt = part_aware_cosine_sim(
                            qv,
                            entry.alt_emb,
                            part_vis_q=pv_q,
                            part_vis_p=entry.part_vis,
                            part_layout=self._part_layout,
                        )
                        if s_alt > s:
                            s = s_alt
                    row_sims[j] = s

            match_idx = np.flatnonzero(row_sims >= min_sim_f)
            if match_idx.size == 0:
                results.append([])
                continue
            hits = [
                GalleryHit(
                    uid=cands[j].uid,
                    global_id=cands[j].global_id,
                    camera_id=cands[j].camera_id,
                    class_label=cands[j].class_label,
                    t_start_ms=cands[j].t_start_ms,
                    t_end_ms=cands[j].t_end_ms,
                    exact_key=cands[j].exact_key,
                    sim=float(row_sims[j]),
                    part_vis=cands[j].part_vis,
                )
                for j in match_idx.tolist()
            ]
            hits.sort(key=lambda h: (-h.sim, h.uid))
            results.append(hits[:top_k_int])
        return results

    def rebind_global_id(self, old_global_id: str, new_global_id: str) -> int:
        changed = 0
        for entry in self._entries.values():
            if entry.global_id == old_global_id:
                entry.global_id = new_global_id
                changed += 1
        return changed

    def delete_by_uids(self, uids: Sequence[str]) -> int:
        removed = 0
        for uid in uids:
            if self._remove_entry(uid):
                removed += 1
        return removed

    def evict_older_than(self, cutoff_ms: int) -> int:
        to_remove = [uid for uid, e in self._entries.items() if e.t_end_ms < cutoff_ms]
        for uid in to_remove:
            self._remove_entry(uid)
        return len(to_remove)

    def clear(self) -> None:
        self._entries.clear()
        self._exact_index.clear()


def _load_rust_gallery_cls() -> Any | None:
    try:
        import cv_edge_sdk_rs

        return getattr(cv_edge_sdk_rs, "PyRustVectorGallery", None)
    except ImportError:
        return None


class VectorGallery:
    """Auto-resolving VectorGallery selecting Rust PyO3 SIMD or Python fallback."""

    def __init__(
        self,
        *,
        dim: int = 512,
        max_entries: int | None = None,
        part_layout: PartLayout = "half_split",
        backend: Literal["auto", "rust", "python"] = "auto",
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._dim = int(dim)
        self._part_layout: PartLayout = validate_part_layout(part_layout)
        self._registry = registry
        rust_cls = None if backend == "python" else _load_rust_gallery_cls()
        if backend == "rust" and rust_cls is None:
            raise ImportError(
                "cv_edge_sdk_rs is not installed; build crates/cv-edge-sdk-rs wheel first"
            )

        if rust_cls is not None:
            self._backend_name = "rust"
            self._impl: Any = rust_cls(self._dim, max_entries, self._part_layout)
        else:
            self._backend_name = "python"
            self._impl = PythonVectorGallery(
                dim=self._dim,
                max_entries=max_entries,
                part_layout=self._part_layout,
                registry=registry,
            )

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return int(len(self._impl))

    @staticmethod
    def _to_rust_vec(vec: np.ndarray | Sequence[float]) -> np.ndarray | list[float]:
        if isinstance(vec, np.ndarray):
            if vec.dtype == np.bool_:
                raise ValueError("CV_MTMC_001: embedding must not be boolean")
            if vec.ndim != 1:
                raise ValueError(f"CV_MTMC_001: embedding must be 1-D, got shape {vec.shape}")
            if vec.dtype in (np.float32, np.float64):
                return np.ascontiguousarray(vec)
            return np.ascontiguousarray(vec, dtype=np.float32)
        if isinstance(vec, (str, bytes)):
            raise ValueError("CV_MTMC_001: embedding must be a numeric 1-D sequence")
        out: list[float] = []
        for x in vec:
            if isinstance(x, bool):
                raise ValueError("CV_MTMC_001: embedding must not contain bool")
            out.append(float(x))
        return out

    def upsert(
        self,
        uid: str,
        global_id: str,
        camera_id: str,
        class_label: str,
        t_start_ms: int,
        t_end_ms: int,
        emb: np.ndarray | Sequence[float],
        *,
        alt_emb: np.ndarray | Sequence[float] | None = None,
        part_vis: tuple[float, float] = (1.0, 1.0),
        exact_key: str | None = None,
    ) -> None:
        if self._backend_name == "python":
            self._impl.upsert(
                uid,
                global_id,
                camera_id,
                class_label,
                t_start_ms,
                t_end_ms,
                emb,
                alt_emb=alt_emb,
                part_vis=part_vis,
                exact_key=exact_key,
            )
            return

        try:
            emb_vec = self._to_rust_vec(emb)
            alt_vec = self._to_rust_vec(alt_emb) if alt_emb is not None else None
            self._impl.upsert(
                uid,
                global_id,
                camera_id,
                class_label,
                int(t_start_ms),
                int(t_end_ms),
                emb_vec,
                alt_vec,
                (float(part_vis[0]), float(part_vis[1])),
                exact_key,
            )
        except (ValueError, TypeError) as exc:
            raise AppError("CV_MTMC_001", str(exc), registry=self._registry) from exc

    def lookup_exact_key(
        self,
        exact_key: str,
        *,
        class_label: str | None = None,
        include_embeddings: bool = False,
    ) -> list[GalleryHit]:
        if self._backend_name == "python":
            return list(
                self._impl.lookup_exact_key(
                    exact_key,
                    class_label=class_label,
                    include_embeddings=include_embeddings,
                )
            )
        rows = self._impl.lookup_exact_key(exact_key, class_label, include_embeddings)
        return [
            GalleryHit(
                uid=str(r[0]),
                global_id=str(r[1]),
                camera_id=str(r[2]),
                class_label=str(r[3]),
                t_start_ms=int(r[4]),
                t_end_ms=int(r[5]),
                exact_key=r[6],
                sim=float(r[7]),
                part_vis=(float(r[8][0]), float(r[8][1])),
                emb=np.asarray(r[9], dtype=np.float32) if r[9] is not None else None,
                alt_emb=np.asarray(r[10], dtype=np.float32) if r[10] is not None else None,
            )
            for r in rows
        ]

    def search(
        self,
        query_emb: np.ndarray | Sequence[float],
        *,
        top_k: int = 10,
        class_label: str | None = None,
        allowed_classes: Sequence[str] | None = None,
        allowed_camera_ids: Sequence[str] | None = None,
        exclude_camera_id: str | None = None,
        exclude_uids: Sequence[str] | None = None,
        min_t_ms: int | None = None,
        max_t_ms: int | None = None,
        min_sim: float = 0.0,
        part_vis_q: tuple[float, float] = (1.0, 1.0),
        approximate: bool = False,
    ) -> list[GalleryHit]:
        if self._backend_name == "python":
            return list(
                self._impl.search(
                    query_emb,
                    top_k=top_k,
                    class_label=class_label,
                    allowed_classes=allowed_classes,
                    allowed_camera_ids=allowed_camera_ids,
                    exclude_camera_id=exclude_camera_id,
                    exclude_uids=exclude_uids,
                    min_t_ms=min_t_ms,
                    max_t_ms=max_t_ms,
                    min_sim=min_sim,
                    part_vis_q=part_vis_q,
                )
            )
        try:
            q_vec = self._to_rust_vec(query_emb)
            if int(top_k) <= 0:
                validate_and_normalize_embedding(q_vec, self._dim, name="query_emb")
                return []
            rows = self._impl.search(
                q_vec,
                int(top_k),
                class_label,
                list(allowed_classes) if allowed_classes is not None else None,
                exclude_camera_id,
                list(exclude_uids) if exclude_uids is not None else None,
                min_t_ms,
                max_t_ms,
                float(min_sim),
                (float(part_vis_q[0]), float(part_vis_q[1])),
                list(allowed_camera_ids) if allowed_camera_ids is not None else None,
                bool(approximate),
            )
        except (ValueError, TypeError) as exc:
            raise AppError("CV_MTMC_001", str(exc), registry=self._registry) from exc
        return [
            GalleryHit(
                uid=str(r[0]),
                global_id=str(r[1]),
                camera_id=str(r[2]),
                class_label=str(r[3]),
                t_start_ms=int(r[4]),
                t_end_ms=int(r[5]),
                exact_key=r[6],
                sim=float(r[7]),
                part_vis=(float(r[8][0]), float(r[8][1])),
            )
            for r in rows
        ]

    def search_batch(
        self,
        query_embs: np.ndarray | Sequence[np.ndarray] | Sequence[Sequence[float]],
        *,
        top_k: int = 10,
        class_label: str | None = None,
        allowed_classes: Sequence[str] | None = None,
        allowed_camera_ids: Sequence[str] | None = None,
        exclude_camera_id: str | None = None,
        exclude_uids: Sequence[str] | None = None,
        min_t_ms: int | None = None,
        max_t_ms: int | None = None,
        min_sim: float = 0.0,
        part_vis_q: tuple[float, float] | Sequence[tuple[float, float]] = (1.0, 1.0),
        approximate: bool = False,
    ) -> list[list[GalleryHit]]:
        if self._backend_name == "python":
            return list(
                self._impl.search_batch(
                    query_embs,
                    top_k=top_k,
                    class_label=class_label,
                    allowed_classes=allowed_classes,
                    allowed_camera_ids=allowed_camera_ids,
                    exclude_camera_id=exclude_camera_id,
                    exclude_uids=exclude_uids,
                    min_t_ms=min_t_ms,
                    max_t_ms=max_t_ms,
                    min_sim=min_sim,
                    part_vis_q=part_vis_q,
                )
            )
        arr = _prepare_batch_query_array(query_embs, self._dim, registry=self._registry)
        n_q = int(arr.shape[0])
        if n_q == 0:
            return []
        if not np.isfinite(arr).all():
            raise AppError(
                "CV_MTMC_001",
                "Embedding 'query_embs' contains NaN or Inf",
                registry=self._registry,
            )
        norms = np.linalg.norm(arr.astype(np.float64), axis=1)
        if not np.all(np.isfinite(norms)) or bool((norms < 1e-6).any()):
            raise AppError(
                "CV_MTMC_001",
                "Embedding 'query_embs' norm below 1e-6",
                registry=self._registry,
            )
        pv_list = _normalize_batch_part_vis(n_q, part_vis_q, registry=self._registry)
        if int(top_k) <= 0:
            return [[] for _ in range(n_q)]
        try:
            batches = self._impl.search_batch(
                arr,
                int(top_k),
                class_label,
                list(allowed_classes) if allowed_classes is not None else None,
                exclude_camera_id,
                list(exclude_uids) if exclude_uids is not None else None,
                min_t_ms,
                max_t_ms,
                float(min_sim),
                pv_list,
                list(allowed_camera_ids) if allowed_camera_ids is not None else None,
                bool(approximate),
            )
        except (ValueError, TypeError) as exc:
            raise AppError("CV_MTMC_001", str(exc), registry=self._registry) from exc
        return [
            [
                GalleryHit(
                    uid=str(r[0]),
                    global_id=str(r[1]),
                    camera_id=str(r[2]),
                    class_label=str(r[3]),
                    t_start_ms=int(r[4]),
                    t_end_ms=int(r[5]),
                    exact_key=r[6],
                    sim=float(r[7]),
                    part_vis=(float(r[8][0]), float(r[8][1])),
                )
                for r in rows
            ]
            for rows in batches
        ]

    def rebind_global_id(self, old_global_id: str, new_global_id: str) -> int:
        return int(self._impl.rebind_global_id(old_global_id, new_global_id))

    def delete_by_uids(self, uids: Sequence[str]) -> int:
        return int(self._impl.delete_by_uids(list(uids)))

    def evict_older_than(self, cutoff_ms: int) -> int:
        return int(self._impl.evict_older_than(int(cutoff_ms)))

    def clear(self) -> None:
        self._impl.clear()
