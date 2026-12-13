"""Optional Qdrant-backed VectorGallery isolated for the `[qdrant]` extra."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import numpy as np

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry
from cv_edge_sdk.reid.gallery import (
    GalleryHit,
    PythonVectorGallery,
    validate_and_normalize_embedding,
)


def _point_uuid(uid: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, uid))


class QdrantVectorGallery:
    """Qdrant vector gallery with lazy `qdrant_client` import and local shadow fallback."""

    def __init__(
        self,
        *,
        collection_name: str = "cv_edge_sdk_tracks",
        dim: int = 512,
        url: str | None = None,
        location: str | None = ":memory:",
        client: Any | None = None,
        use_shadow_fallback: bool = True,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._collection_name = collection_name
        self._dim = int(dim)
        self._registry = registry
        self._shadow = PythonVectorGallery(dim=self._dim, registry=registry)
        self._use_shadow_fallback = use_shadow_fallback

        try:
            from qdrant_client import QdrantClient, models

            self._models = models
            if client is not None:
                self._client = client
            elif url is not None:
                self._client = QdrantClient(url=url)
            else:
                self._client = QdrantClient(location=location or ":memory:")

            if not self._client.collection_exists(self._collection_name):
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=models.VectorParams(
                        size=self._dim,
                        distance=models.Distance.COSINE,
                    ),
                )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                "CV_MTMC_002",
                f"Failed to initialize QdrantVectorGallery ({collection_name}): {exc}",
                registry=registry,
            ) from exc

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return len(self._shadow)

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
        self._shadow.upsert(
            uid,
            global_id,
            camera_id,
            class_label,
            t_start_ms,
            t_end_ms,
            norm_emb,
            alt_emb=alt_emb,
            part_vis=part_vis,
            exact_key=exact_key,
        )
        models = self._models
        payload: dict[str, Any] = {
            "uid": uid,
            "global_id": global_id,
            "camera_id": camera_id,
            "class_label": class_label,
            "t_start_ms": int(t_start_ms),
            "t_end_ms": int(t_end_ms),
            "exact_key": exact_key,
            "part_vis": [float(part_vis[0]), float(part_vis[1])],
        }
        try:
            self._client.upsert(
                collection_name=self._collection_name,
                points=[
                    models.PointStruct(
                        id=_point_uuid(uid),
                        vector=norm_emb.tolist(),
                        payload=payload,
                    )
                ],
            )
        except Exception as exc:
            if not self._use_shadow_fallback:
                raise AppError(
                    "CV_MTMC_002",
                    f"Qdrant upsert failed: {exc}",
                    registry=self._registry,
                ) from exc

    def lookup_exact_key(
        self,
        exact_key: str,
        *,
        class_label: str | None = None,
        include_embeddings: bool = False,
    ) -> list[GalleryHit]:
        return self._shadow.lookup_exact_key(
            exact_key,
            class_label=class_label,
            include_embeddings=include_embeddings,
        )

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
        if top_k <= 0:
            return []
        if allowed_camera_ids is not None and len(allowed_camera_ids) == 0:
            return []

        models = self._models
        must: list[Any] = []
        must_not: list[Any] = []
        if class_label is not None:
            must.append(
                models.FieldCondition(key="class_label", match=models.MatchValue(value=class_label))
            )
        if allowed_classes is not None:
            must.append(
                models.FieldCondition(
                    key="class_label", match=models.MatchAny(any=list(allowed_classes))
                )
            )
        if allowed_camera_ids is not None:
            must.append(
                models.FieldCondition(
                    key="camera_id", match=models.MatchAny(any=list(allowed_camera_ids))
                )
            )
        if exclude_camera_id is not None:
            must_not.append(
                models.FieldCondition(
                    key="camera_id", match=models.MatchValue(value=exclude_camera_id)
                )
            )
        if exclude_uids:
            must_not.append(
                models.FieldCondition(key="uid", match=models.MatchAny(any=list(exclude_uids)))
            )
        if min_t_ms is not None:
            must.append(
                models.FieldCondition(key="t_end_ms", range=models.Range(gte=int(min_t_ms)))
            )
        if max_t_ms is not None:
            must.append(
                models.FieldCondition(key="t_start_ms", range=models.Range(lte=int(max_t_ms)))
            )

        q_filter = models.Filter(must=must or None, must_not=must_not or None)
        try:
            response = self._client.query_points(
                collection_name=self._collection_name,
                query=q_norm.tolist(),
                query_filter=q_filter,
                limit=int(top_k),
                score_threshold=float(min_sim) if min_sim > -1.0 else None,
            )
            hits: list[GalleryHit] = []
            for pt in response.points:
                pl = pt.payload or {}
                pv = pl.get("part_vis") or [1.0, 1.0]
                hits.append(
                    GalleryHit(
                        uid=str(pl["uid"]),
                        global_id=str(pl["global_id"]),
                        camera_id=str(pl["camera_id"]),
                        class_label=str(pl["class_label"]),
                        t_start_ms=int(pl["t_start_ms"]),
                        t_end_ms=int(pl["t_end_ms"]),
                        exact_key=pl.get("exact_key"),
                        sim=float(pt.score),
                        part_vis=(float(pv[0]), float(pv[1])),
                    )
                )
            hits.sort(key=lambda h: (-h.sim, h.uid))
            return hits[:top_k]
        except Exception as exc:
            if not self._use_shadow_fallback:
                raise AppError(
                    "CV_MTMC_002",
                    f"Qdrant search failed: {exc}",
                    registry=self._registry,
                ) from exc
            return self._shadow.search(
                q_norm,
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

    def rebind_global_id(self, old_global_id: str, new_global_id: str) -> int:
        count = self._shadow.rebind_global_id(old_global_id, new_global_id)
        models = self._models
        try:
            self._client.set_payload(
                collection_name=self._collection_name,
                payload={"global_id": new_global_id},
                points=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="global_id",
                            match=models.MatchValue(value=old_global_id),
                        )
                    ]
                ),
            )
        except Exception as exc:
            if not self._use_shadow_fallback:
                raise AppError(
                    "CV_MTMC_002",
                    f"Qdrant rebind_global_id failed: {exc}",
                    registry=self._registry,
                ) from exc
        return count

    def delete_by_uids(self, uids: Sequence[str]) -> int:
        count = self._shadow.delete_by_uids(uids)
        if not uids:
            return count
        models = self._models
        try:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(points=[_point_uuid(u) for u in uids]),
            )
        except Exception as exc:
            if not self._use_shadow_fallback:
                raise AppError(
                    "CV_MTMC_002",
                    f"Qdrant delete_by_uids failed: {exc}",
                    registry=self._registry,
                ) from exc
        return count

    def evict_older_than(self, cutoff_ms: int) -> int:
        count = self._shadow.evict_older_than(cutoff_ms)
        models = self._models
        try:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="t_end_ms",
                                range=models.Range(lt=int(cutoff_ms)),
                            )
                        ]
                    )
                ),
            )
        except Exception as exc:
            if not self._use_shadow_fallback:
                raise AppError(
                    "CV_MTMC_002",
                    f"Qdrant evict_older_than failed: {exc}",
                    registry=self._registry,
                ) from exc
        return count

    def clear(self) -> None:
        self._shadow.clear()
        models = self._models
        try:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.FilterSelector(filter=models.Filter()),
            )
        except Exception as exc:
            if not self._use_shadow_fallback:
                raise AppError(
                    "CV_MTMC_002",
                    f"Qdrant clear failed: {exc}",
                    registry=self._registry,
                ) from exc
