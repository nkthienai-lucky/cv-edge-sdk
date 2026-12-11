"""Class-agnostic Re-ID quality gate, feature pooling, topology, and VectorGallery."""

from cv_edge_sdk.reid.gallery import (
    GalleryHit,
    PythonVectorGallery,
    VectorGallery,
    VectorGalleryProtocol,
    validate_and_normalize_embedding,
)
from cv_edge_sdk.reid.pooling import (
    TrackletPrototype,
    WeightedQualityPooler,
    part_aware_cosine_sim,
)
from cv_edge_sdk.reid.qdrant_gallery import QdrantVectorGallery
from cv_edge_sdk.reid.quality_gate import (
    KeyframeCandidate,
    LazyQualityGate,
    LazyQualityGateConfig,
)
from cv_edge_sdk.reid.topology import (
    CameraCalib,
    CameraProjector,
    CameraTopology,
    StCheckResult,
    TransitionEdge,
    ZoneTransitionEdge,
)

__all__ = [
    "CameraCalib",
    "CameraProjector",
    "CameraTopology",
    "GalleryHit",
    "KeyframeCandidate",
    "LazyQualityGate",
    "LazyQualityGateConfig",
    "PythonVectorGallery",
    "QdrantVectorGallery",
    "StCheckResult",
    "TrackletPrototype",
    "TransitionEdge",
    "VectorGallery",
    "VectorGalleryProtocol",
    "WeightedQualityPooler",
    "ZoneTransitionEdge",
    "part_aware_cosine_sim",
    "validate_and_normalize_embedding",
]
