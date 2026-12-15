"""Class-agnostic Re-ID quality gate, feature pooling, topology, and VectorGallery."""

from cv_edge_sdk.reid.gallery import (
    GalleryHit,
    PythonVectorGallery,
    VectorGallery,
    VectorGalleryProtocol,
    validate_and_normalize_embedding,
)
from cv_edge_sdk.reid.gpu_zero_copy import extract_reid_batch_gpu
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
    compute_crop_sharpness,
    compute_pairwise_max_iou,
    point_in_polygon,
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
    "compute_crop_sharpness",
    "compute_pairwise_max_iou",
    "extract_reid_batch_gpu",
    "part_aware_cosine_sim",
    "point_in_polygon",
    "validate_and_normalize_embedding",
]
