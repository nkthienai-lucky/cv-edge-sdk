"""Taxonomy-agnostic single-camera tracking primitives and UnifiedTracker."""

from cv_edge_sdk.tracking.cbiou import (
    compute_biou_matrix,
    compute_iomin_matrix,
    compute_iou_matrix,
    linear_match,
)
from cv_edge_sdk.tracking.cmc import CMCConfig, SparseFlowCMC
from cv_edge_sdk.tracking.kalman_nsa import (
    KalmanConfig,
    KalmanState,
    initiate_kalman,
    predict_kalman,
    state_to_xyxy,
    update_kalman,
    warp_kalman_state,
)
from cv_edge_sdk.tracking.tracker import (
    PythonUnifiedTracker,
    UnifiedTracker,
    UnifiedTrackerConfig,
)
from cv_edge_sdk.tracking.types import (
    ClosedTrackRecord,
    RawDetection,
    TrackOutput,
    validate_detections,
)

__all__ = [
    "CMCConfig",
    "ClosedTrackRecord",
    "KalmanConfig",
    "KalmanState",
    "PythonUnifiedTracker",
    "RawDetection",
    "SparseFlowCMC",
    "TrackOutput",
    "UnifiedTracker",
    "UnifiedTrackerConfig",
    "compute_biou_matrix",
    "compute_iomin_matrix",
    "compute_iou_matrix",
    "initiate_kalman",
    "linear_match",
    "predict_kalman",
    "state_to_xyxy",
    "update_kalman",
    "validate_detections",
    "warp_kalman_state",
]
