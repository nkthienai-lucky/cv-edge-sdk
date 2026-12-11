"""Media ingest protocols, OpenCV/FFmpeg NVDEC sources, and MotionGate."""

from cv_edge_sdk.ingest.ffmpeg_nvdec import FFmpegNvdecSource
from cv_edge_sdk.ingest.motion_gate import (
    MotionGate,
    MotionGateConfig,
    MotionGateDecision,
)
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.ingest.protocol import (
    VideoFrame,
    VideoSourceProtocol,
    probe_video_stream,
)

__all__ = [
    "FFmpegNvdecSource",
    "MotionGate",
    "MotionGateConfig",
    "MotionGateDecision",
    "OpenCvVideoSource",
    "VideoFrame",
    "VideoSourceProtocol",
    "probe_video_stream",
]
