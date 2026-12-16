"""Media ingest protocols, OpenCV/FFmpeg NVDEC sources, and MotionGate."""

from cv_edge_sdk.ingest.ffmpeg_cpu import (
    ActiveHwAccelKind,
    FFmpegCpuSource,
    HwAccelKind,
    SharedCpuBatchFrame,
    SharedCpuFFmpegMultiSource,
    probe_hw_decoders,
)
from cv_edge_sdk.ingest.ffmpeg_nvdec import FFmpegNvdecSource
from cv_edge_sdk.ingest.gpu_motion_gate import GpuMotionGate
from cv_edge_sdk.ingest.motion_gate import (
    BatchCpuMotionGate,
    MotionGate,
    MotionGateConfig,
    MotionGateDecision,
)
from cv_edge_sdk.ingest.nvdec_zero_copy import (
    ZeroCopyNvdecMultiSource,
    is_zero_copy_nvdec_available,
)
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.ingest.protocol import (
    VideoFrame,
    VideoSourceProtocol,
    probe_video_stream,
    probe_video_stream_batch,
)

__all__ = [
    "ActiveHwAccelKind",
    "BatchCpuMotionGate",
    "FFmpegCpuSource",
    "FFmpegNvdecSource",
    "GpuMotionGate",
    "HwAccelKind",
    "MotionGate",
    "MotionGateConfig",
    "MotionGateDecision",
    "OpenCvVideoSource",
    "SharedCpuBatchFrame",
    "SharedCpuFFmpegMultiSource",
    "VideoFrame",
    "VideoSourceProtocol",
    "ZeroCopyNvdecMultiSource",
    "is_zero_copy_nvdec_available",
    "probe_hw_decoders",
    "probe_video_stream",
    "probe_video_stream_batch",
]
