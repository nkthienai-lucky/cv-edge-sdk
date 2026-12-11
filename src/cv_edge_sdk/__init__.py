"""Shared thin Edge Computer Vision SDK."""

import os

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|timeout;5000000",
)

__version__ = "0.1.0"
__all__ = ["__version__"]
