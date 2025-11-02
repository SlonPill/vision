"""
Camera module: компоненты для работы с видеопотоками.
"""
from .gstreamer_backend import GStreamerBackend
from .deepstream_backend import DeepStreamBackend, create_stream_backend
from .recorder import VideoRecorder

__all__ = [
    "GStreamerBackend",
    "DeepStreamBackend",
    "create_stream_backend",
    "VideoRecorder",
]
