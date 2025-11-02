"""
AI module: компоненты для AI обработки видео.
"""
from .fall_detector import FallDetector, FallDetectionConfig, PersonState
from .qwen_service import QwenVLService
from .object_tracker import ObjectTracker, KalmanBoxTracker

__all__ = [
    "FallDetector",
    "FallDetectionConfig",
    "PersonState",
    "QwenVLService",
    "ObjectTracker",
    "KalmanBoxTracker",
]
