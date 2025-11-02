"""
NVR Dashboard - Security NVR with AI Fall Detection

Professional video surveillance system with:
- 50+ camera support
- AI fall detection (YOLO Pose)
- Qwen2.5-VL integration
- Real-time web dashboard
- Event recording & notifications
"""

__version__ = "1.0.0"
__author__ = "AI Developer"

from . import core
from . import camera
from . import ai
from . import utils

__all__ = ["core", "camera", "ai", "utils"]
