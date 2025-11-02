"""
Core module: базовые модели, интерфейсы и исключения.
"""
from .models import (
    Camera, CameraGroup, Event, User,
    CameraStatus, EventType, UserRole, NotificationChannel,
    StreamConfig, AIModelConfig, SystemConfig, PerformanceMetrics
)
from .exceptions import (
    NVRException, CameraException, ConnectionError, StreamError,
    AuthenticationError, AuthorizationError, ConfigurationError,
    StorageError, AIServiceError, NotificationError, ValidationError
)
from .interfaces import (
    IStreamBackend, IFrameProcessor, IRecorder,
    IObjectDetector, IPoseEstimator, IFallDetector, IObjectTracker,
    IVisionLanguageModel, IEventStore, IVideoStorage,
    IAuthService, IUserManager, INotifier, INotificationService,
    IMetricsCollector, IConfigProvider, ICameraManager
)

__all__ = [
    # Models
    "Camera", "CameraGroup", "Event", "User",
    "CameraStatus", "EventType", "UserRole", "NotificationChannel",
    "StreamConfig", "AIModelConfig", "SystemConfig", "PerformanceMetrics",

    # Exceptions
    "NVRException", "CameraException", "ConnectionError", "StreamError",
    "AuthenticationError", "AuthorizationError", "ConfigurationError",
    "StorageError", "AIServiceError", "NotificationError", "ValidationError",

    # Interfaces
    "IStreamBackend", "IFrameProcessor", "IRecorder",
    "IObjectDetector", "IPoseEstimator", "IFallDetector", "IObjectTracker",
    "IVisionLanguageModel", "IEventStore", "IVideoStorage",
    "IAuthService", "IUserManager", "INotifier", "INotificationService",
    "IMetricsCollector", "IConfigProvider", "ICameraManager"
]
