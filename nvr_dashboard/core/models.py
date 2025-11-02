"""
Базовые модели данных для NVR Dashboard.
Используем dataclasses для типобезопасности и валидации.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class CameraStatus(str, Enum):
    """Статус камеры"""
    ONLINE = "online"
    OFFLINE = "offline"
    ERROR = "error"
    CONNECTING = "connecting"
    RECORDING = "recording"


class EventType(str, Enum):
    """Типы событий"""
    FALL_DETECTED = "fall_detected"
    PERSON_DETECTED = "person_detected"
    MOTION_DETECTED = "motion_detected"
    INTRUSION = "intrusion"
    CAMERA_OFFLINE = "camera_offline"
    SYSTEM_ERROR = "system_error"


class UserRole(str, Enum):
    """Роли пользователей"""
    ADMIN = "admin"
    OPERATOR = "operator"
    VIEWER = "viewer"
    SECURITY_CHIEF = "security_chief"


class NotificationChannel(str, Enum):
    """Каналы уведомлений"""
    EMAIL = "email"
    TELEGRAM = "telegram"
    WEBSOCKET = "websocket"
    SMS = "sms"


@dataclass
class Camera:
    """Модель камеры"""
    id: str
    name: str
    rtsp_url: str
    location: str
    group_id: Optional[str] = None
    status: CameraStatus = CameraStatus.OFFLINE
    enabled: bool = True

    # Настройки детекции падений
    fall_detection_enabled: bool = True
    ratio_threshold: float = 1.6
    angle_threshold: float = 45.0
    velocity_threshold: float = 3.0

    # Настройки записи
    record_continuously: bool = False
    record_on_events: bool = True
    pre_record_seconds: int = 5
    post_record_seconds: int = 10

    # Метаданные
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Валидация после инициализации"""
        if not self.rtsp_url.startswith(('rtsp://', 'rtmp://', 'http://')):
            raise ValueError(f"Invalid RTSP URL: {self.rtsp_url}")


@dataclass
class CameraGroup:
    """Группа камер для организации"""
    id: str
    name: str
    description: str = ""
    camera_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Event:
    """Событие в системе"""
    id: str
    event_type: EventType
    camera_id: str
    timestamp: datetime
    confidence: float = 1.0

    # Данные события
    frame_data: Optional[bytes] = None
    video_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Обработка события
    acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    notes: str = ""


@dataclass
class User:
    """Пользователь системы"""
    id: str
    username: str
    email: str
    password_hash: str
    role: UserRole

    # Права доступа
    camera_groups: List[str] = field(default_factory=list)  # ID групп камер
    enabled: bool = True

    # Настройки уведомлений
    notification_channels: List[NotificationChannel] = field(default_factory=list)
    notification_events: List[EventType] = field(default_factory=list)

    # Метаданные
    created_at: datetime = field(default_factory=datetime.now)
    last_login: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamConfig:
    """Конфигурация видеопотока"""
    width: int = 1920
    height: int = 1080
    fps: int = 25
    codec: str = "h264"
    bitrate: int = 2000000

    # GStreamer/DeepStream настройки
    use_deepstream: bool = False
    gpu_id: int = 0
    batch_size: int = 1

    # Буферизация
    buffer_size: int = 1
    latency_ms: int = 200


@dataclass
class AIModelConfig:
    """Конфигурация AI модели"""
    model_name: str
    model_path: str
    device: str = "cuda"  # cuda, cpu

    # Параметры инференса
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4
    input_size: tuple = (640, 640)

    # Оптимизация
    use_fp16: bool = True
    batch_size: int = 1


@dataclass
class SystemConfig:
    """Глобальная конфигурация системы"""

    # Сервер
    host: str = "0.0.0.0"
    port: int = 8080
    debug: bool = False

    # База данных
    database_url: str = "sqlite:///nvr_dashboard.db"

    # Хранилище видео
    video_storage_path: str = "./recordings"
    max_storage_gb: int = 500
    auto_cleanup_days: int = 30

    # AI сервисы
    fall_detection_model: str = "yolo11n-pose.pt"
    qwen_model: str = "Qwen/Qwen2-VL-7B-Instruct"
    ai_device: str = "cuda"

    # Производительность
    max_cameras: int = 50
    workers_per_camera: int = 1

    # Безопасность
    jwt_secret: str = "change-this-secret-key"
    jwt_expiry_hours: int = 24
    password_min_length: int = 8

    # Логирование
    log_level: str = "INFO"
    log_file: str = "nvr_dashboard.log"


@dataclass
class PerformanceMetrics:
    """Метрики производительности"""
    camera_id: str
    timestamp: datetime

    # FPS и задержка
    fps: float = 0.0
    latency_ms: float = 0.0

    # Использование ресурсов
    cpu_usage: float = 0.0
    memory_mb: float = 0.0
    gpu_usage: float = 0.0

    # Статистика обработки
    frames_processed: int = 0
    events_detected: int = 0
    dropped_frames: int = 0
