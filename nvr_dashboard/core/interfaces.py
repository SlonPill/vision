"""
Абстрактные интерфейсы для компонентов системы.
Следуем принципам SOLID: Interface Segregation и Dependency Inversion.
"""
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any, AsyncIterator
import numpy as np
from .models import (
    Camera, Event, User, StreamConfig,
    PerformanceMetrics, NotificationChannel, EventType
)


# ==================== Camera Interfaces ====================

class IStreamBackend(ABC):
    """
    Интерфейс для бэкенда видеопотока (GStreamer, DeepStream, OpenCV).
    Single Responsibility: только захват и декодирование видео.
    """

    @abstractmethod
    def connect(self, rtsp_url: str, config: StreamConfig) -> bool:
        """Подключиться к потоку"""
        pass

    @abstractmethod
    def read_frame(self) -> Optional[np.ndarray]:
        """Прочитать кадр"""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Отключиться от потока"""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Проверить подключение"""
        pass

    @abstractmethod
    def get_stream_info(self) -> Dict[str, Any]:
        """Получить информацию о потоке (fps, resolution, etc.)"""
        pass


class IFrameProcessor(ABC):
    """
    Интерфейс для обработки кадров.
    Может быть AI детектор, энкодер, или любой другой процессор.
    """

    @abstractmethod
    def process(self, frame: np.ndarray) -> Dict[str, Any]:
        """Обработать кадр и вернуть результат"""
        pass

    @abstractmethod
    def initialize(self) -> bool:
        """Инициализировать процессор"""
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """Освободить ресурсы"""
        pass


class IRecorder(ABC):
    """Интерфейс для записи видео"""

    @abstractmethod
    def start_recording(
        self,
        camera_id: str,
        event_id: Optional[str] = None,
        pre_buffer: Optional[List[np.ndarray]] = None
    ) -> str:
        """Начать запись. Возвращает путь к файлу."""
        pass

    @abstractmethod
    def write_frame(self, recording_id: str, frame: np.ndarray) -> bool:
        """Записать кадр"""
        pass

    @abstractmethod
    def stop_recording(self, recording_id: str) -> str:
        """Остановить запись. Возвращает путь к файлу."""
        pass


# ==================== AI Interfaces ====================

class IObjectDetector(ABC):
    """Интерфейс для детекции объектов"""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Детектировать объекты на кадре.
        Returns: List of detections with bbox, class, confidence
        """
        pass

    @abstractmethod
    def load_model(self, model_path: str) -> bool:
        """Загрузить модель"""
        pass


class IPoseEstimator(ABC):
    """Интерфейс для pose estimation"""

    @abstractmethod
    def estimate_pose(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Оценить позу людей на кадре.
        Returns: List of poses with keypoints
        """
        pass


class IFallDetector(ABC):
    """Интерфейс для детекции падений"""

    @abstractmethod
    def detect_fall(
        self,
        frame: np.ndarray,
        pose_data: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Детектировать падения.
        Returns: List of fall events with confidence and metadata
        """
        pass


class IObjectTracker(ABC):
    """Интерфейс для трекинга объектов"""

    @abstractmethod
    def update(self, detections: List[Dict[str, Any]]) -> List[int]:
        """
        Обновить треки на основе детекций.
        Returns: List of track IDs for each detection
        """
        pass

    @abstractmethod
    def get_track_info(self, track_id: int) -> Optional[Dict[str, Any]]:
        """Получить информацию о треке"""
        pass


class IVisionLanguageModel(ABC):
    """
    Интерфейс для Vision-Language моделей (Qwen2.5VL, GPT-4V, etc.).
    Используется для интеллектуального анализа сцен.
    """

    @abstractmethod
    def analyze_frame(self, frame: np.ndarray, prompt: str) -> str:
        """Проанализировать кадр с помощью VLM"""
        pass

    @abstractmethod
    def analyze_event(self, event: Event) -> Dict[str, Any]:
        """Проанализировать событие (например, падение)"""
        pass


# ==================== Storage Interfaces ====================

class IEventStore(ABC):
    """Интерфейс для хранения событий"""

    @abstractmethod
    def save_event(self, event: Event) -> str:
        """Сохранить событие. Возвращает ID."""
        pass

    @abstractmethod
    def get_event(self, event_id: str) -> Optional[Event]:
        """Получить событие по ID"""
        pass

    @abstractmethod
    def query_events(
        self,
        camera_id: Optional[str] = None,
        event_type: Optional[EventType] = None,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
        limit: int = 100
    ) -> List[Event]:
        """Запросить события с фильтрами"""
        pass

    @abstractmethod
    def acknowledge_event(self, event_id: str, user_id: str, notes: str = "") -> bool:
        """Подтвердить обработку события"""
        pass


class IVideoStorage(ABC):
    """Интерфейс для хранения видео"""

    @abstractmethod
    def save_video(self, video_path: str, metadata: Dict[str, Any]) -> str:
        """Сохранить видео с метаданными"""
        pass

    @abstractmethod
    def get_video_path(self, video_id: str) -> Optional[str]:
        """Получить путь к видео"""
        pass

    @abstractmethod
    def cleanup_old_videos(self, days: int) -> int:
        """Удалить старые видео. Возвращает количество удаленных."""
        pass

    @abstractmethod
    def get_storage_stats(self) -> Dict[str, Any]:
        """Получить статистику хранилища (размер, свободное место)"""
        pass


# ==================== Auth Interfaces ====================

class IAuthService(ABC):
    """Интерфейс для аутентификации"""

    @abstractmethod
    def authenticate(self, username: str, password: str) -> Optional[str]:
        """Аутентифицировать пользователя. Возвращает JWT токен."""
        pass

    @abstractmethod
    def verify_token(self, token: str) -> Optional[User]:
        """Проверить токен и вернуть пользователя"""
        pass

    @abstractmethod
    def check_permission(
        self,
        user: User,
        resource: str,
        action: str
    ) -> bool:
        """Проверить права доступа пользователя"""
        pass


class IUserManager(ABC):
    """Интерфейс для управления пользователями"""

    @abstractmethod
    def create_user(self, user: User) -> str:
        """Создать пользователя"""
        pass

    @abstractmethod
    def get_user(self, user_id: str) -> Optional[User]:
        """Получить пользователя"""
        pass

    @abstractmethod
    def update_user(self, user: User) -> bool:
        """Обновить пользователя"""
        pass

    @abstractmethod
    def delete_user(self, user_id: str) -> bool:
        """Удалить пользователя"""
        pass


# ==================== Notification Interfaces ====================

class INotifier(ABC):
    """Базовый интерфейс для отправки уведомлений"""

    @abstractmethod
    def send(self, recipient: str, message: str, **kwargs) -> bool:
        """Отправить уведомление"""
        pass

    @abstractmethod
    def get_channel(self) -> NotificationChannel:
        """Получить тип канала уведомлений"""
        pass


class INotificationService(ABC):
    """Сервис управления уведомлениями"""

    @abstractmethod
    def register_notifier(self, notifier: INotifier) -> None:
        """Зарегистрировать канал уведомлений"""
        pass

    @abstractmethod
    def notify_event(self, event: Event, users: List[User]) -> Dict[str, bool]:
        """
        Отправить уведомление о событии пользователям.
        Returns: dict с результатами отправки по каналам
        """
        pass


# ==================== Metrics Interfaces ====================

class IMetricsCollector(ABC):
    """Интерфейс для сбора метрик"""

    @abstractmethod
    def record_metric(self, metric: PerformanceMetrics) -> None:
        """Записать метрику"""
        pass

    @abstractmethod
    def get_metrics(
        self,
        camera_id: Optional[str] = None,
        hours: int = 1
    ) -> List[PerformanceMetrics]:
        """Получить метрики"""
        pass


# ==================== Configuration Interface ====================

class IConfigProvider(ABC):
    """Интерфейс для работы с конфигурацией"""

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """Получить значение конфигурации"""
        pass

    @abstractmethod
    def set(self, key: str, value: Any) -> bool:
        """Установить значение конфигурации"""
        pass

    @abstractmethod
    def reload(self) -> bool:
        """Перезагрузить конфигурацию"""
        pass


# ==================== Camera Manager Interface ====================

class ICameraManager(ABC):
    """
    Главный интерфейс для управления камерами.
    Координирует работу стримов, AI, записи.
    """

    @abstractmethod
    def add_camera(self, camera: Camera) -> bool:
        """Добавить камеру"""
        pass

    @abstractmethod
    def remove_camera(self, camera_id: str) -> bool:
        """Удалить камеру"""
        pass

    @abstractmethod
    def start_camera(self, camera_id: str) -> bool:
        """Запустить обработку с камеры"""
        pass

    @abstractmethod
    def stop_camera(self, camera_id: str) -> bool:
        """Остановить камеру"""
        pass

    @abstractmethod
    def get_camera_status(self, camera_id: str) -> Optional[Dict[str, Any]]:
        """Получить статус камеры"""
        pass

    @abstractmethod
    async def get_frame_stream(self, camera_id: str) -> AsyncIterator[bytes]:
        """Получить поток кадров (для WebSocket/MJPEG)"""
        pass
