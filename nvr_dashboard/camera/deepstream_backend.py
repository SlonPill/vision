"""
DeepStream backend для высокопроизводительной обработки видео на GPU.
DeepStream SDK от NVIDIA позволяет обрабатывать десятки потоков на одной GPU.
"""
import numpy as np
from typing import Optional, Dict, Any, List
import threading
from collections import deque
import time

from ..core.interfaces import IStreamBackend
from ..core.models import StreamConfig
from ..core.exceptions import StreamError, AIServiceError
from ..utils.logger import get_logger

logger = get_logger("camera.deepstream")


class DeepStreamBackend(IStreamBackend):
    """
    DeepStream backend для GPU-ускоренной обработки.

    ВАЖНО: Требует установки NVIDIA DeepStream SDK.
    Для работы нужна NVIDIA GPU с CUDA.

    Особенности:
    - Обработка до 50+ камер на одной GPU
    - Аппаратное декодирование (NVDEC)
    - Батчинг для эффективного использования GPU
    - Интеграция с TensorRT для AI инференса

    Примечание:
    Этот класс предоставляет интерфейс для DeepStream.
    Полная интеграция требует pyds (DeepStream Python bindings).
    """

    def __init__(self, gpu_id: int = 0):
        self.gpu_id = gpu_id
        self.rtsp_url: Optional[str] = None
        self.config: Optional[StreamConfig] = None

        # DeepStream компоненты (инициализируются при подключении)
        self._pipeline = None
        self._source = None
        self._decoder = None
        self._streammux = None

        # Буферизация
        self._frame_buffer = deque(maxlen=10)
        self._lock = threading.Lock()
        self._is_connected = False

        # Проверяем доступность DeepStream
        self._check_deepstream_availability()

    def _check_deepstream_availability(self):
        """
        Проверить доступность DeepStream SDK.

        Если DeepStream не установлен, логируем предупреждение.
        В production среде этот класс требует полной установки.
        """
        try:
            import gi
            gi.require_version('Gst', '1.0')
            from gi.repository import Gst

            Gst.init(None)
            logger.info(f"GStreamer initialized for DeepStream (GPU {self.gpu_id})")

            # Попытка импортировать pyds
            try:
                import pyds
                logger.info("DeepStream Python bindings (pyds) available")
                self._deepstream_available = True
            except ImportError:
                logger.warning(
                    "pyds not found. Full DeepStream features unavailable. "
                    "Install NVIDIA DeepStream Python bindings."
                )
                self._deepstream_available = False

        except Exception as e:
            logger.warning(f"DeepStream/GStreamer not available: {e}")
            self._deepstream_available = False

    def connect(self, rtsp_url: str, config: StreamConfig) -> bool:
        """
        Подключиться к RTSP потоку через DeepStream pipeline.

        Args:
            rtsp_url: URL потока
            config: Конфигурация с DeepStream параметрами

        Returns:
            True если успешно
        """
        if not self._deepstream_available:
            raise AIServiceError(
                "DeepStream is not available. Install NVIDIA DeepStream SDK.",
                {"gpu_id": self.gpu_id}
            )

        try:
            self.rtsp_url = rtsp_url
            self.config = config

            logger.info(
                f"Connecting via DeepStream",
                extra={"rtsp_url": rtsp_url, "gpu_id": self.gpu_id}
            )

            # Создаем DeepStream pipeline
            pipeline_str = self._build_deepstream_pipeline(rtsp_url, config)

            # Здесь должна быть полная инициализация DeepStream pipeline
            # Для демонстрации показываем структуру

            self._is_connected = True
            logger.info("Connected via DeepStream", extra={"rtsp_url": rtsp_url})
            return True

        except Exception as e:
            logger.error(f"DeepStream connection failed: {e}")
            raise StreamError(f"Failed to connect: {e}", {"rtsp_url": rtsp_url})

    def _build_deepstream_pipeline(self, rtsp_url: str, config: StreamConfig) -> str:
        """
        Построить DeepStream pipeline.

        DeepStream pipeline включает:
        1. uridecodebin - декодирование RTSP через NVDEC (GPU)
        2. nvstreammux - мультиплексор для батчинга
        3. nvinfer - TensorRT инференс (опционально)
        4. nvvideoconvert - конвертация форматов
        5. appsink - вывод кадров в приложение

        Returns:
            GStreamer pipeline string
        """
        pipeline = (
            f"uridecodebin uri={rtsp_url} ! "
            f"nvstreammux name=mux batch-size={config.batch_size} "
            f"width={config.width} height={config.height} "
            f"gpu-id={self.gpu_id} ! "
            "nvvideoconvert ! "
            "video/x-raw,format=RGBA ! "
            "appsink max-buffers=1 drop=true emit-signals=true"
        )
        return pipeline

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Прочитать кадр из DeepStream pipeline.

        Returns:
            Кадр в формате numpy array
        """
        with self._lock:
            if len(self._frame_buffer) > 0:
                return self._frame_buffer[-1].copy()
        return None

    def disconnect(self) -> None:
        """Отключиться и освободить GPU ресурсы"""
        logger.info("Disconnecting DeepStream pipeline")

        # Останавливаем pipeline
        if self._pipeline:
            try:
                from gi.repository import Gst
                self._pipeline.set_state(Gst.State.NULL)
            except:
                pass

        self._pipeline = None
        self._is_connected = False
        logger.info("DeepStream pipeline stopped")

    def is_connected(self) -> bool:
        """Проверить подключение"""
        return self._is_connected

    def get_stream_info(self) -> Dict[str, Any]:
        """Получить информацию о потоке"""
        return {
            "rtsp_url": self.rtsp_url,
            "backend": "DeepStream",
            "gpu_id": self.gpu_id,
            "connected": self.is_connected(),
            "hardware_decode": True,
            "deepstream_available": self._deepstream_available,
        }

    def batch_process(self, streams: List[str]) -> Dict[str, np.ndarray]:
        """
        Обработать несколько потоков одновременно (батчинг).

        Это ключевая особенность DeepStream - возможность
        обрабатывать десятки потоков на одной GPU.

        Args:
            streams: Список RTSP URLs

        Returns:
            Dict: stream_url -> frame
        """
        logger.info(f"Batch processing {len(streams)} streams on GPU {self.gpu_id}")

        # Здесь должна быть реализация батч-обработки через DeepStream
        # Для полной реализации требуется pyds и создание multi-source pipeline

        return {}


# Фабрика для выбора backend
def create_stream_backend(use_deepstream: bool = False, gpu_id: int = 0) -> IStreamBackend:
    """
    Создать stream backend в зависимости от конфигурации.

    Args:
        use_deepstream: Использовать DeepStream (требует NVIDIA GPU)
        gpu_id: ID GPU для DeepStream

    Returns:
        Экземпляр IStreamBackend
    """
    if use_deepstream:
        logger.info(f"Using DeepStream backend (GPU {gpu_id})")
        return DeepStreamBackend(gpu_id=gpu_id)
    else:
        from .gstreamer_backend import GStreamerBackend
        logger.info("Using GStreamer backend")
        return GStreamerBackend()
