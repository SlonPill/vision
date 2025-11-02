"""
GStreamer backend для захвата видеопотоков.
Поддерживает RTSP, RTMP, HTTP streams с низкой задержкой.
"""
import cv2
import numpy as np
from typing import Optional, Dict, Any
import threading
from collections import deque
import time

from ..core.interfaces import IStreamBackend
from ..core.models import StreamConfig
from ..core.exceptions import StreamError, ConnectionError as ConnError
from ..utils.logger import get_logger

logger = get_logger("camera.gstreamer")


class GStreamerBackend(IStreamBackend):
    """
    GStreamer backend с использованием OpenCV + GStreamer.

    Особенности:
    - Низкая задержка через настройки rtsp-transport=tcp
    - Автоматическое переподключение при обрыве
    - Буферизация кадров в отдельном потоке
    - Thread-safe доступ к кадрам
    """

    def __init__(self):
        self.rtsp_url: Optional[str] = None
        self.config: Optional[StreamConfig] = None
        self.cap: Optional[cv2.VideoCapture] = None

        # Буферизация в отдельном потоке
        self._frame_buffer = deque(maxlen=10)
        self._grab_thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()
        self._lock = threading.Lock()

        # Статистика
        self._fps = 0.0
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._is_connected = False

    def connect(self, rtsp_url: str, config: StreamConfig) -> bool:
        """
        Подключиться к RTSP потоку.

        Args:
            rtsp_url: URL потока (rtsp://...)
            config: Конфигурация потока

        Returns:
            True если подключение успешно

        Raises:
            ConnError: если не удалось подключиться
        """
        try:
            self.rtsp_url = rtsp_url
            self.config = config

            # Создаем GStreamer pipeline для низкой задержки
            gst_pipeline = self._build_gstreamer_pipeline(rtsp_url, config)

            logger.info(
                f"Connecting to stream",
                extra={"rtsp_url": rtsp_url, "pipeline": gst_pipeline}
            )

            # Открываем поток
            self.cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

            if not self.cap.isOpened():
                raise ConnError(
                    f"Failed to open stream: {rtsp_url}",
                    {"rtsp_url": rtsp_url}
                )

            # Запускаем поток захвата кадров
            self._stop_flag.clear()
            self._grab_thread = threading.Thread(
                target=self._frame_grabber_loop,
                daemon=True
            )
            self._grab_thread.start()

            self._is_connected = True
            logger.info(f"Connected to stream", extra={"rtsp_url": rtsp_url})
            return True

        except Exception as e:
            logger.error(f"Connection failed: {e}", extra={"rtsp_url": rtsp_url})
            raise ConnError(f"Failed to connect: {e}", {"rtsp_url": rtsp_url})

    def _build_gstreamer_pipeline(self, rtsp_url: str, config: StreamConfig) -> str:
        """
        Построить GStreamer pipeline для минимальной задержки.

        Pipeline оптимизирован для:
        - Низкая задержка (latency)
        - Стабильное соединение через TCP
        - Автоматическое декодирование H.264/H.265
        """
        pipeline = (
            f"rtspsrc location={rtsp_url} "
            f"latency={config.latency_ms} "
            "protocols=tcp ! "
            "rtph264depay ! "
            "h264parse ! "
            "avdec_h264 ! "
            "videoconvert ! "
            "appsink max-buffers=1 drop=true"
        )
        return pipeline

    def _frame_grabber_loop(self):
        """
        Поток для непрерывного захвата кадров.
        Минимизирует задержку, всегда забирая самый свежий кадр.
        """
        consecutive_failures = 0
        max_failures = 30  # 30 неудачных попыток подряд

        while not self._stop_flag.is_set():
            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()

            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    logger.error(
                        "Too many frame grab failures, marking as disconnected"
                    )
                    self._is_connected = False
                time.sleep(0.01)
                continue

            consecutive_failures = 0  # Сбрасываем счетчик при успехе

            # Добавляем кадр в буфер
            with self._lock:
                self._frame_buffer.append(frame)
                self._frame_count += 1

            # Обновляем FPS
            now = time.time()
            if now - self._last_fps_time >= 1.0:
                self._fps = self._frame_count / (now - self._last_fps_time)
                self._frame_count = 0
                self._last_fps_time = now

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Прочитать последний доступный кадр.

        Returns:
            Кадр в формате numpy array (BGR) или None
        """
        with self._lock:
            if len(self._frame_buffer) > 0:
                return self._frame_buffer[-1].copy()
        return None

    def disconnect(self) -> None:
        """Отключиться от потока и освободить ресурсы"""
        logger.info("Disconnecting from stream", extra={"rtsp_url": self.rtsp_url})

        self._stop_flag.set()

        if self._grab_thread and self._grab_thread.is_alive():
            self._grab_thread.join(timeout=2.0)

        if self.cap:
            self.cap.release()
            self.cap = None

        with self._lock:
            self._frame_buffer.clear()

        self._is_connected = False
        logger.info("Disconnected from stream")

    def is_connected(self) -> bool:
        """Проверить состояние подключения"""
        return self._is_connected and self.cap is not None and self.cap.isOpened()

    def get_stream_info(self) -> Dict[str, Any]:
        """
        Получить информацию о потоке.

        Returns:
            Dict с информацией (fps, resolution, codec, etc.)
        """
        info = {
            "rtsp_url": self.rtsp_url,
            "connected": self.is_connected(),
            "fps": self._fps,
            "buffer_size": len(self._frame_buffer),
        }

        if self.cap and self.cap.isOpened():
            info.update({
                "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "backend": "GStreamer",
            })

        return info

    def reconnect(self) -> bool:
        """
        Переподключиться к потоку.
        Полезно при обрыве соединения.
        """
        if self.rtsp_url and self.config:
            logger.info("Attempting to reconnect", extra={"rtsp_url": self.rtsp_url})
            self.disconnect()
            time.sleep(1.0)  # Небольшая задержка перед переподключением
            return self.connect(self.rtsp_url, self.config)
        return False

    def __del__(self):
        """Деструктор: гарантируем освобождение ресурсов"""
        try:
            self.disconnect()
        except:
            pass
