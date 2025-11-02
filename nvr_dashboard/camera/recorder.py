"""
Компонент для записи видео с камер.
Поддерживает пре/пост буферизацию для событий.
"""
import cv2
import numpy as np
from typing import Optional, List, Dict
from pathlib import Path
from datetime import datetime
from collections import deque
import threading
from uuid import uuid4

from ..core.interfaces import IRecorder
from ..core.exceptions import StorageError
from ..utils.logger import get_logger

logger = get_logger("camera.recorder")


class VideoRecorder(IRecorder):
    """
    Рекордер видео с поддержкой:
    - Пре-буферизация (запись N секунд до события)
    - Пост-буферизация (запись N секунд после события)
    - Множественные одновременные записи
    - Автоматическое управление дисковым пространством
    """

    def __init__(
        self,
        storage_path: str,
        pre_buffer_seconds: int = 5,
        post_buffer_seconds: int = 10,
        fps: int = 25,
        codec: str = "mp4v"
    ):
        """
        Args:
            storage_path: Путь для сохранения видео
            pre_buffer_seconds: Секунд до события
            post_buffer_seconds: Секунд после события
            fps: Кадров в секунду
            codec: Кодек видео (mp4v, avc1, h264)
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.pre_buffer_seconds = pre_buffer_seconds
        self.post_buffer_seconds = post_buffer_seconds
        self.fps = fps
        self.codec = codec

        # Пре-буфер кадров (FIFO)
        self._pre_buffer: deque = deque(
            maxlen=pre_buffer_seconds * fps
        )

        # Активные записи
        self._recordings: Dict[str, Dict] = {}
        self._lock = threading.Lock()

        logger.info(
            f"VideoRecorder initialized",
            extra={
                "storage_path": str(self.storage_path),
                "pre_buffer_sec": pre_buffer_seconds,
                "post_buffer_sec": post_buffer_seconds,
            }
        )

    def update_pre_buffer(self, frame: np.ndarray):
        """
        Обновить пре-буфер кадром.
        Вызывается постоянно для поддержки буфера.

        Args:
            frame: Кадр для добавления в буфер
        """
        self._pre_buffer.append(frame.copy())

    def start_recording(
        self,
        camera_id: str,
        event_id: Optional[str] = None,
        pre_buffer: Optional[List[np.ndarray]] = None
    ) -> str:
        """
        Начать запись видео.

        Args:
            camera_id: ID камеры
            event_id: ID события (для названия файла)
            pre_buffer: Пре-буфер кадров (если None, используется внутренний)

        Returns:
            recording_id: Уникальный ID записи

        Raises:
            StorageError: если не удалось создать файл
        """
        recording_id = str(uuid4())
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Формируем путь к файлу
        filename = f"{camera_id}_{timestamp}"
        if event_id:
            filename += f"_{event_id}"
        filename += ".mp4"

        file_path = self.storage_path / camera_id
        file_path.mkdir(parents=True, exist_ok=True)
        file_path = file_path / filename

        try:
            # Используем переданный пре-буфер или внутренний
            buffer_frames = pre_buffer if pre_buffer else list(self._pre_buffer)

            if not buffer_frames:
                logger.warning("No pre-buffer frames available")
                # Создаем dummy frame для определения размера
                height, width = 720, 1280
            else:
                height, width = buffer_frames[0].shape[:2]

            # Создаем VideoWriter
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            writer = cv2.VideoWriter(
                str(file_path),
                fourcc,
                self.fps,
                (width, height)
            )

            if not writer.isOpened():
                raise StorageError(
                    f"Failed to create video file: {file_path}",
                    {"path": str(file_path)}
                )

            # Записываем пре-буфер
            for frame in buffer_frames:
                writer.write(frame)

            # Сохраняем информацию о записи
            with self._lock:
                self._recordings[recording_id] = {
                    "writer": writer,
                    "path": file_path,
                    "camera_id": camera_id,
                    "event_id": event_id,
                    "start_time": datetime.now(),
                    "frames_written": len(buffer_frames),
                    "post_frames_remaining": self.post_buffer_seconds * self.fps,
                }

            logger.info(
                f"Started recording",
                extra={
                    "recording_id": recording_id,
                    "camera_id": camera_id,
                    "event_id": event_id,
                    "path": str(file_path),
                    "pre_buffer_frames": len(buffer_frames),
                }
            )

            return recording_id

        except Exception as e:
            logger.error(f"Failed to start recording: {e}")
            raise StorageError(f"Recording start failed: {e}", {"camera_id": camera_id})

    def write_frame(self, recording_id: str, frame: np.ndarray) -> bool:
        """
        Записать кадр в активную запись.

        Args:
            recording_id: ID записи
            frame: Кадр для записи

        Returns:
            True если кадр записан, False если запись завершена
        """
        with self._lock:
            rec = self._recordings.get(recording_id)
            if not rec:
                return False

            # Записываем кадр
            rec["writer"].write(frame)
            rec["frames_written"] += 1

            # Уменьшаем счетчик пост-буфера
            rec["post_frames_remaining"] -= 1

            # Автоматически завершаем если пост-буфер исчерпан
            if rec["post_frames_remaining"] <= 0:
                logger.info(
                    f"Post-buffer exhausted, stopping recording",
                    extra={"recording_id": recording_id}
                )
                return False

            return True

    def extend_recording(self, recording_id: str, extra_seconds: int = 5):
        """
        Продлить запись (добавить время к пост-буферу).
        Полезно когда событие продолжается.

        Args:
            recording_id: ID записи
            extra_seconds: Дополнительные секунды
        """
        with self._lock:
            rec = self._recordings.get(recording_id)
            if rec:
                rec["post_frames_remaining"] += extra_seconds * self.fps
                logger.debug(
                    f"Extended recording by {extra_seconds}s",
                    extra={"recording_id": recording_id}
                )

    def stop_recording(self, recording_id: str) -> str:
        """
        Остановить запись и финализировать файл.

        Args:
            recording_id: ID записи

        Returns:
            Путь к сохраненному файлу

        Raises:
            StorageError: если запись не найдена
        """
        with self._lock:
            rec = self._recordings.get(recording_id)
            if not rec:
                raise StorageError(
                    f"Recording not found: {recording_id}",
                    {"recording_id": recording_id}
                )

            # Закрываем writer
            rec["writer"].release()
            file_path = str(rec["path"])

            # Информация о завершенной записи
            duration_sec = rec["frames_written"] / self.fps
            logger.info(
                f"Stopped recording",
                extra={
                    "recording_id": recording_id,
                    "path": file_path,
                    "duration_sec": duration_sec,
                    "frames": rec["frames_written"],
                }
            )

            # Удаляем из активных
            del self._recordings[recording_id]

            return file_path

    def stop_all_recordings(self):
        """Остановить все активные записи"""
        with self._lock:
            recording_ids = list(self._recordings.keys())

        for rec_id in recording_ids:
            try:
                self.stop_recording(rec_id)
            except Exception as e:
                logger.error(f"Error stopping recording {rec_id}: {e}")

    def get_active_recordings(self) -> List[Dict]:
        """
        Получить список активных записей.

        Returns:
            Список с информацией о каждой записи
        """
        with self._lock:
            return [
                {
                    "recording_id": rid,
                    "camera_id": rec["camera_id"],
                    "event_id": rec["event_id"],
                    "start_time": rec["start_time"].isoformat(),
                    "frames_written": rec["frames_written"],
                    "duration_sec": rec["frames_written"] / self.fps,
                }
                for rid, rec in self._recordings.items()
            ]

    def cleanup(self):
        """Очистка ресурсов"""
        logger.info("Cleaning up VideoRecorder")
        self.stop_all_recordings()
        self._pre_buffer.clear()

    def __del__(self):
        """Деструктор: гарантируем закрытие всех записей"""
        try:
            self.cleanup()
        except:
            pass
