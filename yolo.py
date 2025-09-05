import os
import cv2
import math
import numpy as np
from collections import deque, defaultdict
from ultralytics import YOLO
import torch
import logging
import time
from typing import Optional, Tuple, Dict, List

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CameraConfig:
    """Хранит параметры, адаптирующие алгоритм под конкретную камеру."""

    def __init__(
            self,
            baseline_ratio: float = 0.5,
            baseline_angle: float = 0.0,
            ratio_threshold: float = 1.6,
            angle_threshold: float = 45.0,
            fall_speed_frames: int = 15,
            lie_duration_frames: int = 30,
            max_track_age: int = 300
    ):
        # Проверка входных параметров
        if baseline_ratio <= 0:
            raise ValueError("baseline_ratio должен быть положительным")
        if ratio_threshold <= 0:
            raise ValueError("ratio_threshold должен быть положительным")
        if angle_threshold < 0:
            raise ValueError("angle_threshold не может быть отрицательным")
        if any(x <= 0 for x in (fall_speed_frames, lie_duration_frames, max_track_age)):
            raise ValueError("Параметры кадров должны быть положительными")

        self.baseline_ratio = baseline_ratio
        self.baseline_angle = baseline_angle
        self.ratio_threshold = ratio_threshold
        self.angle_threshold = angle_threshold
        self.fall_speed_frames = fall_speed_frames
        self.lie_duration_frames = lie_duration_frames
        self.max_track_age = max_track_age
        self.standing_ratio_max = baseline_ratio * 1.5  # Макс. соотношение для стоячего состояния
        self.standing_angle_max = baseline_angle + 30.0  # Макс. угол для стоячего состояния


class PersonState:
    """Сохраняет историю признаков и текущее состояние одного человека."""

    def __init__(self):
        self.ratio_history = deque(maxlen=60)
        self.angle_history = deque(maxlen=60)
        self.state: str = "standing"  # Состояния: standing, falling, lying
        self.fall_start_frame: int = 0  # Кадр начала падения
        self.fall_reported: bool = False
        self.last_seen_frame: int = 0  # Последний кадр обнаружения


class FallDetector:
    """Ядро алгоритма: извлечение признаков и определение падения."""

    def __init__(self, config: CameraConfig, device: Optional[str] = None):
        """
        device: 'cuda', 'cpu' или None. Если None, будет выбран GPU, если доступен,
        иначе CPU. Указывайте явно 'cpu' на системах без NVIDIA для исключения ошибок.
        """
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Используется устройство: {self.device}")

        # Загрузка модели с обработкой исключений
        try:
            self.model = YOLO("yolo11n-pose.pt")  # Исправлено имя модели
        except Exception as e:
            logger.error(f"Ошибка загрузки модели YOLO: {e}")
            raise RuntimeError("Не удалось загрузить модель YOLO")

        self.config = config
        self.person_states: Dict[int, PersonState] = defaultdict(PersonState)
        self.frame_count: int = 0

    @staticmethod
    def _calculate_aspect_ratio(bbox: np.ndarray) -> float:
        """Вычисляет соотношение сторон (height/width) bounding box."""
        height = bbox[3] - bbox[1]
        width = bbox[2] - bbox[0]
        return height / (width + 1e-5)  # Защита от деления на ноль

    @staticmethod
    def _get_valid_keypoints(keypoints: np.ndarray, indices: List[int]) -> List[Optional[np.ndarray]]:
        """Возвращает список валидных ключевых точек по индексам."""
        return [keypoints[i] if i < len(keypoints) and not np.isnan(keypoints[i]).any() else None for i in indices]

    def nose_ankle_angle(self, keypoints: np.ndarray) -> Optional[float]:
        """Возвращает угол между линией «нос–середина лодыжек» и вертикалью."""
        try:
            # Получаем точки с проверкой валидности
            nose, left_ankle, right_ankle = self._get_valid_keypoints(
                keypoints, [0, 15, 16]
            )

            # Проверка наличия ключевых точек
            if not all([nose, left_ankle, right_ankle]):
                return None

            ankle_mid = (left_ankle + right_ankle) / 2.0
            dx = nose[0] - ankle_mid[0]
            dy = ankle_mid[1] - nose[1]  # Ось Y направлена вниз

            # Вычисляем угол относительно вертикали
            angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-5))
            return angle
        except Exception as e:
            logger.warning(f"Ошибка вычисления угла: {e}", exc_info=True)
            return None

    def _clean_old_tracks(self) -> None:
        """Удаляет устаревшие треки старше max_track_age кадров."""
        current_frame = self.frame_count
        to_remove = [
            track_id for track_id, state in self.person_states.items()
            if current_frame - state.last_seen_frame > self.config.max_track_age
        ]
        for track_id in to_remove:
            del self.person_states[track_id]
            logger.debug(f"Удален устаревший трек {track_id}")

    def _update_state(self, state: PersonState, track_id: int, current_ratio: float, current_angle: float) -> None:
        """Обновляет состояние человека на основе текущих признаков."""
        # 1. Стоячее состояние -> Проверка начала падения
        if state.state == "standing":
            if current_ratio > self.config.ratio_threshold and current_angle > self.config.angle_threshold:
                # Проверяем историю для определения резкого изменения
                if len(state.ratio_history) >= self.config.fall_speed_frames:
                    idx = -self.config.fall_speed_frames
                    old_ratio = list(state.ratio_history)[idx]
                    old_angle = list(state.angle_history)[idx]

                    # Проверка был ли человек в стоячем положении ранее
                    if (old_ratio < self.config.standing_ratio_max and
                            old_angle < self.config.standing_angle_max):
                        state.state = "falling"
                        state.fall_start_frame = self.frame_count
                        logger.info(f"Начало падения у трека {track_id}")

        # 2. Состояние падения -> Проверка подтверждения
        elif state.state == "falling":
            # Отмена падения если человек встал
            if current_ratio < self.config.ratio_threshold or current_angle < self.config.angle_threshold:
                state.state = "standing"
                logger.info(f"Отмена падения у трека {track_id}")
            # Подтверждение падения после N кадров
            elif self.frame_count - state.fall_start_frame >= self.config.lie_duration_frames:
                state.state = "lying"
                if not state.fall_reported:
                    state.fall_reported = True
                    logger.warning(f"ПАДЕНИЕ ОБНАРУЖЕНО у трека {track_id}!")

        # 3. Лежачее состояние -> Проверка подъема
        elif state.state == "lying":
            if current_ratio < self.config.ratio_threshold or current_angle < self.config.angle_threshold:
                state.state = "standing"
                state.fall_reported = False  # Сброс для будущих событий
                logger.info(f"Трек {track_id} вернулся в стоячее положение")

    def process_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Обрабатывает кадр, возвращает frame с аннотациями."""
        self.frame_count += 1
        self._clean_old_tracks()

        # Запуск YOLO
        try:
            results = self.model.track(frame, persist=True, verbose=False)
            if not results or len(results) == 0 or not results[0].boxes:
                return frame
        except Exception as e:
            logger.error(f"Ошибка обработки кадра: {e}")
            return frame

        result = results[0]
        annotated_frame = result.plot()

        # Обработка каждого обнаруженного человека
        if result.boxes.id is None:
            return annotated_frame

        for box, keypoints, track_id in zip(result.boxes, result.keypoints, result.boxes.id):
            if box is None or keypoints is None or track_id is None:
                continue

            track_id = int(track_id.item())
            state = self.person_states[track_id]
            state.last_seen_frame = self.frame_count

            # Вычисление признаков
            bbox = box.xyxy[0].cpu().numpy()
            current_ratio = self._calculate_aspect_ratio(bbox)
            current_angle = self.nose_ankle_angle(keypoints.data.cpu().numpy()[0])

            # Пропуск при отсутствии данных
            if current_angle is None:
                continue

            # Обновление истории
            state.ratio_history.append(current_ratio)
            state.angle_history.append(current_angle)

            # Обновление состояния
            self._update_state(state, track_id, current_ratio, current_angle)

            # Визуализация состояния
            color = (0, 255, 0)  # Зеленый - стоячий
            if state.state == "falling":
                color = (0, 255, 255)  # Желтый - падение
            elif state.state == "lying":
                color = (0, 0, 255)  # Красный - лежачий

            cv2.putText(
                annotated_frame,
                f"ID: {track_id} State: {state.state}",
                (int(bbox[0]), int(bbox[1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

            # Если обнаружено падение - рисуем предупреждение
            if state.fall_reported:
                cv2.putText(
                    annotated_frame,
                    "FALL DETECTED!",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
                )

        return annotated_frame


class RTSPStreamProcessor:
    """Обработчик RTSP потока с детекцией падений."""

    def __init__(self, rtsp_url: str, detector: FallDetector,
                 output_file: Optional[str] = None):
        self.rtsp_url = rtsp_url
        self.detector = detector
        self.output_file = output_file
        self.cap = None
        self.writer = None
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0

    def connect(self) -> bool:
        """Устанавливает соединение с RTSP потоком."""
        try:
            self.cap = cv2.VideoCapture(self.rtsp_url)
            if not self.cap.isOpened():
                logger.error(f"Не удалось открыть RTSP поток: {self.rtsp_url}")
                return False

            # Получение параметров видео
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)

            logger.info(f"Подключено к RTSP: {self.rtsp_url}")
            logger.info(f"Разрешение: {width}x{height}, FPS: {fps:.2f}")

            # Инициализация видеозаписи
            if self.output_file:
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                self.writer = cv2.VideoWriter(
                    self.output_file, fourcc, fps, (width, height)
                )
            return True
        except Exception as e:
            logger.error(f"Ошибка подключения: {e}")
            return False

    def process_stream(self) -> None:
        """Основной цикл обработки потока."""
        if not self.connect():
            return

        logger.info("Запуск обработки потока...")
        last_log_time = time.time()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                logger.warning("Потеряно соединение с потоком. Попытка переподключения...")
                self.cap.release()
                time.sleep(2)  # Пауза перед переподключением
                if not self.connect():
                    break
                continue

            # Обработка FPS
            self.frame_count += 1
            current_time = time.time()
            elapsed = current_time - self.start_time
            if elapsed > 1:
                self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.start_time = current_time

            # Обработка кадра детектором
            processed_frame = self.detector.process_frame(frame)

            # Добавление FPS на кадр
            cv2.putText(
                processed_frame,
                f"FPS: {self.fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )

            # Запись в файл
            if self.writer:
                self.writer.write(processed_frame)

            # Отображение результата
            cv2.imshow("Fall Detection - RTSP Stream", processed_frame)

            # Выход по 'q' или ESC
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):  # q или ESC
                break

            # Логирование каждые 5 секунд
            if current_time - last_log_time > 5:
                logger.info(f"Обработано кадров: {self.frame_count}, FPS: {self.fps:.1f}")
                last_log_time = current_time

        # Освобождение ресурсов
        self.cap.release()
        if self.writer:
            self.writer.release()
        cv2.destroyAllWindows()
        logger.info("Обработка потока завершена")


if __name__ == "__main__":
    # Конфигурация для тестовой камеры
    config = CameraConfig(
        baseline_ratio=0.6,
        ratio_threshold=1.8,
        angle_threshold=40,
        fall_speed_frames=10,
        lie_duration_frames=25,
        max_track_age=200
    )

    # Инициализация детектора
    detector = FallDetector(config, device='cuda' if torch.cuda.is_available() else 'cpu')

    # URL RTSP потока (пример)
    rtsp_url = "rtsp://admin:05010108Zz@10.186.77.65:554"

    # Или использование тестового видео
    # rtsp_url = "path/to/video.mp4"

    # Создание и запуск обработчика потока
    stream_processor = RTSPStreamProcessor(
        rtsp_url=rtsp_url,
        detector=detector,
        output_file="output.avi"  # Опционально
    )

    stream_processor.process_stream()