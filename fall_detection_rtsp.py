"""
Минимальный пример системы определения падений на основе YOLO11‑pose.

Заполняйте переменную ``STREAM_URL`` корректным RTSP‑адресом камеры
или оставьте пустым, чтобы использовать веб‑камеру. При первом запуске
можно выполнить калибровку базовых параметров (аспектное отношение
и угол), чтобы подстроить детектор под угол обзора камеры. Для этого
после запуска нажмите клавишу ``c`` — система соберёт несколько кадров
с человеком в вертикальном положении и рассчитает средние значения.
"""

import os
import cv2
import math
import numpy as np
from collections import deque, defaultdict
from ultralytics import YOLO


class CameraConfig:
    """Хранит параметры, адаптирующие алгоритм под конкретную камеру."""

    def __init__(self,
                 baseline_ratio: float = 0.5,
                 baseline_angle: float = 0.0,
                 ratio_threshold: float = 1.6,
                 angle_threshold: float = 45.0,
                 fall_speed_frames: int = 15,
                 lie_duration_frames: int = 30):
        self.baseline_ratio = baseline_ratio
        self.baseline_angle = baseline_angle
        self.ratio_threshold = ratio_threshold
        self.angle_threshold = angle_threshold
        self.fall_speed_frames = fall_speed_frames
        self.lie_duration_frames = lie_duration_frames


class PersonState:
    """Сохраняет историю признаков и текущее состояние одного человека."""

    def __init__(self):
        self.ratio_history = deque(maxlen=60)
        self.angle_history = deque(maxlen=60)
        self.state = "standing"
        self.last_change_frame = 0
        self.fall_reported = False


class FallDetector:
    """Ядро алгоритма: извлечение признаков и определение падения."""

    def __init__(self, config: CameraConfig):
        # Загрузка модели. Предполагается, что yolo11n-pose.pt лежит в текущем каталоге
        self.model = YOLO("yolo11n-pose.pt")
        self.config = config
        self.person_states: defaultdict[int, PersonState] = defaultdict(PersonState)
        self.frame_count = 0

    @staticmethod
    def nose_ankle_angle(keypoints: np.ndarray) -> float:
        """Возвращает угол между линией «нос–середина лодыжек» и вертикалью."""
        nose = keypoints[0]
        left_ankle = keypoints[15]
        right_ankle = keypoints[16]
        ankle_mid = (left_ankle + right_ankle) / 2.0
        dx = nose[0] - ankle_mid[0]
        dy = ankle_mid[1] - nose[1]
        # atan2 принимает (y, x), но мы хотим угол к вертикали, поэтому меняем местами
        angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-5))
        return angle

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Обрабатывает кадр: выполняет трекинг, обновляет состояния и рисует аннотации."""
        self.frame_count += 1
        results = self.model.track(frame, persist=True)
        # Для каждого обнаруженного объекта
        for box, kp, tid in zip(results[0].boxes, results[0].keypoints, results[0].boxes.id):
            if tid is None:
                continue
            x1, y1, x2, y2 = box.xyxy[0]
            width = float(x2 - x1)
            height = float(y2 - y1)
            if height <= 0:
                continue
            aspect_ratio = width / height
            norm_ratio = aspect_ratio / (self.config.baseline_ratio or 1e-5)
            kp_xy = kp.xy[0].cpu().numpy()
            angle = self.nose_ankle_angle(kp_xy)
            norm_angle = abs(angle - self.config.baseline_angle)

            state = self.person_states[int(tid)]
            state.ratio_history.append(norm_ratio)
            state.angle_history.append(norm_angle)
            is_lying = norm_ratio > self.config.ratio_threshold or norm_angle > self.config.angle_threshold

            # Обновление состояний
            if state.state == "standing" and is_lying:
                state.state = "falling"
                state.last_change_frame = self.frame_count
                state.fall_reported = False
            elif state.state == "falling":
                frames_since = self.frame_count - state.last_change_frame
                if is_lying:
                    if not state.fall_reported and frames_since >= self.config.lie_duration_frames:
                        print(f"Падение зафиксировано (ID={tid}) на кадре {self.frame_count}")
                        state.fall_reported = True
                        state.state = "lying"
                else:
                    state.state = "standing"
            elif state.state == "lying" and not is_lying:
                state.state = "standing"

            # Выбор цвета рамки
            color = (0, 255, 0)  # зелёный
            if state.state == "falling":
                color = (0, 255, 255)
            elif state.state == "lying":
                color = (0, 0, 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"ID{tid} {state.state}", (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return frame


def calibrate_baseline(detector: FallDetector, cap: cv2.VideoCapture, frames_to_collect: int = 60) -> None:
    """Выполняет калибровку базовых параметров по нескольким кадрам со стоящим человеком."""
    ratios = []
    angles = []
    collected = 0
    print("Собираем данные для калибровки. Пожалуйста, встаньте прямо в кадр…")
    while collected < frames_to_collect:
        ret, frame = cap.read()
        if not ret:
            continue
        results = detector.model(frame)
        if len(results[0].boxes) == 0:
            cv2.imshow("Calibration", frame)
            if cv2.waitKey(1) == 27:
                break
            continue
        x1, y1, x2, y2 = results[0].boxes.xyxy[0]
        width = float(x2 - x1)
        height = float(y2 - y1)
        if height > 0:
            aspect_ratio = width / height
            kp = results[0].keypoints[0]
            kp_xy = kp.xy[0].cpu().numpy()
            angle = detector.nose_ankle_angle(kp_xy)
            ratios.append(aspect_ratio)
            angles.append(angle)
            collected += 1
        cv2.imshow("Calibration", frame)
        if cv2.waitKey(1) == 27:
            break
    cv2.destroyWindow("Calibration")
    if ratios:
        detector.config.baseline_ratio = float(sum(ratios) / len(ratios))
    if angles:
        detector.config.baseline_angle = float(sum(angles) / len(angles))
    print(f"Калибровка завершена. baseline_ratio={detector.config.baseline_ratio:.3f}, "
          f"baseline_angle={detector.config.baseline_angle:.2f}")


def main() -> None:
    """Точка входа для запуска детектора с подключением к камере."""
    # Укажите свой RTSP‑адрес здесь или оставьте пустым для встроенной веб‑камеры
    STREAM_URL = ""

    # Используем TCP-транспорт, чтобы снизить потери пакетов
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

    config = CameraConfig()
    detector = FallDetector(config)

    # Открываем поток. Если STREAM_URL пуст, используется веб‑камера (id=0)
    stream_url = "rtsp://admin:05010108Zz@10.186.77.65:554"
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось подключиться к {stream_url}")

    print("Нажмите 'c' для калибровки базовых параметров или любую другую клавишу, чтобы пропустить…")
    # Отображаем первый кадр, ждём нажатия клавиши
    ret, frame = cap.read()
    if ret:
        cv2.imshow("Fall Detection", frame)
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyWindow("Fall Detection")
        if key == ord('c'):
            calibrate_baseline(detector, cap)

    # Главный цикл отображения
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated = detector.process_frame(frame)
        cv2.imshow("Fall Detection", annotated)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()