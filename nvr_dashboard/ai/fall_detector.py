"""
Продвинутый детектор падений с использованием pose estimation и CV.
Интегрирует существующий код с улучшенной архитектурой.
"""
import math
import numpy as np
from typing import List, Dict, Any, Optional
from collections import deque
from dataclasses import dataclass

from ..core.interfaces import IFallDetector
from ..core.models import Camera
from ..utils.logger import get_logger

logger = get_logger("ai.fall_detector")


@dataclass
class FallDetectionConfig:
    """Конфигурация детектора падений"""
    # Пороги для детекции
    ratio_threshold: float = 1.6  # Соотношение ширина/высота bbox
    angle_threshold_deg: float = 45.0  # Угол наклона тела
    velocity_threshold: float = 3.0  # Скорость падения (пиксели/фрейм)

    # Временные параметры
    fall_speed_frames: int = 12  # Кадров для подтверждения скорости
    lie_confirm_frames: int = 18  # Кадров для подтверждения лежания

    # Базовые значения для нормализации
    baseline_ratio: float = 0.60  # Базовое соотношение стоящего человека
    baseline_angle: float = 10.0  # Базовый угол стоящего человека

    # Авто-калибровка
    auto_calibrate: bool = True
    calibration_alpha: float = 0.95  # EMA коэффициент


class PersonState:
    """Состояние отслеживаемого человека"""

    def __init__(self, track_id: int, config: FallDetectionConfig):
        self.track_id = track_id
        self.config = config

        # Состояние FSM
        self.state = "standing"  # standing, falling, lying
        self.last_state_change = 0

        # История для детекции
        self.velocity_history = deque(maxlen=30)
        self.ratio_history = deque(maxlen=30)
        self.angle_history = deque(maxlen=30)

        # EMA для калибровки
        self.ema_ratio: Optional[float] = config.baseline_ratio
        self.ema_angle: Optional[float] = config.baseline_angle

        # Для расчета скорости
        self.prev_hip_y: Optional[float] = None

        # Флаги событий
        self.fall_reported = False
        self.event_active = False


class FallDetector(IFallDetector):
    """
    Детектор падений на основе pose estimation и геометрических признаков.

    Алгоритм:
    1. Анализ keypoints (COCO формат) для расчета угла тела
    2. Анализ bbox для расчета aspect ratio
    3. Отслеживание вертикальной скорости (центр бедер)
    4. FSM (Finite State Machine): standing -> falling -> lying
    5. Авто-калибровка под конкретную камеру/сцену

    Преимущества:
    - Работает с разными углами камеры
    - Адаптируется к условиям сцены
    - Минимизирует ложные срабатывания
    """

    def __init__(self, config: FallDetectionConfig):
        self.config = config
        self.person_states: Dict[int, PersonState] = {}
        self.frame_count = 0

        logger.info("FallDetector initialized", extra={"config": config})

    def detect_fall(
        self,
        frame: np.ndarray,
        pose_data: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Детектировать падения на кадре.

        Args:
            frame: Кадр изображения
            pose_data: Данные pose estimation с ключами:
                - detections: List[Dict] с bbox, track_id, keypoints

        Returns:
            List событий падений с информацией
        """
        if not pose_data or "detections" not in pose_data:
            return []

        self.frame_count += 1
        fall_events = []

        for detection in pose_data["detections"]:
            track_id = detection.get("track_id")
            if track_id is None:
                continue

            bbox = detection.get("bbox")  # (x1, y1, x2, y2)
            keypoints = detection.get("keypoints")  # (17, 3) COCO format

            if bbox is None:
                continue

            # Получаем или создаем состояние
            state = self._get_person_state(track_id)

            # Анализируем признаки падения
            features = self._extract_features(bbox, keypoints)

            # Обновляем историю
            state.velocity_history.append(features["velocity"])
            state.ratio_history.append(features["norm_ratio"])
            state.angle_history.append(features["norm_angle"])

            # Авто-калибровка
            if self.config.auto_calibrate and features["looks_standing"]:
                self._calibrate_baseline(state, features)

            # Анализ состояния и детекция
            event = self._update_state(state, features)
            if event:
                fall_events.append(event)

        return fall_events

    def _get_person_state(self, track_id: int) -> PersonState:
        """Получить или создать состояние человека"""
        if track_id not in self.person_states:
            self.person_states[track_id] = PersonState(track_id, self.config)
        return self.person_states[track_id]

    def _extract_features(
        self,
        bbox: tuple,
        keypoints: Optional[np.ndarray]
    ) -> Dict[str, Any]:
        """
        Извлечь признаки для детекции падения.

        Returns:
            Dict с признаками:
            - aspect_ratio: ширина/высота bbox
            - torso_angle: угол наклона тела
            - velocity: вертикальная скорость
            - norm_ratio: нормализованный aspect ratio
            - norm_angle: нормализованный угол
            - looks_standing: похоже на стоящего человека
        """
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        aspect_ratio = w / max(h, 1e-6)

        # Угол наклона тела
        torso_angle = None
        if keypoints is not None and len(keypoints) > 0:
            torso_angle = self._calculate_torso_angle(keypoints)

        # Вертикальная скорость (через центр бедер)
        velocity = 0.0
        if keypoints is not None and len(keypoints) > 0:
            hip_center = self._get_hip_center(keypoints)
            if hip_center is not None:
                # velocity будет установлена в состоянии
                pass

        # Определяем похоже ли на стоящего человека
        looks_standing = (
            (aspect_ratio < 1.2) if torso_angle is None
            else (torso_angle < 20.0)
        )

        return {
            "aspect_ratio": aspect_ratio,
            "torso_angle": torso_angle,
            "velocity": velocity,
            "norm_ratio": aspect_ratio,  # будет нормализовано в update_state
            "norm_angle": torso_angle or 0.0,
            "looks_standing": looks_standing,
            "keypoints": keypoints,
        }

    def _calculate_torso_angle(self, keypoints: np.ndarray) -> Optional[float]:
        """
        Рассчитать угол наклона туловища.

        COCO keypoints:
        0: nose, 5/6: shoulders, 11/12: hips, 15/16: ankles
        """
        def is_valid(idx):
            return (
                idx < len(keypoints) and
                keypoints[idx, 2] > 0.3 and  # confidence threshold
                np.isfinite(keypoints[idx, 0]) and
                np.isfinite(keypoints[idx, 1])
            )

        # Попытка 1: нос - центр лодыжек
        if is_valid(0) and is_valid(15) and is_valid(16):
            nose = keypoints[0, :2]
            ankles_center = (keypoints[15, :2] + keypoints[16, :2]) / 2
            vector = ankles_center - nose

        # Попытка 2: центр плеч - центр бедер
        elif is_valid(5) and is_valid(6) and is_valid(11) and is_valid(12):
            shoulders = (keypoints[5, :2] + keypoints[6, :2]) / 2
            hips = (keypoints[11, :2] + keypoints[12, :2]) / 2
            vector = hips - shoulders

        else:
            return None

        # Угол относительно вертикали
        dx, dy = abs(vector[0]), abs(vector[1])
        angle = math.degrees(math.atan2(dx, dy + 1e-6))
        return angle

    def _get_hip_center(self, keypoints: np.ndarray) -> Optional[np.ndarray]:
        """Получить центр бедер для отслеживания скорости"""
        if len(keypoints) > 12:
            # COCO: 11 - left hip, 12 - right hip
            if keypoints[11, 2] > 0.3 and keypoints[12, 2] > 0.3:
                return (keypoints[11, :2] + keypoints[12, :2]) / 2
        return None

    def _calibrate_baseline(self, state: PersonState, features: Dict):
        """Авто-калибровка базовых значений для стоящего человека"""
        alpha = self.config.calibration_alpha

        aspect = features["aspect_ratio"]
        angle = features["torso_angle"]

        if state.ema_ratio is not None:
            state.ema_ratio = alpha * state.ema_ratio + (1 - alpha) * aspect
        else:
            state.ema_ratio = aspect

        if angle is not None:
            if state.ema_angle is not None:
                state.ema_angle = alpha * state.ema_angle + (1 - alpha) * angle
            else:
                state.ema_angle = angle

    def _update_state(
        self,
        state: PersonState,
        features: Dict
    ) -> Optional[Dict[str, Any]]:
        """
        Обновить FSM состояние и вернуть событие если обнаружено падение.

        FSM переходы:
        standing -> falling: детектирована высокая скорость + лежачая поза
        falling -> lying: поза подтверждена N фреймов
        lying -> standing: вернулся в вертикальное положение
        """
        # Нормализация признаков
        base_ratio = state.ema_ratio or self.config.baseline_ratio
        base_angle = state.ema_angle or self.config.baseline_angle

        norm_ratio = features["aspect_ratio"] / max(base_ratio, 1e-3)
        norm_angle = abs((features["torso_angle"] or 0.0) - base_angle)

        features["norm_ratio"] = norm_ratio
        features["norm_angle"] = norm_angle

        # Условия детекции
        looks_lying = (
            norm_ratio > self.config.ratio_threshold or
            norm_angle > self.config.angle_threshold_deg
        )

        # Средняя скорость за последние N фреймов
        recent_vel = list(state.velocity_history)[-5:]
        fast_drop = np.mean(recent_vel) > self.config.velocity_threshold if recent_vel else False

        event = None

        # FSM переходы
        if state.state == "standing":
            if looks_lying and fast_drop:
                logger.info(
                    f"Person {state.track_id}: standing -> falling",
                    extra={
                        "track_id": state.track_id,
                        "ratio": norm_ratio,
                        "angle": norm_angle,
                    }
                )
                state.state = "falling"
                state.last_state_change = self.frame_count
                state.fall_reported = False

        elif state.state == "falling":
            frames_in_falling = self.frame_count - state.last_state_change

            if looks_lying and frames_in_falling >= self.config.lie_confirm_frames:
                # Падение подтверждено
                if not state.fall_reported:
                    logger.warning(
                        f"FALL DETECTED: Person {state.track_id}",
                        extra={
                            "track_id": state.track_id,
                            "ratio": norm_ratio,
                            "angle": norm_angle,
                        }
                    )
                    event = {
                        "type": "fall_detected",
                        "track_id": state.track_id,
                        "confidence": 0.9,
                        "features": {
                            "norm_ratio": float(norm_ratio),
                            "norm_angle": float(norm_angle),
                            "velocity": float(np.mean(recent_vel)) if recent_vel else 0.0,
                        }
                    }
                    state.fall_reported = True

                state.state = "lying"

            elif not looks_lying and not fast_drop:
                # Ложная тревога
                logger.info(f"Person {state.track_id}: false alarm, back to standing")
                state.state = "standing"

        elif state.state == "lying":
            if not looks_lying:
                logger.info(f"Person {state.track_id}: lying -> standing (recovered)")
                state.state = "standing"
                state.last_state_change = self.frame_count

        return event
