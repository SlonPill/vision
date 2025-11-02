"""
Трекер объектов для отслеживания людей между кадрами.
Использует IoU и Kalman фильтр для стабильного трекинга.
"""
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import cv2

from ..core.interfaces import IObjectTracker
from ..utils.logger import get_logger

logger = get_logger("ai.tracker")


class KalmanBoxTracker:
    """
    Kalman фильтр для трекинга bbox.
    Предсказывает положение объекта между детекциями.
    """
    count = 0

    def __init__(self, bbox: np.ndarray):
        """
        Args:
            bbox: [x1, y1, x2, y2]
        """
        # Создаем Kalman фильтр
        # State: [x_center, y_center, scale, ratio, vx, vy, vs]
        self.kf = cv2.KalmanFilter(7, 4)

        # Transition matrix
        self.kf.transitionMatrix = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ], dtype=np.float32)

        # Measurement matrix
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ], dtype=np.float32)

        # Noise covariances
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 0.01
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1.0

        # Initialize state
        self.kf.statePost = self._bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def _bbox_to_z(self, bbox: np.ndarray) -> np.ndarray:
        """
        Конвертировать bbox [x1,y1,x2,y2] в state [cx,cy,s,r]
        где cx,cy - центр, s - площадь, r - aspect ratio
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2
        y = bbox[1] + h / 2
        s = w * h
        r = w / float(h)
        return np.array([[x], [y], [s], [r], [0], [0], [0]], dtype=np.float32)

    def _z_to_bbox(self, z: np.ndarray) -> np.ndarray:
        """Конвертировать state обратно в bbox"""
        w = np.sqrt(z[2] * z[3])
        h = z[2] / w
        x1 = z[0] - w / 2
        y1 = z[1] - h / 2
        x2 = z[0] + w / 2
        y2 = z[1] + h / 2
        return np.array([x1[0], y1[0], x2[0], y2[0]])

    def predict(self) -> np.ndarray:
        """Предсказать следующее положение"""
        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1
        self.history.append(self._z_to_bbox(self.kf.statePost))
        return self.history[-1]

    def update(self, bbox: np.ndarray):
        """Обновить с новым измерением"""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.correct(self._bbox_to_z(bbox))

    def get_state(self) -> np.ndarray:
        """Получить текущий bbox"""
        return self._z_to_bbox(self.kf.statePost)


class ObjectTracker(IObjectTracker):
    """
    SORT-подобный трекер с IoU matching и Kalman фильтром.

    Алгоритм:
    1. Предсказать положение всех треков (Kalman)
    2. Ассоциировать с новыми детекциями (Hungarian + IoU)
    3. Обновить совпавшие треки
    4. Создать новые треки для неассоциированных детекций
    5. Удалить потерянные треки

    Преимущества:
    - Стабильный трекинг при окклюзиях
    - Работает в реальном времени
    - Простая реализация
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3
    ):
        """
        Args:
            max_age: Максимум кадров без детекции перед удалением
            min_hits: Минимум попаданий перед подтверждением трека
            iou_threshold: Порог IoU для сопоставления
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

        logger.info(
            "ObjectTracker initialized",
            extra={
                "max_age": max_age,
                "min_hits": min_hits,
                "iou_threshold": iou_threshold
            }
        )

    @staticmethod
    def _iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """Рассчитать IoU между двумя bbox"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])

        union = area1 + area2 - intersection

        return intersection / (union + 1e-6)

    def _associate_detections_to_trackers(
        self,
        detections: np.ndarray,
        trackers: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Ассоциировать детекции с треками используя IoU.

        Returns:
            matched_indices: (N, 2) индексы совпавших детекций и треков
            unmatched_detections: индексы несовпавших детекций
            unmatched_trackers: индексы несовпавших треков
        """
        if len(trackers) == 0:
            return (
                np.empty((0, 2), dtype=int),
                np.arange(len(detections)),
                np.empty((0,), dtype=int)
            )

        # Матрица IoU
        iou_matrix = np.zeros((len(detections), len(trackers)))
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                iou_matrix[d, t] = self._iou(det, trk)

        # Жадный алгоритм сопоставления
        # (для production лучше использовать Hungarian algorithm)
        matched_indices = []
        unmatched_detections = list(range(len(detections)))
        unmatched_trackers = list(range(len(trackers)))

        for _ in range(min(len(detections), len(trackers))):
            # Находим максимальный IoU
            max_iou = iou_matrix.max()
            if max_iou < self.iou_threshold:
                break

            max_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            d, t = max_idx

            matched_indices.append([d, t])
            unmatched_detections.remove(d)
            unmatched_trackers.remove(t)

            # Обнуляем строку и столбец
            iou_matrix[d, :] = 0
            iou_matrix[:, t] = 0

        matched_indices = np.array(matched_indices) if matched_indices else np.empty((0, 2), dtype=int)
        return matched_indices, np.array(unmatched_detections), np.array(unmatched_trackers)

    def update(self, detections: List[Dict[str, Any]]) -> List[int]:
        """
        Обновить треки с новыми детекциями.

        Args:
            detections: Список детекций с ключами:
                - bbox: [x1, y1, x2, y2]
                - confidence: float (опционально)
                - class_id: int (опционально)

        Returns:
            Список track_id для каждой детекции
        """
        self.frame_count += 1

        # Конвертируем детекции в numpy array
        if len(detections) > 0:
            dets = np.array([d["bbox"] for d in detections])
        else:
            dets = np.empty((0, 4))

        # Предсказываем положение всех треков
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()
            trks[t, :] = pos
            if np.any(np.isnan(pos)):
                to_del.append(t)

        # Удаляем невалидные треки
        for t in reversed(to_del):
            self.trackers.pop(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))

        # Ассоциация
        matched, unmatched_dets, unmatched_trks = self._associate_detections_to_trackers(
            dets, trks
        )

        # Обновляем совпавшие треки
        for m in matched:
            self.trackers[m[1]].update(dets[m[0]])

        # Создаем новые треки для несовпавших детекций
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i])
            self.trackers.append(trk)

        # Удаляем мертвые треки
        ret_trackers = []
        for trk in self.trackers:
            if trk.time_since_update < self.max_age and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                ret_trackers.append(trk)

        # Удаляем старые треки
        self.trackers = [
            t for t in self.trackers
            if t.time_since_update < self.max_age
        ]

        # Возвращаем track_id для каждой детекции
        track_ids = [-1] * len(detections)

        for m in matched:
            track_ids[m[0]] = self.trackers[m[1]].id

        for i in unmatched_dets:
            # Находим соответствующий новый трек
            for trk in self.trackers:
                if trk.time_since_update == 0 and trk.hits == 1:
                    track_ids[i] = trk.id
                    break

        return track_ids

    def get_track_info(self, track_id: int) -> Optional[Dict[str, Any]]:
        """
        Получить информацию о треке.

        Args:
            track_id: ID трека

        Returns:
            Dict с информацией или None
        """
        for trk in self.trackers:
            if trk.id == track_id:
                return {
                    "track_id": track_id,
                    "bbox": trk.get_state().tolist(),
                    "age": trk.age,
                    "hits": trk.hits,
                    "time_since_update": trk.time_since_update,
                }
        return None
