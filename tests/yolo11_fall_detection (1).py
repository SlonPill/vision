"""Simplified YOLO11 fall detection.

This script detects people and flags potential falls using the
Ultralytics YOLO 11 pose model.  It has been pared down to the
essentials: you only need to provide a video source, such as an RTSP
URL, and ensure that the `yolo11n‑pose.pt` weight file is present in
the working directory.  The script will display a live window with
bounding boxes drawn around detected persons; boxes turn red when a
fall is suspected.  Press `q` to quit.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


try:
    from ultralytics import YOLO  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
    ) from exc


@dataclass
class TrackedObject:
    """State for a tracked person to compute fall metrics.

    Attributes
    ----------
    id: int
        Unique identifier for the detected person provided by the model.
    aspect_history: Deque[float]
        Recent history of width/height ratios; used to detect posture changes.
    area_history: Deque[float]
        Recent history of bounding‑box areas.
    fall: bool
        Whether a fall has been flagged for this object.
    """

    id: int
    aspect_history: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    area_history: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    fall: bool = False

    def update(self, bbox: Tuple[float, float, float, float]) -> None:
        """Update history with a new bounding box.

        Parameters
        ----------
        bbox : Tuple[float, float, float, float]
            Bounding box in (x1, y1, x2, y2) format.
        """
        x1, y1, x2, y2 = bbox
        width = max(x2 - x1, 1.0)
        height = max(y2 - y1, 1.0)
        aspect = width / height
        area = width * height
        self.aspect_history.append(aspect)
        self.area_history.append(area)

    def detect_fall(self, aspect_thresh: float = 1.3, area_factor: float = 1.5) -> bool:
        """Determine whether the object has fallen based on history.

        A fall is flagged if the current aspect ratio suggests the body
        is wider than tall (``aspect_thresh``) *and* if the bounding
        area has increased relative to earlier frames by the given
        ``area_factor``.  Adjust these thresholds for your camera
        placement and field of view.  Top‑down views often make a
        standing person appear slim and a prone person appear larger.

        Parameters
        ----------
        aspect_thresh : float
            Minimum width/height ratio considered to be prone.
        area_factor : float
            Required increase in area relative to the median of the
            historical area to consider the subject lying down.

        Returns
        -------
        bool
            True if a fall has been detected; otherwise False.
        """
        if not self.aspect_history or not self.area_history:
            return False
        recent_aspect = self.aspect_history[-1]
        # Compute the median area of previous frames to ignore outliers.
        median_area = np.median(list(self.area_history)[:-1]) if len(self.area_history) > 1 else 0
        current_area = self.area_history[-1]
        # Flag as fall when aspect ratio and area both exceed thresholds.
        if (
            recent_aspect > aspect_thresh
            and median_area > 0
            and current_area / median_area > area_factor
        ):
            self.fall = True
        return self.fall


def ask_user_for_rtsp() -> str:
    """Prompt the user to enter an RTSP URL.

    Returns
    -------
    str
        The user‑provided RTSP URL, or an empty string if the default
        webcam should be used.
    """
    try:
        # Prompt in Russian because the rest of the assistant is in Russian.
        rtsp = input(
            "rtsp://admin:05010108Zz@10.186.77.65:554 "
        ).strip()
        return rtsp
    except EOFError:
        # In non‑interactive environments just return empty string.
        return ""


def main() -> None:
    """Run simplified fall detection on a video source.

    The user is prompted for an RTSP URL.  If left blank, the default
    webcam (index 0) is used.  The YOLO model is loaded from
    `yolo11n‑pose.pt` in the current working directory.  Each detected
    person is tracked and a simple aspect‑ratio/area‑based heuristic is
    used to flag falls.  Bounding boxes are drawn in green for normal
    posture and red when a fall is detected.
    """
    # Ask the user for an RTSP URL; blank means use webcam
    rtsp = ask_user_for_rtsp()
    src: str | int
    if rtsp:
        src = rtsp
    else:
        src = 0  # default camera

    weights_path = "../yolo11n-pose.pt"
    # Load the YOLO model.  The docs show this pattern for creating a
    # model instance with pre‑trained weights【655155082305051†L283-L300】.
    model = YOLO(weights_path)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Не удалось открыть источник видео: {src}")

    # Container for tracked objects by unique ID
    tracked: Dict[int, TrackedObject] = {}
    window_name = "YOLO11 Fall Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Inference parameters
    imgsz = 640
    confidence = 0.25

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Конец потока или не удалось прочитать кадр.")
            break
        # Run tracking inference; persist=True enables IDs for tracking
        results = model.track(
            source=frame,
            imgsz=imgsz,
            conf=confidence,
            persist=True,
        )
        if not results:
            continue
        annotated = frame.copy()
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                box = boxes[i]
                # YOLO11 pose models detect only class 0 (person)【655155082305051†L160-L161】
                cls = int(box.cls[0]) if hasattr(box, "cls") else 0
                if cls != 0:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                bbox = (float(x1), float(y1), float(x2), float(y2))
                # Retrieve unique ID if available
                obj_id: Optional[int] = int(box.id[0]) if box.id is not None else None
                color = (0, 255, 0)
                if obj_id is not None:
                    tracked_obj = tracked.get(obj_id)
                    if tracked_obj is None:
                        tracked_obj = TrackedObject(obj_id)
                        tracked[obj_id] = tracked_obj
                    tracked_obj.update(bbox)
                    if tracked_obj.detect_fall():
                        color = (0, 0, 255)
                # Draw bounding box only (no skeleton)
                cv2.rectangle(
                    annotated,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    color,
                    thickness=2,
                )
        cv2.imshow(window_name, annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
    main()