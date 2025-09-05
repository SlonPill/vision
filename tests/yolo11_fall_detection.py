"""
Real-time person detection and fall detection using Ultralytics YOLO 11
=====================================================================

This script demonstrates how to use the `ultralytics` Python package to
perform person detection and pose estimation on a live video stream and
identify potential fall events.  It is tailored for overhead (top‑down)
cameras, where a person appears from above.  A simple rule‑based fall
detection algorithm monitors the aspect ratio of the detected person and
the relative size of the bounding box over several frames.  When a
person transitions from an upright to a prone posture the bounding box
becomes wider than it is tall; this is flagged as a fall.

Dependencies
------------

* Python 3.8 or newer
* OpenCV (`pip install opencv-python`)
* Ultralytics (`pip install ultralytics`)

The Ultralytics package supplies the latest YOLO models.  YOLO 11
supports many computer‑vision tasks—including detection and pose
estimation—using a single interface【655155082305051†L139-L148】.  Models
pre‑trained on the COCO dataset are available under AGPL‑3.0 (for
non‑commercial research and evaluation).  To run this script you will
need the weight file for the pose variant of YOLO 11, e.g.
```
yolo11n-pose.pt
```
which can be downloaded from the Ultralytics HUB or GitHub release.

Usage
-----

1. Place the desired YOLO 11 pose model (e.g., `yolo11n-pose.pt`) in
   your working directory or provide an absolute path via the
   `--weights` argument.
2. Point `--source` to a video file, RTSP/HTTP stream, or a camera
   index (defaults to 0 for the first webcam).
3. Run the script.  Press `q` to quit the live preview.

Example:

```
python yolo11_fall_detection.py --weights yolo11n-pose.pt --source 0
```

This will display a window showing the live feed annotated with
bounding boxes and skeletons.  Potential falls are highlighted in red.

Note: Without a GPU the inference speed may be limited.  Ultralytics
supports CPU inference, but for real‑time performance a CUDA‑enabled
GPU is recommended.
"""

import argparse
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

# The Ultralytics package provides the YOLO class.  According to the
# official documentation, models (including YOLO 11) are loaded by
# passing the weight file to the ``YOLO()`` constructor【655155082305051†L283-L300】.
try:
    from ultralytics import YOLO  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Ultralytics not found. Install it with 'pip install ultralytics' "
        "before running this script."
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


def parse_args() -> argparse.Namespace:
    """Parse command‑line arguments."""
    parser = argparse.ArgumentParser(description="YOLO11 fall detection on live video")
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to the YOLO11 pose weight file (e.g. yolo11n-pose.pt)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source (file path, URL, or camera index). Defaults to 0 (webcam).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size. Larger values may improve accuracy at the cost of speed.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Confidence threshold for person detections.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Load the YOLO model.  The docs show this pattern for creating a
    # model instance with pre‑trained weights【655155082305051†L283-L300】.
    model = YOLO(args.weights)

    # Open the video source.  If args.source is a digit, treat it as a camera index.
    try:
        src = int(args.source)
    except ValueError:
        src = args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Unable to open video source: {args.source}")

    # Dictionary of tracked objects keyed by their unique ID.
    tracked: Dict[int, TrackedObject] = {}

    window_name = "YOLO11 Fall Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream or cannot read frame.")
            break
        # Run tracking inference.  The Ultralytics API will assign IDs to
        # detections when using ``track()`` with ``persist=True``.
        results = model.track(
            source=frame,
            imgsz=args.imgsz,
            conf=args.confidence,
            persist=True,
        )
        # ``results`` can be a list depending on batch size.  For a single
        # frame there is one element.  Each element holds detection boxes
        # and keypoints.
        if not results:
            continue
        annotated = frame.copy()
        for r in results:
            # r.boxes: bounding boxes; r.keypoints: pose keypoints
            boxes = r.boxes
            kpts = r.keypoints
            if boxes is None:
                continue
            # Iterate through detections
            for i in range(len(boxes)):
                box = boxes[i]
                # Only process class 0 (person).  YOLO11 pose models are
                # trained on a single 'person' class【655155082305051†L160-L161】.
                cls = int(box.cls[0]) if hasattr(box, "cls") else 0
                if cls != 0:
                    continue
                # Bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                bbox = (float(x1), float(y1), float(x2), float(y2))
                # Unique ID for the detection.  If no ID, skip fall logic.
                obj_id: Optional[int] = int(box.id[0]) if box.id is not None else None
                # Draw the bounding box; red if fall, green otherwise
                color = (0, 255, 0)
                # Update tracked object state
                if obj_id is not None:
                    tracked_obj = tracked.get(obj_id)
                    if tracked_obj is None:
                        tracked_obj = TrackedObject(obj_id)
                        tracked[obj_id] = tracked_obj
                    tracked_obj.update(bbox)
                    if tracked_obj.detect_fall():
                        color = (0, 0, 255)
                # Draw rectangle
                cv2.rectangle(
                    annotated,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    color,
                    thickness=2,
                )
                # Draw keypoints and skeleton if available
                if kpts is not None and i < len(kpts):
                    kp = kpts[i]
                    pts: List[Tuple[int, int]] = []
                    for xy in kp.xy.cpu().numpy():
                        x, y = int(xy[0]), int(xy[1])
                        pts.append((x, y))
                        cv2.circle(annotated, (x, y), 3, (255, 0, 0), -1)
                    # Connect keypoints with simple skeleton lines (e.g., head to hips)
                    # This mapping uses COCO‑style indices: shoulders 5/6, hips 11/12.
                    skeleton_pairs = [
                        (5, 6),
                        (5, 11),
                        (6, 12),
                        (11, 12),
                    ]
                    for p1, p2 in skeleton_pairs:
                        if p1 < len(pts) and p2 < len(pts):
                            cv2.line(annotated, pts[p1], pts[p2], (255, 0, 0), 2)
        # Display the annotated frame
        cv2.imshow(window_name, annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
    # Release resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
    main()