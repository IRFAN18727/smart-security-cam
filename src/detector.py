"""
Detector — YOLOv8 + ByteTrack + Identity Annotations
"""

import cv2
import numpy as np
from ultralytics import YOLO
from config import CONFIDENCE_THRESHOLD, PERSON_CLASS_ID, DETECTION_FRAME_SKIP


class PersonDetectorTracker:
    def __init__(self, model_name: str = "yolov8n.pt"):
        self.model       = YOLO(model_name)
        self.frame_count = 0
        self.last_results = []

    def process_frame(self, frame: np.ndarray) -> list[dict]:
        self.frame_count += 1

        if self.frame_count % DETECTION_FRAME_SKIP != 0:
            return self.last_results

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        tracked_objects = []
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                track_id = int(boxes.id[i].item())
                bbox     = boxes.xyxy[i].cpu().numpy().astype(int)
                conf     = float(boxes.conf[i].item())
                tracked_objects.append({
                    "track_id": track_id,
                    "bbox":     bbox,
                    "confidence": conf
                })

        self.last_results = tracked_objects
        return tracked_objects

    def draw_annotations(self, frame: np.ndarray,
                         tracked_objects: list,
                         timer_info: dict,
                         identities: dict = None) -> np.ndarray:
        annotated = frame.copy()

        colors = [
            (0, 255, 0),
            (255, 165, 0),
            (0, 0, 255),
            (255, 0, 255),
            (0, 255, 255),
            (255, 255, 0),
        ]

        for obj in tracked_objects:
            tid          = obj["track_id"]
            x1, y1, x2, y2 = obj["bbox"]
            elapsed      = timer_info.get(tid, 0)
            remaining    = max(0, 30 - elapsed)
            identity     = identities.get(tid) if identities else None

            # Color based on identity
            if identity:
                if identity["is_known"]:
                    color = (0, 255, 0)    # green = known
                else:
                    color = (0, 0, 255)    # red   = unknown
            else:
                color = colors[tid % len(colors)]  # default color per ID

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Identity label
            if identity:
                name_text = f"{identity['name']} ({identity['confidence']}%)"
            else:
                name_text = f"ID:{tid} — Identifying..."

            # Timer label
            timer_text = f"{elapsed:.1f}s | Alert in {remaining:.1f}s"

            # Draw label backgrounds + text
            for i, text in enumerate([name_text, timer_text]):
                y_pos     = y1 - 30 + (i * 18)
                text_size = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
                cv2.rectangle(annotated,
                              (x1, y_pos - 13),
                              (x1 + text_size[0] + 6, y_pos + 3),
                              color, -1)
                cv2.putText(annotated, text,
                            (x1 + 3, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 0), 1)

        # Top summary
        total = len(tracked_objects)
        known = sum(1 for tid in (identities or {})
                    if identities[tid]["is_known"])
        unknown = total - known
        summary = f"Tracking: {total} | Known: {known} | Unknown: {unknown}"
        cv2.putText(annotated, summary, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)
        return annotated