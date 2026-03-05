"""
Smart Security Camera — main.py
Fixed: parallel timers + images to Telegram
"""

import cv2
import threading
from datetime import datetime
from loguru import logger

from src.logger_config import setup_logger
from src.detector import PersonDetectorTracker
from src.timer_manager import TimerManager
from src.capture import BestFaceCapture, save_visit_image, save_alert_images
from src.alert import send_visit_alert, send_30s_alert
from src.face_recognizer import FaceRecognizer
from src.database import init_database, log_event, log_detection
from config import CAMERA_INDEX, ALERT_THRESHOLD_SECONDS

setup_logger()
RECOGNITION_INTERVAL = 15


def handle_exit(track_id, entry_time, exit_time,
                duration, alerted, identity,
                best_frame, best_face, alert_frame_path):
    """
    Called when ANY person leaves frame.
    < 30s  → 1 Telegram image (clarity face + info)
    ≥ 30s  → 2 Telegram images (full frame + clarity face)
    """
    logger.info(f"handle_exit — ID:{track_id} | {duration}s | alerted:{alerted}")
    logger.info(f"best_face:{best_face is not None} | best_frame:{best_frame is not None}")

    # Save visit image for every person
    visit_path = save_visit_image(
        best_face  = best_face,
        best_frame = best_frame,
        track_id   = track_id,
        identity   = identity,
        entry_time = entry_time,
        exit_time  = exit_time,
        duration   = duration
    )
    logger.info(f"visit_path: {visit_path}")

    # Log detection
    log_detection(
        track_id   = track_id,
        name       = identity.get("name", "UNKNOWN"),
        is_known   = identity.get("is_known", False),
        confidence = identity.get("confidence", 0.0),
        duration   = duration,
        alerted    = alerted
    )

    if alerted:
        # ≥ 30s — send 2 images
        logger.info(f"Sending 30s alert — ID:{track_id}")
        send_30s_alert(
            frame_image_path = alert_frame_path,
            visit_image_path = visit_path,
            track_id         = track_id,
            elapsed          = duration,
            identity         = identity,
            entry_time       = entry_time,
            exit_time        = exit_time
        )
    else:
        # < 30s — send 1 image
        logger.info(f"Sending visit alert — ID:{track_id}")
        send_visit_alert(
            visit_image_path = visit_path,
            track_id         = track_id,
            elapsed          = duration,
            identity         = identity,
            entry_time       = entry_time,
            exit_time        = exit_time
        )


def main():
    init_database()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.critical("Cannot open webcam.")
        return

    detector   = PersonDetectorTracker()
    timer_mgr  = TimerManager(threshold_seconds=ALERT_THRESHOLD_SECONDS)
    face_cap   = BestFaceCapture()
    recognizer = FaceRecognizer(
        known_faces_dir="known_faces",
        model_name="Facenet"
    )

    identities:        dict[int, dict]    = {}
    best_frames:       dict[int, object]  = {}   # tid → best frame
    best_faces:        dict[int, object]  = {}   # tid → best face crop
    alert_frame_paths: dict[int, str]     = {}   # tid → saved frame at 30s
    frame_count:       int = 0

    # ── Exit callback ────────────────────────────────────
    def on_person_exit(track_id, entry_time, exit_time,
                       duration, alerted):
        # Grab copies before they get cleaned
        identity         = identities.pop(track_id, {
            "name": "UNKNOWN", "confidence": 0.0, "is_known": False
        })
        best_frame       = best_frames.pop(track_id, None)
        best_face        = best_faces.pop(track_id, None)
        alert_frame_path = alert_frame_paths.pop(track_id, None)

        threading.Thread(
            target = handle_exit,
            args   = (
                track_id, entry_time, exit_time,
                duration, alerted, identity,
                best_frame, best_face, alert_frame_path
            ),
            daemon = True
        ).start()

    timer_mgr.on_exit = on_person_exit

    logger.info("System started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_count += 1

        # Detect + track
        tracked_objects = detector.process_frame(frame)
        active_ids      = [obj["track_id"] for obj in tracked_objects]

        # Update face capture
        face_cap.update(frame, active_ids, tracked_objects)

        # ✅ Update best frames/faces every frame
        for tid in active_ids:
            bf = face_cap.get_best_frame(tid)
            bc = face_cap.get_best_face_crop(tid)
            if bf is not None:
                best_frames[tid] = bf.copy()
            if bc is not None:
                best_faces[tid] = bc.copy()

        # Face recognition every N frames
        if frame_count % RECOGNITION_INTERVAL == 0:
            for obj in tracked_objects:
                tid       = obj["track_id"]
                face_crop = best_faces.get(tid)
                if face_crop is not None:
                    def recognize(t=tid, fc=face_crop):
                        identities[t] = recognizer.identify(fc)
                    threading.Thread(
                        target=recognize, daemon=True
                    ).start()

        # Update timers
        triggered   = timer_mgr.update(active_ids)
        elapsed_map = timer_mgr.get_elapsed()

        # ✅ Handle 30s trigger — save frame immediately
        for (tid, actual_elapsed) in triggered:
            identity = identities.get(tid, {
                "name": "UNKNOWN", "confidence": 0.0, "is_known": False
            })

            # Save full frame at 30s mark
            saved = save_alert_images(
                best_face  = best_faces.get(tid),
                best_frame = best_frames.get(tid),
                track_id   = tid
            )
            alert_frame_paths[tid] = saved.get("enhanced_frame")

            logger.info(
                f"🚨 30s — ID:{tid} | "
                f"{identity.get('name','UNKNOWN')} | "
                f"frame saved: {alert_frame_paths[tid]}"
            )

            # Log to DB
            log_event(
                track_id   = tid,
                name       = identity.get("name", "UNKNOWN"),
                is_known   = identity.get("is_known", False),
                confidence = identity.get("confidence", 0.0),
                duration   = actual_elapsed,
                image_path = saved.get("best_face"),
                alert_sent = True
            )

        # Draw
        annotated = detector.draw_annotations(
            frame, tracked_objects, elapsed_map, identities
        )
        cv2.imshow("Smart Security Camera", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    logger.info("System shut down.")


if __name__ == "__main__":
    main()
    