"""
Face Recognizer using DeepFace
Identifies known vs unknown persons during tracking
"""

import os
import cv2
import numpy as np
from pathlib import Path
from loguru import logger

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from deepface import DeepFace


class FaceRecognizer:
    def __init__(self, known_faces_dir: str = "known_faces",
                 model_name: str = "Facenet",
                 tolerance: float = 0.6):
        self.known_faces_dir = known_faces_dir
        self.model_name = model_name
        self.tolerance = tolerance
        self.known_faces: list[dict] = []
        self._load_known_faces()

    def _load_known_faces(self):
        dir_path = Path(self.known_faces_dir)
        if not dir_path.exists():
            logger.warning("known_faces/ folder not found.")
            return

        supported = {".jpg", ".jpeg", ".png"}
        loaded = 0

        for img_path in dir_path.iterdir():
            if img_path.suffix.lower() not in supported:
                continue
            name = img_path.stem.replace("_", " ")
            self.known_faces.append({
                "name": name,
                "path": str(img_path)
            })
            loaded += 1
            logger.success(f"Registered: {name}")

        logger.info(f"Face database ready — {loaded} person(s) loaded.")

    def identify(self, face_crop: np.ndarray) -> dict:
        """
        Compare face_crop against all known faces.
        Returns best match or UNKNOWN.
        """
        if face_crop is None or face_crop.size == 0:
            return {"name": "NO FACE", "confidence": 0.0, "is_known": False}

        if len(self.known_faces) == 0:
            return {"name": "UNKNOWN", "confidence": 0.0, "is_known": False}

        # Save temp image for DeepFace
        temp_path = "temp_face.jpg"
        cv2.imwrite(temp_path, face_crop)

        best_name       = "UNKNOWN"
        best_confidence = 0.0
        best_match      = False

        for known in self.known_faces:
            try:
                result = DeepFace.verify(
                    img1_path=temp_path,
                    img2_path=known["path"],
                    model_name=self.model_name,
                    enforce_detection=False,
                    silent=True
                )

                is_match   = result["verified"]
                distance   = result["distance"]
                confidence = round((1 - distance) * 100, 1)

                if is_match and confidence > best_confidence:
                    best_match      = True
                    best_confidence = confidence
                    best_name       = known["name"]

            except Exception as e:
                logger.debug(f"DeepFace compare error: {e}")
                continue

        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

        if best_match:
            logger.info(f"Matched: {best_name} ({best_confidence}%)")
            return {
                "name":       best_name,
                "confidence": best_confidence,
                "is_known":   True
            }
        else:
            logger.warning("Unknown face.")
            return {
                "name":       "UNKNOWN",
                "confidence": best_confidence,
                "is_known":   False
            }