import os
import cv2
import numpy as np


# Eye landmark indices in the 68-point model layout (used by EARCalculator)
# We synthesize 6 points per eye from the eye bounding box detected by OpenCV
RIGHT_EYE_INDICES = slice(36, 42)
LEFT_EYE_INDICES = slice(42, 48)


class LandmarkPredictor:
    """Predicts eye landmarks using OpenCV's Haar cascade eye detector.

    Returns a (68, 2) array where only indices 36-47 (eye landmarks) are
    populated. This is compatible with EARCalculator which only uses those
    indices.
    """

    def __init__(self, model_path: str) -> None:
        # model_path kept for API compatibility but not used (OpenCV built-in)
        self._eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    def predict(self, frame: np.ndarray, face_rect) -> np.ndarray:
        """Detect eyes within the face region and synthesize 6 landmark points
        per eye compatible with the EAR formula.

        Args:
            frame:     BGR image
            face_rect: object with .left(), .top(), .right(), .bottom() methods

        Returns:
            np.ndarray of shape (68, 2), dtype int
        """
        landmarks = np.zeros((68, 2), dtype=int)

        x1 = max(0, face_rect.left())
        y1 = max(0, face_rect.top())
        x2 = min(frame.shape[1], face_rect.right())
        y2 = min(frame.shape[0], face_rect.bottom())

        if x2 <= x1 or y2 <= y1:
            return landmarks

        face_roi = frame[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

        # Only search top half of face for eyes
        h = gray_roi.shape[0]
        eye_region = gray_roi[:h // 2, :]

        face_w = x2 - x1
        max_eye_w = face_w // 2

        eyes = self._eye_cascade.detectMultiScale(
            eye_region,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(15, 15),
            maxSize=(max_eye_w, max_eye_w),
        )

        if len(eyes) == 0:
            return landmarks

        # Sort eyes left-to-right
        eyes = sorted(eyes, key=lambda e: e[0])

        for i, (ex, ey, ew, eh) in enumerate(eyes[:2]):
            ax, ay = x1 + ex, y1 + ey
            pts = _box_to_eye_points(ax, ay, ew, eh)
            if i == 0:
                landmarks[36:42] = pts
            else:
                landmarks[42:48] = pts

        return landmarks


def _box_to_eye_points(x: int, y: int, w: int, h: int) -> np.ndarray:
    """Synthesize 6 eye landmark points from a bounding box.

    Point layout matches dlib 68-point eye order:
      0: outer corner, 1: top-outer, 2: top-inner,
      3: inner corner, 4: bot-inner, 5: bot-outer
    """
    cx = x + w // 2
    cy = y + h // 2
    hw = w // 2
    hh = h // 2

    return np.array([
        [x,          cy],          # 0 outer corner
        [x + w // 3, y],           # 1 top-outer
        [x + 2*w//3, y],           # 2 top-inner
        [x + w,      cy],          # 3 inner corner
        [x + 2*w//3, y + h],       # 4 bot-inner
        [x + w // 3, y + h],       # 5 bot-outer
    ], dtype=int)
