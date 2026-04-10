import logging
from typing import Literal

import numpy as np
from scipy.spatial.distance import euclidean

logger = logging.getLogger(__name__)


class EARCalculator:
    """Computes the Eye Aspect Ratio (EAR) from 68-point dlib facial landmarks."""

    LEFT_EYE_IDX: tuple[int, int] = (42, 48)
    RIGHT_EYE_IDX: tuple[int, int] = (36, 42)

    def get_eye_points(
        self, landmarks: np.ndarray, eye: Literal["left", "right"]
    ) -> np.ndarray:
        """Extract 6 landmark points for the specified eye.

        Args:
            landmarks: np.ndarray of shape (68, 2) — (x, y) coordinate pairs.
            eye: "left" or "right".

        Returns:
            np.ndarray of shape (6, 2).
        """
        start, end = self.LEFT_EYE_IDX if eye == "left" else self.RIGHT_EYE_IDX
        return landmarks[start:end]

    def compute_ear(self, landmarks: np.ndarray) -> float:
        """Compute the average Eye Aspect Ratio across both eyes.

        Args:
            landmarks: np.ndarray of shape (68, 2) — (x, y) coordinate pairs.

        Returns:
            float: Average EAR; 0.0 if eye width is degenerate.
        """
        left_eye = self.get_eye_points(landmarks, "left")
        right_eye = self.get_eye_points(landmarks, "right")

        ear_left = self._eye_aspect_ratio(left_eye)
        ear_right = self._eye_aspect_ratio(right_eye)

        if ear_left is None or ear_right is None:
            return 0.0

        return (ear_left + ear_right) / 2.0

    def _eye_aspect_ratio(self, eye: np.ndarray) -> float | None:
        """Compute EAR for a single eye.

        Args:
            eye: np.ndarray of shape (6, 2).

        Returns:
            float EAR, or None if horizontal width is zero.
        """
        A = euclidean(eye[1], eye[5])
        B = euclidean(eye[2], eye[4])
        C = euclidean(eye[0], eye[3])

        if C == 0:
            logger.warning(
                "Zero horizontal eye width detected; returning EAR=0.0"
            )
            return None

        return (A + B) / (2.0 * C)
