import cv2
import numpy as np


class FaceDetector:
    """Locates face bounding boxes using OpenCV's Haar cascade detector."""

    def __init__(self, upsample: int = 1) -> None:
        self._detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.upsample = upsample  # kept for API compatibility (unused by Haar)

    def detect_faces(self, frame: np.ndarray) -> list:
        """Detect frontal faces in a BGR frame.

        Returns a list of objects with .left(), .top(), .right(), .bottom()
        methods — compatible with dlib.rectangle interface used downstream.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(rects) == 0:
            return []
        return [_CvRect(x, y, x + w, y + h) for (x, y, w, h) in rects]


class _CvRect:
    """Mimics dlib.rectangle interface for downstream compatibility."""

    def __init__(self, l: int, t: int, r: int, b: int) -> None:
        self._l, self._t, self._r, self._b = l, t, r, b

    def left(self) -> int:   return self._l
    def top(self) -> int:    return self._t
    def right(self) -> int:  return self._r
    def bottom(self) -> int: return self._b
