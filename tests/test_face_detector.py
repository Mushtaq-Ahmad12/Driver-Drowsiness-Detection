"""Tests for FaceDetector (dlib mocked)."""
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Stub dlib before any src import so the module loads without the native lib
if "dlib" not in sys.modules:
    sys.modules["dlib"] = MagicMock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bgr_frame(h=100, w=100):
    return np.zeros((h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. detect_faces returns a list (may be empty)
# ---------------------------------------------------------------------------
def test_detect_faces_returns_list():
    with patch("dlib.get_frontal_face_detector") as mock_ctor:
        mock_detector = MagicMock(return_value=[])
        mock_ctor.return_value = mock_detector

        from src.model.face_detector import FaceDetector
        fd = FaceDetector()
        result = fd.detect_faces(_bgr_frame())

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 2. Grayscale conversion happens before detection
# ---------------------------------------------------------------------------
def test_detect_faces_converts_to_grayscale_before_detection():
    with patch("dlib.get_frontal_face_detector") as mock_ctor, \
         patch("cv2.cvtColor") as mock_cvtColor:

        import cv2
        gray_frame = np.zeros((100, 100), dtype=np.uint8)
        mock_cvtColor.return_value = gray_frame

        mock_detector = MagicMock(return_value=[])
        mock_ctor.return_value = mock_detector

        from src.model.face_detector import FaceDetector
        fd = FaceDetector()
        frame = _bgr_frame()
        fd.detect_faces(frame)

    # cvtColor must have been called with BGR2GRAY
    mock_cvtColor.assert_called_once_with(frame, cv2.COLOR_BGR2GRAY)
    # The detector must have received the grayscale output
    mock_detector.assert_called_once_with(gray_frame, fd.upsample)
