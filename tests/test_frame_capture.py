"""Unit tests for FrameCapture (Requirements 1.1–1.3)."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.pipeline.frame_capture import FrameCapture


def _make_mock_cap(is_opened: bool = True):
    """Return a mock cv2.VideoCapture instance."""
    cap = MagicMock()
    cap.isOpened.return_value = is_opened
    return cap


class TestFrameCaptureInit:
    def test_raises_runtime_error_when_source_cannot_open(self):
        mock_cap = _make_mock_cap(is_opened=False)
        with patch("src.pipeline.frame_capture.cv2.VideoCapture", return_value=mock_cap):
            with pytest.raises(RuntimeError):
                FrameCapture(0)


class TestFrameCaptureReadFrame:
    def test_read_frame_returns_true_and_frame_on_success(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_cap = _make_mock_cap(is_opened=True)
        mock_cap.read.return_value = (True, frame)

        with patch("src.pipeline.frame_capture.cv2.VideoCapture", return_value=mock_cap):
            fc = FrameCapture(0)

        ret, result = fc.read_frame()
        assert ret is True
        assert result is frame

    def test_read_frame_returns_false_and_none_on_failure(self):
        mock_cap = _make_mock_cap(is_opened=True)
        mock_cap.read.return_value = (False, None)

        with patch("src.pipeline.frame_capture.cv2.VideoCapture", return_value=mock_cap):
            fc = FrameCapture(0)

        ret, result = fc.read_frame()
        assert ret is False
        assert result is None


class TestFrameCaptureRelease:
    def test_release_calls_cap_release(self):
        mock_cap = _make_mock_cap(is_opened=True)

        with patch("src.pipeline.frame_capture.cv2.VideoCapture", return_value=mock_cap):
            fc = FrameCapture(0)

        fc.release()
        mock_cap.release.assert_called_once()


class TestFrameCaptureIsOpened:
    def test_is_opened_delegates_to_cap(self):
        mock_cap = _make_mock_cap(is_opened=True)

        with patch("src.pipeline.frame_capture.cv2.VideoCapture", return_value=mock_cap):
            fc = FrameCapture(0)

        assert fc.is_opened() is True
        mock_cap.isOpened.assert_called()
