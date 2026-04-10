"""Tests for LandmarkPredictor."""
import sys
from unittest.mock import MagicMock

import pytest

# dlib may not be installed in the test environment; stub it out before import
if "dlib" not in sys.modules:
    sys.modules["dlib"] = MagicMock()

from src.model.landmark_predictor import LandmarkPredictor


def test_landmark_predictor_raises_file_not_found_for_missing_model():
    with pytest.raises(FileNotFoundError):
        LandmarkPredictor("/nonexistent/path/to/model.dat")
