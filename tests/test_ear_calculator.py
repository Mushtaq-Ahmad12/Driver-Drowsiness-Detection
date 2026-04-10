"""Tests for EARCalculator."""
import numpy as np
import pytest

from src.model.ear_calculator import EARCalculator


@pytest.fixture
def calc():
    return EARCalculator()


def _make_landmarks(eye_points: np.ndarray, eye: str) -> np.ndarray:
    """Build a (68, 2) landmark array with the given 6 points placed at the
    correct indices for the requested eye."""
    landmarks = np.zeros((68, 2), dtype=float)
    if eye == "right":
        start, end = 36, 42
    else:
        start, end = 42, 48
    landmarks[start:end] = eye_points
    return landmarks


# ---------------------------------------------------------------------------
# 1. compute_ear returns non-negative float for valid landmarks
# ---------------------------------------------------------------------------
def test_compute_ear_returns_non_negative_float(calc):
    # Use a simple open-eye shape for both eyes
    eye_pts = np.array([[0, 0], [1, 1], [2, 1], [3, 0], [2, -1], [1, -1]], dtype=float)
    landmarks = np.zeros((68, 2), dtype=float)
    landmarks[36:42] = eye_pts  # right eye
    landmarks[42:48] = eye_pts  # left eye

    result = calc.compute_ear(landmarks)

    assert isinstance(result, float)
    assert result >= 0.0


# ---------------------------------------------------------------------------
# 2. Zero horizontal eye width returns 0.0
# ---------------------------------------------------------------------------
def test_compute_ear_zero_horizontal_width_returns_zero(calc):
    # All points at the same x → horizontal distance = 0
    eye_pts = np.array([[1, 0], [1, 1], [1, 1], [1, 0], [1, -1], [1, -1]], dtype=float)
    landmarks = np.zeros((68, 2), dtype=float)
    landmarks[36:42] = eye_pts
    landmarks[42:48] = eye_pts

    result = calc.compute_ear(landmarks)

    assert result == 0.0


# ---------------------------------------------------------------------------
# 3. get_eye_points returns shape (6, 2) for both eyes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("eye", ["left", "right"])
def test_get_eye_points_shape(calc, eye):
    landmarks = np.zeros((68, 2), dtype=float)
    pts = calc.get_eye_points(landmarks, eye)
    assert pts.shape == (6, 2)


# ---------------------------------------------------------------------------
# 4. Known hand-crafted rectangle eye produces analytically correct EAR
# ---------------------------------------------------------------------------
def test_compute_ear_rectangle_eye_known_value(calc):
    # Rectangle eye:
    #   corners:  (0,0) and (6,0)  → horizontal width C = 6
    #   top:      (2,2) and (4,2)
    #   bottom:   (2,-2) and (4,-2)
    #
    # dlib eye point order: [outer, top-outer, top-inner, inner, bot-inner, bot-outer]
    #   idx 0 = (0, 0)   outer corner
    #   idx 1 = (2, 2)   top-outer
    #   idx 2 = (4, 2)   top-inner
    #   idx 3 = (6, 0)   inner corner
    #   idx 4 = (4, -2)  bot-inner
    #   idx 5 = (2, -2)  bot-outer
    #
    # A = dist(eye[1], eye[5]) = dist((2,2),(2,-2)) = 4
    # B = dist(eye[2], eye[4]) = dist((4,2),(4,-2)) = 4
    # C = dist(eye[0], eye[3]) = dist((0,0),(6,0))  = 6
    # EAR_single = (4 + 4) / (2 * 6) = 8/12 ≈ 0.6667
    # Average of both eyes (identical) = 0.6667

    eye_pts = np.array(
        [[0, 0], [2, 2], [4, 2], [6, 0], [4, -2], [2, -2]], dtype=float
    )
    landmarks = np.zeros((68, 2), dtype=float)
    landmarks[36:42] = eye_pts  # right eye
    landmarks[42:48] = eye_pts  # left eye

    result = calc.compute_ear(landmarks)

    expected = 8.0 / 12.0  # ≈ 0.6667
    assert abs(result - expected) < 1e-6
