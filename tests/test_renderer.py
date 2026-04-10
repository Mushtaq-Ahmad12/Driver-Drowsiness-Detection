import numpy as np
import pytest

from src.pipeline.renderer import OverlayRenderer
from src.pipeline.state_machine import DrowsinessState


@pytest.fixture
def renderer():
    return OverlayRenderer()


@pytest.fixture
def frame():
    """A simple 100x200 BGR frame filled with zeros."""
    return np.zeros((100, 200, 3), dtype=np.uint8)


@pytest.fixture
def landmarks():
    """Minimal 68-point landmark array with non-degenerate eye points."""
    pts = np.zeros((68, 2), dtype=np.int32)
    # Right eye: indices 36–41 — spread across x=10..60, y=50
    for i, x in enumerate(range(10, 70, 10)):
        pts[36 + i] = [x, 50]
    # Left eye: indices 42–47 — spread across x=110..160, y=50
    for i, x in enumerate(range(110, 170, 10)):
        pts[42 + i] = [x, 50]
    return pts


# ── draw_overlay ──────────────────────────────────────────────────────────────

def test_draw_overlay_returns_same_shape(renderer, frame, landmarks):
    out = renderer.draw_overlay(frame, landmarks, ear=0.30, state=DrowsinessState.AWAKE)
    assert out.shape == frame.shape


def test_draw_overlay_does_not_mutate_input(renderer, frame, landmarks):
    original = frame.copy()
    renderer.draw_overlay(frame, landmarks, ear=0.30, state=DrowsinessState.AWAKE)
    np.testing.assert_array_equal(frame, original)


def test_draw_overlay_alert_state_returns_same_shape(renderer, frame, landmarks):
    out = renderer.draw_overlay(frame, landmarks, ear=0.15, state=DrowsinessState.ALERT)
    assert out.shape == frame.shape


def test_draw_overlay_alert_adds_red_banner(renderer, frame, landmarks):
    """When state is ALERT the banner area should contain red pixels."""
    out = renderer.draw_overlay(frame, landmarks, ear=0.15, state=DrowsinessState.ALERT)
    # The filled red rectangle covers (0,0)–(width,80).
    # Check the very top-left corner which is pure red (no text there).
    b, g, r = out[2, 2]
    assert r == 255 and b == 0 and g == 0


def test_draw_overlay_no_alert_no_red_banner(renderer, frame, landmarks):
    """When state is AWAKE the top area should NOT be a red rectangle."""
    out = renderer.draw_overlay(frame, landmarks, ear=0.30, state=DrowsinessState.AWAKE)
    b, g, r = out[40, 100]
    # The pixel should not be pure red (no banner drawn)
    assert not (r == 255 and b == 0 and g == 0)


def test_draw_overlay_drowsy_state_returns_same_shape(renderer, frame, landmarks):
    out = renderer.draw_overlay(frame, landmarks, ear=0.20, state=DrowsinessState.DROWSY)
    assert out.shape == frame.shape


# ── draw_no_face ──────────────────────────────────────────────────────────────

def test_draw_no_face_returns_same_shape(renderer, frame):
    out = renderer.draw_no_face(frame)
    assert out.shape == frame.shape


def test_draw_no_face_does_not_mutate_input(renderer, frame):
    original = frame.copy()
    renderer.draw_no_face(frame)
    np.testing.assert_array_equal(frame, original)


def test_draw_no_face_modifies_output(renderer, frame):
    """The returned frame should differ from the blank input (text was drawn)."""
    out = renderer.draw_no_face(frame)
    assert not np.array_equal(out, frame)
