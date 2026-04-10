"""Tests for DrowsinessStateMachine."""

import pytest
from src.pipeline.state_machine import DrowsinessState, DrowsinessStateMachine


EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 3


def make_sm() -> DrowsinessStateMachine:
    return DrowsinessStateMachine(ear_threshold=EAR_THRESHOLD, consec_frames=CONSEC_FRAMES)


# 1. AWAKE → DROWSY → ALERT transition with exact frame counts
def test_awake_to_drowsy_to_alert_transition():
    sm = make_sm()
    assert sm.state == DrowsinessState.AWAKE

    # First low-EAR frame → DROWSY
    state = sm.update(0.10)
    assert state == DrowsinessState.DROWSY
    assert sm.counter == 1

    # Second low-EAR frame → still DROWSY
    state = sm.update(0.10)
    assert state == DrowsinessState.DROWSY
    assert sm.counter == 2

    # Third low-EAR frame (== consec_frames) → ALERT
    state = sm.update(0.10)
    assert state == DrowsinessState.ALERT
    assert sm.counter == CONSEC_FRAMES


# 2. reset() sets counter to 0 and state to AWAKE
def test_reset():
    sm = make_sm()
    sm.update(0.10)
    sm.update(0.10)
    sm.reset()
    assert sm.counter == 0
    assert sm.state == DrowsinessState.AWAKE


# 3. Counter is always non-negative after any sequence of updates
def test_counter_always_non_negative():
    sm = make_sm()
    sequence = [0.10, 0.30, 0.10, 0.30, 0.10, 0.10, 0.10, 0.30]
    for ear in sequence:
        sm.update(ear)
        assert sm.counter >= 0


# 4. ALERT only reached after consec_frames consecutive low-EAR values
def test_alert_only_after_consec_frames():
    sm = make_sm()
    # Feed consec_frames - 1 low-EAR frames → should NOT be ALERT
    for _ in range(CONSEC_FRAMES - 1):
        sm.update(0.10)
    assert sm.state != DrowsinessState.ALERT

    # One more low-EAR frame → ALERT
    sm.update(0.10)
    assert sm.state == DrowsinessState.ALERT


# 5. Single high-EAR value after low-EAR sequence resets to AWAKE with counter=0
def test_high_ear_resets_to_awake():
    sm = make_sm()
    for _ in range(CONSEC_FRAMES - 1):
        sm.update(0.10)
    assert sm.state == DrowsinessState.DROWSY

    sm.update(0.30)  # above threshold
    assert sm.state == DrowsinessState.AWAKE
    assert sm.counter == 0
