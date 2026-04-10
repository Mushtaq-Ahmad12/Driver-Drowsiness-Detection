"""Tests for DetectionConfig."""

import pytest
from src.data.config import DetectionConfig


# 1. Default values are correct
def test_default_values():
    cfg = DetectionConfig()
    assert cfg.ear_threshold == 0.25
    assert cfg.consec_frames == 48
    assert cfg.source == 0


# 2. ear_threshold=0.0 raises ValueError
def test_ear_threshold_zero_raises():
    with pytest.raises(ValueError):
        DetectionConfig(ear_threshold=0.0)


# 3. ear_threshold=1.0 raises ValueError
def test_ear_threshold_one_raises():
    with pytest.raises(ValueError):
        DetectionConfig(ear_threshold=1.0)


# 4. consec_frames=0 raises ValueError
def test_consec_frames_zero_raises():
    with pytest.raises(ValueError):
        DetectionConfig(consec_frames=0)


# 5. consec_frames=-1 raises ValueError
def test_consec_frames_negative_raises():
    with pytest.raises(ValueError):
        DetectionConfig(consec_frames=-1)


# 6. Valid values are accepted
def test_valid_values_accepted():
    cfg = DetectionConfig(ear_threshold=0.3, consec_frames=30)
    assert cfg.ear_threshold == 0.3
    assert cfg.consec_frames == 30
