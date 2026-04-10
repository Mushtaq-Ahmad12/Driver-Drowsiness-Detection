"""Configuration dataclass for the drowsiness detection system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

_DEFAULT_LANDMARK_MODEL_PATH = "data/shape_predictor_68_face_landmarks.dat"
_DEFAULT_ALARM_SOUND_PATH = "data/alarm.wav"


@dataclass
class DetectionConfig:
    """Holds all configuration parameters for the drowsiness detection system.

    Validation is performed in ``__post_init__``:
    - ``ear_threshold`` must be in the open interval ``(0.0, 1.0)``
    - ``consec_frames`` must be a positive integer
    - ``landmark_model_path`` and ``alarm_sound_path`` must exist on disk,
      unless they are the default placeholder values and the files are absent
      (to allow unit testing without assets).
    """

    # Video source: 0 = default webcam, or a file path string
    source: int | str = 0

    # Path to dlib's 68-point shape predictor .dat file
    landmark_model_path: str = _DEFAULT_LANDMARK_MODEL_PATH

    # Path to alarm audio file
    alarm_sound_path: str = _DEFAULT_ALARM_SOUND_PATH

    # EAR below this value is considered "eye closed"
    ear_threshold: float = 0.25

    # Number of consecutive frames below threshold before alarm triggers
    consec_frames: int = 48

    # HOG detector upsampling passes
    upsample: int = 1

    # Display window name
    window_title: str = "Drowsiness Detection"

    def __post_init__(self) -> None:
        if not (0.0 < self.ear_threshold < 1.0):
            raise ValueError(
                f"ear_threshold must be in the open interval (0.0, 1.0), "
                f"got {self.ear_threshold!r}"
            )

        if self.consec_frames <= 0:
            raise ValueError(
                f"consec_frames must be a positive integer, "
                f"got {self.consec_frames!r}"
            )

        self._validate_file_path(
            self.landmark_model_path,
            _DEFAULT_LANDMARK_MODEL_PATH,
            "landmark_model_path",
        )
        self._validate_file_path(
            self.alarm_sound_path,
            _DEFAULT_ALARM_SOUND_PATH,
            "alarm_sound_path",
        )

    @staticmethod
    def _validate_file_path(path: str, default_path: str, field_name: str) -> None:
        """Raise ``FileNotFoundError`` if *path* does not exist on disk.

        The check is skipped when *path* equals *default_path* and the file is
        absent — this allows unit tests to construct ``DetectionConfig`` without
        the real asset files being present.
        """
        is_default = path == default_path
        exists = os.path.exists(path)

        if not exists and not is_default:
            raise FileNotFoundError(
                f"{field_name} does not exist: {path!r}"
            )
