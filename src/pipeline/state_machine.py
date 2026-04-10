from enum import Enum, auto


class DrowsinessState(Enum):
    AWAKE = auto()   # EAR above threshold
    DROWSY = auto()  # EAR below threshold, counter accumulating
    ALERT = auto()   # counter >= consec_frames → alarm active


class DrowsinessStateMachine:
    """Tracks consecutive low-EAR frames and transitions between drowsiness states."""

    def __init__(self, ear_threshold: float, consec_frames: int) -> None:
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self._counter: int = 0
        self._state: DrowsinessState = DrowsinessState.AWAKE

    def update(self, ear: float) -> DrowsinessState:
        """Update state based on current EAR value."""
        if ear < self.ear_threshold:
            self._counter += 1
            if self._counter >= self.consec_frames:
                self._state = DrowsinessState.ALERT
            else:
                self._state = DrowsinessState.DROWSY
        else:
            self._counter = 0
            self._state = DrowsinessState.AWAKE
        return self._state

    def reset(self) -> None:
        """Reset counter to zero and return to AWAKE state."""
        self._counter = 0
        self._state = DrowsinessState.AWAKE

    @property
    def counter(self) -> int:
        return self._counter

    @property
    def state(self) -> DrowsinessState:
        return self._state
