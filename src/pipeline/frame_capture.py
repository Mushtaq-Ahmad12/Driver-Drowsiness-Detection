import cv2
import numpy as np


class FrameCapture:
    """Abstracts webcam or video-file access; yields frames one at a time."""

    def __init__(self, source: int | str = 0) -> None:
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source!r}")

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        ret, frame = self._cap.read()
        return (ret, frame if ret else None)

    def release(self) -> None:
        self._cap.release()

    def is_opened(self) -> bool:
        return self._cap.isOpened()
