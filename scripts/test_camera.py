"""
Quick webcam sanity check.

Opens the default webcam, reads a single frame, displays it for 2 seconds,
then reports success or failure.
"""

import sys
import os

# Allow running from the project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
from src.pipeline.frame_capture import FrameCapture


def test_camera() -> None:
    capture = None
    try:
        capture = FrameCapture(source=0)
        ok, frame = capture.read_frame()

        if ok and frame is not None:
            cv2.imshow("Camera Test", frame)
            cv2.waitKey(2000)
            print("Camera test passed")
        else:
            print("Camera test failed: could not read a frame from the webcam")
    except Exception as e:
        print(f"Camera test failed: {e}")
    finally:
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_camera()
