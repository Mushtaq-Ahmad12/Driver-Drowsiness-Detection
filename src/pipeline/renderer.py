import numpy as np
import cv2

from src.pipeline.state_machine import DrowsinessState


class OverlayRenderer:
    """Draws landmarks, EAR value, and drowsiness state onto video frames."""

    def draw_overlay(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        ear: float,
        state: DrowsinessState,
    ) -> np.ndarray:
        """Draw eye contours, EAR value, state label, and optional alert banner.

        Args:
            frame:     BGR input frame
            landmarks: NumPy array of shape (68, 2) with (x, y) landmark coords
            ear:       Eye Aspect Ratio value for the current frame
            state:     Current DrowsinessState

        Returns:
            Annotated copy of the input frame with the same shape.
        """
        out = frame.copy()

        # Draw left eye contour (landmarks 42–47)
        left_eye = landmarks[42:48].reshape((-1, 1, 2)).astype(np.int32)
        cv2.polylines(out, [left_eye], isClosed=True, color=(0, 255, 0), thickness=1)

        # Draw right eye contour (landmarks 36–41)
        right_eye = landmarks[36:42].reshape((-1, 1, 2)).astype(np.int32)
        cv2.polylines(out, [right_eye], isClosed=True, color=(0, 255, 0), thickness=1)

        # EAR text
        cv2.putText(out, f"EAR: {ear:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # State text
        cv2.putText(out, f"State: {state.name}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Red alert banner when state is ALERT
        if state == DrowsinessState.ALERT:
            cv2.rectangle(out, (0, 0), (out.shape[1], 80), (0, 0, 255), -1)
            cv2.putText(out, "DROWSINESS ALERT!", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        return out

    def draw_no_face(self, frame: np.ndarray) -> np.ndarray:
        """Draw a 'No face detected' message on the frame.

        Args:
            frame: BGR input frame

        Returns:
            Annotated copy of the input frame with the same shape.
        """
        out = frame.copy()
        cv2.putText(out, "No face detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return out
