"""Main entry point for the drowsiness detection system."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse

import cv2

from src.data.config import DetectionConfig
from src.model.ear_calculator import EARCalculator
from src.model.face_detector import FaceDetector
from src.model.landmark_predictor import LandmarkPredictor
from src.pipeline.alarm_player import AlarmPlayer
from src.pipeline.frame_capture import FrameCapture
from src.pipeline.renderer import OverlayRenderer
from src.pipeline.state_machine import DrowsinessState, DrowsinessStateMachine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time drowsiness detection")

    def int_or_str(value: str) -> int | str:
        try:
            return int(value)
        except ValueError:
            return value

    parser.add_argument(
        "--source",
        default=0,
        type=int_or_str,
        help="Video source: camera index (int) or file path (str). Default: 0",
    )
    parser.add_argument(
        "--ear-threshold",
        default=0.25,
        type=float,
        help="EAR value below which eye is considered closed. Default: 0.25",
    )
    parser.add_argument(
        "--consec-frames",
        default=48,
        type=int,
        help="Consecutive frames below threshold before alarm triggers. Default: 48",
    )
    parser.add_argument(
        "--model",
        default="data/shape_predictor_68_face_landmarks.dat",
        help="Path to dlib 68-point shape predictor .dat file.",
    )
    parser.add_argument(
        "--alarm",
        default="data/alarm.wav",
        help="Path to alarm audio file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = DetectionConfig(
        source=args.source,
        ear_threshold=args.ear_threshold,
        consec_frames=args.consec_frames,
        landmark_model_path=args.model,
        alarm_sound_path=args.alarm,
    )

    camera = FrameCapture(config.source)
    detector = FaceDetector(config.upsample)
    predictor = LandmarkPredictor(config.landmark_model_path)
    ear_calc = EARCalculator()
    state_machine = DrowsinessStateMachine(config.ear_threshold, config.consec_frames)
    alarm = AlarmPlayer(config.alarm_sound_path)
    renderer = OverlayRenderer()

    try:
        while camera.is_opened():
            ok, frame = camera.read_frame()
            if not ok:
                break

            faces = detector.detect_faces(frame)
            if not faces:
                state_machine.reset()
                annotated = renderer.draw_no_face(frame)
            else:
                face = faces[0]
                landmarks = predictor.predict(frame, face)
                ear = ear_calc.compute_ear(landmarks)
                state = state_machine.update(ear)

                if state == DrowsinessState.ALERT and not alarm.is_playing():
                    alarm.play()
                elif state != DrowsinessState.ALERT and alarm.is_playing():
                    alarm.stop()

                annotated = renderer.draw_overlay(frame, landmarks, ear, state)

            cv2.imshow(config.window_title, annotated)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                break
    finally:
        alarm.stop()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
