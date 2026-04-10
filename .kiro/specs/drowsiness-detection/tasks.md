# Implementation Plan: Drowsiness Detection System

## Overview

Incremental implementation of the real-time drowsiness detection pipeline in Python. Each task builds on the previous, starting with project scaffolding and configuration, moving through each component, and finishing by wiring everything together in the main entry point.

## Tasks

- [x] 1. Project scaffolding and configuration
  - Create the full directory structure: `app/`, `data/`, `scripts/`, `src/data/`, `src/model/`, `src/pipeline/`
  - Add `__init__.py` files to all `src/` packages
  - Create `requirements.txt` listing: `opencv-python>=4.8`, `dlib>=19.24`, `numpy>=1.24`, `pygame>=2.5`, `scipy>=1.11`, `imutils>=0.5.4`, `hypothesis>=6`, `pytest>=7`
  - Create `data/.gitkeep` as a placeholder (model `.dat` and `alarm.wav` are not committed)
  - _Requirements: 9.1_

- [x] 2. Implement `DetectionConfig` dataclass with validation
  - [x] 2.1 Implement `DetectionConfig` in `src/data/config.py`
    - Define all fields with defaults: `source=0`, `landmark_model_path`, `alarm_sound_path`, `ear_threshold=0.25`, `consec_frames=48`, `upsample=1`, `window_title`
    - Add `__post_init__` validation: raise `ValueError` when `ear_threshold` is outside `(0.0, 1.0)`, raise `ValueError` when `consec_frames <= 0`
    - Raise `FileNotFoundError` when `landmark_model_path` or `alarm_sound_path` do not exist (skip file checks when paths are the default placeholders and files are absent, to allow unit testing without assets)
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_

  - [ ]* 2.2 Write property test for `DetectionConfig` validation
    - **Property 10: DetectionConfig rejects invalid ear_threshold**
    - **Property 11: DetectionConfig rejects non-positive consec_frames**
    - **Validates: Requirements 8.1, 8.2**
    - Use `hypothesis` `@given` with `floats` outside `(0.0, 1.0)` and `integers(max_value=0)` to assert `ValueError` is raised

  - [ ]* 2.3 Write unit tests for `DetectionConfig`
    - Test default values are set correctly
    - Test valid `ear_threshold` and `consec_frames` values are accepted
    - Test boundary values (exactly `0.0`, exactly `1.0`) are rejected
    - _Requirements: 8.1, 8.2, 8.5_

- [x] 3. Implement `DrowsinessState` enum and `DrowsinessStateMachine`
  - [x] 3.1 Implement `DrowsinessState` enum and `DrowsinessStateMachine` in `src/pipeline/state_machine.py`
    - Define `DrowsinessState(Enum)` with `AWAKE`, `DROWSY`, `ALERT`
    - Implement `__init__(self, ear_threshold, consec_frames)`, `update(ear)`, `reset()`, `counter` property, `state` property
    - Follow the state transition algorithm from the design exactly
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

  - [ ]* 3.2 Write property test for `DrowsinessStateMachine` — counter non-negativity
    - **Property 6: State machine counter is always non-negative**
    - **Validates: Requirements 5.5**
    - Use `hypothesis` `lists(floats(min_value=0.0, max_value=1.0))` to feed arbitrary EAR sequences and assert `sm.counter >= 0` after each update

  - [ ]* 3.3 Write property test for `DrowsinessStateMachine` — ALERT requires sufficient frames
    - **Property 7: ALERT state requires sufficient consecutive low-EAR frames**
    - **Validates: Requirements 5.1, 5.2**
    - Generate random `ear_threshold` and `consec_frames`; feed fewer than `consec_frames` low-EAR values; assert state is never `ALERT`

  - [ ]* 3.4 Write property test for `DrowsinessStateMachine` — AWAKE resets counter
    - **Property 8: AWAKE state resets counter**
    - **Validates: Requirements 5.3, 5.7**
    - Feed arbitrary low-EAR sequence then one high-EAR value; assert state is `AWAKE` and `counter == 0`

  - [ ]* 3.5 Write unit tests for `DrowsinessStateMachine`
    - Test `AWAKE → DROWSY → ALERT` transition with exact frame counts
    - Test `reset()` sets counter to zero and state to `AWAKE`
    - Test that `ALERT` persists while EAR stays below threshold
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

- [x] 4. Checkpoint — state machine tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement `EARCalculator`
  - [x] 5.1 Implement `EARCalculator` in `src/model/ear_calculator.py`
    - Define `LEFT_EYE_IDX = (42, 48)` and `RIGHT_EYE_IDX = (36, 42)` class constants
    - Implement `get_eye_points(landmarks, eye)` returning shape `(6, 2)` array
    - Implement `compute_ear(landmarks)` using the formula `(A + B) / (2 * C)` per eye, averaged across both eyes
    - Handle zero horizontal width: return `0.0` and log a warning
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

  - [ ]* 5.2 Write property test for `EARCalculator` — EAR is always non-negative
    - **Property 4: EAR is always non-negative**
    - **Validates: Requirements 4.1**
    - Use `hypothesis` to generate valid `(68, 2)` landmark arrays with non-zero eye width; assert `compute_ear(landmarks) >= 0`

  - [ ]* 5.3 Write property test for `EARCalculator` — EAR symmetry
    - **Property 5: EAR symmetry**
    - **Validates: Requirements 4.2, 4.3**
    - Generate landmark arrays; swap left/right eye index ranges; assert averaged EAR is identical

  - [ ]* 5.4 Write unit tests for `EARCalculator`
    - Test with hand-crafted eye points where EAR is analytically known
    - Test zero-width eye returns `0.0`
    - Test `get_eye_points` returns correct slice for each eye
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

- [x] 6. Implement `FaceDetector`
  - [x] 6.1 Implement `FaceDetector` in `src/model/face_detector.py`
    - Instantiate `dlib.get_frontal_face_detector()` in `__init__`
    - Implement `detect_faces(frame)`: convert BGR to grayscale, run detector with `upsample` passes, return list of `dlib.rectangle`
    - _Requirements: 2.1, 2.2, 2.3, 2.4_

  - [ ]* 6.2 Write property test for `FaceDetector` — rectangles within frame bounds
    - **Property 2: Detected face rectangles are within frame bounds**
    - **Validates: Requirements 2.3**
    - Use `hypothesis` to generate synthetic frames of varying sizes; assert all returned rectangles are within bounds (mock dlib detector to return controlled rectangles)

  - [ ]* 6.3 Write unit tests for `FaceDetector`
    - Test that grayscale conversion is performed before detection (mock dlib)
    - Test empty list returned when no face detected
    - _Requirements: 2.1, 2.2, 2.4_

- [x] 7. Implement `LandmarkPredictor`
  - [x] 7.1 Implement `LandmarkPredictor` in `src/model/landmark_predictor.py`
    - In `__init__`, check that `model_path` exists; raise `FileNotFoundError` with message directing user to `scripts/download_model.py` if missing
    - Load `dlib.shape_predictor(model_path)`
    - Implement `predict(frame, face_rect)`: convert to grayscale, run predictor, convert dlib shape to `np.ndarray` of shape `(68, 2)` with `dtype=int`
    - _Requirements: 3.1, 3.2, 3.3_

  - [ ]* 7.2 Write property test for `LandmarkPredictor` — output shape
    - **Property 3: Landmark prediction output shape**
    - **Validates: Requirements 3.1, 3.2**
    - Mock the dlib shape predictor to return controlled point sets; assert output shape is always `(68, 2)` and all coordinates are within frame bounds

  - [ ]* 7.3 Write unit tests for `LandmarkPredictor`
    - Test `FileNotFoundError` raised when model path is missing
    - Test output dtype is integer
    - _Requirements: 3.1, 3.3_

- [x] 8. Checkpoint — model layer tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Implement `FrameCapture`
  - [x] 9.1 Implement `FrameCapture` in `src/pipeline/frame_capture.py`
    - In `__init__`, open `cv2.VideoCapture(source)`; raise `RuntimeError` with descriptive message if `isOpened()` returns `False`
    - Implement `read_frame()` returning `(bool, np.ndarray | None)`
    - Implement `release()` and `is_opened()`
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

  - [ ]* 9.2 Write property test for `FrameCapture` — read returns valid tuple
    - **Property 1: Frame read returns valid tuple**
    - **Validates: Requirements 1.2, 1.3**
    - Mock `cv2.VideoCapture`; use `hypothesis` to generate success/failure scenarios; assert return type is always `(bool, np.ndarray | None)`

  - [ ]* 9.3 Write unit tests for `FrameCapture`
    - Test `RuntimeError` raised when source cannot be opened (mock `cv2.VideoCapture`)
    - Test `release()` calls `cap.release()`
    - Test `is_opened()` delegates to underlying capture
    - _Requirements: 1.1, 1.4, 1.5_

- [x] 10. Implement `AlarmPlayer`
  - [x] 10.1 Implement `AlarmPlayer` in `src/pipeline/alarm_player.py`
    - In `__init__`, initialise `pygame.mixer` and load the sound file; catch exceptions and log a warning (do not raise)
    - Implement `play()`: if not already playing, start looped playback (`loops=-1`)
    - Implement `stop()`: stop playback
    - Implement `is_playing()`: return `True` while audio is active
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

  - [ ]* 10.2 Write unit tests for `AlarmPlayer`
    - Mock `pygame.mixer`; assert `play()` calls mixer with `loops=-1`
    - Assert `stop()` calls mixer stop
    - Assert `is_playing()` reflects mixer state
    - Assert graceful degradation when mixer raises an exception
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

- [x] 11. Implement `OverlayRenderer`
  - [x] 11.1 Implement `OverlayRenderer` in `src/pipeline/renderer.py`
    - Implement `draw_overlay(frame, landmarks, ear, state)`: draw eye contour polygons, render EAR value and state label as text, add red warning banner when state is `ALERT`; return annotated frame
    - Implement `draw_no_face(frame)`: render "No face detected" text; return annotated frame
    - Both methods must return an array with the same shape as the input frame
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

  - [ ]* 11.2 Write property test for `OverlayRenderer` — output preserves frame shape
    - **Property 9: Overlay output preserves frame shape**
    - **Validates: Requirements 7.5**
    - Use `hypothesis` to generate frames of varying `(H, W, 3)` shapes; assert `draw_overlay()` and `draw_no_face()` return arrays with identical shape

  - [ ]* 11.3 Write unit tests for `OverlayRenderer`
    - Test red banner is present in output when state is `ALERT`
    - Test "No face detected" text is rendered by `draw_no_face`
    - _Requirements: 7.3, 7.4_

- [x] 12. Checkpoint — pipeline layer tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 13. Implement helper scripts
  - [x] 13.1 Implement `scripts/download_model.py`
    - Download `shape_predictor_68_face_landmarks.dat.bz2` from the official dlib release URL
    - Decompress and save to `data/shape_predictor_68_face_landmarks.dat`
    - Print progress and confirm success
    - _Requirements: 3.3, 8.3_

  - [x] 13.2 Implement `scripts/test_camera.py`
    - Open the default webcam using `FrameCapture`, read a single frame, display it for 2 seconds, then release
    - Print a success or failure message
    - _Requirements: 1.1, 1.4_

- [x] 14. Implement main entry point and wire all components
  - [x] 14.1 Implement `app/main.py`
    - Parse optional CLI arguments for `--source`, `--ear-threshold`, `--consec-frames`, `--model`, `--alarm`
    - Instantiate `DetectionConfig` from arguments
    - Instantiate all components: `FrameCapture`, `FaceDetector`, `LandmarkPredictor`, `EARCalculator`, `DrowsinessStateMachine`, `AlarmPlayer`, `OverlayRenderer`
    - Run the main detection loop following the pseudocode in the design: read frame → detect faces → predict landmarks → compute EAR → update state machine → control alarm → render overlay → display → check ESC
    - Wrap the loop in a `try/finally` block to guarantee `alarm.stop()`, `camera.release()`, and `cv2.destroyAllWindows()` are called on exit
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 10.1, 10.2, 10.3_

  - [ ]* 14.2 Write integration tests for the main pipeline
    - Mock `FrameCapture` to yield a short sequence of synthetic frames (some with faces, some without)
    - Mock `FaceDetector`, `LandmarkPredictor`, and `AlarmPlayer`
    - Assert alarm is triggered after `consec_frames` consecutive low-EAR frames
    - Assert alarm is not triggered when no face is detected
    - Assert all resources are released after the loop exits
    - _Requirements: 9.1, 9.2, 9.3, 9.5, 10.1, 10.2_

- [x] 15. Final checkpoint — all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Property tests use `hypothesis` and are placed immediately after the component they validate
- Each property test references the property number from `design.md` for traceability
- The `data/` directory is excluded from version control; run `scripts/download_model.py` to populate it before running the app
- Run tests with: `pytest tests/ -v`
