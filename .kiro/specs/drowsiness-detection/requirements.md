# Requirements Document

## Introduction

This document defines the requirements for a real-time drowsiness detection system. The system monitors a driver's or user's eye state via webcam, computes the Eye Aspect Ratio (EAR) from facial landmarks on each frame, and triggers an audible alarm when the EAR falls below a configured threshold for a sustained number of consecutive frames. The system is built in Python using OpenCV, dlib, and pygame.

## Glossary

- **System**: The drowsiness detection application as a whole
- **FrameCapture**: The component responsible for opening and reading frames from a video source
- **FaceDetector**: The component that locates face bounding boxes in a frame using dlib's HOG detector
- **LandmarkPredictor**: The component that predicts 68 facial landmark coordinates for a detected face
- **EARCalculator**: The component that computes the Eye Aspect Ratio from landmark coordinates
- **DrowsinessStateMachine**: The component that tracks consecutive low-EAR frames and manages state transitions
- **AlarmPlayer**: The component that plays and stops a looping alarm sound
- **OverlayRenderer**: The component that draws landmarks, EAR value, and state annotations onto video frames
- **DetectionConfig**: The dataclass holding all configuration parameters for the system
- **EAR**: Eye Aspect Ratio — a scalar value derived from six eye landmark points; lower values indicate closed eyes
- **AWAKE**: Drowsiness state where EAR is at or above threshold
- **DROWSY**: Drowsiness state where EAR is below threshold but the consecutive frame count has not yet reached the alarm threshold
- **ALERT**: Drowsiness state where the consecutive low-EAR frame count has reached or exceeded the configured threshold, triggering the alarm

---

## Requirements

### Requirement 1: Frame Capture

**User Story:** As a system operator, I want the system to capture video frames from a webcam or video file, so that the detection pipeline has a continuous stream of images to process.

#### Acceptance Criteria

1. THE FrameCapture SHALL open a video source specified by an integer device index or a file path string.
2. WHEN a frame is read successfully, THE FrameCapture SHALL return a tuple of `(True, frame)` where `frame` is a valid BGR NumPy array.
3. WHEN the video source is exhausted or a read fails, THE FrameCapture SHALL return `(False, None)`.
4. WHEN a video source cannot be opened, THE FrameCapture SHALL raise a `RuntimeError` with a descriptive message identifying the source.
5. WHEN `release()` is called, THE FrameCapture SHALL free all underlying hardware and file resources.

---

### Requirement 2: Face Detection

**User Story:** As a developer, I want the system to detect faces in each frame, so that landmark prediction is only attempted when a face is present.

#### Acceptance Criteria

1. WHEN a valid BGR frame is provided, THE FaceDetector SHALL return a list of `dlib.rectangle` objects representing detected face bounding boxes.
2. WHEN no face is present in a frame, THE FaceDetector SHALL return an empty list.
3. WHEN faces are detected, THE FaceDetector SHALL return only rectangles that are fully contained within the frame boundaries.
4. THE FaceDetector SHALL convert the input BGR frame to grayscale before running detection.

---

### Requirement 3: Landmark Prediction

**User Story:** As a developer, I want the system to predict 68 facial landmarks for a detected face, so that eye coordinates are available for EAR computation.

#### Acceptance Criteria

1. WHEN a valid frame and face rectangle are provided, THE LandmarkPredictor SHALL return a NumPy array of shape `(68, 2)` containing integer `(x, y)` coordinate pairs.
2. WHEN landmarks are predicted, THE LandmarkPredictor SHALL return coordinates where all points lie within the frame dimensions.
3. WHEN the landmark model file is missing, THE LandmarkPredictor SHALL raise a `FileNotFoundError` with a message directing the user to `scripts/download_model.py`.

---

### Requirement 4: EAR Computation

**User Story:** As a developer, I want the system to compute the Eye Aspect Ratio from landmark coordinates, so that eye openness can be quantified on each frame.

#### Acceptance Criteria

1. WHEN a valid 68-point landmark array is provided, THE EARCalculator SHALL return a non-negative float representing the average EAR across both eyes.
2. THE EARCalculator SHALL compute EAR using the formula `(||p2−p6|| + ||p3−p5||) / (2 · ||p1−p4||)` applied to each eye's six landmark points, then average the two results.
3. THE EARCalculator SHALL extract left eye landmarks from indices 42–47 and right eye landmarks from indices 36–41 of the 68-point dlib model.
4. WHEN the horizontal eye width (distance between outer and inner corner landmarks) is zero, THE EARCalculator SHALL return `0.0` and log a warning.

---

### Requirement 5: Drowsiness State Machine

**User Story:** As a system operator, I want the system to track consecutive low-EAR frames and transition through drowsiness states, so that the alarm is triggered only after a sustained period of eye closure.

#### Acceptance Criteria

1. WHEN the EAR value is below `ear_threshold` for fewer than `consec_frames` consecutive frames, THE DrowsinessStateMachine SHALL be in the `DROWSY` state.
2. WHEN the EAR value is below `ear_threshold` for `consec_frames` or more consecutive frames, THE DrowsinessStateMachine SHALL transition to the `ALERT` state.
3. WHEN the EAR value rises to or above `ear_threshold`, THE DrowsinessStateMachine SHALL reset the internal counter to zero and return the `AWAKE` state.
4. WHEN `reset()` is called, THE DrowsinessStateMachine SHALL set the counter to zero and return to the `AWAKE` state.
5. THE DrowsinessStateMachine counter SHALL always be a non-negative integer after any sequence of `update()` calls.
6. IF the EAR value is `ALERT` state, THEN THE DrowsinessStateMachine counter SHALL be greater than or equal to `consec_frames`.
7. IF the state is `AWAKE`, THEN THE DrowsinessStateMachine counter SHALL equal zero.

---

### Requirement 6: Alarm Playback

**User Story:** As a driver, I want an audible alarm to play when drowsiness is detected, so that I am alerted to regain focus.

#### Acceptance Criteria

1. WHEN the drowsiness state transitions to `ALERT` and the alarm is not already playing, THE AlarmPlayer SHALL begin non-blocking looped audio playback.
2. WHEN the drowsiness state is no longer `ALERT` and the alarm is currently playing, THE AlarmPlayer SHALL stop audio playback.
3. THE AlarmPlayer SHALL expose an `is_playing()` method that returns `True` while audio is playing and `False` otherwise.
4. IF the audio file cannot be loaded or playback fails, THEN THE AlarmPlayer SHALL log a warning and allow the system to continue operating without audio.

---

### Requirement 7: Overlay Rendering

**User Story:** As a user, I want the video feed to display real-time annotations showing eye landmarks, EAR value, and drowsiness state, so that I can understand what the system is detecting.

#### Acceptance Criteria

1. WHEN a frame with valid landmarks is provided, THE OverlayRenderer SHALL draw eye contour polygons over the detected eye regions.
2. WHEN rendering an annotated frame, THE OverlayRenderer SHALL display the current EAR value and drowsiness state as text on the frame.
3. WHEN the drowsiness state is `ALERT`, THE OverlayRenderer SHALL display a red warning banner on the frame.
4. WHEN no face is detected, THE OverlayRenderer SHALL display a "No face detected" message on the frame.
5. WHEN `draw_overlay()` is called, THE OverlayRenderer SHALL return the annotated frame as a NumPy array of the same shape as the input frame.

---

### Requirement 8: Configuration and Validation

**User Story:** As a developer, I want the system configuration to be validated at startup, so that misconfigured parameters are caught before the detection loop begins.

#### Acceptance Criteria

1. THE DetectionConfig SHALL accept an `ear_threshold` parameter and validate that it is a float in the open interval `(0.0, 1.0)`.
2. THE DetectionConfig SHALL accept a `consec_frames` parameter and validate that it is a positive integer.
3. WHEN `landmark_model_path` does not point to an existing `.dat` file, THE DetectionConfig SHALL raise a `FileNotFoundError`.
4. WHEN `alarm_sound_path` does not point to an existing audio file, THE DetectionConfig SHALL raise a `FileNotFoundError`.
5. THE DetectionConfig SHALL provide default values: `ear_threshold = 0.25`, `consec_frames = 48`, `source = 0`, `upsample = 1`.

---

### Requirement 9: Main Detection Pipeline

**User Story:** As a system operator, I want the detection pipeline to run continuously, processing each frame through all components in sequence, so that drowsiness is monitored in real time.

#### Acceptance Criteria

1. THE System SHALL wire all components together and run the detection loop using the provided `DetectionConfig`.
2. WHEN a face is detected in a frame, THE System SHALL run landmark prediction, EAR computation, state machine update, alarm control, and overlay rendering in that order.
3. WHEN no face is detected in a frame, THE System SHALL call `DrowsinessStateMachine.reset()` and render the no-face overlay.
4. WHEN the ESC key is pressed, THE System SHALL exit the detection loop cleanly.
5. WHEN the detection loop exits for any reason, THE System SHALL stop the alarm, release the camera, and close all display windows.
6. THE System SHALL process only the first detected face per frame.

---

### Requirement 10: Resource Management and Error Recovery

**User Story:** As a system operator, I want the system to handle errors gracefully and release all resources on exit, so that the application does not leave hardware in a locked state.

#### Acceptance Criteria

1. WHEN the detection loop exits normally or due to an error, THE System SHALL release the `FrameCapture` handle and stop the `AlarmPlayer`.
2. WHEN the detection loop exits, THE System SHALL close all OpenCV display windows.
3. WHEN a transient error occurs during a single frame (such as a degenerate landmark), THE System SHALL log the error and continue processing subsequent frames.
