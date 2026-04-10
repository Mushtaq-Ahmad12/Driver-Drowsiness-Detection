# Design Document: Drowsiness Detection System

## Overview

A real-time drowsiness detection system that uses a webcam feed to monitor a driver's or user's eye state. It computes the Eye Aspect Ratio (EAR) from facial landmarks on each frame; when the EAR falls below a threshold for a sustained number of consecutive frames, an audible alarm is triggered to alert the user.

The system is built in Python using OpenCV for video capture and image processing, dlib for facial landmark detection, and pygame (or playsound) for alarm audio playback.

---

## Architecture

```mermaid
graph TD
    A[Webcam / Video Source] -->|raw frames| B[Frame Capture Module]
    B -->|BGR frame| C[Face Detector]
    C -->|face ROI + bounding box| D[Landmark Predictor]
    D -->|68 facial landmarks| E[EAR Calculator]
    E -->|EAR value| F[Drowsiness State Machine]
    F -->|alert condition met| G[Alarm Trigger]
    F -->|annotated frame data| H[Display / Overlay Renderer]
    H -->|annotated frame| I[Output Window]
    G -->|audio signal| J[Audio Player]
```

---

## Sequence Diagrams

### Main Detection Loop

```mermaid
sequenceDiagram
    participant Main
    participant Camera
    participant FaceDetector
    participant LandmarkPredictor
    participant EARCalculator
    participant StateMachine
    participant AlarmPlayer
    participant Renderer

    Main->>Camera: read_frame()
    Camera-->>Main: frame (BGR)
    Main->>FaceDetector: detect_faces(frame)
    FaceDetector-->>Main: [face_rect, ...]

    alt No face detected
        Main->>StateMachine: reset()
        Main->>Renderer: draw_no_face(frame)
    else Face detected
        Main->>LandmarkPredictor: predict_landmarks(frame, face_rect)
        LandmarkPredictor-->>Main: landmarks (68 points)
        Main->>EARCalculator: compute_ear(landmarks)
        EARCalculator-->>Main: ear_value
        Main->>StateMachine: update(ear_value)
        StateMachine-->>Main: state (AWAKE | DROWSY | ALERT)

        alt state == ALERT
            Main->>AlarmPlayer: play()
        else state == AWAKE
            Main->>AlarmPlayer: stop()
        end

        Main->>Renderer: draw_overlay(frame, landmarks, ear_value, state)
        Renderer-->>Main: annotated_frame
    end

    Main->>Main: display(annotated_frame)
```

### Alarm Lifecycle

```mermaid
sequenceDiagram
    participant StateMachine
    participant AlarmPlayer

    StateMachine->>AlarmPlayer: play()
    Note over AlarmPlayer: starts audio loop
    AlarmPlayer-->>StateMachine: playing=True

    loop Every frame while ALERT
        StateMachine->>AlarmPlayer: is_playing() → True
    end

    StateMachine->>AlarmPlayer: stop()
    Note over AlarmPlayer: stops audio loop
    AlarmPlayer-->>StateMachine: playing=False
```

---

## Components and Interfaces

### Component 1: FrameCapture

**Purpose**: Abstracts webcam or video-file access; yields frames one at a time.

**Interface**:
```python
class FrameCapture:
    def __init__(self, source: int | str = 0) -> None: ...
    def read_frame(self) -> tuple[bool, np.ndarray]: ...
    def release(self) -> None: ...
    def is_opened(self) -> bool: ...
```

**Responsibilities**:
- Open and manage the OpenCV `VideoCapture` handle
- Return `(success, frame)` tuples on each call
- Release hardware resources on shutdown

---

### Component 2: FaceDetector

**Purpose**: Locates face bounding boxes in a frame using dlib's HOG-based frontal face detector.

**Interface**:
```python
class FaceDetector:
    def __init__(self, upsample: int = 1) -> None: ...
    def detect_faces(self, frame: np.ndarray) -> list[dlib.rectangle]: ...
```

**Responsibilities**:
- Convert BGR frame to grayscale before detection
- Return a list of `dlib.rectangle` objects (may be empty)
- Support configurable upsampling for small faces

---

### Component 3: LandmarkPredictor

**Purpose**: Predicts 68 facial landmarks for a given face rectangle using dlib's shape predictor.

**Interface**:
```python
class LandmarkPredictor:
    def __init__(self, model_path: str) -> None: ...
    def predict(
        self,
        frame: np.ndarray,
        face_rect: dlib.rectangle
    ) -> np.ndarray: ...          # shape (68, 2), dtype int
```

**Responsibilities**:
- Load the pre-trained `.dat` shape predictor model
- Convert dlib shape object to a NumPy array of `(x, y)` coordinates
- Operate on grayscale frames for consistency

---

### Component 4: EARCalculator

**Purpose**: Computes the Eye Aspect Ratio (EAR) from landmark coordinates.

**Interface**:
```python
class EARCalculator:
    # Landmark index ranges (dlib 68-point model)
    LEFT_EYE_IDX:  tuple[int, int] = (42, 48)
    RIGHT_EYE_IDX: tuple[int, int] = (36, 42)

    def compute_ear(self, landmarks: np.ndarray) -> float: ...
    def get_eye_points(
        self,
        landmarks: np.ndarray,
        eye: Literal["left", "right"]
    ) -> np.ndarray: ...           # shape (6, 2)
```

**Responsibilities**:
- Extract 6 landmark points per eye
- Apply the EAR formula (see Low-Level Design)
- Return the average EAR across both eyes

---

### Component 5: DrowsinessStateMachine

**Purpose**: Tracks consecutive low-EAR frames and transitions between AWAKE / DROWSY / ALERT states.

**Interface**:
```python
class DrowsinessStateMachine:
    def __init__(self, ear_threshold: float, consec_frames: int) -> None: ...
    def update(self, ear: float) -> DrowsinessState: ...
    def reset(self) -> None: ...
    @property
    def counter(self) -> int: ...
    @property
    def state(self) -> DrowsinessState: ...
```

**Responsibilities**:
- Increment counter when `ear < ear_threshold`
- Reset counter when `ear >= ear_threshold`
- Transition to ALERT when `counter >= consec_frames`
- Transition back to AWAKE when eyes reopen

---

### Component 6: AlarmPlayer

**Purpose**: Plays and stops a looping alarm sound file.

**Interface**:
```python
class AlarmPlayer:
    def __init__(self, sound_path: str) -> None: ...
    def play(self) -> None: ...
    def stop(self) -> None: ...
    def is_playing(self) -> bool: ...
```

**Responsibilities**:
- Load audio file via pygame mixer (or playsound)
- Play in a non-blocking loop
- Expose `is_playing` to avoid redundant play calls

---

### Component 7: OverlayRenderer

**Purpose**: Draws landmarks, EAR value, and drowsiness state onto the video frame.

**Interface**:
```python
class OverlayRenderer:
    def draw_overlay(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        ear: float,
        state: DrowsinessState
    ) -> np.ndarray: ...
    def draw_no_face(self, frame: np.ndarray) -> np.ndarray: ...
```

**Responsibilities**:
- Draw eye contour polygons
- Render EAR value and state label as text
- Show a red warning banner when state is ALERT

---

## Data Models

### DrowsinessState (Enum)

```python
from enum import Enum, auto

class DrowsinessState(Enum):
    AWAKE  = auto()   # EAR above threshold
    DROWSY = auto()   # EAR below threshold, counter accumulating
    ALERT  = auto()   # counter >= consec_frames → alarm active
```

---

### DetectionConfig (Dataclass)

```python
from dataclasses import dataclass, field

@dataclass
class DetectionConfig:
    # Video source (0 = default webcam, or file path)
    source: int | str = 0

    # Path to dlib's 68-point shape predictor .dat file
    landmark_model_path: str = "data/shape_predictor_68_face_landmarks.dat"

    # Path to alarm audio file
    alarm_sound_path: str = "data/alarm.wav"

    # EAR below this value is considered "eye closed"
    ear_threshold: float = 0.25

    # Number of consecutive frames below threshold before alarm
    consec_frames: int = 48          # ~2 seconds at 24 fps

    # HOG detector upsampling passes
    upsample: int = 1

    # Display window name
    window_title: str = "Drowsiness Detection"
```

**Validation Rules**:
- `ear_threshold` must be in range `(0.0, 1.0)`
- `consec_frames` must be a positive integer
- `landmark_model_path` must point to an existing `.dat` file
- `alarm_sound_path` must point to an existing audio file

---

### FrameResult (Dataclass)

```python
@dataclass
class FrameResult:
    frame: np.ndarray
    faces_detected: int
    ear: float | None          # None when no face found
    state: DrowsinessState
    landmarks: np.ndarray | None   # shape (68, 2) or None
```

---

## Project Folder Structure

```
project-root/
├── app/
│   └── main.py                  # Entry point; wires all components together
├── data/
│   ├── shape_predictor_68_face_landmarks.dat   # dlib pre-trained model
│   └── alarm.wav                # Alarm audio file
├── scripts/
│   ├── download_model.py        # Helper to fetch the .dat model
│   └── test_camera.py           # Quick webcam sanity check
└── src/
    ├── data/
    │   └── config.py            # DetectionConfig dataclass
    ├── model/
    │   ├── face_detector.py     # FaceDetector class
    │   ├── landmark_predictor.py# LandmarkPredictor class
    │   └── ear_calculator.py    # EARCalculator class
    └── pipeline/
        ├── frame_capture.py     # FrameCapture class
        ├── state_machine.py     # DrowsinessStateMachine + DrowsinessState
        ├── alarm_player.py      # AlarmPlayer class
        └── renderer.py          # OverlayRenderer class
```

---

## Algorithmic Pseudocode

### Main Detection Pipeline

```pascal
ALGORITHM run_detection_pipeline(config: DetectionConfig)
INPUT:  config — system configuration
OUTPUT: (side-effects) display window + alarm audio

BEGIN
  camera        ← FrameCapture(config.source)
  detector      ← FaceDetector(config.upsample)
  predictor     ← LandmarkPredictor(config.landmark_model_path)
  ear_calc      ← EARCalculator()
  state_machine ← DrowsinessStateMachine(config.ear_threshold, config.consec_frames)
  alarm         ← AlarmPlayer(config.alarm_sound_path)
  renderer      ← OverlayRenderer()

  WHILE camera.is_opened() DO
    (ok, frame) ← camera.read_frame()

    IF NOT ok THEN
      BREAK
    END IF

    faces ← detector.detect_faces(frame)

    IF faces IS EMPTY THEN
      state_machine.reset()
      annotated ← renderer.draw_no_face(frame)
    ELSE
      face      ← faces[0]                          // use largest / first face
      landmarks ← predictor.predict(frame, face)
      ear       ← ear_calc.compute_ear(landmarks)
      state     ← state_machine.update(ear)

      IF state = ALERT AND NOT alarm.is_playing() THEN
        alarm.play()
      ELSE IF state ≠ ALERT AND alarm.is_playing() THEN
        alarm.stop()
      END IF

      annotated ← renderer.draw_overlay(frame, landmarks, ear, state)
    END IF

    display(annotated, config.window_title)

    IF key_pressed(ESC) THEN
      BREAK
    END IF
  END WHILE

  alarm.stop()
  camera.release()
  close_all_windows()
END
```

**Preconditions**:
- `config.landmark_model_path` exists and is a valid dlib `.dat` file
- `config.alarm_sound_path` exists and is a playable audio file
- A video source is accessible at `config.source`

**Postconditions**:
- All hardware resources (camera, audio) are released before exit
- Display window is closed

---

### EAR Computation Algorithm

```pascal
ALGORITHM compute_ear(landmarks: array[68, 2]) → float
INPUT:  landmarks — array of 68 (x, y) coordinate pairs
OUTPUT: ear — Eye Aspect Ratio averaged over both eyes

BEGIN
  // Extract 6 points for each eye (dlib 68-point indices)
  left_eye  ← landmarks[42..47]    // indices 42, 43, 44, 45, 46, 47
  right_eye ← landmarks[36..41]    // indices 36, 37, 38, 39, 40, 41

  ear_left  ← eye_aspect_ratio(left_eye)
  ear_right ← eye_aspect_ratio(right_eye)

  ear ← (ear_left + ear_right) / 2.0

  RETURN ear
END

ALGORITHM eye_aspect_ratio(eye: array[6, 2]) → float
INPUT:  eye — 6 (x, y) landmark points for one eye
OUTPUT: ear — scalar ratio

  // Vertical distances
  A ← euclidean_distance(eye[1], eye[5])
  B ← euclidean_distance(eye[2], eye[4])

  // Horizontal distance
  C ← euclidean_distance(eye[0], eye[3])

  ear ← (A + B) / (2.0 * C)

  RETURN ear
END
```

**EAR Formula**:

```
        ||p2 - p6|| + ||p3 - p5||
EAR =  ─────────────────────────
              2 · ||p1 - p4||
```

Where `p1..p6` are the six eye landmark points in order:
- `p1` = outer corner, `p4` = inner corner (horizontal axis)
- `p2, p3` = upper lid points, `p5, p6` = lower lid points

**Preconditions**:
- `eye` contains exactly 6 valid `(x, y)` coordinate pairs
- `C > 0` (eye width is non-zero)

**Postconditions**:
- Returns a float in approximately `[0.0, 0.5]`
- Open eye: EAR ≈ 0.25–0.35; Closed eye: EAR < 0.20

---

### Drowsiness State Machine Algorithm

```pascal
ALGORITHM DrowsinessStateMachine.update(ear: float) → DrowsinessState
INPUT:  ear — current frame EAR value
OUTPUT: state — updated drowsiness state

BEGIN
  IF ear < self.ear_threshold THEN
    self.counter ← self.counter + 1

    IF self.counter >= self.consec_frames THEN
      self.state ← ALERT
    ELSE
      self.state ← DROWSY
    END IF
  ELSE
    self.counter ← 0
    self.state   ← AWAKE
  END IF

  RETURN self.state
END
```

**Preconditions**:
- `ear` is a non-negative float
- `self.ear_threshold` and `self.consec_frames` are set at construction

**Postconditions**:
- `self.counter` is always non-negative
- State transitions are monotonic within a closed-eye episode:
  `AWAKE → DROWSY → ALERT`
- Counter resets to 0 on any frame where `ear >= ear_threshold`

**Loop Invariant** (across frames):
- `self.counter` equals the number of consecutive frames where `ear < ear_threshold`
  since the last reset

---

## Key Functions with Formal Specifications

### `eye_aspect_ratio(eye)`

```python
def eye_aspect_ratio(eye: np.ndarray) -> float:
    """
    Compute EAR for a single eye.

    Args:
        eye: np.ndarray of shape (6, 2) — landmark (x, y) pairs

    Returns:
        float: Eye Aspect Ratio
    """
```

**Preconditions**:
- `eye.shape == (6, 2)`
- All coordinates are finite floats
- `euclidean_distance(eye[0], eye[3]) > 0`

**Postconditions**:
- Return value is a finite positive float
- Approximately in range `[0.0, 0.5]` for human eyes

---

### `FaceDetector.detect_faces(frame)`

```python
def detect_faces(self, frame: np.ndarray) -> list[dlib.rectangle]:
    """
    Detect frontal faces in a BGR frame.

    Args:
        frame: np.ndarray of shape (H, W, 3), dtype uint8

    Returns:
        List of dlib.rectangle objects; empty list if none found
    """
```

**Preconditions**:
- `frame` is a valid BGR image (3-channel, uint8)
- `frame.shape[2] == 3`

**Postconditions**:
- Returns a list (possibly empty) of non-overlapping rectangles
- Each rectangle is fully contained within frame bounds

---

### `LandmarkPredictor.predict(frame, face_rect)`

```python
def predict(self, frame: np.ndarray, face_rect: dlib.rectangle) -> np.ndarray:
    """
    Predict 68 facial landmarks for a detected face.

    Args:
        frame:     BGR image as np.ndarray
        face_rect: dlib.rectangle from face detector

    Returns:
        np.ndarray of shape (68, 2), dtype int — (x, y) per landmark
    """
```

**Preconditions**:
- `face_rect` is a valid rectangle within `frame` bounds
- Shape predictor model is loaded

**Postconditions**:
- Returns array of exactly 68 points
- All points lie within `frame` dimensions

---

### `DrowsinessStateMachine.update(ear)`

```python
def update(self, ear: float) -> DrowsinessState:
    """
    Update state based on current EAR value.

    Args:
        ear: Eye Aspect Ratio for the current frame

    Returns:
        DrowsinessState: current state after update
    """
```

**Preconditions**:
- `0.0 <= ear <= 1.0`

**Postconditions**:
- `self.counter >= 0`
- If returned state is `ALERT`, then `self.counter >= self.consec_frames`
- If returned state is `AWAKE`, then `self.counter == 0`

---

## Example Usage

```python
from src.data.config import DetectionConfig
from src.model.face_detector import FaceDetector
from src.model.landmark_predictor import LandmarkPredictor
from src.model.ear_calculator import EARCalculator
from src.pipeline.frame_capture import FrameCapture
from src.pipeline.state_machine import DrowsinessStateMachine
from src.pipeline.alarm_player import AlarmPlayer
from src.pipeline.renderer import OverlayRenderer

# Example 1: Default webcam with standard config
config = DetectionConfig()
capture = FrameCapture(source=config.source)
ok, frame = capture.read_frame()

# Example 2: Compute EAR for a single frame
detector   = FaceDetector()
predictor  = LandmarkPredictor(config.landmark_model_path)
ear_calc   = EARCalculator()

faces = detector.detect_faces(frame)
if faces:
    landmarks = predictor.predict(frame, faces[0])
    ear = ear_calc.compute_ear(landmarks)
    print(f"EAR: {ear:.3f}")   # e.g. EAR: 0.312

# Example 3: State machine transition
sm = DrowsinessStateMachine(ear_threshold=0.25, consec_frames=48)
for _ in range(50):
    state = sm.update(ear=0.18)   # simulate closed eyes
print(state)   # DrowsinessState.ALERT

# Example 4: Alarm control
alarm = AlarmPlayer("data/alarm.wav")
if state.ALERT and not alarm.is_playing():
    alarm.play()
```

---

## Error Handling

### Scenario 1: Camera Not Available

**Condition**: `cv2.VideoCapture(source)` fails to open  
**Response**: Raise `RuntimeError("Cannot open video source: {source}")`  
**Recovery**: User checks device index or file path; system exits cleanly

### Scenario 2: Landmark Model File Missing

**Condition**: `.dat` file not found at `landmark_model_path`  
**Response**: Raise `FileNotFoundError` with descriptive message pointing to `scripts/download_model.py`  
**Recovery**: User runs `python scripts/download_model.py` to fetch the model

### Scenario 3: No Face Detected

**Condition**: `detect_faces()` returns empty list  
**Response**: State machine is reset; overlay shows "No face detected" text  
**Recovery**: Automatic — detection resumes on next frame

### Scenario 4: EAR Computation with Zero Eye Width

**Condition**: `euclidean_distance(eye[0], eye[3]) == 0` (degenerate landmark)  
**Response**: Return `0.0` (treated as closed eye) and log a warning  
**Recovery**: Transient; corrects itself on subsequent frames

### Scenario 5: Audio Playback Failure

**Condition**: pygame mixer fails to load or play the sound file  
**Response**: Log warning; alarm state is still tracked but no audio plays  
**Recovery**: User verifies audio file path and format (WAV recommended)

---

## Testing Strategy

### Unit Testing Approach

Test each component in isolation with known inputs:
- `EARCalculator`: provide hand-crafted landmark arrays with known EAR values
- `DrowsinessStateMachine`: feed sequences of EAR values and assert state transitions
- `LandmarkPredictor`: mock dlib shape predictor; verify output array shape `(68, 2)`
- `AlarmPlayer`: mock pygame mixer; verify `play()`/`stop()` call counts

### Property-Based Testing Approach

**Property Test Library**: `hypothesis`

Key properties to verify:
- `eye_aspect_ratio(eye)` always returns a non-negative float for any valid 6-point eye array
- `DrowsinessStateMachine.counter` is always non-negative after any sequence of `update()` calls
- If all EAR values in a sequence are `>= ear_threshold`, state is always `AWAKE`
- If `N >= consec_frames` consecutive EAR values are `< ear_threshold`, state reaches `ALERT`
- `compute_ear(landmarks)` is symmetric: swapping left/right eye points yields the same average EAR

### Integration Testing Approach

- Feed a pre-recorded video clip with known drowsy segments; assert alarm triggers within expected frame window
- Feed a clip with no face; assert state machine stays in AWAKE and alarm never plays
- End-to-end pipeline test: run `run_detection_pipeline` on a short test video; assert clean exit with no resource leaks

---

## Performance Considerations

- **Frame rate**: dlib HOG detector is the bottleneck (~15–30 ms/frame on CPU). For real-time use, process every frame; for slower hardware, skip every other frame.
- **Grayscale conversion**: convert once per frame and reuse for both detection and landmark prediction.
- **Single face assumption**: only process `faces[0]` (largest/first) to avoid O(n) landmark predictions.
- **Threading**: run alarm playback in a separate thread (pygame handles this internally) to avoid blocking the main loop.
- **Resolution**: resize frames to 640×480 before processing to balance accuracy and speed.

---

## Security Considerations

- **Local processing only**: all video data is processed on-device; no frames are transmitted over a network.
- **Model file integrity**: verify the SHA-256 checksum of the downloaded `.dat` model file against the known dlib release hash.
- **No persistent storage**: frames are never written to disk during normal operation.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `opencv-python` | ≥ 4.8 | Video capture, image processing, display |
| `dlib` | ≥ 19.24 | HOG face detector, 68-point shape predictor |
| `numpy` | ≥ 1.24 | Landmark array manipulation, distance computation |
| `pygame` | ≥ 2.5 | Non-blocking alarm audio playback |
| `scipy` | ≥ 1.11 | `spatial.distance.euclidean` for EAR calculation |
| `imutils` | ≥ 0.5.4 | Convenience helpers for landmark conversion |
| `hypothesis` | ≥ 6.x | Property-based testing |
| `pytest` | ≥ 7.x | Unit and integration test runner |


---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Frame read returns valid tuple

*For any* successfully opened video source, every call to `FrameCapture.read_frame()` SHALL return a tuple whose first element is a boolean and whose second element is either a valid NumPy array (on success) or `None` (on failure).

**Validates: Requirements 1.2, 1.3**

---

### Property 2: Detected face rectangles are within frame bounds

*For any* valid BGR frame passed to `FaceDetector.detect_faces()`, every returned `dlib.rectangle` SHALL have its left, top, right, and bottom coordinates fully contained within the frame's width and height.

**Validates: Requirements 2.3**

---

### Property 3: Landmark prediction output shape

*For any* valid frame and face rectangle, `LandmarkPredictor.predict()` SHALL always return a NumPy array of shape `(68, 2)` with all coordinate values lying within the frame dimensions.

**Validates: Requirements 3.1, 3.2**

---

### Property 4: EAR is always non-negative

*For any* valid 68-point landmark array where the horizontal eye width is non-zero, `EARCalculator.compute_ear()` SHALL return a non-negative float.

**Validates: Requirements 4.1**

---

### Property 5: EAR symmetry

*For any* valid landmark array, swapping the left-eye and right-eye landmark index ranges and recomputing EAR SHALL yield the same averaged result, confirming the formula is symmetric across both eyes.

**Validates: Requirements 4.2, 4.3**

---

### Property 6: State machine counter is always non-negative

*For any* sequence of `DrowsinessStateMachine.update()` calls with arbitrary EAR values, the internal counter SHALL never be negative.

**Validates: Requirements 5.5**

---

### Property 7: ALERT state requires sufficient consecutive low-EAR frames

*For any* `ear_threshold` and `consec_frames` configuration, the `DrowsinessStateMachine` SHALL only reach the `ALERT` state after receiving at least `consec_frames` consecutive EAR values strictly below `ear_threshold`.

**Validates: Requirements 5.1, 5.2**

---

### Property 8: AWAKE state resets counter

*For any* sequence of low-EAR updates followed by a single EAR value at or above `ear_threshold`, the `DrowsinessStateMachine` SHALL return `AWAKE` and the counter SHALL equal zero.

**Validates: Requirements 5.3, 5.7**

---

### Property 9: Overlay output preserves frame shape

*For any* input frame and any drowsiness state, `OverlayRenderer.draw_overlay()` and `OverlayRenderer.draw_no_face()` SHALL return a NumPy array with the same shape as the input frame.

**Validates: Requirements 7.5**

---

### Property 10: DetectionConfig rejects invalid ear_threshold

*For any* `ear_threshold` value outside the open interval `(0.0, 1.0)`, constructing a `DetectionConfig` SHALL raise a validation error.

**Validates: Requirements 8.1**

---

### Property 11: DetectionConfig rejects non-positive consec_frames

*For any* `consec_frames` value that is zero or negative, constructing a `DetectionConfig` SHALL raise a validation error.

**Validates: Requirements 8.2**
