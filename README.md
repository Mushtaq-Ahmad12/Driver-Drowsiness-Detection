# Driver Drowsiness Detection

Real-time drowsiness detection using a webcam. Monitors eye state via facial landmarks and triggers an alarm when eyes stay closed for too long.

## How it works

1. Captures webcam frames
2. Detects face using dlib's HOG detector
3. Predicts 68 facial landmarks
4. Computes Eye Aspect Ratio (EAR) from eye landmarks
5. Triggers alarm when EAR stays below threshold for ~2 seconds

## Project structure

```
app/            → main.py entry point
data/           → model .dat file + alarm.wav (not committed)
scripts/        → download_model.py, test_camera.py
src/
  data/         → config.py (DetectionConfig)
  model/        → face_detector, landmark_predictor, ear_calculator
  pipeline/     → frame_capture, state_machine, alarm_player, renderer
tests/          → unit and property-based tests
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> Note: `dlib` requires CMake and a C++ compiler. On Windows, install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) first.

### 2. Download the landmark model

```bash
python scripts/download_model.py
```

This downloads `shape_predictor_68_face_landmarks.dat` (~100 MB) into `data/`.

### 3. Add an alarm sound

Place a `alarm.wav` file in the `data/` folder. Any short WAV file works.

### 4. Test your camera

```bash
python scripts/test_camera.py
```

## Run

```bash
python app/main.py
```

Press **ESC** to quit.

### Options

```
--source          Camera index or video file path (default: 0)
--ear-threshold   EAR below this = eye closed (default: 0.25)
--consec-frames   Frames below threshold before alarm (default: 48 ≈ 2s at 24fps)
--model           Path to .dat model file
--alarm           Path to alarm .wav file
```

Example with a video file:

```bash
python app/main.py --source test_video.mp4 --ear-threshold 0.22 --consec-frames 30
```

## Run tests

```bash
pytest tests/ -v
```

## EAR formula

```
        ||p2 - p6|| + ||p3 - p5||
EAR =  ─────────────────────────
              2 · ||p1 - p4||
```

Open eye: EAR ≈ 0.25–0.35 · Closed eye: EAR < 0.20
