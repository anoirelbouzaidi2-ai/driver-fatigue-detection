# Driver Fatigue Detection

Python program that monitors a person's face with a camera and triggers an alert when it detects signs of fatigue. Study project, École supérieure de technologie (Salé), 2024-2025.

## What it detects

- **Closed eyes and blinking**: eye aspect ratio (EAR) below a threshold (0.25), with a blink counter per minute.
- **Yawning**: mouth aspect ratio (MAR) above a threshold (0.30) for a certain number of consecutive frames.
- **Hand too close to the face**: alert based on the distance in pixels.

A Tkinter interface displays the image and the state, with a sound and voice alert.

## Two versions

- `src/detection_mediapipe.py`: MediaPipe Face Mesh (main version).
- `src/detection_dlib.py`: dlib, with the 68 facial landmarks. `shape_predictor_68_face_landmarks.dat` must be downloaded separately and placed next to the script.

## Installation

```bash
pip install -r requirements.txt
python src/detection_mediapipe.py
```

This code uses `winsound`, so it runs on Windows.
