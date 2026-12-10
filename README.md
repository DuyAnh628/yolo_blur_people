# YoloBlur

Small computer-vision demos for face matching, person tracking and blurring, hand detection, and depth visualization.

## Run a demo

Run commands from the project root so local model and media paths resolve consistently:

```powershell
python detect_people.py
```

The original script names remain as launchers. The implementations live in the `yolo_blur` package and can also be imported directly:

```python
from yolo_blur.video import detect_person_yolov8
```

The person and depth demos use `media/vlog_japan.mp4` by default. Their weights live under `models/`; face reference images live under `assets/faces/`.

## Project layout

```text
assets/
  faces/                 # face_1.png and face_2.png reference images
  images/                # sample images
media/                   # sample video
models/
  openvino/yolov8n/       # OpenVINO model bundle
  *.pt                   # YOLO person and depth weights
  uniface/               # vendored face-analysis library
docs/                    # historical change summary and performance notes
yolo_blur/
  demos/                 # optional hand and depth demos
  face_recognition.py    # face detection and embedding extraction
  identity.py            # per-track identity state and vote policy
  video.py               # person tracking, face checks, blur, and display
datasets/                 # local YOLO training datasets
runs/                     # local YOLO training outputs
changed.txt               # detailed change history
```

`HandDetector` is intended for repeated frames: use it as a context manager so its MediaPipe graph is reused and closed cleanly. `detect_hands(frame)` remains available for one-off callers.
