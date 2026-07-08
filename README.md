# Human-Centered Computer Vision Projects

A collection of computer vision projects focused on human movement analysis — tracking pose, measuring joint angles, and evaluating exercise form in real time.

## Projects

| Project | Status | Description |
|---------|--------|-------------|
| [Squat Movement Analysis](src/squat_movement_analysis/) | Active | Webcam-based squat tracker using MediaPipe Pose Landmarker. Measures knee angle and counts reps via a state machine. |
| [Running Biomechanical Analysis](src/running_biomechanical_analysis/) | Planned | Gait and running-form analysis (not yet implemented). |

## Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** — package and environment manager
- **Webcam** — required for the squat tracker
- **Pose model file** — see [Download models](#download-models) below
- **Docker** — optional

## Quick Start

### 1. Clone and install dependencies

```bash
git clone <repository-url>
cd human_centered_cv_projects
uv sync
```

`uv sync` creates a virtual environment (`.venv`) and installs dependencies from `pyproject.toml`:

- `mediapipe` — pose estimation (Tasks API)
- `opencv-python` — camera capture and visualization
- `numpy` — angle and vector math

### 2. Download models

The squat tracker expects the MediaPipe pose model at `models/mediapipe/pose_landmarker_heavy.task`.

**Windows (PowerShell)**

```powershell
New-Item -ItemType Directory -Force -Path models\mediapipe
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task" `
  -OutFile "models\mediapipe\pose_landmarker_heavy.task"
```

**Linux / macOS**

```bash
mkdir -p models/mediapipe
curl -L -o models/mediapipe/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

For a lighter, faster model, use `pose_landmarker.task` instead:

```text
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker/float16/latest/pose_landmarker.task
```

Update `MODEL_PATH` in `src/squat_movement_analysis/squat_movement_tracker.py` if you switch models.

### 3. Run a project

**Windows (PowerShell)**

```powershell
uv run src\squat_movement_analysis\squat_movement_tracker.py
```

**Linux / macOS**

```bash
uv run src/squat_movement_analysis/squat_movement_tracker.py
```

Press **`q`** in the video window to quit.

## Squat Tracker Overview

The squat tracker:

1. Captures frames from the default webcam (`VideoCapture(0)`).
2. Detects body pose with MediaPipe **Pose Landmarker** (Tasks API, video mode).
3. Reads left hip, knee, and ankle landmarks.
4. Computes the knee interior angle from 2D landmark coordinates.
5. Drives a state machine: `STAND` → `DESCEND` → `DEEP` → rep counted on return to `STAND`.
6. Overlays joint lines, angle, state, and rep count on the live feed.

**Tips for best results**

- Stand side-on to the camera so the left leg is clearly visible.
- Ensure good lighting and keep hip, knee, and ankle in frame.
- Adjust `DEEP_THRESHOLD` and `STAND_THRESHOLD` in `squat_movement_tracker.py` if reps are missed or counted too early.

## Docker

Docker support is planned. `dockerfile` and `docker-compose.yaml` are placeholders for a future containerized workflow (useful when deploying without a local Python install).

## Repository Structure

```text
human_centered_cv_projects/
├── README.md
├── pyproject.toml          # project metadata and dependencies
├── .env.example            # environment variable template
├── .gitignore
├── dockerfile              # (planned)
├── docker-compose.yaml     # (planned)
├── makefile                # (planned)
├── models/
│   ├── mediapipe/          # MediaPipe .task model files
│   └── yolov8-pose/        # reserved for YOLOv8 pose models
├── assets/                 # images, sample videos, etc.
└── src/
    ├── squat_movement_analysis/
    │   ├── squat_movement_tracker.py
    │   └── README.md
    └── running_biomechanical_analysis/
        └── running_biomechanical_analysis.py
```

## Development

### Activate the virtual environment manually

**Windows**

```powershell
.\.venv\Scripts\Activate.ps1   # if using a standard venv layout
# or
.\.venv\Scripts\activate.bat
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

If `uv` created the environment, prefer `uv run <script>` so the correct interpreter and dependencies are always used.

### Add a dependency

```bash
uv add <package-name>
```

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| `Pose model not found` | Download the model into `models/mediapipe/` (see above). |
| `No pose landmarks detected` | Improve lighting, move back from the camera, or face the camera side-on. |
| `Landmarks are not visible` | Keep the left leg fully in frame; lower `VISIBILITY_THRESHOLD` if needed. |
| Webcam not opening | Change `VideoCapture(0)` to `VideoCapture(1)` for a second camera. |
| Import errors for `mediapipe` | Run `uv sync` from the project root. |

## License

The MIT license (MIT)
Copyright © 2026 Arya Nicosa
