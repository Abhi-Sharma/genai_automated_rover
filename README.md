# GenAI-Powered Intelligent Autonomous Exploration Rover

## 1. Problem Statement
Traditional autonomous robots require manual coordinate entry or low-level algorithmic configuration. This project enables an e-puck rover in Webots to accept ordinary English instructions, translate them into validated structured missions, and execute safe autonomous exploration, object detection, and navigation.

## 2. Proposed Solution & System Architecture
A layered hybrid architecture separates natural-language interpretation from real-time safety and motor control:
- **GenAI Mission Interpreter (`generative_planner.py`)**: Uses Hugging Face `SmolLM2` (CPU) with strict JSON schema validation and a deterministic `RULE_BASED_FALLBACK`.
- **Mission Management (`mission_manager.py`, `mission_worker.py`)**: Owns mission identity, lifecycle states, and non-blocking background inference.
- **Perception & Tracking (`object_recognizer.py`, `target_tracker.py`)**: Combines `YOLOv5s` COCO detection with Webots `can recognition camera` and pinhole geometry.
- **Global & Local Navigation (`deliberative_layer.py`, `apf_controller.py`, `sensor_fusion.py`)**: RRT* plans collision-free routes; APF handles local obstacle avoidance and differential-drive control.
- **Dashboard & Reporting (`mission_ui.py`, `mission_report.py`)**: Live web UI at `http://127.0.0.1:8765` with Start, Pause, Resume, Stop, Reset, and Return to Start controls, plus JSON/text mission reports.

See [ARCHITECTURE.md](ARCHITECTURE.md) and [PROJECT_AUDIT.md](PROJECT_AUDIT.md) for details.

## 3. Installation (Rocky Linux 9.8)
```bash
cd /home/abhi007/Documents/genai_automated_rover
python3 -m pip install -r requirements.txt
cp .env.example .env
```

## 4. Execution
```bash
./run.sh
```
Open `http://127.0.0.1:8765` in your browser to submit natural-language commands such as:
- `Explore the environment.`
- `Explore the environment and identify all objects.`
- `Find a soda can and approach it.`
- `Go to the left side of the room.`
- `Return to the starting position.`

## 5. Testing
```bash
python3 -m py_compile controllers/main/*.py
python3 -m unittest discover -s tests -v
```
See [TEST_REPORT.md](TEST_REPORT.md) for full unit and Webots acceptance test results.

## 6. Known Limitations
- **Offline GenAI Weights**: `SmolLM2-135M-Instruct` is not cached locally and `SmolLM2-360M-Instruct` cache is incomplete; the system uses `RULE_BASED_FALLBACK` unless `GENAI_ALLOW_DOWNLOAD=1` is set.
- **COCO Classes vs. Soda Cans**: Standard `yolov5s.pt` COCO weights do not include a `soda_can` class; simulation cans are detected via Webots `can recognition camera` unless custom `ROVER_YOLO_WEIGHTS` are provided.
