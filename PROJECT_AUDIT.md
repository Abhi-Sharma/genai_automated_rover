# Project Audit — GenAI Automated Rover

## 1. Current Architecture
The project is a Webots R2027a e-puck controller (`controllers/main/main.py`) with a localhost Mission Control dashboard (`http://127.0.0.1:8765`):

- **Entry point**: `run.sh` -> `controllers/main/main.py`
- **Natural-language interpretation**: `controllers/main/generative_planner.py` (`GenerativePlanner`, `validate_mission_json`, `interpret_clear_command`, `parse_control_command`)
- **Background AI execution**: `controllers/main/mission_worker.py` (`MissionWorker` with single-thread `ThreadPoolExecutor`)
- **Mission lifecycle**: `controllers/main/mission_manager.py` (`MissionManager`, `MissionRecord`)
- **Perception & tracking**: `controllers/main/object_recognizer.py` (`ObjectRecognizer` using `yolov5s.pt` + Webots `can recognition camera`), `controllers/main/target_tracker.py` (`TargetTracker` + persistent `inventory`)
- **Global & local navigation**: `controllers/main/deliberative_layer.py` (`DeliberativeLayer`, `RRTStar`), `controllers/main/apf_controller.py` (`APFController`), `controllers/main/sensor_fusion.py` (`SensorFusion`)
- **Robot hardware abstraction**: `controllers/main/robot.py` (`Robot(Supervisor)`)
- **Dashboard & reporting**: `controllers/main/mission_ui.py` (`ThreadingHTTPServer`), `controllers/main/mission_report.py` (`generate_mission_report`, `save_mission_report`)

## 2. Working Features
- Non-blocking background mission interpretation and planning via `MissionWorker`.
- Strict JSON schema validation (`validate_mission_json`) and deterministic `RULE_BASED_FALLBACK` (`interpret_clear_command`).
- `MissionManager` authoritative state machine (`IDLE`, `INTERPRETING`, `VALIDATING`, `PLANNING`, `EXPLORING`, `DETECTING`, `APPROACHING`, `RETURNING`, `PAUSED`, `COMPLETED`, `FAILED`, `STOPPED`).
- RRT* global path planning + APF local obstacle avoidance + stuck detection & bounded recovery.
- Webots `Can` recognition + YOLOv5s COCO object detection + `TargetTracker` deduplicated object inventory.
- Evidence-based mission reporting (`mission_report.py` -> `mission_report.json`).
- 62 passing unit/integration tests and 7 verified Webots acceptance scenarios.

## 3. Incomplete / Missing Features Identified
1. **Dashboard Controls & Telemetry (`mission_ui.py`)**:
   - Missing **Reset** and **Return to Start** quick-action buttons.
   - Missing explicit **Planned path**, **Obstacle information** (front/left/right sensor risk), and **GenAI model status** fields.
2. **GenAI Model Status Reporting (`generative_planner.py`)**:
   - `SmolLM2-360M-Instruct` in `~/.cache/huggingface/hub` is an incomplete download (missing `model.safetensors`), and `SmolLM2-135M-Instruct` is not cached locally.
   - The planner falls back cleanly to `RULE_BASED_FALLBACK`, but the dashboard should explicitly display the model name, load status, and fallback reason.
3. **Documentation**:
   - Missing `ARCHITECTURE.md`, `TEST_REPORT.md`, `README.md`, and `.env.example`.

## 4. Performance & Safety Notes
- CPU-only execution (Intel i5-1235U, 7.2 GB RAM): YOLOv5s runs every `SKIP_FRAMES = 8` steps; `MissionWorker` uses a single worker thread so Webots `step()` is never blocked.
- All motor commands are clamped in `Robot.set_motors_speeds()` and `APFController._wheel_speeds()`; LLM output never touches motors directly.

## 5. Proposed Implementation Plan
1. Expose `get_model_status()` on `GenerativePlanner` and publish `model_status`, `planned_path`, and `obstacle_info` from `main.py`.
2. Add **Reset** and **Return to Start** controls + the missing telemetry fields to `mission_ui.py` and handle `reset` in `main.py`.
3. Add unit tests for the new UI actions and model status reporting.
4. Create `ARCHITECTURE.md`, `TEST_REPORT.md`, `README.md`, and `.env.example`.
5. Run static checks, unit tests, and verify.
