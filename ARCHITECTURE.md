# System Architecture — GenAI Automated Rover

## Overview
The system separates high-level natural-language mission interpretation from real-time robot safety and motor control. The LLM never accesses robot motors directly; all physical movement passes through `MissionManager`, `DeliberativeLayer` (RRT*), `APFController`, and `Robot`.

## Data & Control Flow
```text
User (Browser Dashboard http://127.0.0.1:8765)
  │
  ▼
mission_ui.py (ThreadingHTTPServer + non-blocking request queue)
  │
  ▼
main.py (Webots time-stepped control loop)
  ├──► mission_worker.py (Single-thread ThreadPoolExecutor)
  │       └──► generative_planner.py
  │              ├── SmolLM2 (CPU, local_files_only unless GENAI_ALLOW_DOWNLOAD=1)
  │              ├── validate_mission_json() (strict schema & enum checks)
  │              └── RULE_BASED_FALLBACK (interpret_clear_command)
  │
  ├──► mission_manager.py (Authoritative MissionRecord & lifecycle state)
  │
  ├──► object_recognizer.py (YOLOv5s COCO + Webots camera recognition for Can)
  │       └──► target_tracker.py (Short-term tracking + persistent ObjectInventory)
  │
  ├──► deliberative_layer.py (RRT* global path planning on static + avoid-region map)
  │
  ├──► sensor_fusion.py (8 e-puck distance sensors -> front/left/right risk)
  │
  ├──► apf_controller.py (Waypoint following + APF obstacle avoidance + stuck monitor)
  │
  ├──► robot.py (Webots Supervisor/Robot interface, clamped wheel speeds)
  │
  └──► mission_report.py (JSON + text summary saved to mission_report.json)
```

## Module Responsibilities
| Module | Responsibility |
| :--- | :--- |
| `main.py` | Main Webots `simulator_step()` loop, signal handling, safety overrides, orchestration |
| `generative_planner.py` | LLM/fallback mission interpretation, JSON validation, high-level goal selection |
| `mission_worker.py` | Offloads slow AI inference from Webots control thread; generation-based cancellation |
| `mission_manager.py` | Owns active mission ID, state, target, navigation goal, and execution events |
| `object_recognizer.py` | YOLOv5s COCO detection + Webots `Can` recognition + pinhole range/bearing |
| `target_tracker.py` | Associates noisy detections, smooths world coordinates, maintains `ObjectInventory` |
| `deliberative_layer.py` | RRT* global route planning with obstacle inflation and avoid-region support |
| `apf_controller.py` | Differential-drive waypoint follower with APF repulsion and stuck detection |
| `sensor_fusion.py` | Maps inverse-range e-puck distance sensors to `HIGH`/`MEDIUM`/`LOW` risk |
| `robot.py` | Webots device initialization, GPS/IMU/camera/sensors, clamped motor commands |
| `mission_ui.py` | Localhost web dashboard (`/`, `/api/status`, `/api/mission`, `/api/pause`, `/api/resume`, `/api/stop`, `/api/reset`, `/api/report`) |
| `mission_report.py` | Generates structured JSON and human-readable reports from recorded mission data |
