# Test Report — GenAI Automated Rover

## 1. Static Verification
- `python3 -m py_compile controllers/main/*.py` — **PASS** (exit code 0).

## 2. Automated Unit & Integration Tests
Command:
```bash
python3 -m unittest discover -s tests -v
```
Result: **62 tests ran in 0.055s — OK**

Coverage:
- Natural-language parsing & control command separation (`CommandInterpretationTests`)
- Strict JSON schema validation & rejection of malformed/conflicting fields (`MissionJsonTests`)
- `MissionManager` lifecycle, duplicate submission, target persistence, pause/resume/stop (`MissionManagerTests`)
- `MissionWorker` background execution, cancellation, and exception surfacing (`MissionWorkerTests`)
- `mission_ui` request queuing (`MissionUiTests`)
- `ObjectRecognizer`, `TargetTracker`, `DeliberativeLayer` RRT*, and safety overrides (`SafetyAndObstacleTests`)
- `APFController`, differential-drive kinematics, sensor angles, and stuck monitor (`SensorAndMotorControlTests`)
- Report/inventory commands, `NaN` start-position guard, persistent inventory, margin-escape RRT*, and `mission_report.py` (`Phase3IntegrationAndReportingTests`)

## 3. Real Webots Simulation Acceptance Tests
Executed live against `worlds/project_world.wbt` with `e-puck` (`CONTROLLER_EXIT_CODE: 0`):

| Scenario | Status | Observed Evidence |
| :--- | :--- | :--- |
| 1. Explore the environment | **PASS** | `EXPLORING` (`RULE_BASED_FALLBACK`), goal `[0.08, 0.08]`, moved `0.118 m` from `(0.568, 0.806)` to `(0.505, 0.705)`, `1/35` sectors covered |
| 2. Explore and identify all objects | **PASS** | `DETECTING`, moved `0.043 m`, detected 4 inventory objects (`3` `soda_can` via Webots camera recognition + `1` `traffic light` via YOLOv5s) |
| 3. Find a soda can and approach it | **PASS** | `COMPLETED` (`TARGET_REACHED` on `target-8` at `(0.098, 0.143)`), moved `0.527 m` from `(0.508, 0.631)` to `(0.271, 0.161)`, `target_found: true` |
| 4. Go to the left side of the room | **PASS** | `COMPLETED`, goal `[0.08, 0.56]`, moved `0.394 m` from `(0.323, 0.181)` to `(0.094, 0.502)` |
| 5. Return to the starting position | **PASS** | `COMPLETED`, goal `[0.568, 0.806]`, moved `0.505 m` from `(0.094, 0.502)` to `(0.512, 0.785)` (`0.059 m` from start) |
| 6. Pause and Resume | **PASS** | `PAUSED` (`paused_moved_m: 0.0001`), `retained_mission_id: true`, `resumed_state: EXPLORING`, moved `0.032 m` |
| 7. Stop | **PASS** | `STOPPED`, `safety_status: "motors stopped"`, `moved_after_stop_m: 0.0`, `report_generated: true` |

## 4. GenAI Inference Note
Local `SmolLM2-135M-Instruct` weights are not cached and `SmolLM2-360M-Instruct` in `~/.cache/huggingface/hub` is incomplete (missing `model.safetensors`). With `GENAI_ALLOW_DOWNLOAD=0` (default), `GenerativePlanner` transparently reports and uses `RULE_BASED_FALLBACK`.
