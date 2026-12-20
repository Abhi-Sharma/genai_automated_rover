import os
import sys
import atexit
from pathlib import Path


def _prepare_runtime():
    """Set the Webots controller environment, then re-run this process once.

    LD_LIBRARY_PATH is only read when the process starts, so the variables
    have to be applied with exec rather than assigned after Python is running.
    """
    controller_dir = Path(__file__).resolve().parent
    os.chdir(controller_dir)

    if os.environ.get("_ROVER_ENV_READY") == "1":
        return

    webots_home = os.environ.get(
        "WEBOTS_HOME", "/snap/webots/current/usr/share/webots"
    )
    os.environ["WEBOTS_HOME"] = webots_home
    os.environ["DISPLAY"] = os.environ.get("DISPLAY", ":0")
    os.environ.setdefault("WEBOTS_CONTROLLER_URL", "tcp://127.0.0.1:1234")
    os.environ.setdefault("WEBOTS_ROBOT_NAME", "e-puck")

    lib_dir = str(Path(webots_home) / "lib" / "controller")
    python_dir = str(Path(lib_dir) / "python")

    ld_parts = [part for part in os.environ.get("LD_LIBRARY_PATH", "").split(":") if part]
    if lib_dir not in ld_parts:
        os.environ["LD_LIBRARY_PATH"] = ":".join([lib_dir, *ld_parts])

    py_parts = [part for part in os.environ.get("PYTHONPATH", "").split(":") if part]
    if python_dir not in py_parts:
        os.environ["PYTHONPATH"] = ":".join([python_dir, *py_parts])

    os.environ["_ROVER_ENV_READY"] = "1"
    script = str(controller_dir / "main.py")
    os.execv(sys.executable, [sys.executable, "-u", script, *sys.argv[1:]])


_prepare_runtime()

import random
import signal
import numpy as np
from logger import Logger
from deliberative_layer import DeliberativeLayer, PathDoesNotExist, Waypoint
from apf_controller import APFController
from robot import Robot
from constants import obstacle_map, rand_area, play_area
from object_recognizer import ObjectRecognizer
from visualizer import Visualizer
from sensor_fusion import SensorFusion
from generative_planner import (
    GenerativePlanner,
    MissionInterpretationError,
    Sighting,
    UnsafeGoalError,
    matching_sightings,
    parse_control_command,
)
from mission_ui import next_request, start_server, update_status as _update_status
from mission_worker import MissionWorker
from target_tracker import TargetTracker
from mission_manager import MissionManager
from mission_report import (
    format_mission_report_text,
    generate_mission_report,
    save_mission_report,
)


# general options
SHOW_RRT_ANIMATION = False  # avoid a second GUI event loop inside Webots

# object detection options
ENABLE_OBJECT_DETECTION = True  # enable object detection
OBJECT_DETECTION_ALGORITHM = "YOLO"  # "SIFT" or "YOLO"
SKIP_FRAMES = 16  # balance CPU YOLO overhead with Webots simulation speed
MIN_REPLAN_INTERVAL_STEPS = 25
NAVIGATION_LOG_INTERVAL_STEPS = 32
MAX_RECOVERY_ATTEMPTS = 3


def _is_new_sighting(sighting: Sighting, known: list) -> bool:
    for previous in known:
        if previous.class_name != sighting.class_name:
            continue
        gap = ((previous.x - sighting.x) ** 2 + (previous.y - sighting.y) ** 2) ** 0.5
        if gap < 0.15:
            return False
    return True


def _free_coverage_cells(divisions=7):
    xmin, xmax, ymin, ymax = play_area
    step_x = (xmax - xmin) / divisions
    step_y = (ymax - ymin) / divisions
    cells = {}
    for ix in range(divisions):
        for iy in range(divisions):
            point = (xmin + (ix + 0.5) * step_x, ymin + (iy + 0.5) * step_y)
            if not obstacle_map.is_inside_obstacle(Waypoint(*point), robot_radius=0.0355):
                cells[(ix, iy)] = point
    return cells


def _mark_coverage(position, cells, visited):
    if not cells:
        return
    point = (float(position[0]), float(position[1]))
    cell, center = min(
        cells.items(),
        key=lambda entry: (entry[1][0] - point[0]) ** 2 + (entry[1][1] - point[1]) ** 2,
    )
    if (center[0] - point[0]) ** 2 + (center[1] - point[1]) ** 2 <= 0.15**2:
        visited.add(cell)


def _mission_navigation_goal(mission, start_position, coverage_cells):
    """Resolve mission-level locations without changing RRT/APF behavior."""
    if mission.get("objective") == "return_to_start":
        return tuple(float(value) for value in start_position)
    if mission.get("objective") != "navigate_to_location":
        return None
    side = mission.get("destination")
    if side not in {"left", "right"}:
        return None
    xmin, xmax, ymin, ymax = play_area
    center_x, center_y = (xmin + xmax) / 2, (ymin + ymax) / 2
    target_x = xmin + 0.18 * (xmax - xmin) if side == "left" else xmax - 0.18 * (xmax - xmin)
    candidates = [
        point for point in coverage_cells.values()
        if (point[0] < center_x if side == "left" else point[0] >= center_x)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda point: (point[0] - target_x) ** 2 + (point[1] - center_y) ** 2)


if __name__ == "__main__":
    random.seed(0)

    Logger.success("Starting simulation...")
    Logger.warning(
        f"""Options:
        - {SHOW_RRT_ANIMATION = }
        - {ENABLE_OBJECT_DETECTION = }
        - {OBJECT_DETECTION_ALGORITHM = }
    """
    )

    ui_server = None
    if os.environ.get("ROVER_MISSION_UI_ENABLED", "1") == "1":
        try:
            ui_server = start_server()
        except OSError as error:
            Logger.warning(f"Mission Control UI could not start: {error}")

    # initialize objects
    robot = Robot()
    object_recognizer = ObjectRecognizer(robot)
    Logger.info(
        f"Detector={object_recognizer.detector_source}; "
        f"supported classes={sorted(object_recognizer.class_names)}"
    )
    deliberative_layer = DeliberativeLayer(
        obstacle_map, rand_area=rand_area, play_area=play_area
    )
    speed_controller = APFController(robot, deliberative_layer)
    visualizer = Visualizer(robot, obstacle_map)
    sensor_fusion = SensorFusion(robot)
    planner = GenerativePlanner()
    mission_worker = MissionWorker(planner)
    mission_manager = MissionManager(None)
    sightings = []
    target_tracker = TargetTracker(sightings)
    coverage_cells = _free_coverage_cells()
    covered_cells = set()
    failed_goals = []
    camera_frame_count = [0]
    camera_status = ["waiting"]
    last_error_or_recovery = [""]

    def _remaining_exploration_cells():
        return [
            point for cell, point in coverage_cells.items()
            if cell not in covered_cells
            and not deliberative_layer.is_inside_obstacle(point)
            and all(
                np.hypot(point[0] - fg[0], point[1] - fg[1]) > 0.10
                for fg in failed_goals
            )
        ]

    def update_status(**changes):
        """Publish one authoritative mission snapshot with each UI update."""
        snapshot = mission_manager.as_dict()
        remaining_cells = _remaining_exploration_cells()
        wp = speed_controller.current_waypoint
        active_path = deliberative_layer.get_path()
        fields = {
            "mission_id": snapshot["mission_id"],
            "mission_state": snapshot["mission_state"],
            "original_command": snapshot["original_command"],
            "mission": snapshot["mission"],
            "target_object": snapshot["target_object"],
            "selected_target_id": snapshot["selected_target_id"],
            "current_navigation_goal": snapshot["current_navigation_goal"],
            "start_position": snapshot["start_position"],
            "failure_reason": snapshot["failure_reason"],
            "interpreter_source": snapshot["interpreter_source"],
            "model_status": planner.get_model_status(),
            "planned_path": f"{len(active_path)} waypoints" if active_path else "none",
            "camera_frame_count": camera_frame_count[0],
            "camera_status": camera_status[0],
            "visited_sectors": len(covered_cells),
            "total_sectors": len(coverage_cells),
            "remaining_sectors": len(remaining_cells),
            "blocked_sectors": len(failed_goals),
            "exploration_coverage_pct": (
                round(100.0 * len(covered_cells) / len(coverage_cells), 2)
                if coverage_cells else 0.0
            ),
            "current_exploration_target": snapshot["current_navigation_goal"],
            "stuck_detected": bool(speed_controller.stuck),
            "recovery_attempts": recovery_attempts,
            "last_error_or_recovery": last_error_or_recovery[0],
            "explored_areas": f"{len(covered_cells)} / {len(coverage_cells)} sectors",
            "remaining_exploration_goals": len(remaining_cells),
            "object_inventory": target_tracker.get_inventory(),
            "execution_logs": snapshot["events"],
            "current_waypoint": [wp.x, wp.y] if wp is not None else None,
            "current_waypoint_index": (
                speed_controller.current_waypoint_index if wp is not None else None
            ),
        }
        fields.update(changes)
        _update_status(**fields)

    def _finalize_mission_report(final_pos=None):
        report = generate_mission_report(
            mission_manager.as_dict(),
            inventory=target_tracker.get_inventory(),
            covered_sectors=len(covered_cells),
            total_sectors=len(coverage_cells),
            unreachable_goals=len(failed_goals),
            final_position=final_pos,
        )
        try:
            save_mission_report(report)
        except Exception as error:
            Logger.warning(f"Could not save mission_report.json: {error}")
        Logger.success(format_mission_report_text(report))
        update_status(mission_report=report)
        return report

    runtime_closed = [False]
    shutdown_requested = [False]

    def _handle_signal(_signum, _frame):
        shutdown_requested[0] = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    def cleanup_runtime():
        if runtime_closed[0]:
            return
        runtime_closed[0] = True
        try:
            robot.set_motors_speeds(0, 0)
        except Exception:
            pass
        finally:
            mission_worker.close()
            if ui_server is not None:
                ui_server.shutdown()
                ui_server.server_close()
                ui_thread = getattr(ui_server, "mission_ui_thread", None)
                if ui_thread is not None:
                    ui_thread.join(timeout=2.0)

    atexit.register(cleanup_runtime)
    pending_job = None
    pending_kind = None
    pending_generation = None
    replan_requested = False
    critical_latched = False
    critical_recovery = False
    last_plan_tick = -MIN_REPLAN_INTERVAL_STEPS
    last_progress_position = None
    recovery_attempts = 0
    visualizer.draw_rectangular_obstacles()

    # Keep motors idle until a user mission is received.
    counter = 0
    simulation_tick = 0
    while not shutdown_requested[0] and robot.simulator_step() != -1:
        simulation_tick += 1
        pos_now = robot.get_current_position()
        if mission_manager.start_position is None and np.all(np.isfinite(pos_now)):
            mission_manager.set_start_position(pos_now)
        replan_reason = "route complete or mission start"
        # Quit simulation by pressing Q
        if robot.getKey() == ord("Q"):
            Logger.warning("Simulation stopped by user. Generating final map...")
            can_positions = visualizer.finetune_detected_objects()
            Logger.success(f"Can positions: {can_positions}")
            robot.saveDisplay("map.png")
            Logger.success("Map saved as 'map.png'")
            Logger.success("Latest RRT* graph saved as 'planning_graph.png'")
            Logger.success("Generated decisions saved in 'mission_log.txt'")
            robot.set_motors_speeds(0, 0)
            update_status(
                status="stopped", selected_action="stop", safety_status="motors stopped",
                completion_status="simulation stopped by user",
            )
            break

        request = next_request()
        if request and request["type"] == "mission":
            control = parse_control_command(request["command"])
            if control:
                request = {"type": control}
        if request and request["type"] == "stop":
            mission_worker.cancel_pending()
            pending_job = pending_kind = pending_generation = None
            robot.set_motors_speeds(0, 0)
            deliberative_layer.clear_path()
            deliberative_layer.set_avoid_regions([])
            sim_t = float(robot.getTime())
            mission_manager.record_event("STOP", "Mission stopped by user", sim_t)
            mission_manager.stop(simulation_time=sim_t)
            speed_controller.reset()
            replan_requested = False
            update_status(
                status="stopped", selected_action="stop", safety_status="motors stopped",
                completion_status="mission stopped by user",
            )
            _finalize_mission_report(robot.get_current_position())
        elif request and request["type"] == "reset":
            mission_worker.cancel_pending()
            pending_job = pending_kind = pending_generation = None
            robot.set_motors_speeds(0, 0)
            deliberative_layer.clear_path()
            deliberative_layer.set_avoid_regions([])
            speed_controller.reset()
            replan_requested = False
            covered_cells.clear()
            failed_goals.clear()
            recovery_attempts = 0
            sightings.clear()
            target_tracker.reset_inventory()
            mission_manager.record = None
            update_status(
                status="idle", selected_action="", selected_target="",
                target_state="", target_world_position=None, target_range=None,
                goal=None, explanation="System reset. Enter a mission to begin.",
                safety_status="motors stopped", completion_status="waiting for a mission",
                clarification_question="", detector_note="", mission_report=None,
            )
        elif request and request["type"] == "pause":
            if mission_manager.pause():
                mission_worker.cancel_pending()
                pending_job = pending_kind = pending_generation = None
                robot.set_motors_speeds(0, 0)
                deliberative_layer.clear_path()
                speed_controller.reset()
                replan_requested = False
                mission_manager.record_event("PAUSE", "Mission paused; motors stopped", float(robot.getTime()))
                update_status(status="paused", selected_action="pause", safety_status="motors stopped",
                              completion_status="mission paused")
            else:
                update_status(status=mission_manager.state.lower(),
                              completion_status="mission cannot pause before it is executing")
        elif request and request["type"] == "resume":
            if mission_manager.resume():
                mission_worker.cancel_pending()
                pending_job = pending_kind = pending_generation = None
                deliberative_layer.set_avoid_regions(mission_manager.mission["avoid_regions"])
                deliberative_layer.clear_path()
                speed_controller.reset()
                replan_requested = True
                mission_manager.record_event("RESUME", "Mission resumed; replanning", float(robot.getTime()))
                update_status(status="planning", mission=mission_manager.mission,
                              completion_status="resuming mission")
            else:
                update_status(status=mission_manager.state.lower(), completion_status="there is no paused mission to resume")
        elif request and request["type"] == "mission":
            command = request["command"]
            accepted, message, duplicate = mission_manager.start_interpretation(
                command, simulation_time=float(robot.getTime())
            )
            if not accepted:
                mission_manager.record_event("REJECTED", f"Command rejected: {message}", float(robot.getTime()))
                update_status(
                    status=mission_manager.state.lower(),
                    completion_status=message,
                    clarification_question=message if not duplicate else "",
                )
            else:
                mission_manager.record_event("ACCEPTED", f"Command accepted: {command}", float(robot.getTime()))
                robot.set_motors_speeds(0, 0)
                deliberative_layer.clear_path()
                speed_controller.reset()
                try:
                    pending_generation = mission_worker.submit("interpret", command)
                    pending_job, pending_kind = "interpret", "interpret"
                    update_status(status="interpreting", mission_report=None,
                                  completion_status="interpreting command in background; motors stopped")
                except Exception as error:
                    sim_t = float(robot.getTime())
                    mission_manager.record_event("FAILED", f"Interpreter error: {error}", sim_t)
                    mission_manager.fail(f"could not start mission interpreter: {error}", simulation_time=sim_t)
                    robot.set_motors_speeds(0, 0)
                    update_status(status="failed", safety_status="motors stopped",
                                  completion_status=str(error))
                    _finalize_mission_report(robot.get_current_position())

        completed_task = mission_worker.poll()
        if completed_task:
            kind, result, error = completed_task
            pending_job = pending_kind = pending_generation = None
            if kind == "interpret":
                try:
                    if error:
                        raise error
                    interpreted = result
                    mission = interpreted["mission"]
                    mission_manager.validating()
                    coverage_cells = _free_coverage_cells()
                    initial_goal = _mission_navigation_goal(
                        mission, mission_manager.start_position, coverage_cells
                    )
                    mission_manager.accept(
                        mission, interpreted["source"],
                        simulation_time=float(robot.getTime()),
                        navigation_goal=initial_goal,
                    )
                    if mission["needs_clarification"]:
                        replan_requested = False
                        update_status(
                            status="awaiting clarification", mission=mission,
                            clarification_question=mission["clarification_question"],
                            decision_source=interpreted["source"], explanation=mission["explanation"],
                            completion_status="mission not applied; clarification required",
                        )
                    else:
                        replan_requested = True
                        deliberative_layer.set_avoid_regions(mission["avoid_regions"])
                        mission_manager.set_selected_target(None)
                        covered_cells.clear()
                        failed_goals.clear()
                        recovery_attempts = 0
                        for item in sightings:
                            item.visited = False
                        mission_manager.record_event(
                            "INTERPRETED",
                            f"intent={mission['objective']} target={mission['target_object']} source={interpreted['source']}",
                            float(robot.getTime()),
                        )
                        detector_note = ""
                        target_label = mission["target_object"]
                        model_label = {"phone": "cell phone"}.get(target_label, target_label)
                        if target_label and target_label != "any_detected_object" and not object_recognizer.supports_class(model_label):
                            detector_note = (
                                f"{object_recognizer.detector_source} does not support the exact class "
                                f"'{mission['target_object']}'. Bottle/other labels are not accepted as substitutes. "
                                "Configure ROVER_YOLO_WEIGHTS with a detector trained for this class."
                            )
                            mission_manager.fail(detector_note)
                            mission_manager.clear_navigation_goal()
                            robot.set_motors_speeds(0, 0)
                            deliberative_layer.clear_path()
                            replan_requested = False
                            update_status(
                                status="unsupported target class", mission=mission,
                                selected_target=f"{target_label} (unsupported by detector)", goal=None,
                                target_state="UNSUPPORTED_TARGET_CLASS",
                                target_world_position=None, target_range=None,
                                explanation=mission["explanation"], detector_note=detector_note,
                                    decision_source=f"intent: {interpreted['source']}; detector: {object_recognizer.detector_source}",
                                safety_status="no target goal generated; motors stopped",
                                completion_status=f"mission blocked: detector cannot search for {target_label}",
                            )
                            continue
                        update_status(
                            status="planning", mission=mission, selected_action="",
                            goal=None, explanation=mission["explanation"],
                            selected_target="",
                            target_state="SEARCHING_FOR_TARGET" if mission["target_object"] else "",
                            target_world_position=None, target_range=None,
                            safety_status="mission validated; each goal checked before RRT*",
                            decision_source=f"intent: {interpreted['source']}; detector: {object_recognizer.detector_source}; goal planner: pending",
                            completion_status="mission accepted; rover planning",
                            clarification_question="", detector_note=detector_note,
                        )
                except Exception as error:
                    mission_manager.fail(str(error))
                    deliberative_layer.clear_path()
                    update_status(
                        status="awaiting clarification", clarification_question=str(error),
                        decision_source="mission not applied", safety_status="rejected; no new mission started",
                        completion_status="please clarify and submit again",
                    )
            elif kind == "plan":
                decision = None
                try:
                    if error:
                        raise error
                    decision = result
                    position = robot.get_current_position()
                    path = deliberative_layer.generate_path(
                        position, decision.goal, show_animation=SHOW_RRT_ANIMATION,
                        planner_label=(f"{decision.source}: {decision.action} -> "
                                       f"({decision.goal[0]:.2f}, {decision.goal[1]:.2f})"),
                    )
                    # The layer swaps its stored route only after RRT* returns
                    # one. Reset the follower cursor only after that valid swap.
                    speed_controller.reset()
                    # A stop or pause can arrive while RRT* is searching. Honor
                    # it before the same loop can send a non-zero wheel speed.
                    late_request = next_request()
                    if late_request and late_request["type"] == "mission":
                        control = parse_control_command(late_request["command"])
                        if control:
                            late_request = {"type": control}
                    if late_request and late_request["type"] in {"stop", "pause", "mission"}:
                        mission_worker.cancel_pending()
                        deliberative_layer.clear_path()
                        speed_controller.reset()
                        if late_request["type"] == "stop":
                            mission_manager.stop()
                            deliberative_layer.set_avoid_regions([])
                            robot.set_motors_speeds(0, 0)
                            replan_requested = False
                            update_status(status="stopped", selected_action="stop",
                                          safety_status="motors stopped",
                                          completion_status="mission stopped by user")
                        elif late_request["type"] == "pause":
                            mission_manager.pause()
                            robot.set_motors_speeds(0, 0)
                            replan_requested = False
                            update_status(status="paused", selected_action="pause",
                                          safety_status="motors stopped",
                                          completion_status="mission paused")
                        else:
                            queue_request(late_request)
                    elif late_request:
                        queue_request(late_request)
                    if mission_manager.is_running:
                        replan_requested = False
                        mission_manager.set_navigation_goal(decision.goal)
                        critical_recovery = decision.action == "avoid"
                        targets = matching_sightings(sightings, mission_manager.mission)
                        planned_target_id = (
                            min(targets, key=lambda item: (item.x - position[0]) ** 2
                                + (item.y - position[1]) ** 2).target_id
                            if decision.action == "approach" and targets
                            else "exploration frontier" if decision.action == "explore" else "safe retreat"
                        )
                        Logger.success(
                            f"Planner ({decision.source}) {decision.action}: {decision.reason} "
                            f"-> goal ({decision.goal[0]:.2f}, {decision.goal[1]:.2f}); "
                            f"RRT* route has {len(path)} ordered waypoints "
                            f"from ({path[0].x:.2f},{path[0].y:.2f}) "
                            f"to ({path[-1].x:.2f},{path[-1].y:.2f})"
                        )
                        mission_manager.record_event(
                            "RRT_PLAN",
                            f"{decision.action} -> ({decision.goal[0]:.2f}, {decision.goal[1]:.2f}) ({len(path)} waypoints)",
                            float(robot.getTime()),
                        )
                        if decision.action == "approach":
                            mission_manager.set_state("APPROACHING", decision.reason)
                        elif mission_manager.mission.get("objective") == "return_to_start":
                            mission_manager.set_state("RETURNING", decision.reason)
                        elif mission_manager.mission.get("objective") in {"find_objects", "approach_object"}:
                            mission_manager.set_state("DETECTING", decision.reason)
                        else:
                            mission_manager.set_state("EXPLORING", decision.reason)
                        update_status(
                            status="approaching" if decision.action == "approach" else "executing",
                            target_state=("APPROACHING" if decision.action == "approach" else
                                          "SEARCHING_FOR_TARGET" if mission_manager.mission.get("objective") in {"find_objects", "approach_object"} else ""),
                            selected_action=decision.action,
                            selected_target=planned_target_id,
                            goal=decision.goal, explanation=decision.reason,
                            safety_status=decision.safety_status,
                            decision_source=f"intent: {mission_manager.interpreter_source}; detector: {object_recognizer.detector_source}; goal planner: {decision.source}",
                            completion_status="path validated; APF driving the Webots motors",
                        )
                        visualizer.draw_path_on_map(path)
                        visualizer.draw_path_on_display(path)
                        Logger.info(f"Path: {path}")
                except PathDoesNotExist as error:
                    robot.set_motors_speeds(0, 0)
                    mission_obj = mission_manager.mission or {}
                    if decision is not None and mission_obj.get("objective") in {"explore", "find_objects", "approach_object"}:
                        failed_goals.append(decision.goal)
                        mission_manager.clear_navigation_goal()
                        if _remaining_exploration_cells():
                            replan_requested = True
                            mission_manager.record_event(
                                "UNREACHABLE_GOAL",
                                f"Skipped unreachable goal ({decision.goal[0]:.2f}, {decision.goal[1]:.2f}); replanning",
                                float(robot.getTime()),
                            )
                            update_status(status="replanning", safety_status="unreachable frontier skipped; selecting next goal",
                                          completion_status="replanning to next reachable frontier")
                            continue
                    replan_requested = False
                    sim_t = float(robot.getTime())
                    mission_manager.record_event("FAILED", f"Planning failed: {error}", sim_t)
                    mission_manager.fail(str(error), simulation_time=sim_t)
                    update_status(status="failed", safety_status=str(error),
                                  completion_status="rover stopped after bounded planning attempts")
                    _finalize_mission_report(robot.get_current_position())
                except Exception as error:
                    robot.set_motors_speeds(0, 0)
                    replan_requested = False
                    sim_t = float(robot.getTime())
                    mission_manager.record_event("FAILED", f"Planning failed: {error}", sim_t)
                    mission_manager.fail(str(error), simulation_time=sim_t)
                    update_status(status="failed", safety_status=str(error),
                                  completion_status="rover stopped after bounded planning attempts")
                    _finalize_mission_report(robot.get_current_position())

        # 1. Perception: keep all labels for diagnostics, but only the requested
        # target class may change an object-search goal.
        needs_replan = (
            mission_manager.is_running
            and (deliberative_layer.get_path() is None or replan_requested)
            and pending_job is None
        )
        if mission_manager.is_running and ENABLE_OBJECT_DETECTION and counter == 0:
            image = robot.get_camera_image()
            camera_frame_count[0] += 1
            camera_status[0] = f"updated at t={float(robot.getTime()):.1f}s ({image.shape[1]}x{image.shape[0]})"
            detected_objects = object_recognizer.detect_objects(
                image, model=OBJECT_DETECTION_ALGORITHM
            )
            if detected_objects is not None:
                for detected in detected_objects:
                    world = robot.point_from_detection(
                        detected["distance"], detected["angle"]
                    )
                    Logger.info(
                        "Detection "
                        f"class={detected['class_name']} conf={detected.get('confidence', 0):.2f} "
                        f"source={detected.get('source', object_recognizer.detector_source)} "
                        f"bbox={detected.get('bbox')} range={detected['distance']:.2f}m "
                        f"bearing={detected['angle']:.2f}rad "
                        f"pose=({robot.get_current_position()[0]:.2f},{robot.get_current_position()[1]:.2f},"
                        f"yaw={robot.get_current_angle():.2f}) world=({world[0]:.2f},{world[1]:.2f})"
                    )
                    visualizer.draw_detected_objects_on_display(
                        (detected["distance"], detected["angle"])
                    )
                    min_conf = 0.40 if "webots" in str(detected.get("source", "")).lower() else 0.55
                    if detected.get("confidence", 0.0) < min_conf:
                        continue
                    xmin, xmax, ymin, ymax = play_area
                    if not (xmin - 0.05 <= world[0] <= xmax + 0.05 and ymin - 0.05 <= world[1] <= ymax + 0.05):
                        continue
                    update = target_tracker.observe(
                        detected, world, float(robot.getTime())
                    )
                    sighting = update.sighting
                    if update.created:
                        mission_manager.record_event(
                            "OBJECT_DETECTED",
                            f"{sighting.class_name} ({sighting.target_id}) est=({sighting.x:.2f}, {sighting.y:.2f}) conf={sighting.confidence:.2f}",
                            float(robot.getTime()),
                        )
                    target_matches = bool(
                        mission_manager.mission
                        and any(item.target_id == sighting.target_id for item in
                                matching_sightings([sighting], mission_manager.mission, include_visited=True))
                    )
                    if target_matches:
                        if mission_manager.selected_target_id is None:
                            mission_manager.set_selected_target(sighting.target_id)
                        if mission_manager.selected_target_id == sighting.target_id:
                            moved_enough = update.created or update.moved >= 0.07
                            if moved_enough and mission_manager.navigation_goal is not None:
                                replan_requested = True
                                mission_manager.clear_navigation_goal()
                                needs_replan = True
                                replan_reason = "selected target localization changed"
                            update_status(
                                status="target detected", selected_target=sighting.target_id,
                                target_state="TARGET_DETECTED",
                                target_world_position=[sighting.x, sighting.y],
                                target_range=sighting.distance,
                                completion_status=(
                                    f"locked {sighting.class_name}; range={sighting.distance:.2f}m; "
                                    "planning safe approach"
                                ),
                            )

        position = robot.get_current_position()
        sensor_report = sensor_fusion.analyze()
        front_raw = float(sensor_report["data"]["front"])
        # This world's lookup table is inverse range: low raw value is near contact.
        critical_obstacle = front_raw <= 80
        if not critical_obstacle:
            critical_latched = False
            critical_recovery = False
        # Retain the global route while APF can react to nearby obstacles.
        # A persistent HIGH reading previously cleared/rebuilt the path every
        # 32 ticks and interrupted waypoint progress. Critical proximity below
        # still stops and replans; lack of APF progress triggers bounded stuck
        # recovery.
        if critical_obstacle and not critical_latched:
            robot.set_motors_speeds(0, 0)
            critical_latched = True
            critical_recovery = False
            mission_manager.record_event("OBSTACLE", f"Critical front proximity (raw={front_raw:.0f}); motors stopped", float(robot.getTime()))
            obj = (mission_manager.mission or {}).get("objective")
            if obj == "explore" and mission_manager.navigation_goal is not None and _remaining_exploration_cells():
                failed_goals.append(mission_manager.navigation_goal)
                mission_manager.clear_navigation_goal()
                last_error_or_recovery[0] = "front obstacle at frontier; switching sector"
            if deliberative_layer.get_path() is not None:
                replan_requested = True
                needs_replan = True
                replan_reason = "critical obstacle recovery"
            update_status(status="replanning", safety_status="critical front proximity; motors stopped",
                          completion_status="waiting for a safe route")
        update_status(
            current_position=[float(position[0]), float(position[1])],
            current_heading=float(robot.get_current_angle()),
            obstacle_info=(
                f"front={sensor_report['front_risk']} ({front_raw:.0f}), "
                f"left={sensor_report['left_risk']}, right={sensor_report['right_risk']}"
            ),
        )
        _mark_coverage(position, coverage_cells, covered_cells)
        selected_target = None
        if mission_manager.is_running and mission_manager.mission:
            now = float(robot.getTime())
            all_targets = matching_sightings(sightings, mission_manager.mission, include_visited=True)
            selected_target = target_tracker.get(mission_manager.selected_target_id)
            if selected_target is not None and now - selected_target.last_seen > 2.5:
                Logger.warning(
                    f"Selected target {selected_target.target_id} lost for "
                    f"{now - selected_target.last_seen:.1f}s; returning to search."
                )
                mission_manager.set_selected_target(None)
                mission_manager.set_state("DETECTING", "selected target lost; resuming search")
                if mission_manager.navigation_goal is not None:
                    mission_manager.clear_navigation_goal()
                    replan_requested = True
                    needs_replan = True
                    replan_reason = "selected target lost; resume search"
                update_status(status="searching", selected_target="",
                              target_state="TARGET_LOST",
                              completion_status="target lost; resuming safe target search")
                selected_target = None
            targets = [item for item in all_targets if now - item.last_seen <= 2.5]
            if (mission_manager.target_object == "soda_can"
                    and mission_manager.simulation_started_at is not None
                    and now - mission_manager.simulation_started_at >= 120.0
                    and not targets):
                robot.set_motors_speeds(0, 0)
                deliberative_layer.clear_path()
                replan_requested = False
                mission_manager.record_event("FAILED", "120 seconds elapsed without a soda_can detection", now)
                mission_manager.fail("120 seconds elapsed without a soda_can detection", simulation_time=now)
                update_status(status="target not found", target_state="TARGET_NOT_FOUND",
                              safety_status="motors stopped; no target fabricated",
                              completion_status="120 seconds elapsed without a soda_can detection")
                _finalize_mission_report(position)
                continue
            target_visited = False
            if selected_target is not None and not selected_target.visited:
                gap = float(np.hypot(selected_target.x - position[0], selected_target.y - position[1]))
                if (now - selected_target.last_seen <= 1.0 and gap <= 0.175
                        and selected_target.confidence >= 0.40):
                    selected_target.visited = True
                    target_visited = True
                    Logger.success(
                        f"TARGET_REACHED id={selected_target.target_id} class={selected_target.class_name} "
                        f"range={gap:.3f}m confidence={selected_target.confidence:.2f}; stopping motors"
                    )
            if target_visited:
                replan_requested = True
                needs_replan = True
                replan_reason = "target approached"

            mission = mission_manager.mission
            condition = mission["completion_condition"]
            coverage_complete = (
                len(covered_cells) == len(coverage_cells)
                or not _remaining_exploration_cells()
            )
            target_complete = bool(targets) and all(item.visited for item in targets)
            complete = (
                condition == "arena_covered" and coverage_complete
            ) or (
                condition == "target_approached" and selected_target is not None and selected_target.visited
            ) or (
                condition == "all_detected_targets_visited"
                and bool(targets) and coverage_complete and target_complete
            ) or (
                condition == "destination_reached"
                and mission_manager.navigation_goal is not None
                and np.hypot(position[0] - mission_manager.navigation_goal[0],
                             position[1] - mission_manager.navigation_goal[1]) <= 0.06
            ) or (
                condition == "start_reached"
                and mission_manager.start_position is not None
                and np.hypot(position[0] - mission_manager.start_position[0],
                             position[1] - mission_manager.start_position[1]) <= 0.06
            )
            if complete:
                robot.set_motors_speeds(0, 0)
                deliberative_layer.clear_path()
                replan_requested = False
                mission_manager.record_event("COMPLETED", "Mission goal reached and position verified", now)
                mission_manager.complete("mission goal reached and position verified", simulation_time=now)
                update_status(
                    status="completed", target_state="TARGET_REACHED", selected_action="complete",
                    safety_status="mission completed using validated goals",
                    completion_status=(
                        f"completed; visited {len(covered_cells)}/{len(coverage_cells)} "
                        f"free arena sectors and {sum(item.visited for item in targets)} targets"
                    ),
                )
                _finalize_mission_report(position)

        if mission_manager.is_running and mission_manager.mission:
            condition = mission_manager.mission["completion_condition"]
            progress = f"arena coverage {len(covered_cells)}/{len(coverage_cells)} sectors"
            if condition in {"all_detected_targets_visited", "target_approached"}:
                targets = matching_sightings(sightings, mission_manager.mission, include_visited=True)
                progress += f"; visited {sum(item.visited for item in targets)}/{len(targets)} targets"
            if not critical_obstacle:
                searching_for_object = (
                    mission_manager.mission.get("objective") in {"find_objects", "approach_object"}
                    and selected_target is None
                )
                update_status(
                    status="searching" if searching_for_object else
                    "approaching" if selected_target is not None else "executing",
                    target_state="SEARCHING_FOR_TARGET" if searching_for_object else
                    "APPROACHING" if selected_target is not None else "",
                    completion_status=("searching for requested target; " + progress)
                    if searching_for_object else progress,
                )

        # 2. Ask the existing local planner for a goal, then RRT* plans its path.
        if (needs_replan and mission_manager.is_running and pending_job is None
                and simulation_tick - last_plan_tick >= MIN_REPLAN_INTERVAL_STEPS):
            replan_requested = True
            fresh_sightings = [
                item for item in sightings if float(robot.getTime()) - item.last_seen <= 2.5
            ]
            if mission_manager.selected_target_id is not None:
                locked = target_tracker.get(mission_manager.selected_target_id)
                if locked is not None and locked in fresh_sightings:
                    fresh_sightings = [locked]
            pending_generation = mission_worker.submit(
                "plan",
                position=position.copy(),
                yaw=float(robot.get_current_angle()),
                sensor_report=sensor_report,
                sightings=fresh_sightings,
                play_area=play_area,
                is_inside_obstacle=deliberative_layer.is_inside_obstacle,
                mission=mission_manager.mission,
                preferred_goal=mission_manager.navigation_goal,
                exploration_candidates=_remaining_exploration_cells(),
            )
            pending_job, pending_kind = "plan", "plan"
            last_plan_tick = simulation_tick
            Logger.info(f"RRT* replanning reason: {replan_reason}")
            update_status(status="planning", completion_status="selecting a safe goal")

        # 3. follow path
        if (not mission_manager.is_running or replan_requested or pending_job is not None
                or deliberative_layer.get_path() is None):
            robot.set_motors_speeds(0, 0)
        else:
            candidate_target = target_tracker.get(mission_manager.selected_target_id)
            final_approach = bool(
                candidate_target is not None
                and float(robot.getTime()) - candidate_target.last_seen <= 1.0
                and np.hypot(candidate_target.x - position[0], candidate_target.y - position[1]) <= 0.32
            )
            left_speed, right_speed = speed_controller.compute_motors_speed(
                final_approach=final_approach
            )
            if critical_obstacle and not critical_recovery:
                # Never drive forward into a critical front obstacle, but allow
                # safe in-place rotation so the rover can turn away and clear it.
                if (left_speed + right_speed) > 0:
                    turn_dir = 1.0 if sensor_report["data"]["left"] >= sensor_report["data"]["right"] else -1.0
                    left_speed, right_speed = -2.0 * turn_dir, 2.0 * turn_dir
            robot.set_motors_speeds(left_speed, right_speed)
            if speed_controller.debug_state.get("goal_reached"):
                Logger.info(f"Final goal {mission_manager.navigation_goal} reached; route complete.")
                mission_manager.increment_goals_reached()
                mission_manager.record_event(
                    "GOAL_REACHED",
                    f"Reached navigation goal {mission_manager.navigation_goal}",
                    float(robot.getTime()),
                )
                # Clear completed search/approach goals so the next plan computes
                # a fresh frontier or updated approach standoff instead of
                # retaining an already-reached waypoint.
                objective = (mission_manager.mission or {}).get("objective")
                if objective not in {"navigate_to_location", "return_to_start"}:
                    mission_manager.clear_navigation_goal()
            if last_progress_position is None:
                last_progress_position = position.copy()
            elif np.linalg.norm(position - last_progress_position) >= 0.05:
                recovery_attempts = 0
                last_progress_position = position.copy()
            if speed_controller.stuck:
                recovery_attempts += 1
                Logger.warning(
                    f"Stuck detected at ({position[0]:.2f}, {position[1]:.2f}); "
                    f"safe recovery {recovery_attempts}/{MAX_RECOVERY_ATTEMPTS}."
                )
                mission_manager.record_event(
                    "STUCK",
                    f"Stuck at ({position[0]:.2f}, {position[1]:.2f}); recovery {recovery_attempts}/{MAX_RECOVERY_ATTEMPTS}",
                    float(robot.getTime()),
                )
                robot.set_motors_speeds(0, 0)
                left_speed = right_speed = 0.0
                speed_controller.reset()
                objective = (mission_manager.mission or {}).get("objective")
                if (mission_manager.navigation_goal is not None
                        and mission_manager.selected_target_id is None
                        and objective not in {"navigate_to_location", "return_to_start"}):
                    failed_goals.append(mission_manager.navigation_goal)
                    mission_manager.clear_navigation_goal()
                replan_requested = True
                needs_replan = True
                replan_reason = "insufficient progress at waypoint"
                if recovery_attempts >= MAX_RECOVERY_ATTEMPTS:
                    if objective == "explore" and _remaining_exploration_cells():
                        recovery_attempts = 0
                        last_error_or_recovery[0] = "marked sector blocked; trying next reachable sector"
                        replan_requested = True
                        needs_replan = True
                        update_status(status="replanning", safety_status="sector blocked; selecting next frontier",
                                      completion_status=last_error_or_recovery[0])
                    else:
                        sim_t = float(robot.getTime())
                        last_error_or_recovery[0] = "stuck after three safe route attempts"
                        mission_manager.record_event("FAILED", "Stuck after three safe route attempts", sim_t)
                        mission_manager.fail("stuck after three safe route attempts", simulation_time=sim_t)
                        update_status(status="failed", selected_action="stop",
                                      safety_status="recovery limit reached; motors stopped",
                                      completion_status="stuck after three safe route attempts")
                        _finalize_mission_report(position)
                else:
                    last_error_or_recovery[0] = f"recovery attempt {recovery_attempts}/{MAX_RECOVERY_ATTEMPTS}"
                    update_status(status="replanning", safety_status="stuck; route cleared for safe recovery",
                                  completion_status=last_error_or_recovery[0])
            if simulation_tick % NAVIGATION_LOG_INTERVAL_STEPS == 0:
                state = speed_controller.debug_state
                Logger.info(
                    "Motor execution "
                    f"mission={mission_manager.mission_id} "
                    f"pos=({state.get('position', [0, 0])[0]:.2f},{state.get('position', [0, 0])[1]:.2f}) "
                    f"yaw={state.get('heading', 0):.2f} waypoint#{state.get('waypoint_index')}="
                    f"{state.get('waypoint')} goal={mission_manager.navigation_goal} d={state.get('distance', 0):.3f}m "
                    f"err={state.get('heading_error', 0):.2f}rad "
                    f"att={state.get('attractive')} rep={state.get('repulsive')} "
                    f"v={state.get('linear_velocity', 0):.3f} w={state.get('angular_velocity', 0):.3f} "
                    f"wheels=({state.get('left_wheel_speed', 0):.2f},{state.get('right_wheel_speed', 0):.2f}) "
                    f"applied=({left_speed:.2f},{right_speed:.2f}) "
                    f"mode={state.get('navigation_mode')} stuck={state.get('stuck')}"
                )
                if mission_manager.is_running:
                    update_status(status="executing", safety_status="sensor-monitored APF motor control")
        visualizer.draw_robot()

        counter = (counter + 1) % SKIP_FRAMES
    cleanup_runtime()
