import json
import sys
import types
import unittest
from pathlib import Path

import numpy as np


CONTROLLER_DIR = Path(__file__).resolve().parents[1] / "controllers" / "main"
sys.path.insert(0, str(CONTROLLER_DIR))

# Webots provides this module inside its controller runtime. Unit tests only
# need its ANSI-code constants and do not instantiate or execute a robot.
if "controller" not in sys.modules:
    controller_stub = types.ModuleType("controller")

    class _AnsiCodes:
        BLUE_FOREGROUND = ""
        YELLOW_FOREGROUND = ""
        RED_FOREGROUND = ""
        BOLD = ""
        RESET = ""
        GREEN_FOREGROUND = ""

    class _Supervisor:
        pass

    class _Keyboard:
        pass

    controller_stub.AnsiCodes = _AnsiCodes
    controller_stub.Supervisor = _Supervisor
    controller_stub.Keyboard = _Keyboard
    sys.modules["controller"] = controller_stub

from deliberative_layer import (  # noqa: E402
    DeliberativeLayer,
    PathDoesNotExist,
    ObstaclesMap,
    PathTraversalCompleted,
    RRT,
    Rectangle,
    Waypoint,
    _MissionObstacleMap,
)
from generative_planner import (  # noqa: E402
    GenerativePlanner,
    MissionInterpretationError,
    Sighting,
    UnsafeGoalError,
    matching_sightings,
    parse_control_command,
    validate_mission_json,
)
from mission_ui import (  # noqa: E402
    get_status,
    next_request,
    queue_request,
)
from mission_worker import MissionWorker  # noqa: E402
from mission_manager import MissionManager  # noqa: E402
from sensor_fusion import SensorFusion  # noqa: E402
from apf_controller import APFController  # noqa: E402
from robot import Robot  # noqa: E402
from object_recognizer import ObjectRecognizer, extract_webots_can_detections  # noqa: E402
from target_tracker import TargetTracker  # noqa: E402
from constants import obstacle_map, play_area, rand_area  # noqa: E402


def mission_json(
    objective="explore",
    target=None,
    mode="explore",
    regions=None,
    completion="arena_covered",
):
    return {
        "mission_name": "Test mission",
        "objective": objective,
        "target_object": target,
        "destination": None,
        "navigation_mode": mode,
        "goal_selection_strategy": (
            "nearest_target" if mode == "approach_nearest" else
            "specified_destination" if mode == "navigate_to_location" else
            "start_position" if mode == "return_to_start" else
            "coverage_sweep" if completion == "arena_covered" else "safe_frontier"
        ),
        "avoid_regions": regions or [],
        "avoidance_preferences": "specified_regions" if regions else "prefer_low_risk",
        "risk_preference": "high_safety",
        "completion_condition": completion,
        "explanation": "Follow the requested rover mission safely.",
        "needs_clarification": False,
        "clarification_question": None,
    }


class MissionJsonTests(unittest.TestCase):
    def test_schema_accepts_supported_mission(self):
        result = validate_mission_json(json.dumps(mission_json()))
        self.assertEqual(result["objective"], "explore")

    def test_schema_rejects_extra_keys_and_conflicting_fields(self):
        invalid = mission_json()
        invalid["raw_code"] = "should never be accepted"
        with self.assertRaises(MissionInterpretationError):
            validate_mission_json(json.dumps(invalid))
        invalid = mission_json(objective="avoid_region", regions=[])
        with self.assertRaises(MissionInterpretationError):
            validate_mission_json(json.dumps(invalid))

    def test_llm_json_is_parsed_without_executing_content(self):
        planner = GenerativePlanner()
        planner._generate = lambda *_args, **_kwargs: json.dumps(
            mission_json("find_objects", "soda_can", "explore_and_approach", completion="all_detected_targets_visited")
        )
        result = planner.interpret_mission("Find all soda cans")
        self.assertEqual(result["source"], "SmolLM2")
        self.assertEqual(result["mission"]["target_object"], "soda_can")


class CommandInterpretationTests(unittest.TestCase):
    cases = [
        ("Explore the entire arena.", "explore", None, []),
        ("Find all soda cans.", "find_objects", "soda_can", []),
        ("Approach the nearest detected soda can.", "approach_object", "soda_can", []),
        ("Avoid the left side of the arena.", "avoid_region", None, ["left"]),
        ("Explore while avoiding high-risk areas.", "explore", None, []),
        ("Move towards the detected object.", "approach_object", "any_detected_object", []),
    ]

    def test_requested_commands_have_valid_fallback_interpretations(self):
        planner = GenerativePlanner()
        planner._model_failed = True
        for command, objective, target, regions in self.cases:
            with self.subTest(command=command):
                result = planner.interpret_mission(command)
                parsed = validate_mission_json(json.dumps(result["mission"]))
                self.assertEqual(result["source"], "RULE_BASED_FALLBACK")
                self.assertEqual(parsed["objective"], objective)
                self.assertEqual(parsed["target_object"], target)
                self.assertEqual(parsed["avoid_regions"], regions)

    def test_acceptance_commands_have_clear_fallbacks(self):
        planner = GenerativePlanner()
        planner._model_failed = True
        for command in (
            "Find a soda can and approach it",
            "Explore the environment",
            "Explore while avoiding obstacles",
            "Find all visible soda cans",
        ):
            with self.subTest(command=command):
                result = planner.interpret_mission(command)
                self.assertEqual(result["source"], "RULE_BASED_FALLBACK")
                self.assertFalse(result["mission"]["needs_clarification"])

    def test_phase_two_command_matrix_and_locations(self):
        planner = GenerativePlanner()
        planner._model_failed = True
        expected = {
            "Explore the environment.": ("explore", None, None),
            "Explore the entire room.": ("explore", None, None),
            "Find a book.": ("find_objects", "book", None),
            "Find a bottle.": ("find_objects", "bottle", None),
            "Find a soda can.": ("find_objects", "soda_can", None),
            "Find all visible objects.": ("find_objects", "any_detected_object", None),
            "Find a book and approach it.": ("approach_object", "book", None),
            "Approach the bottle.": ("approach_object", "bottle", None),
            "Explore while avoiding obstacles.": ("explore", None, None),
            "Go to the left side of the room.": ("navigate_to_location", None, "left"),
            "Go to the right side of the room.": ("navigate_to_location", None, "right"),
            "Return to the starting position.": ("return_to_start", None, None),
        }
        for command, (objective, target, destination) in expected.items():
            with self.subTest(command=command):
                mission = planner.interpret_mission(command)["mission"]
                self.assertEqual(mission["objective"], objective)
                self.assertEqual(mission["target_object"], target)
                self.assertEqual(mission["destination"], destination)
                validate_mission_json(json.dumps(mission))

    def test_control_synonyms_are_separated_from_mission_interpretation(self):
        for command, expected in (
            ("Please stop the current mission", "stop"),
            ("halt", "stop"), ("pause the rover", "pause"),
            ("continue the previous mission", "resume"),
        ):
            with self.subTest(command=command):
                self.assertEqual(parse_control_command(command), expected)

    def test_destination_json_requires_consistent_intent(self):
        value = mission_json(objective="navigate_to_location", mode="navigate_to_location",
                             completion="destination_reached")
        value["destination"] = "left"
        self.assertEqual(validate_mission_json(json.dumps(value))["destination"], "left")
        value["destination"] = "up"
        with self.assertRaises(MissionInterpretationError):
            validate_mission_json(json.dumps(value))

    def test_mocked_llm_responses_map_all_requested_commands(self):
        responses = [
            mission_json(),
            mission_json("find_objects", "soda_can", "explore_and_approach", completion="all_detected_targets_visited"),
            mission_json("approach_object", "soda_can", "approach_nearest", completion="target_approached"),
            mission_json("avoid_region", None, "avoid_regions", ["left"], "user_stops"),
            mission_json(),
            mission_json("approach_object", "any_detected_object", "approach_nearest", completion="target_approached"),
        ]
        planner = GenerativePlanner()
        for (command, objective, target, regions), response in zip(self.cases, responses):
            with self.subTest(command=command):
                planner._generate = lambda *_args, _response=response, **_kwargs: json.dumps(_response)
                result = planner.interpret_mission(command)
                self.assertEqual(result["source"], "SmolLM2")
                self.assertEqual(result["mission"]["objective"], objective)
                self.assertEqual(result["mission"]["target_object"], target)
                self.assertEqual(result["mission"]["avoid_regions"], regions)


class MissionWorkerTests(unittest.TestCase):
    def test_interpretation_runs_on_worker_and_returns_result(self):
        planner = GenerativePlanner()
        planner.interpret_mission = lambda command: {"command": command}
        worker = MissionWorker(planner)
        worker.submit("interpret", "Explore the environment")
        result = None
        for _ in range(100):
            result = worker.poll()
            if result:
                break
            import time
            time.sleep(0.001)
        worker.close()
        self.assertEqual(result, ("interpret", {"command": "Explore the environment"}, None))

    def test_close_waits_for_running_inference_and_is_idempotent(self):
        import threading
        import time

        entered = threading.Event()
        release = threading.Event()

        class SlowPlanner:
            def plan(self, **_kwargs):
                entered.set()
                release.wait(1.0)
                return "done"

        worker = MissionWorker(SlowPlanner())
        worker.submit("plan")
        self.assertTrue(entered.wait(0.5))
        closer = threading.Thread(target=worker.close)
        closer.start()
        time.sleep(0.02)
        self.assertTrue(closer.is_alive())
        release.set()
        closer.join(0.5)
        self.assertFalse(closer.is_alive())
        worker.close()

    def test_cancelled_inference_cannot_become_a_mission(self):
        planner = GenerativePlanner()
        planner.interpret_mission = lambda command: {"command": command}
        worker = MissionWorker(planner)
        worker.submit("interpret", "Find a soda can")
        worker.cancel_pending()
        import time
        time.sleep(0.01)
        self.assertIsNone(worker.poll())
        worker.close()

    def test_worker_exception_is_returned_to_controller_thread(self):
        class BrokenPlanner:
            def interpret_mission(self, _command):
                raise ValueError("invalid model response")

        worker = MissionWorker(BrokenPlanner())
        worker.submit("interpret", "Explore")
        import time
        result = None
        for _ in range(100):
            result = worker.poll()
            if result:
                break
            time.sleep(0.001)
        worker.close()
        self.assertEqual(result[0], "interpret")
        self.assertIsInstance(result[2], ValueError)


class MissionManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = MissionManager((0.5, 0.6))
        self.mission = mission_json("approach_object", "book", "approach_nearest",
                                    completion="target_approached")

    def _start(self):
        accepted, _, _ = self.manager.start_interpretation("Find a book and approach it", 1.0)
        self.assertTrue(accepted)
        self.manager.validating()
        self.manager.accept(self.mission, "RULE_BASED_FALLBACK", 1.0, (0.8, 0.6))

    def test_ids_lifecycle_and_duplicate_submission(self):
        self._start()
        first_id = self.manager.mission_id
        accepted, message, duplicate = self.manager.start_interpretation("Find a book and approach it", 2.0)
        self.assertFalse(accepted)
        self.assertTrue(duplicate)
        self.assertIn("duplicate", message)
        self.manager.complete("approached")
        accepted, _, _ = self.manager.start_interpretation("Explore the room", 3.0)
        self.assertTrue(accepted)
        self.assertNotEqual(first_id, self.manager.mission_id)

    def test_target_persists_when_navigation_goal_changes(self):
        self._start()
        self.manager.set_selected_target("book-1")
        self.manager.set_navigation_goal((0.7, 0.65))
        self.assertEqual(self.manager.target_object, "book")
        self.assertEqual(self.manager.selected_target_id, "book-1")
        self.assertEqual(self.manager.navigation_goal, (0.7, 0.65))

    def test_pause_resume_stop_and_completion_are_explicit(self):
        self._start()
        self.assertTrue(self.manager.pause())
        self.assertEqual(self.manager.state, "PAUSED")
        self.assertFalse(self.manager.is_running)
        self.assertTrue(self.manager.resume())
        self.assertEqual(self.manager.state, "PLANNING")
        self.assertEqual(self.manager.target_object, "book")
        self.assertTrue(self.manager.stop())
        self.assertEqual(self.manager.state, "STOPPED")
        self.assertIsNone(self.manager.navigation_goal)

    def test_navigation_goal_update_does_not_complete_mission(self):
        self._start()
        self.manager.set_navigation_goal((0.1, 0.2))
        self.assertEqual(self.manager.state, "PLANNING")
        self.assertIsNone(self.manager.record.completed_at)

    def test_unclear_and_invalid_commands_request_clarification(self):
        planner = GenerativePlanner()
        planner._model_failed = True
        for command in ("do something", "fly over the wall"):
            with self.subTest(command=command):
                with self.assertRaises(MissionInterpretationError):
                    planner.interpret_mission(command)

    def test_unsupported_motor_or_flight_commands_are_rejected(self):
        planner = GenerativePlanner()
        with self.assertRaises(MissionInterpretationError):
            planner.interpret_mission("Fly over the obstacle")

    def test_llm_clarification_is_returned_without_activating_a_guess(self):
        clarification = mission_json()
        clarification["needs_clarification"] = True
        clarification["clarification_question"] = "Which side should I avoid?"
        planner = GenerativePlanner()
        planner._generate = lambda *_args, **_kwargs: json.dumps(clarification)
        result = planner.interpret_mission("Avoid somewhere")
        self.assertTrue(result["mission"]["needs_clarification"])

    def test_invalid_llm_json_uses_only_explicit_fallback_or_rejects(self):
        planner = GenerativePlanner()
        planner._generate = lambda *_args, **_kwargs: '{"objective": "run code"}'
        result = planner.interpret_mission("Explore the entire arena")
        self.assertEqual(result["source"], "RULE_BASED_FALLBACK")
        with self.assertRaises(MissionInterpretationError):
            planner.interpret_mission("do something")


class SafetyAndObstacleTests(unittest.TestCase):
    def test_failed_replan_keeps_last_valid_route_until_replacement_exists(self):
        from unittest.mock import patch

        layer = DeliberativeLayer(obstacle_map, rand_area=rand_area, play_area=play_area)
        previous = [Waypoint(0.2, 0.2), Waypoint(0.3, 0.3)]
        layer._DeliberativeLayer__path = previous
        layer._DeliberativeLayer__path_iterator = iter(previous)

        class FailedRRT:
            def __init__(self, **_kwargs):
                pass

            def planning(self, **_kwargs):
                raise PathDoesNotExist("simulated failed replacement")

        with patch("deliberative_layer.RRTStar", FailedRRT):
            with self.assertRaises(PathDoesNotExist):
                layer.generate_path((0.1, 0.1), (0.8, 0.8), retry_on_failure=False)
        self.assertIs(layer.get_path(), previous)
        self.assertEqual(layer.get_next_waypoint(), previous[0])

    def test_soda_can_matches_only_exact_custom_detector_class(self):
        recognizer = object.__new__(ObjectRecognizer)
        recognizer.class_names = {"bottle", "cell phone", "book"}
        recognizer.simulation_can_recognition = False
        self.assertFalse(recognizer.supports_class("soda_can"))
        self.assertTrue(recognizer.supports_class("bottle"))

    def test_webots_can_recognition_uses_can_label_and_filters_other_solids(self):
        records = [
            {"colors": (2 / 3, 0, 0), "position_on_image": (112, 112),
             "size_on_image": (20, 40), "position": (0.3, 0, 0)},
            {"colors": (0, 1, 0), "position_on_image": (50, 80),
             "size_on_image": (18, 30), "position": (0.4, 0, 0)},
        ]
        result = extract_webots_can_detections(records, 224, 1.57)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["class_name"], "soda_can")
        self.assertEqual(result[0]["source"], "Webots camera recognition")
        self.assertAlmostEqual(result[0]["angle"], 0.0, places=6)
        self.assertAlmostEqual(result[0]["distance"], 0.356, delta=0.02)

    def test_detector_geometry_uses_actual_frame_width_and_bbox_center(self):
        recognizer = object.__new__(ObjectRecognizer)
        recognizer._ObjectRecognizer__fov = 1.57
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        distance, bearing = recognizer.compute_distance_and_angle(
            (100, 40, 124, 180), frame, object_width_m=0.066
        )
        self.assertAlmostEqual(bearing, 0.0, places=6)
        self.assertAlmostEqual(distance, 0.308, delta=0.01)
        _, right_bearing = recognizer.compute_distance_and_angle(
            (130, 40, 154, 180), frame
        )
        self.assertGreater(right_bearing, 0)

    def test_camera_to_world_accounts_for_camera_mount_and_image_right_sign(self):
        class Pose:
            get_current_position = lambda _self: np.array([1.0, 2.0])
            get_current_angle = lambda _self: 0.0

        point = Robot.point_from_detection(Pose(), 0.5, 0.2)
        self.assertAlmostEqual(point[0], 1.03 + 0.5 * np.cos(0.2), places=6)
        self.assertLess(point[1], 2.0)

    def test_empty_webots_recognition_does_not_read_null_object_array(self):
        class EmptyRecognitionCamera:
            def getRecognitionNumberOfObjects(self):
                return 0

            def getRecognitionObjects(self):
                raise AssertionError("must not wrap an empty native object array")

        robot = Robot.__new__(Robot)
        robot._Robot__can_recognition_enabled = True
        robot._Robot__can_camera = EmptyRecognitionCamera()
        self.assertEqual(robot.get_can_recognition_objects(), [])

    def test_target_tracker_smooths_detections_and_reacquires_after_timeout(self):
        sightings = []
        tracker = TargetTracker(sightings)
        detection = {
            "class_name": "soda_can", "distance": 1.0, "angle": 0.0,
            "confidence": 0.8, "bbox": (1, 2, 30, 40),
        }
        first = tracker.observe(detection, (1.0, 1.0), 1.0)
        second = tracker.observe(detection, (1.1, 1.0), 1.2)
        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.sighting.target_id, second.sighting.target_id)
        self.assertAlmostEqual(second.sighting.x, 1.035, places=6)
        third = tracker.observe(detection, (1.1, 1.0), 5.0)
        self.assertTrue(third.created)
        self.assertNotEqual(second.sighting.target_id, third.sighting.target_id)

    def test_rrt_final_course_includes_exact_goal(self):
        start = RRT.Node(0.1, 0.1)
        mid = RRT.Node(0.4, 0.4)
        mid.parent = start
        planner = type("FakeRRT", (), {})()
        planner.end = RRT.Node(0.5, 0.5)
        planner.node_list = [start, mid]
        path = RRT.generate_final_course(planner, 1)
        self.assertEqual(path[-1].to_tuple(), (0.5, 0.5))

    def test_cleared_route_reports_traversal_end_instead_of_crashing(self):
        layer = DeliberativeLayer(obstacle_map, rand_area=rand_area, play_area=play_area)
        layer.clear_path()
        with self.assertRaises(PathTraversalCompleted):
            layer.get_next_waypoint()

    def test_front_sensor_risk_overrides_llm_approach(self):
        planner = GenerativePlanner()
        planner._generate = lambda *_args, **_kwargs: (
            "ACTION: approach\nGOAL_X: 0.7\nGOAL_Y: 0.5\nREASON: approach target"
        )
        decision = planner.plan(
            position=(0.5, 0.5), yaw=0.0,
            sensor_report={"front_risk": "HIGH", "left_risk": "LOW", "right_risk": "LOW"},
            sightings=[], play_area=play_area,
            is_inside_obstacle=lambda _point: False,
            mission=mission_json("approach_object", "soda_can", "approach_nearest", completion="target_approached"),
        )
        self.assertEqual(decision.action, "avoid")
        self.assertEqual(decision.source, "safety override")

    def test_replan_retains_previous_goal_when_it_remains_safe(self):
        planner = GenerativePlanner()
        planner._generate = lambda *_args, **_kwargs: (
            "ACTION: explore\nGOAL_X: 0.3\nGOAL_Y: 0.3\nREASON: explore"
        )
        decision = planner.plan(
            position=(0.5, 0.5), yaw=0.0,
            sensor_report={"front_risk": "LOW", "left_risk": "LOW", "right_risk": "LOW"},
            sightings=[], play_area=play_area,
            is_inside_obstacle=lambda _point: False,
            mission=mission_json(), preferred_goal=(0.8, 0.8),
        )
        self.assertEqual(decision.goal, (0.8, 0.8))
        self.assertEqual(decision.safety_status, "current goal retained and revalidated")

    def test_exploration_fallback_changes_frontier_instead_of_repeating_goal(self):
        planner = GenerativePlanner()
        planner._model_failed = True
        mission = mission_json()
        decisions = [
            planner.plan(
                position=(0.5, 0.5), yaw=0.0,
                sensor_report={"front_risk": "LOW", "left_risk": "LOW", "right_risk": "LOW"},
                sightings=[], play_area=play_area, is_inside_obstacle=lambda _point: False,
                mission=mission,
            )
            for _ in range(2)
        ]
        self.assertNotEqual(decisions[0].goal, decisions[1].goal)

    def test_unsafe_llm_goal_is_replaced_by_a_safe_in_bounds_goal(self):
        planner = GenerativePlanner()
        goal, status = planner._safe_goal(
            "explore", (2.0, 2.0), (0.5, 0.5), 0.0, [], play_area,
            lambda _point: False,
        )
        self.assertTrue(0.08 <= goal[0] <= 1.04)
        self.assertTrue(0.08 <= goal[1] <= 1.04)
        self.assertIn("rejected", status)

    def test_planner_stops_when_no_safe_goal_exists(self):
        planner = GenerativePlanner()
        with self.assertRaises(UnsafeGoalError):
            planner._safe_goal(
                "explore", (0.5, 0.5), (0.5, 0.5), 0.0, [], play_area,
                lambda _point: True,
            )

    def test_soda_can_target_never_uses_bottle_proxy(self):
        bottle = Sighting("bottle", 0.7, 0.7, 0.2)
        cup = Sighting("cup", 0.6, 0.6, 0.3)
        result = matching_sightings([bottle, cup], {"target_object": "soda_can"})
        self.assertEqual(result, [])

    def test_any_detected_object_matches_all_detector_classes(self):
        items = [Sighting("book", 0.2, 0.2, 0.3),
                 Sighting("soda_can", 0.4, 0.4, 0.5),
                 Sighting("chair", 0.6, 0.6, 0.7)]
        result = matching_sightings(items, {"target_object": "any_detected_object"})
        self.assertEqual(result, items)

    def test_mission_goal_policy_approaches_nearest_matching_detection(self):
        planner = GenerativePlanner()
        sightings = [
            Sighting("soda_can", 0.90, 0.50, 0.4),
            Sighting("soda_can", 0.62, 0.50, 0.2),
            Sighting("cup", 0.55, 0.50, 0.1),
        ]
        mission = {"objective": "approach_object", "target_object": "soda_can",
                   "risk_preference": "high_safety"}
        action, goal, _reason = planner._apply_mission_policy(
            "explore", (0.8, 0.8), "search", (0.5, 0.5), sightings, mission
        )
        self.assertEqual(action, "approach")
        self.assertLess(goal[0], sightings[1].x)
        self.assertAlmostEqual(goal[1], sightings[1].y)

    def test_existing_obstacles_and_user_avoid_region_are_enforced(self):
        layer = DeliberativeLayer(obstacle_map, rand_area, play_area=play_area)
        layer.set_avoid_regions(["left"])
        self.assertTrue(layer.is_inside_obstacle((0.3, 0.5)))
        self.assertTrue(layer.is_inside_obstacle((0.2, 0.8)))
        self.assertFalse(layer.is_inside_obstacle((0.9, 0.8)))

    def test_rrt_collision_check_respects_physical_obstacles(self):
        node = RRT.Node(0.3, 0.65)
        node.path_x = [0.3]
        node.path_y = [0.65]
        self.assertFalse(RRT.check_collision(node, obstacle_map, 0.0355))

    def test_rrt_allows_escape_from_avoid_region_but_blocks_reentry(self):
        region = Rectangle(Waypoint(0.0, 1.12), Waypoint(0.56, 0.0))
        constrained = _MissionObstacleMap(
            ObstaclesMap([]), [region], (0.1, 0.8), ["left"]
        )
        escaping = RRT.Node(0.1, 0.8)
        escaping.path_x, escaping.path_y = [0.1, 0.4], [0.8, 0.8]
        reentering = RRT.Node(0.4, 0.8)
        reentering.path_x, reentering.path_y = [0.4, 0.05], [0.8, 0.8]
        self.assertTrue(RRT.check_collision(escaping, constrained, 0.0))
        self.assertFalse(RRT.check_collision(reentering, constrained, 0.0))


class MissionUiTests(unittest.TestCase):
    def test_ui_mission_request_is_queued_for_controller(self):
        while next_request() is not None:
            pass
        accepted = queue_request({"type": "mission", "command": "Explore the entire arena"})
        self.assertTrue(accepted)
        self.assertEqual(next_request()["command"], "Explore the entire arena")
        self.assertEqual(get_status()["original_command"], "Explore the entire arena")

    def test_ui_stop_request_is_queued(self):
        while next_request() is not None:
            pass
        self.assertTrue(queue_request({"type": "stop"}))
        self.assertEqual(next_request()["type"], "stop")


class SensorAndMotorControlTests(unittest.TestCase):
    class FakeRobot:
        MAX_DISTANCE_SENSOR_VALUE = 1000
        MAX_SPEED = 6.2

        def __init__(self, position=(0.0, 0.0), yaw=0.0, distances=None):
            self.position = np.asarray(position, dtype=float)
            self.yaw = yaw
            self.distances = np.asarray(distances or [1000] * 8, dtype=float)

        def get_distances(self):
            return self.distances

        def get_current_position(self):
            return self.position

        def get_current_angle(self):
            return self.yaw

        def get_sensors_angles(self):
            return self.yaw + np.asarray([-0.3, -0.8, -1.57, -2.64, 2.64, 1.57, 0.8, 0.3])

        def get_front_distance(self):
            return float(min(self.distances[0], self.distances[7]))

    class FakeLayer:
        def __init__(self, waypoints):
            self.waypoints = iter(waypoints)

        def get_next_waypoint(self):
            try:
                return next(self.waypoints)
            except StopIteration:
                raise PathTraversalCompleted()

    def test_world_sensor_lookup_treats_low_value_as_near(self):
        class FakeSensors:
            values = np.asarray([1000] * 8)

            def get_distances(self):
                return self.values

        fake = FakeSensors()
        clear = SensorFusion(fake).analyze()
        self.assertEqual(clear["front_risk"], "LOW")
        fake.values[7] = 100
        near = SensorFusion(fake).analyze()
        self.assertEqual(near["data"]["front"], 100)
        self.assertEqual(near["front_risk"], "HIGH")
        self.assertEqual(SensorFusion(fake).get_risk(0), "HIGH")

    def test_world_sensor_sides_match_configured_sensor_yaw(self):
        class IndexedSensors:
            def get_distances(self):
                return np.asarray([900, 100, 200, 300, 400, 500, 600, 700])

        report = SensorFusion(IndexedSensors()).analyze()["data"]
        self.assertEqual(report["front_left"], 600)  # ds6 points positive-y
        self.assertEqual(report["front_right"], 100)  # ds1 points negative-y
        self.assertEqual(report["left"], 500)  # ds5
        self.assertEqual(report["right"], 200)  # ds2

    def test_robot_sensor_angles_match_world_device_rotations(self):
        class FakeImu:
            def getRollPitchYaw(self):
                return 0.0, 0.0, 0.4

        robot = Robot.__new__(Robot)
        robot._Robot__imu = FakeImu()
        angles = robot.get_sensors_angles()
        local = Robot.RELATIVE_ANGLES_OF_DISTANCE_SENSORS
        self.assertAlmostEqual(angles[0], 0.4 - 0.26079969)
        self.assertAlmostEqual(angles[7], 0.4 + 0.26180031)
        self.assertEqual(len(local), 8)

    def test_webots_motor_boundary_clamps_to_maximum(self):
        class FakeMotor:
            speed = None

            def setVelocity(self, speed):
                self.speed = speed

        robot = Robot.__new__(Robot)
        left, right = FakeMotor(), FakeMotor()
        robot._Robot__left_motor = left
        robot._Robot__right_motor = right
        robot.set_motors_speeds(99, -99)
        self.assertEqual(left.speed, Robot.MAX_SPEED)
        self.assertEqual(right.speed, -Robot.MAX_SPEED)

    def test_robot_stop_command_sets_both_motor_velocities_to_zero(self):
        class FakeMotor:
            def __init__(self):
                self.speed = 2.0

            def setVelocity(self, speed):
                self.speed = speed

        robot = Robot.__new__(Robot)
        left, right = FakeMotor(), FakeMotor()
        robot._Robot__left_motor = left
        robot._Robot__right_motor = right
        robot.set_motors_speeds(0, 0)
        self.assertEqual((left.speed, right.speed), (0.0, 0.0))

    def test_open_space_goal_drives_forward_without_spin(self):
        robot = self.FakeRobot(position=(0, 0))
        controller = APFController(robot, self.FakeLayer([Waypoint(0.4, 0)]))
        left, right = controller.compute_motors_speed()
        self.assertGreater(left, 0)
        self.assertAlmostEqual(left, right, places=5)
        self.assertLessEqual(max(abs(left), abs(right)), APFController.MAX_WHEEL_SPEED)

    def test_final_approach_caps_forward_speed(self):
        robot = self.FakeRobot(position=(0, 0))
        controller = APFController(robot, self.FakeLayer([Waypoint(0.4, 0)]))
        controller.compute_motors_speed(final_approach=True)
        self.assertEqual(controller.debug_state["navigation_mode"], "FINAL_APPROACH")
        self.assertLessEqual(controller.debug_state["linear_velocity"], 0.025)

    def test_turn_goal_rotates_toward_target_with_differential_wheels(self):
        robot = self.FakeRobot(position=(0, 0))
        controller = APFController(robot, self.FakeLayer([Waypoint(0, 0.4)]))
        left, right = controller.compute_motors_speed()
        self.assertLess(left, 0)
        self.assertGreater(right, 0)
        self.assertEqual(controller.debug_state["linear_velocity"], 0.0)

    def test_differential_drive_wheel_signs_match_forward_and_ccw_turn(self):
        controller = APFController(self.FakeRobot(), self.FakeLayer([]))
        forward_left, forward_right = controller._wheel_speeds(0.05, 0.0)
        turn_left, turn_right = controller._wheel_speeds(0.0, 1.0)
        self.assertGreater(forward_left, 0.0)
        self.assertAlmostEqual(forward_left, forward_right)
        self.assertLess(turn_left, 0.0)
        self.assertGreater(turn_right, 0.0)

    def test_reached_path_samples_advance_until_outside_tolerance(self):
        robot = self.FakeRobot(position=(0, 0))
        controller = APFController(
            robot, self.FakeLayer([Waypoint(0, 0), Waypoint(0.01, 0), Waypoint(0.02, 0), Waypoint(0.2, 0)])
        )
        controller.compute_motors_speed()
        self.assertEqual(controller.current_waypoint_index, 3)
        self.assertEqual(controller.debug_state["waypoint"], [0.2, 0])

    def test_completed_waypoint_route_returns_zero_motor_speeds(self):
        controller = APFController(
            self.FakeRobot(), self.FakeLayer([])
        )
        self.assertEqual(controller.compute_motors_speed(), (0.0, 0.0))
        self.assertTrue(controller.debug_state["goal_reached"])

    def test_stuck_monitor_excludes_alignment_and_flags_failed_translation(self):
        robot = self.FakeRobot(position=(0, 0))
        controller = APFController(
            robot, self.FakeLayer([Waypoint(0.5, 0)]), stuck_window=5
        )
        for _ in range(5):
            controller.compute_motors_speed()
        self.assertTrue(controller.stuck)
        controller.acknowledge_stuck()
        self.assertFalse(controller.stuck)

    def test_stuck_monitor_covers_slow_final_approach(self):
        robot = self.FakeRobot(position=(0, 0))
        controller = APFController(
            robot, self.FakeLayer([Waypoint(0.5, 0)]), stuck_window=5
        )
        for _ in range(5):
            controller.compute_motors_speed(final_approach=True)
        self.assertEqual(controller.debug_state["linear_velocity"], 0.025)
        self.assertTrue(controller.stuck)


class Phase3IntegrationAndReportingTests(unittest.TestCase):
    def test_report_and_identify_commands_have_fallbacks(self):
        from generative_planner import interpret_clear_command
        report_cmd = interpret_clear_command("Explore the environment and generate a report.")
        self.assertIsNotNone(report_cmd)
        self.assertEqual(report_cmd["objective"], "explore")
        self.assertEqual(report_cmd["completion_condition"], "arena_covered")

        identify_cmd = interpret_clear_command("Explore the environment and identify all objects.")
        self.assertIsNotNone(identify_cmd)
        self.assertEqual(identify_cmd["objective"], "find_objects")
        self.assertEqual(identify_cmd["target_object"], "any_detected_object")

    def test_matching_sightings_ignores_objects_during_explore_mission(self):
        from generative_planner import interpret_clear_command
        can = Sighting("soda_can", 0.3, 0.4, 0.25, target_id="target-1", confidence=1.0)
        explore_mission = interpret_clear_command("Explore the environment.")
        self.assertEqual(matching_sightings([can], explore_mission), [])

    def test_mission_manager_ignores_nan_start_and_records_events(self):
        manager = MissionManager((float("nan"), float("nan")))
        self.assertIsNone(manager.start_position)
        manager.set_start_position((0.55, 0.80))
        self.assertEqual(manager.start_position, (0.55, 0.80))
        manager.start_interpretation("Explore the environment.", simulation_time=1.0)
        manager.record_event("ACCEPTED", "Command accepted", 1.0)
        manager.increment_goals_reached()
        snap = manager.as_dict()
        self.assertEqual(snap["navigation_goals_reached"], 1)
        self.assertEqual(len(snap["events"]), 1)
        self.assertEqual(snap["events"][0]["type"], "ACCEPTED")

    def test_target_tracker_inventory_deduplicates_and_preserves_visited(self):
        sightings = []
        tracker = TargetTracker(sightings)
        det = {
            "class_name": "soda_can",
            "distance": 0.30,
            "angle": 0.1,
            "confidence": 1.0,
            "bbox": (10, 0, 40, 40),
            "source": "Webots camera recognition",
        }
        first = tracker.observe(det, (0.20, 0.80), 1.0)
        first.sighting.visited = True
        second = tracker.observe(det, (0.21, 0.80), 2.0)
        self.assertTrue(second.sighting.visited)
        self.assertEqual(second.sighting.observations, 2)
        # Re-observed after 10s at same location: persistent inventory still deduplicates
        tracker.observe(det, (0.21, 0.80), 12.0)
        inv = tracker.get_inventory()
        self.assertEqual(len(inv), 1)
        self.assertEqual(inv[0]["observations"], 3)
        self.assertEqual(inv[0]["first_seen"], 1.0)
        self.assertEqual(inv[0]["last_seen"], 12.0)
        self.assertEqual(inv[0]["source"], "Webots camera recognition")

    def test_mission_obstacle_map_allows_escape_from_margin_graze(self):
        from deliberative_layer import ObstaclesMap, Rectangle, _MissionObstacleMap
        obs_map = ObstaclesMap([Rectangle(Waypoint(0.0, 0.5), Waypoint(0.1, 0.0))])
        # Start at x=0.12 is within robot_radius=0.0355 of x=0.10, but outside physical obstacle
        start = (0.12, 0.25)
        wrapped = _MissionObstacleMap(obs_map, [], start, [])
        self.assertFalse(wrapped.is_inside_obstacle(Waypoint(0.12, 0.25), robot_radius=0.0355))
        self.assertTrue(wrapped.is_inside_obstacle(Waypoint(0.05, 0.25), robot_radius=0.0355))

    def test_mission_report_generation_and_formatting(self):
        from generative_planner import interpret_clear_command
        from mission_report import format_mission_report_text, generate_mission_report
        manager = MissionManager((0.55, 0.80))
        manager.start_interpretation("Find a soda can and approach it.", simulation_time=2.0)
        mission = interpret_clear_command("Find a soda can and approach it.")
        manager.accept(mission, "RULE_BASED_FALLBACK", simulation_time=2.5)
        manager.increment_goals_reached()
        manager.record_event("TARGET_REACHED", "Approached soda_can", 14.0)
        manager.complete("target approached", simulation_time=14.0)
        inv = [{
            "object_id": "obj-1",
            "class_name": "soda_can",
            "source": "Webots camera recognition",
            "confidence": 1.0,
            "position": [0.06, 0.83],
            "observations": 5,
            "uncertainty_m": 0.04,
        }]
        report = generate_mission_report(
            manager.as_dict(),
            inventory=inv,
            covered_sectors=4,
            total_sectors=35,
            final_position=(0.20, 0.82),
        )
        self.assertEqual(report["mission_status"], "COMPLETED")
        self.assertTrue(report["target_found"])
        self.assertEqual(report["simulation_duration_s"], 11.5)
        self.assertEqual(report["areas_explored"]["covered_sectors_measured"], 4)
        text = format_mission_report_text(report)
        self.assertIn("soda_can", text)
        self.assertIn("FOUND", text)

    def test_explore_entire_environment_while_avoiding_obstacles(self):
        from generative_planner import interpret_clear_command
        mission = interpret_clear_command("Explore the entire environment while avoiding obstacles.")
        self.assertIsNotNone(mission)
        self.assertEqual(mission["objective"], "explore")
        self.assertEqual(mission["completion_condition"], "arena_covered")

    def test_safe_goal_snaps_to_nearest_valid_point_not_origin_corner(self):
        planner = GenerativePlanner()
        goal, _status = planner._safe_goal(
            "approach",
            (1.10, 0.21),
            position=(0.90, 0.21),
            yaw=0.0,
            sightings=[],
            play_area=(0.0, 1.12, 0.0, 1.12),
            is_inside_obstacle=lambda _pt: False,
        )
        # Should snap near x=1.02, y=0.21, NOT jump across the arena to (0.10, 0.10)
        self.assertGreater(goal[0], 0.90)
        self.assertAlmostEqual(goal[1], 0.21, delta=0.10)


if __name__ == "__main__":
    unittest.main()
