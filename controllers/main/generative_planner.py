"""Generative mission planner.

A local instruction model reads the rover's position, distance-sensor risks,
and camera sightings, then writes the next action, a goal, and a one-sentence
reason. Geometry checks keep that goal inside the free space of the arena.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from logger import Logger


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SMOLLM_SOURCE = "SmolLM2"
FALLBACK_SOURCE = "RULE_BASED_FALLBACK"
SYSTEM_PROMPT = (
    "You are the mission planner for a rover searching a square room for "
    "cans, bottles, cups, phones, and books. "
    "Room coordinates run from 0.08 to 1.04 meters in both x and y. "
    "Reply with exactly four lines and no other text:\n"
    "ACTION: explore\n"
    "GOAL_X: 0.50\n"
    "GOAL_Y: 0.50\n"
    "REASON: one short sentence\n"
    "ACTION must be explore, approach, or avoid. "
    "Use approach when a target was seen and the front risk is not HIGH. "
    "Use avoid when the front risk is HIGH. "
    "Otherwise use explore and pick an unvisited part of the room."
)
MISSION_INTENT_PROMPT = """You translate rover commands into a mission, without controlling motors.
Return exactly one JSON object with these keys:
{
  "mission_name": "short name",
  "objective": "explore | find_objects | approach_object | avoid_region | navigate_to_location | return_to_start",
  "target_object": "soda_can | bottle | cup | phone | book | any_detected_object | null",
  "destination": "left | right | null",
  "navigation_mode": "explore | explore_and_approach | approach_nearest | avoid_regions | navigate_to_location | return_to_start",
  "goal_selection_strategy": "unexplored_frontier | nearest_target | coverage_sweep | safe_frontier | specified_destination | start_position",
  "avoid_regions": [],
  "avoidance_preferences": "obstacles_only | prefer_low_risk | specified_regions",
  "risk_preference": "high_safety | balanced",
  "completion_condition": "arena_covered | all_detected_targets_visited | target_approached | destination_reached | start_reached | user_stops",
  "explanation": "brief explanation",
  "needs_clarification": false,
  "clarification_question": null
}
Allowed avoid_regions: left, right, top, bottom. For a destination mission, destination is left or right and avoid_regions is empty. For return_to_start, both target_object and destination are null. If the instruction is unclear or asks for an unsupported action, set needs_clarification=true and ask one concise question. Do not invent missing details. Use only the listed enum values. Do not output markdown or extra keys."""

MISSION_ENUMS = {
    "objective": {
        "explore", "find_objects", "approach_object", "avoid_region",
        "navigate_to_location", "return_to_start",
    },
    "target_object": {
        None, "soda_can", "bottle", "cup", "phone", "book", "any_detected_object"
    },
    "destination": {None, "left", "right"},
    "navigation_mode": {
        "explore", "explore_and_approach", "approach_nearest", "avoid_regions",
        "navigate_to_location", "return_to_start",
    },
    "goal_selection_strategy": {
        "unexplored_frontier", "nearest_target", "coverage_sweep", "safe_frontier",
        "specified_destination", "start_position",
    },
    "avoidance_preferences": {"obstacles_only", "prefer_low_risk", "specified_regions"},
    "risk_preference": {"high_safety", "balanced"},
    "completion_condition": {
        "arena_covered", "all_detected_targets_visited", "target_approached",
        "destination_reached", "start_reached", "user_stops",
    },
}
MISSION_KEYS = {
    "mission_name", "objective", "target_object", "destination", "navigation_mode",
    "goal_selection_strategy", "avoid_regions", "avoidance_preferences",
    "risk_preference", "completion_condition", "explanation", "needs_clarification",
    "clarification_question",
}
APPROACH_STOP_DISTANCE_M = 0.15
TARGET_REACHED_TOLERANCE_M = 0.025


class MissionInterpretationError(ValueError):
    pass


class UnsafeGoalError(ValueError):
    pass


@dataclass
class Sighting:
    class_name: str
    x: float
    y: float
    distance: float
    visited: bool = False
    target_id: Optional[str] = None
    confidence: float = 0.0
    bbox: Optional[Tuple[float, float, float, float]] = None
    bearing: Optional[float] = None
    last_seen: float = 0.0
    source: str = ""
    first_seen: Optional[float] = None
    observations: int = 1
    uncertainty: Optional[float] = None


@dataclass
class MissionDecision:
    action: str
    goal: Tuple[float, float]
    reason: str
    generated_text: str
    source: str
    safety_status: str = "validated"


class GenerativePlanner:
    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.environ.get("GENAI_MODEL", DEFAULT_MODEL)
        self._tokenizer = None
        self._model = None
        self._model_failed = False
        self._model_error = None
        self._goal_history = []
        self._log_path = Path("mission_log.txt")

    def get_model_status(self) -> str:
        if self._model is not None:
            return f"{self.model_name} (loaded on CPU)"
        if self._model_failed:
            return f"{self.model_name} (unavailable; using {FALLBACK_SOURCE})"
        return f"{self.model_name} (not loaded yet; local_only={os.environ.get('GENAI_ALLOW_DOWNLOAD', '0') != '1'})"

    def plan(
        self,
        position: Sequence[float],
        yaw: float,
        sensor_report: dict,
        sightings: Sequence[Sighting],
        play_area: Tuple[float, float, float, float],
        is_inside_obstacle: Callable[[Tuple[float, float]], bool],
        mission: Optional[dict] = None,
        preferred_goal: Optional[Tuple[float, float]] = None,
        exploration_candidates: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> MissionDecision:
        prompt = self._build_prompt(
            position, yaw, sensor_report, sightings, self._goal_history, mission
        )
        generated = self._generate(prompt)
        if generated is None:
            action, goal, reason = self._fallback(
                position, yaw, sensor_report, sightings, play_area, mission,
                is_inside_obstacle, exploration_candidates=exploration_candidates,
            )
            generated_text = "[local safety planner: language model unavailable]"
            source = FALLBACK_SOURCE
        else:
            action, goal, reason = self._parse(generated)
            generated_text = generated.strip()
            source = SMOLLM_SOURCE
        action, goal, reason = self._apply_mission_policy(
            action, goal, reason, position, sightings, mission
        )
        if sensor_report.get("front_risk") == "HIGH":
            # Sensor risk overrides all high-level mission preferences; the
            # LLM cannot make the rover approach into a close obstacle.
            action, goal, reason = self._fallback(
                position, yaw, sensor_report, sightings, play_area, mission,
                is_inside_obstacle, exploration_candidates=exploration_candidates,
            )
            source = "safety override" if generated is not None else FALLBACK_SOURCE
        if preferred_goal is not None and sensor_report.get("front_risk") != "HIGH":
            xmin, xmax, ymin, ymax = play_area
            dist_to_preferred = float(np.hypot(
                preferred_goal[0] - float(position[0]),
                preferred_goal[1] - float(position[1]),
            ))
            preferred_is_safe = (
                dist_to_preferred > 0.03
                and xmin + 0.08 <= preferred_goal[0] <= xmax - 0.08
                and ymin + 0.08 <= preferred_goal[1] <= ymax - 0.08
                and not is_inside_obstacle(preferred_goal)
            )
        else:
            preferred_is_safe = False
        if preferred_is_safe:
            goal = (float(preferred_goal[0]), float(preferred_goal[1]))
            safety_status = "current goal retained and revalidated"
        else:
            goal, safety_status = self._safe_goal(
                action, goal, position, yaw, sightings, play_area,
                is_inside_obstacle, mission,
            )
        decision = MissionDecision(
            action, goal, reason, generated_text, source, safety_status
        )
        self._record(decision, position)
        self._goal_history.append(goal)
        return decision

    def interpret_mission(self, command: str) -> dict:
        """Interpret one user command, then validate the generated mission JSON."""
        command = command.strip()
        if not command or len(command) > 400:
            raise MissionInterpretationError(
                "Enter a mission between 1 and 400 characters."
            )
        if re.search(
            r"\b(fly|jump|climb|grab|pick up|lift|teleport|set motor|motor speed)\b",
            command.lower(),
        ):
            raise MissionInterpretationError(
                "That command asks for an unsupported rover action. "
                "Use explore, approach a detected object, or avoid an arena region."
            )
        generated = self._generate(
            f"User mission: {command}",
            system_prompt=MISSION_INTENT_PROMPT,
            max_new_tokens=220,
        )
        if generated is not None:
            try:
                mission = validate_mission_json(generated)
                return {
                    "mission": mission,
                    "source": SMOLLM_SOURCE,
                    "raw_response": generated.strip(),
                }
            except MissionInterpretationError as error:
                Logger.warning(f"SmolLM2 returned invalid mission JSON: {error}")

        fallback = interpret_clear_command(command)
        if fallback is not None:
            return {
                "mission": fallback,
                "source": FALLBACK_SOURCE,
                "raw_response": json.dumps(fallback, indent=2),
            }
        raise MissionInterpretationError(
            "I could not safely interpret that command. Please specify what to "
            "explore or approach, and any arena side to avoid."
        )

    def _load(self) -> None:
        if self._model is not None:
            return
        Logger.warning(f"Loading generative model {self.model_name}...")
        # Offline mode avoids blocking the simulation on a partial or rate-limited
        # Hub download. Set GENAI_ALLOW_DOWNLOAD=1 to fetch the public model once.
        local_only = os.environ.get("GENAI_ALLOW_DOWNLOAD", "0") != "1"
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=local_only
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, local_files_only=local_only
        )
        self._model.to("cpu")
        self._model.eval()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        Logger.success("Generative model ready.")

    def _generate(
        self, user_text: str, *, system_prompt: str = SYSTEM_PROMPT,
        max_new_tokens: int = 80
    ) -> Optional[str]:
        if self._model_failed:
            return None
        try:
            self._load()
        except Exception as error:
            self._model_failed = True
            self._model_error = str(error)
            Logger.warning(
                f"Could not load local GenAI model {self.model_name}: {error}. "
                "Continuing with the rover's local safety planner. "
                "Set GENAI_ALLOW_DOWNLOAD=1 to download the public model."
            )
            return None
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ]
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(prompt, return_tensors="pt")
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id,
                )
        except Exception as error:
            self._model_failed = True
            self._model_error = str(error)
            Logger.warning(
                f"GenAI inference failed: {error}. "
                "Continuing with the rover's local safety planner."
            )
            return None
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _fallback(
        self, position, yaw, sensor_report, sightings, play_area, mission=None,
        is_inside_obstacle=None, exploration_candidates=None,
    ):
        """Choose a safe deterministic goal when the local language model is unavailable."""
        targets = matching_sightings(sightings, mission)
        if targets and sensor_report.get("front_risk") != "HIGH":
            target = min(
                targets,
                key=lambda item: (item.x - float(position[0])) ** 2
                + (item.y - float(position[1])) ** 2,
            )
            return (
                "approach",
                _standoff(position, target),
                f"Move toward the detected {target.class_name} while keeping a stopping margin.",
            )

        xmin, xmax, ymin, ymax = play_area
        x, y = float(position[0]), float(position[1])
        if sensor_report.get("front_risk") == "HIGH":
            action = "avoid"
            reason = "The front sensor reports a nearby obstacle, so move away before exploring."
            candidates = [
                (x - 0.32 * np.cos(yaw), y - 0.32 * np.sin(yaw)),
                (x + 0.30, y),
                (x - 0.30, y),
                (x, y + 0.30),
                (x, y - 0.30),
            ]
        else:
            action = "explore"
            reason = "No safe target is visible, so continue toward an open part of the room."
            # Prefer explicit uncovered exploration cells when provided, otherwise
            # sweep free-space frontiers across the arena. Recent goals receive
            # a penalty, so fallback exploration does not loop over fixed corners.
            if exploration_candidates:
                candidates = [
                    (float(gx), float(gy)) for gx, gy in exploration_candidates
                ]
                # Nearest reachable unexplored sector selection
                candidates.sort(
                    key=lambda point: np.hypot(point[0] - x, point[1] - y)
                )
            else:
                candidates = [
                    (float(gx), float(gy))
                    for gx in np.linspace(xmin + 0.12, xmax - 0.12, 9)
                    for gy in np.linspace(ymin + 0.12, ymax - 0.12, 9)
                ]
                history = self._goal_history[-24:]
                candidates.sort(
                    key=lambda point: (
                        min(
                            [np.hypot(point[0] - gx, point[1] - gy) for gx, gy in history]
                            or [0.6]
                        ) + 0.15 * np.hypot(point[0] - x, point[1] - y)
                    ),
                    reverse=True,
                )
                candidates = candidates[:32]
        candidates = [
            point for point in candidates
            if xmin + 0.08 <= point[0] <= xmax - 0.08
            and ymin + 0.08 <= point[1] <= ymax - 0.08
            and (is_inside_obstacle is None or not is_inside_obstacle(point))
        ]
        if not candidates:
            raise UnsafeGoalError("No safe fallback frontier is available.")
        return action, candidates[0], reason

    def _build_prompt(
        self, position, yaw, sensor_report, sightings, goal_history, mission=None
    ) -> str:
        x, y = float(position[0]), float(position[1])
        lines = [
            f"Robot position: x={x:.2f}, y={y:.2f}.",
            f"Heading: {float(yaw):.2f} radians.",
            (
                "Distance sensors: "
                f"front={sensor_report['front_risk']}, "
                f"left={sensor_report['left_risk']}, "
                f"right={sensor_report['right_risk']}."
            ),
        ]
        if sightings:
            lines.append("Objects seen:")
            for sighting in list(sightings)[-5:]:
                lines.append(
                    f"- {sighting.class_name} at x={sighting.x:.2f}, "
                    f"y={sighting.y:.2f}, distance={sighting.distance:.2f} m, "
                    f"visited={sighting.visited}."
                )
        else:
            lines.append("Objects seen: none yet.")
        if goal_history:
            previous_goals = ", ".join(
                f"({goal[0]:.2f}, {goal[1]:.2f})" for goal in goal_history[-6:]
            )
            lines.append(f"Previously attempted goals: {previous_goals}.")
            lines.append("Prefer a different reachable area unless returning to a target.")
        if mission:
            lines.append("Active user mission JSON:")
            lines.append(json.dumps(mission, sort_keys=True))
            lines.append("Honor its target and avoidance constraints.")
        lines.append("Choose the next move.")
        return "\n".join(lines)

    def _apply_mission_policy(self, action, goal, reason, position, sightings, mission):
        if not mission:
            return action, goal, reason
        objective = mission["objective"]
        if objective in {"find_objects", "approach_object"}:
            targets = matching_sightings(sightings, mission)
            if targets:
                target = min(
                    targets,
                    key=lambda item: (item.x - float(position[0])) ** 2
                    + (item.y - float(position[1])) ** 2,
                )
                return (
                    "approach",
                    _standoff(
                        position,
                        target,
                        APPROACH_STOP_DISTANCE_M,
                    ),
                    f"Approach the nearest detected {target.class_name} for the active mission.",
                )
            return "explore", goal, "Search for the requested target. " + reason
        if objective == "avoid_region":
            return "avoid", goal, mission["explanation"]
        if objective == "navigate_to_location":
            return "explore", goal, mission["explanation"]
        if objective == "return_to_start":
            return "explore", goal, mission["explanation"]
        # Exploration missions remain exploration missions. The safety planner
        # may still choose avoid when the front sensors report immediate danger.
        return action if action == "avoid" else "explore", goal, reason

    def _parse(self, text: str) -> Tuple[str, Tuple[float, float], str]:
        action = "explore"
        goal_x, goal_y = 0.56, 0.56
        reason = "Search an unvisited part of the room."
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip().upper()
            value = value.strip()
            if key == "ACTION":
                candidate = value.split()[0].lower().strip(".,")
                if candidate in {"explore", "approach", "avoid"}:
                    action = candidate
            elif key == "GOAL_X":
                goal_x = _first_float(value, goal_x)
            elif key == "GOAL_Y":
                goal_y = _first_float(value, goal_y)
            elif key == "REASON":
                if value:
                    reason = value
        return action, (goal_x, goal_y), reason

    def _safe_goal(
        self,
        action: str,
        goal: Tuple[float, float],
        position: Sequence[float],
        yaw: float,
        sightings: Sequence[Sighting],
        play_area: Tuple[float, float, float, float],
        is_inside_obstacle: Callable[[Tuple[float, float]], bool],
        mission: Optional[dict] = None,
    ) -> Tuple[Tuple[float, float], str]:
        candidates: List[Tuple[float, float]] = []
        if action == "approach":
            targets = matching_sightings(sightings, mission) if mission else list(sightings)
            if targets:
                target = min(
                    targets,
                    key=lambda item: (item.x - float(position[0])) ** 2
                    + (item.y - float(position[1])) ** 2,
                )
                candidates.append(_standoff(position, target, APPROACH_STOP_DISTANCE_M))
        if action == "avoid":
            candidates.append(
                (
                    float(position[0]) - 0.35 * np.cos(yaw),
                    float(position[1]) - 0.35 * np.sin(yaw),
                )
            )
        xmin, xmax, ymin, ymax = play_area
        proposed_is_inside = not (
            xmin + 0.08 <= goal[0] <= xmax - 0.08
            and ymin + 0.08 <= goal[1] <= ymax - 0.08
        ) or is_inside_obstacle(goal)
        if not proposed_is_inside:
            candidates.append(goal)

        # Deterministic grid fallback gives reproducible, auditable safety behavior.
        # Sort by distance to the proposed goal so an out-of-bounds approach
        # snaps to the nearest safe point instead of jumping to (0.10, 0.10).
        grid_candidates = [
            (float(x), float(y))
            for x in np.linspace(xmin + 0.10, xmax - 0.10, 12)
            for y in np.linspace(ymin + 0.10, ymax - 0.10, 12)
        ]
        grid_candidates.sort(
            key=lambda pt: (pt[0] - float(goal[0])) ** 2 + (pt[1] - float(goal[1])) ** 2
        )
        candidates.extend(grid_candidates)

        for candidate in candidates:
            if not (
                xmin + 0.08 <= candidate[0] <= xmax - 0.08
                and ymin + 0.08 <= candidate[1] <= ymax - 0.08
            ):
                continue
            if not is_inside_obstacle(candidate):
                status = (
                    "generated goal rejected; safe replacement selected"
                    if proposed_is_inside
                    else "validated against arena and obstacles"
                )
                return candidate, status
        raise UnsafeGoalError("No safe goal is available under the active constraints.")

    def _record(self, decision: MissionDecision, position: Sequence[float]) -> None:
        entry = (
            f"position=({float(position[0]):.2f}, {float(position[1]):.2f}) "
            f"action={decision.action} "
            f"source={decision.source} "
            f"safety={decision.safety_status} "
            f"goal=({decision.goal[0]:.2f}, {decision.goal[1]:.2f}) "
            f"reason={decision.reason}\n"
            f"generated:\n{decision.generated_text}\n---\n"
        )
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(entry)


def _first_float(text: str, default: float) -> float:
    token = ""
    for character in text:
        if character.isdigit() or character in ".-":
            token += character
        elif token:
            break
    try:
        return float(token)
    except ValueError:
        return default


def validate_mission_json(text: str) -> dict:
    """Parse and strictly validate the mission JSON emitted by the LLM."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I)
    start = candidate.find("{")
    if start < 0:
        raise MissionInterpretationError("response contains no JSON object")
    if candidate[:start].strip():
        raise MissionInterpretationError("extra text appears before the JSON object")
    try:
        mission, end = json.JSONDecoder().raw_decode(candidate[start:])
    except json.JSONDecodeError as error:
        raise MissionInterpretationError(f"invalid JSON: {error.msg}") from error
    if candidate[start + end :].strip():
        raise MissionInterpretationError("extra text appears after the JSON object")
    if not isinstance(mission, dict) or set(mission) != MISSION_KEYS:
        raise MissionInterpretationError("JSON keys do not match the mission schema")

    name = mission["mission_name"]
    explanation = mission["explanation"]
    question = mission["clarification_question"]
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise MissionInterpretationError("mission_name must be 1 to 80 characters")
    if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 300:
        raise MissionInterpretationError("explanation must be 1 to 300 characters")
    if not isinstance(mission["needs_clarification"], bool):
        raise MissionInterpretationError("needs_clarification must be boolean")
    if mission["needs_clarification"]:
        if not isinstance(question, str) or not question.strip():
            raise MissionInterpretationError("clarification needs a question")
    elif question is not None:
        raise MissionInterpretationError("clarification_question must be null when clear")

    mission["target_object"] = normalize_target_name(mission["target_object"])
    if isinstance(mission["destination"], str):
        mission["destination"] = mission["destination"].strip().lower()
    for field, allowed in MISSION_ENUMS.items():
        value = mission[field]
        valid_type = (
            value is None or isinstance(value, str)
            if field in {"target_object", "destination"}
            else isinstance(value, str)
        )
        if not valid_type or value not in allowed:
            raise MissionInterpretationError(f"unsupported {field}: {mission[field]!r}")
    regions = mission["avoid_regions"]
    if not isinstance(regions, list) or any(
        not isinstance(region, str) or region not in {"left", "right", "top", "bottom"}
        for region in regions
    ):
        raise MissionInterpretationError("avoid_regions must contain allowed region names")
    mission["avoid_regions"] = list(dict.fromkeys(regions))

    if not mission["needs_clarification"]:
        if mission["objective"] == "avoid_region" and not mission["avoid_regions"]:
            raise MissionInterpretationError("avoid_region missions need a region")
        if mission["objective"] != "avoid_region" and mission["avoid_regions"]:
            raise MissionInterpretationError("avoid_regions require objective=avoid_region")
        if mission["objective"] in {"find_objects", "approach_object"} and not mission["target_object"]:
            raise MissionInterpretationError("object missions need a target_object")
        if mission["objective"] not in {"find_objects", "approach_object"} and mission["target_object"] is not None:
            raise MissionInterpretationError("target_object is only valid for object missions")
        if mission["objective"] in {"navigate_to_location", "return_to_start"} and mission["avoid_regions"]:
            raise MissionInterpretationError("location missions cannot also specify avoided regions")
        if mission["objective"] == "navigate_to_location" and mission["destination"] not in {"left", "right"}:
            raise MissionInterpretationError("location missions need a supported destination")
        if mission["objective"] != "navigate_to_location" and mission["destination"] is not None:
            raise MissionInterpretationError("destination is only valid for location missions")
        expected = {
            "explore": {"explore", "explore_and_approach"},
            "find_objects": {"explore_and_approach"},
            "approach_object": {"approach_nearest"},
            "avoid_region": {"avoid_regions"},
            "navigate_to_location": {"navigate_to_location"},
            "return_to_start": {"return_to_start"},
        }[mission["objective"]]
        if mission["navigation_mode"] not in expected:
            raise MissionInterpretationError("navigation_mode conflicts with objective")
        expected_completion = {
            "explore": {"arena_covered"},
            "find_objects": {"all_detected_targets_visited"},
            "approach_object": {"target_approached"},
            "avoid_region": {"user_stops"},
            "navigate_to_location": {"destination_reached"},
            "return_to_start": {"start_reached"},
        }[mission["objective"]]
        if mission["completion_condition"] not in expected_completion:
            raise MissionInterpretationError("completion_condition conflicts with objective")
        expected_strategy = {
            "explore": {"unexplored_frontier", "coverage_sweep", "safe_frontier"},
            "find_objects": {"unexplored_frontier", "safe_frontier"},
            "approach_object": {"nearest_target"},
            "avoid_region": {"unexplored_frontier", "safe_frontier"},
            "navigate_to_location": {"specified_destination"},
            "return_to_start": {"start_position"},
        }[mission["objective"]]
        if mission["goal_selection_strategy"] not in expected_strategy:
            raise MissionInterpretationError("goal_selection_strategy conflicts with objective")
        if mission["objective"] == "avoid_region" and mission["avoidance_preferences"] != "specified_regions":
            raise MissionInterpretationError("avoid_region needs specified_regions preference")
    return mission


def _mission(
    name, objective, target, mode, regions, risk, completion, explanation,
    destination=None,
) -> dict:
    return {
        "mission_name": name,
        "objective": objective,
        "target_object": target,
        "destination": destination,
        "navigation_mode": mode,
        "goal_selection_strategy": (
            "nearest_target" if mode == "approach_nearest" else
            "specified_destination" if mode == "navigate_to_location" else
            "start_position" if mode == "return_to_start" else
            "coverage_sweep" if completion == "arena_covered" else "safe_frontier"
        ),
        "avoid_regions": regions,
        "avoidance_preferences": "specified_regions" if regions else "prefer_low_risk",
        "risk_preference": risk,
        "completion_condition": completion,
        "explanation": explanation,
        "needs_clarification": False,
        "clarification_question": None,
    }


def normalize_target_name(value):
    if value is None:
        return None
    text = re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()
    aliases = {
        "soda can": "soda_can", "soda cans": "soda_can", "can": "soda_can",
        "cans": "soda_can", "mobile phone": "phone", "cell phone": "phone",
        "phone": "phone", "books": "book", "bottles": "bottle", "cups": "cup",
        "object": "any_detected_object", "all objects": "any_detected_object", "visible objects": "any_detected_object",
        "any object": "any_detected_object", "objects": "any_detected_object",
    }
    return aliases.get(text, text.replace(" ", "_"))


def parse_control_command(command: str) -> Optional[str]:
    """Recognize safety controls before submitting a normal mission to the LLM."""
    text = re.sub(r"[^a-z0-9 ]+", " ", command.lower())
    text = " ".join(text.split())
    text = re.sub(r"^(please |robot |rover )+", "", text)
    text = re.sub(r"( please| now)$", "", text)
    if re.fullmatch(r"(stop|halt|cancel)( the)?( current)?( mission)?", text):
        return "stop"
    if re.fullmatch(r"pause( the)?( current)?( mission)?( robot| rover)?", text):
        return "pause"
    if re.fullmatch(r"(resume|continue)( the)?( previous| current)?( mission)?", text):
        return "resume"
    return None


def interpret_clear_command(command: str) -> Optional[dict]:
    """Deterministic semantic fallback for supported mission families."""
    text = re.sub(r"[^a-z0-9 ]+", " ", command.lower())
    text = " ".join(text.split())
    text = re.sub(r"\b(please|robot|rover)\b", "", text)
    text = " ".join(text.split())
    text = text.replace("look for ", "find ").replace("search for ", "find ")
    text = text.replace("seek ", "find ")

    if re.fullmatch(
        r"(explore )?(the )?((entire|whole|full|all) )?(arena|room|area|environment)"
        r"( and (generate|create|produce|make) (a )?(mission )?report)?", text
    ) or text in {
        "explore", "explore environment", "explore the environment",
        "explore the arena", "explore and generate a report",
    }:
        return _mission(
            "Explore the Environment", "explore", None, "explore", [], "high_safety",
            "arena_covered", "Explore reachable areas while respecting obstacle sensors.",
        )

    if re.fullmatch(
        r"(explore (the )?(entire |whole )?(arena|room|area|environment) and )?"
        r"(find|identify|detect|list|scan for) (all )?(the )?(visible )?(objects|things|items)", text
    ):
        return _mission(
            "Explore and Identify Objects", "find_objects", "any_detected_object",
            "explore_and_approach", [], "high_safety", "all_detected_targets_visited",
            "Explore reachable areas, identify supported objects, and approach detected targets.",
        )

    if re.fullmatch(r"(return|go back)( to)?( the)?( starting position| start| origin| home)", text):
        return _mission(
            "Return to Start", "return_to_start", None, "return_to_start", [],
            "high_safety", "start_reached", "Return to the recorded starting position.",
        )

    destination = re.fullmatch(r"(go|move|navigate|drive) to (the )?(left|right)( side)?( of (the )?(room|arena|environment))?", text)
    if destination:
        side = destination.group(3)
        return _mission(
            f"Go to {side.title()} Side", "navigate_to_location", None,
            "navigate_to_location", [], "high_safety", "destination_reached",
            f"Navigate to a safe reachable point on the {side} side of the room.",
            destination=side,
        )

    if re.fullmatch(r"find (all )?(the )?(visible )?(objects|things|items)", text):
        return _mission(
            "Find Visible Objects", "find_objects", "any_detected_object",
            "explore_and_approach", [], "high_safety", "all_detected_targets_visited",
            "Search reachable areas and approach detected objects supported by the detector.",
        )

    # Find/approach a named supported category; optional clauses cover common
    # natural variations without accepting arbitrary target class names.
    object_match = re.fullmatch(
        r"(find|approach|move towards|move toward|go to) (all )?(the )?(visible )?(nearest )?(detected )?(?:a |an )?"
        r"(soda cans?|bottles?|books?|cups?|phones?|cell phones?|mobile phones?|objects?)"
        r"(?: and approach (it|them))?", text,
    )
    if object_match:
        verb, _all, _the, _visible, _nearest, _detected, raw_target, approach_pronoun = object_match.groups()
        target = normalize_target_name(raw_target)
        approach = verb != "find" or approach_pronoun is not None
        all_targets = bool(_all) and not approach
        if target == "any_detected_object" and verb == "approach":
            approach = True
        if approach:
            objective, mode, completion = "approach_object", "approach_nearest", "target_approached"
            name = f"Find and Approach {target.replace('_', ' ').title()}"
            explanation = f"Search for and approach a detected {target.replace('_', ' ')}."
        else:
            objective, mode, completion = "find_objects", "explore_and_approach", "all_detected_targets_visited"
            name = f"Find {target.replace('_', ' ').title()}"
            explanation = f"Search reachable areas for detected {target.replace('_', ' ')} objects."
        if all_targets:
            name = f"Find All {target.replace('_', ' ').title()} Objects"
        return _mission(
            name, objective, target, mode, [], "high_safety", completion, explanation,
        )

    if re.fullmatch(
        r"explore (the )?((entire|whole|full) )?(room|arena|environment)? ?while avoiding (all )?"
        r"(obstacles|high risk( areas)?|risky areas|dangerous areas)", text
    ) or text in {"explore while avoiding obstacles safely", "explore safely around obstacles"}:
        return _mission(
            "Obstacle-Aware Exploration", "explore", None, "explore", [],
            "high_safety", "arena_covered", "Explore while avoiding sensor-detected obstacles.",
        )

    avoid = re.fullmatch(r"avoid (the )?(left|right|top|bottom)( side)?( of the (room|arena))?", text)
    if avoid:
        side = avoid.group(2)
        return _mission(
            f"Avoid {side.title()} Side", "avoid_region", None, "avoid_regions", [side],
            "high_safety", "user_stops", f"Explore while avoiding the {side} side.",
        )
    return None


def matching_sightings(sightings, mission, include_visited=False):
    if not mission:
        return [item for item in sightings if include_visited or not item.visited]
    if not mission.get("target_object"):
        return []
    target = mission["target_object"]
    if target == "any_detected_object":
        # Keep all detector-confirmed classes (including explicit Webots
        # simulation-can observations) in the inventory for this mission.
        return [item for item in sightings if include_visited or not item.visited]
    labels = {
        # Never infer a soda can from a bottle or other COCO class. Custom
        # detector weights must include an explicit soda_can class.
        "soda_can": {"soda_can"},
        "bottle": {"bottle"},
        "cup": {"cup"},
        "phone": {"cell phone"},
        "book": {"book"},
    }.get(target, {target})
    return [
        item for item in sightings
        if (include_visited or not item.visited) and item.class_name.lower() in labels
    ]


def _clamp(
    goal: Tuple[float, float], play_area: Tuple[float, float, float, float]
) -> Tuple[float, float]:
    xmin, xmax, ymin, ymax = play_area
    return (
        float(np.clip(goal[0], xmin + 0.08, xmax - 0.08)),
        float(np.clip(goal[1], ymin + 0.08, ymax - 0.08)),
    )


def _standoff(
    position: Sequence[float], sighting: Sighting,
    stopping_margin: float = APPROACH_STOP_DISTANCE_M,
) -> Tuple[float, float]:
    """Stop short of a seen object so the rover does not drive into it."""
    robot = np.array([float(position[0]), float(position[1])])
    target = np.array([sighting.x, sighting.y])
    offset = target - robot
    distance = float(np.linalg.norm(offset))
    if distance < 1e-3:
        return float(target[0]), float(target[1])
    stop_at = max(distance - stopping_margin, 0.05)
    point = robot + offset * (stop_at / distance)
    return float(point[0]), float(point[1])
