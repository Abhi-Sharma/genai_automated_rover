"""Authoritative mission identity and lifecycle state for the controller loop."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4
from typing import Optional, Tuple


MISSION_STATES = {
    "IDLE", "INTERPRETING", "VALIDATING", "PLANNING", "EXPLORING",
    "DETECTING", "APPROACHING", "RETURNING", "PAUSED", "COMPLETED",
    "FAILED", "STOPPED",
}
ACTIVE_STATES = {
    "INTERPRETING", "VALIDATING", "PLANNING", "EXPLORING", "DETECTING",
    "APPROACHING", "RETURNING", "PAUSED",
}
TERMINAL_STATES = {"COMPLETED", "FAILED", "STOPPED"}


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class MissionRecord:
    mission_id: str
    original_command: str
    state: str
    created_at: str = field(default_factory=_timestamp)
    updated_at: str = field(default_factory=_timestamp)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    mission: Optional[dict] = None
    interpreter_source: Optional[str] = None
    target_object: Optional[str] = None
    selected_target_id: Optional[str] = None
    current_navigation_goal: Optional[Tuple[float, float]] = None
    start_position: Optional[Tuple[float, float]] = None
    simulation_started_at: Optional[float] = None
    simulation_ended_at: Optional[float] = None
    navigation_goals_reached: int = 0
    events: list = field(default_factory=list)
    completion_status: str = ""
    failure_reason: Optional[str] = None


class MissionManager:
    """Owns one mission at a time; navigation updates cannot replace its intent."""

    def __init__(self, start_position=None):
        self.record: Optional[MissionRecord] = None
        self._initial_position = self._point(start_position)
        self._resume_state = "PLANNING"

    @staticmethod
    def _point(point):
        if point is None or len(point) < 2:
            return None
        x, y = float(point[0]), float(point[1])
        if not (x == x and y == y):  # NaN guard
            return None
        return x, y

    def set_start_position(self, position):
        point = self._point(position)
        if point is None:
            return
        self._initial_position = point
        if self.record is not None and self.record.start_position is None:
            self.record.start_position = point
            self._touch()

    @property
    def state(self):
        return self.record.state if self.record else "IDLE"

    @property
    def mission(self):
        return self.record.mission if self.record else None

    @property
    def original_command(self):
        return self.record.original_command if self.record else ""

    @property
    def mission_id(self):
        return self.record.mission_id if self.record else None

    @property
    def target_object(self):
        return self.record.target_object if self.record else None

    @property
    def navigation_goal(self):
        return self.record.current_navigation_goal if self.record else None

    @property
    def selected_target_id(self):
        return self.record.selected_target_id if self.record else None

    @property
    def start_position(self):
        return self.record.start_position if self.record else self._initial_position

    @property
    def simulation_started_at(self):
        return self.record.simulation_started_at if self.record else None

    @property
    def interpreter_source(self):
        return self.record.interpreter_source if self.record else None

    @property
    def is_running(self):
        return self.state in {
            "PLANNING", "EXPLORING", "DETECTING", "APPROACHING", "RETURNING"
        }

    def start_interpretation(self, command: str, simulation_time=None):
        normalized = " ".join(command.strip().lower().split())
        if self.state in ACTIVE_STATES:
            current = " ".join(self.original_command.strip().lower().split())
            if normalized == current:
                return False, "duplicate mission submission", True
            return False, "another mission is active; stop or finish it before submitting a new one", False
        self.record = MissionRecord(
            mission_id=uuid4().hex[:10],
            original_command=command.strip(),
            state="INTERPRETING",
            start_position=self._initial_position,
            simulation_started_at=(float(simulation_time) if simulation_time is not None else None),
            completion_status="interpreting command",
        )
        self._touch()
        return True, "mission accepted for interpretation", False

    def validating(self):
        self._set_state("VALIDATING", "validating interpreted mission")

    def accept(self, mission: dict, source: str, simulation_time=None, navigation_goal=None):
        if self.record is None or self.state not in {"INTERPRETING", "VALIDATING"}:
            raise RuntimeError("there is no mission awaiting validation")
        self.record.mission = dict(mission)
        self.record.target_object = mission.get("target_object")
        self.record.interpreter_source = source
        self.record.started_at = _timestamp()
        if simulation_time is not None:
            self.record.simulation_started_at = float(simulation_time)
        if navigation_goal is not None:
            self.record.current_navigation_goal = self._point(navigation_goal)
        if mission.get("needs_clarification"):
            reason = mission.get("clarification_question") or "clarification required"
            self.record.failure_reason = str(reason)
            self._set_state("FAILED", reason)
            return
        self._set_state("PLANNING", "mission validated; selecting a safe goal")

    def set_state(self, state: str, completion_status: Optional[str] = None):
        if state not in MISSION_STATES:
            raise ValueError(f"invalid mission state: {state}")
        self._set_state(state, completion_status)

    def set_navigation_goal(self, goal):
        if self.record is None:
            return
        self.record.current_navigation_goal = self._point(goal)
        self._touch()

    def clear_navigation_goal(self):
        self.set_navigation_goal(None)

    def set_selected_target(self, target_id):
        if self.record is None:
            return
        self.record.selected_target_id = target_id
        self._touch()

    def pause(self):
        if not self.is_running:
            return False
        self._resume_state = self.state
        self._set_state("PAUSED", "mission paused; motors stopped")
        return True

    def resume(self):
        if self.state != "PAUSED":
            return False
        self._set_state("PLANNING", "resuming mission; current target retained")
        return True

    def stop(self, reason="mission stopped by user", simulation_time=None):
        if self.record is None:
            return False
        self.record.current_navigation_goal = None
        if simulation_time is not None:
            self.record.simulation_ended_at = float(simulation_time)
        self._set_state("STOPPED", reason)
        return True

    def complete(self, reason="mission completed", simulation_time=None):
        if self.record is None:
            return False
        self.record.completed_at = _timestamp()
        if simulation_time is not None:
            self.record.simulation_ended_at = float(simulation_time)
        self._set_state("COMPLETED", reason)
        return True

    def fail(self, reason: str, simulation_time=None):
        if self.record is None:
            return False
        self.record.failure_reason = str(reason)
        if simulation_time is not None:
            self.record.simulation_ended_at = float(simulation_time)
        self._set_state("FAILED", str(reason))
        return True

    def increment_goals_reached(self):
        if self.record is None:
            return 0
        self.record.navigation_goals_reached += 1
        self._touch()
        return self.record.navigation_goals_reached

    def record_event(self, event_type: str, message: str, sim_time: Optional[float] = None):
        if self.record is None:
            return None
        entry = {
            "timestamp": _timestamp(),
            "sim_time": round(float(sim_time), 2) if sim_time is not None else None,
            "type": str(event_type),
            "message": str(message),
        }
        self.record.events.append(entry)
        if len(self.record.events) > 200:
            self.record.events = self.record.events[-200:]
        self._touch()
        return entry

    def as_dict(self):
        if self.record is None:
            return {
                "mission_id": None, "original_command": "", "mission": None,
                "mission_state": "IDLE", "target_object": None,
                "selected_target_id": None, "current_navigation_goal": None,
                "start_position": self._initial_position,
                "completion_status": "waiting for a mission", "failure_reason": None,
                "interpreter_source": None, "created_at": None, "updated_at": None,
                "started_at": None, "completed_at": None,
                "simulation_started_at": None, "simulation_ended_at": None,
                "navigation_goals_reached": 0, "events": [],
            }
        r = self.record
        return {
            "mission_id": r.mission_id,
            "original_command": r.original_command,
            "mission": r.mission,
            "mission_state": r.state,
            "target_object": r.target_object,
            "selected_target_id": r.selected_target_id,
            "current_navigation_goal": r.current_navigation_goal,
            "start_position": r.start_position,
            "completion_status": r.completion_status,
            "failure_reason": r.failure_reason,
            "interpreter_source": r.interpreter_source,
            "created_at": r.created_at,
            "updated_at": r.updated_at,
            "started_at": r.started_at,
            "completed_at": r.completed_at,
            "simulation_started_at": r.simulation_started_at,
            "simulation_ended_at": r.simulation_ended_at,
            "navigation_goals_reached": r.navigation_goals_reached,
            "events": list(r.events),
        }

    def _set_state(self, state, completion_status=None):
        self.record.state = state
        if completion_status is not None:
            self.record.completion_status = str(completion_status)
        if state in TERMINAL_STATES and self.record.completed_at is None:
            self.record.completed_at = _timestamp()
        self._touch()

    def _touch(self):
        if self.record is not None:
            self.record.updated_at = _timestamp()
