"""Generate structured, evidence-based mission reports from recorded execution data."""

from pathlib import Path
import json
from typing import Any, Dict, List, Optional, Sequence


def generate_mission_report(
    mission_snapshot: Dict[str, Any],
    *,
    inventory: Optional[Sequence[Dict[str, Any]]] = None,
    events: Optional[Sequence[Dict[str, Any]]] = None,
    covered_sectors: int = 0,
    total_sectors: int = 0,
    unreachable_goals: int = 0,
    final_position: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Build a mission summary strictly from measured/recorded mission data."""
    mission = mission_snapshot.get("mission") or {}
    target_object = mission_snapshot.get("target_object")
    inventory_list = [dict(item) for item in (inventory or [])]
    event_list = [dict(item) for item in (events if events is not None else mission_snapshot.get("events", []))]

    target_found: Optional[bool] = None
    matching_objects: List[Dict[str, Any]] = []
    if target_object:
        if target_object == "any_detected_object":
            matching_objects = list(inventory_list)
        else:
            aliases = {"phone": {"phone", "cell phone"}}.get(target_object, {target_object})
            matching_objects = [
                item for item in inventory_list
                if str(item.get("class_name", "")).lower() in aliases
            ]
        target_found = len(matching_objects) > 0

    sim_start = mission_snapshot.get("simulation_started_at")
    sim_end = mission_snapshot.get("simulation_ended_at")
    sim_duration = (
        round(float(sim_end) - float(sim_start), 2)
        if sim_start is not None and sim_end is not None
        else None
    )

    coverage_pct = (
        round(100.0 * covered_sectors / total_sectors, 1)
        if total_sectors > 0
        else None
    )

    report = {
        "mission_id": mission_snapshot.get("mission_id"),
        "original_instruction": mission_snapshot.get("original_command", ""),
        "interpreted_intent": mission.get("objective"),
        "mission_name": mission.get("mission_name"),
        "interpreter_source": mission_snapshot.get("interpreter_source"),
        "mission_status": mission_snapshot.get("mission_state"),
        "completion_status": mission_snapshot.get("completion_status", ""),
        "failure_reason": mission_snapshot.get("failure_reason"),
        "start_time": mission_snapshot.get("started_at") or mission_snapshot.get("created_at"),
        "end_time": mission_snapshot.get("completed_at"),
        "simulation_duration_s": sim_duration,
        "start_position_measured": mission_snapshot.get("start_position"),
        "final_position_measured": (
            [round(float(final_position[0]), 4), round(float(final_position[1]), 4)]
            if final_position is not None and len(final_position) >= 2
            else None
        ),
        "areas_explored": {
            "covered_sectors_measured": int(covered_sectors),
            "total_free_sectors": int(total_sectors),
            "coverage_percent_estimated": coverage_pct,
            "unreachable_goals_skipped": int(unreachable_goals),
        },
        "requested_target": target_object,
        "target_found": target_found,
        "matching_objects_detected": matching_objects,
        "objects_detected_inventory": inventory_list,
        "navigation_goals_reached": int(mission_snapshot.get("navigation_goals_reached", 0)),
        "important_events": event_list[-30:],
    }
    return report


def format_mission_report_text(report: Dict[str, Any]) -> str:
    """Format a mission report dictionary into a human-readable summary."""
    areas = report.get("areas_explored", {})
    cov_str = (
        f"{areas.get('covered_sectors_measured', 0)}/{areas.get('total_free_sectors', 0)} "
        f"sectors ({areas.get('coverage_percent_estimated')}%)"
        if areas.get("total_free_sectors")
        else "not measured"
    )
    lines = [
        f"=== MISSION REPORT ({report.get('mission_id') or 'N/A'}) ===",
        f"Instruction: {report.get('original_instruction')}",
        f"Intent: {report.get('interpreted_intent')} ({report.get('mission_name') or '-'})",
        f"Interpreter: {report.get('interpreter_source') or 'N/A'}",
        f"Status: {report.get('mission_status')} - {report.get('completion_status')}",
    ]
    if report.get("failure_reason"):
        lines.append(f"Failure Reason: {report['failure_reason']}")
    lines.extend([
        f"Start Time: {report.get('start_time') or 'N/A'} | End Time: {report.get('end_time') or 'N/A'}",
        f"Sim Duration: {report.get('simulation_duration_s')} s"
        if report.get("simulation_duration_s") is not None
        else "Sim Duration: N/A",
        f"Start Pose (GPS measured): {report.get('start_position_measured')}",
        f"Final Pose (GPS measured): {report.get('final_position_measured')}",
        f"Areas Explored: {cov_str}",
        f"Navigation Goals Reached: {report.get('navigation_goals_reached', 0)}",
    ])
    if report.get("requested_target") is not None:
        lines.append(
            f"Requested Target ({report['requested_target']}): "
            f"{'FOUND' if report.get('target_found') else 'NOT FOUND'}"
        )
    inventory = report.get("objects_detected_inventory") or []
    lines.append(f"Objects Detected ({len(inventory)}):")
    for obj in inventory:
        pos = obj.get("position", [0, 0])
        lines.append(
            f"  - {obj.get('object_id')} {obj.get('class_name')} "
            f"conf={obj.get('confidence')} obs={obj.get('observations')} "
            f"est_pos=({pos[0]:.2f}, {pos[1]:.2f}) +/-{obj.get('uncertainty_m', '?')}m "
            f"source={obj.get('source')}"
        )
    events = report.get("important_events") or []
    if events:
        lines.append(f"Recent Events ({len(events)}):")
        for ev in events[-10:]:
            lines.append(f"  [{ev.get('type')}] {ev.get('message')}")
    return "\n".join(lines)


def save_mission_report(report: Dict[str, Any], path: Path = Path("mission_report.json")) -> None:
    """Persist the latest mission report to disk."""
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
