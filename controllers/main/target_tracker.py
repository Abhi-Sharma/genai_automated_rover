"""Short-term world-coordinate association for noisy camera detections."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from generative_planner import Sighting


@dataclass
class TargetUpdate:
    sighting: Sighting
    created: bool
    moved: float


class TargetTracker:
    def __init__(self, sightings, *, association_radius=0.22, smooth_alpha=0.35):
        self.sightings = sightings
        self.association_radius = association_radius
        self.smooth_alpha = smooth_alpha
        self._next_id = 1
        self.inventory = []
        self._next_inventory_id = 1

    @staticmethod
    def _estimate_uncertainty(distance: float, source: str) -> float:
        base = 0.02 if "webots" in source.lower() else 0.04
        return round(base + 0.08 * max(float(distance), 0.0), 3)

    def _update_inventory(self, detection, point, now: float, source: str):
        name = str(detection["class_name"]).lower()
        distance = float(detection["distance"])
        confidence = float(detection.get("confidence", 0.0))
        uncertainty = self._estimate_uncertainty(distance, source)
        candidates = [
            item for item in self.inventory
            if item["class_name"] == name
            and np.hypot(item["position"][0] - point[0], item["position"][1] - point[1]) <= self.association_radius
        ]
        existing = min(
            candidates,
            key=lambda item: np.hypot(item["position"][0] - point[0], item["position"][1] - point[1]),
            default=None,
        )
        if existing is None:
            record = {
                "object_id": f"obj-{self._next_inventory_id}",
                "class_name": name,
                "source": source or "unknown",
                "confidence": round(confidence, 3),
                "position": [round(float(point[0]), 4), round(float(point[1]), 4)],
                "position_type": "estimated_camera_geometry",
                "first_seen": round(float(now), 2),
                "last_seen": round(float(now), 2),
                "observations": 1,
                "uncertainty_m": uncertainty,
            }
            self._next_inventory_id += 1
            self.inventory.append(record)
            return record

        alpha = self.smooth_alpha
        existing["position"] = [
            round(float((1 - alpha) * existing["position"][0] + alpha * point[0]), 4),
            round(float((1 - alpha) * existing["position"][1] + alpha * point[1]), 4),
        ]
        existing["confidence"] = round(max(existing["confidence"], confidence), 3)
        if source:
            existing["source"] = source
        existing["last_seen"] = round(float(now), 2)
        existing["observations"] += 1
        existing["uncertainty_m"] = min(existing["uncertainty_m"], uncertainty)
        return existing

    def get_inventory(self):
        return [dict(item) for item in self.inventory]

    def reset_inventory(self):
        self.inventory.clear()
        self._next_inventory_id = 1

    def observe(self, detection, world_position, now: float) -> TargetUpdate:
        name = str(detection["class_name"]).lower()
        source = str(detection.get("source", ""))
        point = np.asarray(world_position, dtype=float)
        self._update_inventory(detection, point, now, source)
        uncertainty = self._estimate_uncertainty(float(detection["distance"]), source)
        candidates = [
            item for item in self.sightings
            if item.class_name.lower() == name and now - item.last_seen <= 3.0
            and np.hypot(item.x - point[0], item.y - point[1]) <= self.association_radius
        ]
        previous = min(
            candidates,
            key=lambda item: np.hypot(item.x - point[0], item.y - point[1]),
            default=None,
        )
        if previous is None:
            item = Sighting(
                class_name=name, x=float(point[0]), y=float(point[1]),
                distance=float(detection["distance"]),
                target_id=f"target-{self._next_id}",
                confidence=float(detection.get("confidence", 0.0)),
                bbox=tuple(detection["bbox"]) if detection.get("bbox") else None,
                bearing=float(detection["angle"]), last_seen=float(now),
                source=source, first_seen=float(now), observations=1,
                uncertainty=uncertainty,
            )
            self._next_id += 1
            self.sightings.append(item)
            return TargetUpdate(item, True, float("inf"))

        old = np.array([previous.x, previous.y], dtype=float)
        moved = float(np.linalg.norm(point - old))
        alpha = self.smooth_alpha
        previous.x = float((1 - alpha) * old[0] + alpha * point[0])
        previous.y = float((1 - alpha) * old[1] + alpha * point[1])
        previous.distance = float((1 - alpha) * previous.distance + alpha * detection["distance"])
        previous.confidence = float(detection.get("confidence", previous.confidence))
        previous.bbox = tuple(detection["bbox"]) if detection.get("bbox") else previous.bbox
        previous.bearing = float(detection["angle"])
        previous.last_seen = float(now)
        if source:
            previous.source = source
        previous.observations += 1
        previous.uncertainty = uncertainty
        return TargetUpdate(previous, False, moved)

    def get(self, target_id: Optional[str]):
        if target_id is None:
            return None
        return next((item for item in self.sightings if item.target_id == target_id), None)
