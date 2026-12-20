"""APF waypoint follower for the e-puck differential drive."""

from collections import deque
from typing import Tuple

import numpy as np

from deliberative_layer import PathTraversalCompleted
from logger import Logger


class APFController:
    # e-puck dimensions (wheel angular speed is the Webots motor command unit).
    WHEEL_RADIUS = 0.0205
    AXLE_LENGTH = 0.052
    MAX_WHEEL_SPEED = 6.2
    MAX_LINEAR_SPEED = 0.075
    MAX_ANGULAR_SPEED = 2.0
    ALIGNMENT_ANGLE = 0.42

    def __init__(
        self,
        robot,
        deliberative_layer,
        *,
        distance_to_goal_threshold: float = 0.025,
        stuck_window: int = 120,
        stuck_distance: float = 0.015,
    ) -> None:
        self.__robot = robot
        self.__distance_threshold = distance_to_goal_threshold
        self.__deliberative_layer = deliberative_layer
        self.__destination = None
        self.__waypoint_index = -1
        self.__stuck_window = stuck_window
        self.__stuck_distance = stuck_distance
        self.__progress = deque(maxlen=stuck_window)
        self.__stuck = False
        self.debug_state = {}

    def reset(self) -> None:
        self.__destination = None
        self.__waypoint_index = -1
        self.__progress.clear()
        self.__stuck = False
        self.debug_state = {}

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    def _advance_to_unreached_waypoint(self, position):
        """Skip all route samples already inside the reached tolerance."""
        while True:
            if self.__destination is None:
                self.__destination = self.__deliberative_layer.get_next_waypoint()
                self.__waypoint_index += 1
            delta = self.__destination.to_numpy() - position
            distance = float(np.linalg.norm(delta))
            if distance > self.__distance_threshold:
                return delta, distance
            Logger.info(
                f"Waypoint {self.__waypoint_index} {self.__destination} reached "
                f"within {distance:.3f} m."
            )
            self.__destination = None

    def _repulsive_force(self) -> np.ndarray:
        readings = np.asarray(self.__robot.get_distances(), dtype=float)
        # Sensor lookup is inverse range: 0 is contact and 1000 is clear.
        proximity = np.clip(1.0 - readings / self.__robot.MAX_DISTANCE_SENSOR_VALUE, 0, 1)
        magnitudes = 7.0 * proximity**2
        angles = self.__robot.get_sensors_angles()
        vectors = np.column_stack((np.cos(angles), np.sin(angles)))
        return -np.sum(vectors * magnitudes[:, None], axis=0)

    def _wheel_speeds(self, linear: float, angular: float) -> Tuple[float, float]:
        left_linear = linear - angular * self.AXLE_LENGTH / 2.0
        right_linear = linear + angular * self.AXLE_LENGTH / 2.0
        left = left_linear / self.WHEEL_RADIUS
        right = right_linear / self.WHEEL_RADIUS
        return tuple(
            float(np.clip(value, -self.MAX_WHEEL_SPEED, self.MAX_WHEEL_SPEED))
            for value in (left, right)
        )

    def _update_stuck(self, position, distance, heading_error, linear):
        self.__progress.append((np.asarray(position, dtype=float).copy(), distance))
        if len(self.__progress) < self.__stuck_window:
            return
        start_pos, start_distance = self.__progress[0]
        moved = float(np.linalg.norm(np.asarray(position) - start_pos))
        progressed = start_distance - distance
        # Large heading corrections are intentional in-place alignment. Only
        # flag stuck when forward motion was requested and alignment was good.
        if (
            abs(heading_error) <= self.ALIGNMENT_ANGLE
            # Include slow final-approach commands. Their deliberate speed cap
            # is 0.025 m/s, so a strict >0.025 check made that mode invisible
            # to stuck detection.
            and linear > 0.005
            and moved < self.__stuck_distance
            and progressed < self.__stuck_distance / 2
        ):
            self.__stuck = True

    @property
    def stuck(self) -> bool:
        return self.__stuck

    def acknowledge_stuck(self) -> None:
        self.__stuck = False
        self.__progress.clear()

    @property
    def current_waypoint(self):
        return self.__destination

    @property
    def current_waypoint_index(self):
        return self.__waypoint_index

    def compute_motors_speed(self, *, final_approach: bool = False) -> Tuple[float, float]:
        position = self.__robot.get_current_position()
        try:
            delta, distance = self._advance_to_unreached_waypoint(position)
        except PathTraversalCompleted:
            self.debug_state = {"goal_reached": True, "position": position.tolist()}
            return 0.0, 0.0

        attractive = 5.0 * delta / max(distance, 1e-9)
        repulsive = self._repulsive_force()
        total = attractive + repulsive
        if float(np.linalg.norm(total)) < 0.2:
            # Resolve a near-perfect APF cancellation without dropping obstacle
            # forces: bias a little toward the goal and let the stuck monitor
            # request a bounded recovery if this still cannot make progress.
            total = attractive * 0.25 + repulsive
        target_heading = float(np.arctan2(total[1], total[0]))
        heading_error = self._wrap_angle(target_heading - float(self.__robot.get_current_angle()))

        alignment_angle = 0.22 if final_approach else self.ALIGNMENT_ANGLE
        if abs(heading_error) > alignment_angle:
            linear = 0.0
            angular = float(np.clip(2.0 * heading_error,
                                    -self.MAX_ANGULAR_SPEED, self.MAX_ANGULAR_SPEED))
        else:
            front = float(self.__robot.get_front_distance())
            front_proximity = np.clip(1.0 - front / self.__robot.MAX_DISTANCE_SENSOR_VALUE, 0, 1)
            obstacle_scale = float(np.clip(1.0 - 0.9 * front_proximity, 0.18, 1.0))
            speed_limit = 0.025 if final_approach else self.MAX_LINEAR_SPEED
            linear = min(speed_limit, 0.8 * distance) * obstacle_scale
            linear *= max(0.35, float(np.cos(heading_error)))
            angular = float(np.clip(2.0 * heading_error,
                                    -self.MAX_ANGULAR_SPEED, self.MAX_ANGULAR_SPEED))

        self._update_stuck(position, distance, heading_error, linear)
        left, right = self._wheel_speeds(linear, angular)
        self.debug_state = {
            "goal_reached": False,
            "position": [float(position[0]), float(position[1])],
            "heading": float(self.__robot.get_current_angle()),
            "waypoint_index": self.__waypoint_index,
            "waypoint": [self.__destination.x, self.__destination.y],
            "distance": distance,
            "heading_error": heading_error,
            "attractive": attractive.tolist(),
            "repulsive": repulsive.tolist(),
            "linear_velocity": linear,
            "angular_velocity": angular,
            "left_wheel_speed": left,
            "right_wheel_speed": right,
            "stuck": self.__stuck,
            "navigation_mode": "FINAL_APPROACH" if final_approach else "PATH_FOLLOWING",
        }
        return left, right
