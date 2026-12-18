import numpy as np


class SensorFusion:
    """
    Combines the e-puck distance sensors with camera/YOLO information.

    The e-puck has 8 distance sensors:
        ds0, ds7 -> front
        ds1/ds2/ds3 -> front-right/right/rear-right
        ds6/ds5/ds4 -> front-left/left/rear-left
    """

    def __init__(self, robot, sensor_max=1000.0):
        self.robot = robot
        self.sensor_max = sensor_max

    def get_sensor_data(self):
        values = self.robot.get_distances()

        # Group sensors according to their orientation.
        # project_world.wbt maps 0 m -> sensor value 0 and 0.05 m -> 1000.
        # Lower values therefore mean closer obstacles; use the minimum of the
        # two forward sensors to represent the nearest reading.
        front = float(np.min(values[[0, 7]]))
        # In project_world.wbt, positive sensor yaw is counter-clockwise
        # (robot-left) in the arena x/y plane. Therefore ds1/ds2/ds3 are on
        # the robot's right and ds6/ds5/ds4 are on its left.
        front_left = float(values[6])
        front_right = float(values[1])
        left = float(values[5])
        right = float(values[2])
        rear_left = float(values[4])
        rear_right = float(values[3])

        return {
            "front": front,
            "front_left": front_left,
            "front_right": front_right,
            "left": left,
            "right": right,
            "rear_left": rear_left,
            "rear_right": rear_right,
            "raw": values,
        }

    def get_risk(self, value):
        """
        Convert this world's inverse-range lookup values into risk levels.

        The configured sensor table maps a reading near zero to contact and
        1000 to 5 cm or farther, so smaller values indicate more risk.
        """
        if value <= 200:
            return "HIGH"
        elif value <= 600:
            return "MEDIUM"
        else:
            return "LOW"

    def analyze(self):
        data = self.get_sensor_data()

        return {
            "data": data,
            "front_risk": self.get_risk(data["front"]),
            "left_risk": self.get_risk(data["left"]),
            "right_risk": self.get_risk(data["right"]),
        }
