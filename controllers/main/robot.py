from controller import Supervisor
from controller import Keyboard
import numpy as np


class Robot(Supervisor):
    MAX_SPEED = 6.2
    # Local sensor orientations copied from the DistanceSensor `rotation`
    # fields on this project's e-puck in worlds/project_world.wbt. Positive
    # angles rotate counter-clockwise in the arena x/y plane.
    RELATIVE_ANGLES_OF_DISTANCE_SENSORS = np.array(
        [
            -0.26079969,
            -0.78440031,
            -1.56979969,
            -2.66000000,
            2.62318531,
            1.57079561,
            0.78540031,
            0.26180031,
        ]
    )

    def __init__(self, max_distance_sensor_value=1000) -> None:
        super().__init__()

        self.MAX_DISTANCE_SENSOR_VALUE = max_distance_sensor_value

        self.__time_step = int(self.getBasicTimeStep())

        self.__pen = self.getDevice("pen")

        self.__keyboard = self.getKeyboard()
        self.__keyboard.enable(self.__time_step)

        self.__gps = self.getDevice("gps")
        self.__gps.enable(self.__time_step)

        self.__imu = self.getDevice("IMU")
        self.__imu.enable(self.__time_step)

        self.__camera = self.getDevice("camera")
        self.__camera.enable(self.__time_step)

        # Webots Camera recognition is an optional simulator-side label source.
        # The project world exposes it on a second camera for Can PROTO objects.
        self.__can_camera = self.getDevice("can recognition camera")
        self.__can_recognition_enabled = False
        if self.__can_camera is not None and self.__can_camera.hasRecognition():
            self.__can_camera.enable(self.__time_step)
            self.__can_camera.recognitionEnable(self.__time_step)
            self.__can_recognition_enabled = True

        self.__display = self.getDevice("display")

        self.__distance_sensors = [self.getDevice(f"ds{i}") for i in range(8)]
        for ds in self.__distance_sensors:
            ds.enable(self.__time_step)

        self.__left_motor = self.getDevice("left wheel motor")
        self.__right_motor = self.getDevice("right wheel motor")
        for motor in [self.__left_motor, self.__right_motor]:
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)

    def get_current_position(self) -> np.ndarray:
        """Returns the (x, y) position of the robot from the GPS device."""
        return np.array(self.__gps.getValues())[:2]

    def get_camera_image(self):
        """Returns RGB channels of the image from the camera."""
        img = self.__camera.getImageArray()  # returns RGBA image
        return np.array(img, dtype=np.uint8)[
            :, :, :3
        ]  # remove alpha channel and return image

    def has_can_recognition(self) -> bool:
        return self.__can_recognition_enabled

    def get_can_recognition_objects(self):
        """Copy visible recognition metadata before the next Webots step."""
        if not self.__can_recognition_enabled:
            return []
        count = int(self.__can_camera.getRecognitionNumberOfObjects())
        if count <= 0:
            # Avoid asking the native binding to wrap a null object-array pointer.
            return []
        objects = self.__can_camera.getRecognitionObjects()
        if objects is None:
            return []
        copied = []
        for obj in objects[:count]:
            num_colors = int(obj.getNumberOfColors()) if hasattr(obj, "getNumberOfColors") else 0
            colors_ptr = obj.getColors()
            if colors_ptr is not None and num_colors > 0:
                colors = tuple(float(colors_ptr[i]) for i in range(3 * num_colors))
            elif colors_ptr is not None and not hasattr(obj, "getNumberOfColors"):
                colors = tuple(float(value) for value in colors_ptr)
            else:
                colors = ()
            copied.append({
                "colors": colors,
                "position_on_image": tuple(int(value) for value in obj.getPositionOnImage()),
                "size_on_image": tuple(int(value) for value in obj.getSizeOnImage()),
                "position": tuple(float(value) for value in obj.getPosition()),
            })
        return copied

    def get_current_angle(self) -> np.float64:
        """Returns the yaw angle of the robot in radians"""
        _, _, yaw = self.__imu.getRollPitchYaw()
        return np.float64(yaw)

    def get_sensors_angles(self) -> np.ndarray:
        return self.get_current_angle() + Robot.RELATIVE_ANGLES_OF_DISTANCE_SENSORS

    def get_distances(self) -> np.ndarray:
        """Returns the a list of distances returned by the distance sensors."""
        return np.array([ds.getValue() for ds in self.__distance_sensors])

    def get_front_distance(self) -> float:
        """Returns the distance of the obstacles in front of the robot."""
        return min(self.get_distances()[[0, 7]])

    def set_motors_speeds(self, left_speed: float, right_speed: float) -> None:
        # Webots rotational motor limits; clamp at the robot boundary as a
        # final guard even if another controller produces an oversized value.
        left_speed = float(np.clip(left_speed, -self.MAX_SPEED, self.MAX_SPEED))
        right_speed = float(np.clip(right_speed, -self.MAX_SPEED, self.MAX_SPEED))
        self.__left_motor.setVelocity(left_speed)
        self.__right_motor.setVelocity(right_speed)

    def simulator_step(self) -> int:
        """Runs a single step in the simulator."""
        return self.step(self.__time_step)

    def getKey(self):
        return self.__keyboard.getKey()

    def saveDisplay(self, filename: str):
        self.__display.imageSave(None, filename)

    def getFov(self):
        return self.__camera.getFov()

    def point_from_detection(self, distance: float, angle: float) -> np.ndarray:
        """Map camera-relative range and bearing into the Webots ground plane.

        Webots e-puck camera is mounted 3 cm ahead of the GPS/robot origin with
        zero yaw offset in the stock PROTO. ``angle`` is positive to image-right.
        """
        x, y = self.get_current_position()
        yaw = float(self.get_current_angle())
        camera_x = x + 0.03 * np.cos(yaw)
        camera_y = y + 0.03 * np.sin(yaw)
        bearing = yaw - float(angle)
        return np.array(
            [
                camera_x + float(distance) * np.cos(bearing),
                camera_y + float(distance) * np.sin(bearing),
            ]
        )
