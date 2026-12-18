from typing import Literal
import os
import numpy as np
import cv2
import random
import torch


# -------------------------------------
# Functions for object recognition
# -------------------------------------
def read_image(path):
    img = cv2.imread(path)
    if img is None:
        print("Image not found")
        return None
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_gray


def SIFT(img):
    # siftDetector= cv2.SIFT_create(nfeatures=100, nOctaveLayers=4, contrastThreshold=0.04, edgeThreshold=1, sigma=1.6)
    siftDetector = cv2.SIFT_create()
    kp, des = siftDetector.detectAndCompute(img, None)
    return kp, des


def homography(pairs):
    rows = []
    for i in range(pairs.shape[0]):
        p1 = np.append(pairs[i][0:2], 1)
        p2 = np.append(pairs[i][2:4], 1)
        row1 = [
            0,
            0,
            0,
            p1[0],
            p1[1],
            p1[2],
            -p2[1] * p1[0],
            -p2[1] * p1[1],
            -p2[1] * p1[2],
        ]
        row2 = [
            p1[0],
            p1[1],
            p1[2],
            0,
            0,
            0,
            -p2[0] * p1[0],
            -p2[0] * p1[1],
            -p2[0] * p1[2],
        ]
        rows.append(row1)
        rows.append(row2)
    rows = np.array(rows)
    U, s, V = np.linalg.svd(rows)
    H = V[-1].reshape(3, 3)
    H = H / H[2, 2]  # standardize to let w*H[2,2] = 1
    return H


def random_point(matches, k=4):
    idx = random.sample(range(len(matches)), k)
    point = [matches[i] for i in idx]
    return np.array(point)


def get_error(points, H):
    num_points = len(points)
    all_p1 = np.concatenate((points[:, 0:2], np.ones((num_points, 1))), axis=1)
    all_p2 = points[:, 2:4]
    estimate_p2 = np.zeros((num_points, 2))
    for i in range(num_points):
        temp = np.dot(H, all_p1[i])
        estimate_p2[i] = (temp / temp[2])[0:2]
    errors = np.linalg.norm(all_p2 - estimate_p2, axis=1) ** 2
    return errors


def ransac(matches, threshold, iters):
    best_inliers = None
    best_H = None
    num_best_inliers = 0
    for i in range(iters):
        points = random_point(matches)
        H = homography(points)
        #  avoid dividing by zero
        if np.linalg.matrix_rank(H) < 3:
            continue
        errors = get_error(matches, H)
        idx = np.where(errors < threshold)[0]
        inliers = matches[idx]
        num_inliers = len(inliers)
        if num_inliers > num_best_inliers:
            best_inliers = inliers.copy()
            num_best_inliers = num_inliers
            best_H = H.copy()
    return best_inliers, best_H


def find_position(H, image_left, image_right):
    if H is None:
        return None, None, None, None
    h, w = image_left.shape
    corners = np.array([[0, 0, 1], [0, h, 1], [w, 0, 1], [w, h, 1]])
    corners = np.dot(H, corners.T).T
    corners = corners / corners[:, 2].reshape(-1, 1)
    x_min, y_min = np.min(corners[:, 0]), np.min(corners[:, 1])
    x_max, y_max = np.max(corners[:, 0]), np.max(corners[:, 1])
    return x_min, y_min, x_max, y_max


def extract_webots_can_detections(recognition_objects, frame_width, fov):
    """Convert Webots labels for its Can PROTO into camera detections."""
    expected = np.array([2.0 / 3.0, 0.0, 0.0])
    focal_px = frame_width / (2 * np.tan(fov / 2))
    detections = []
    for obj in recognition_objects:
        colors = np.asarray(obj.get("colors", ()), dtype=float).reshape(-1, 3)
        if not any(np.allclose(color, expected, atol=0.002) for color in colors):
            continue
        center_x, _center_y = obj["position_on_image"]
        bbox_width, bbox_height = obj["size_on_image"]
        if bbox_width <= 0:
            continue
        x_min = center_x - bbox_width / 2
        x_max = center_x + bbox_width / 2
        angle = float(np.arctan((center_x - frame_width / 2) / focal_px))
        optical_depth = focal_px * 0.0635 / bbox_width
        detections.append({
            "class_name": "soda_can",
            "confidence": 1.0,
            "bbox": (float(x_min), 0.0, float(x_max), float(bbox_height)),
            "distance": float(optical_depth / max(np.cos(angle), 1e-6)),
            "angle": angle,
            "source": "Webots camera recognition",
        })
    return detections


# -------------------------------------
# End of functions for object recognition
# -------------------------------------


# -------------------------------------
# ObjectRecognizer class
# -------------------------------------
class ObjectRecognizer:
    def __init__(self, robot) -> None:
        self.__robot = robot
        self.__fov = robot.getFov()  # in radian
        self.__target_image_gray = read_image("sift_reference_target.png")
        self.__kp_target, self.__des_target = SIFT(self.__target_image_gray)
        self.__k = 4
        weights = os.environ.get("ROVER_YOLO_WEIGHTS")
        if weights:
            if not os.path.isfile(weights):
                raise FileNotFoundError(f"ROVER_YOLO_WEIGHTS does not exist: {weights}")
            self.yolo_model = torch.hub.load(
                "ultralytics/yolov5", "custom", path=weights,
                force_reload=False, verbose=False,
            ).to("cpu")
            self.detector_source = f"custom weights: {weights}"
        else:
            self.yolo_model = torch.hub.load(
                "ultralytics/yolov5", "yolov5s", pretrained=True,
                force_reload=False, verbose=False,
            ).to("cpu")
            self.detector_source = "YOLOv5s COCO pretrained"
        names = self.yolo_model.names
        self.class_names = set(
            str(name).lower() for name in (names.values() if isinstance(names, dict) else names)
        )
        self.simulation_can_recognition = bool(robot.has_can_recognition())
        if self.simulation_can_recognition and "soda_can" not in self.class_names:
            self.detector_source += " + Webots camera recognition (simulation cans)"

    def supports_class(self, class_name: str) -> bool:
        return class_name.lower() in self.class_names or (
            class_name.lower() == "soda_can" and self.simulation_can_recognition
        )

    def compute_distance_and_angle(self, bbox, scene_image, object_width_m=0.066):
        """Estimate radial distance and camera-right bearing from pinhole geometry."""
        if bbox is None:
            return None, None
        x_min, _y_min, x_max, _y_max = bbox
        bbox_width = x_max - x_min
        if bbox_width <= 0:
            return None, None
        width = scene_image.shape[1]
        focal_px = width / (2 * np.tan(self.__fov / 2))
        optical_depth = focal_px * object_width_m / bbox_width
        center_x = (x_min + x_max) / 2
        bearing = float(np.arctan((center_x - width / 2) / focal_px))
        return float(optical_depth / max(np.cos(bearing), 1e-6)), bearing

    def detect_objects(
        self, scene_image: np.ndarray, *, model: Literal["YOLO", "SIFT"]
    ) -> np.ndarray:
        if model == "YOLO":
            return self.__detect_objects_yolo(scene_image)
        elif model == "SIFT":
            if self.__target_image_gray is None:
                return None
            return self.__detect_objects_sift(scene_image)
        else:
            raise ValueError("Invalid object detection algorithm")

    def __detect_objects_sift(self, scene_image: np.ndarray) -> np.ndarray:
        """Detects target objects in the image and returns the coordinates of the object(s) if any."""
        if scene_image is None:
            raise ValueError("Image not found")
        scene_image = cv2.cvtColor(scene_image, cv2.COLOR_RGB2GRAY)
        kp_scene, des_scene = SIFT(scene_image)
        if des_scene is None:
            return None
        kp_target, des_target = self.__kp_target, np.float32(self.__des_target)
        des_scene = np.float32(des_scene)

        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des_target, des_scene, k=2)  # find the best two matches
        if len(matches) < 2:
            return None
        good = []
        for match in matches:
            if len(match) < 2:
                continue
            m, n = match
            if m.distance < 0.49 * n.distance:
                good.append(m)
        good = np.array(good)
        if len(good) < self.__k:
            return None
        matches_param = np.array(
            [
                [
                    kp_target[m.queryIdx].pt[0],
                    kp_target[m.queryIdx].pt[1],
                    kp_scene[m.trainIdx].pt[0],
                    kp_scene[m.trainIdx].pt[1],
                ]
                for m in good
            ]
        )
        _, best_H = ransac(matches_param, 10, 1000)
        x_min, y_min, x_max, y_max = find_position(
            best_H, self.__target_image_gray, scene_image
        )
        if x_max and x_min and (x_max - x_min) < 0.01:
            return None
        distance, angle = self.compute_distance_and_angle(
            (x_min, y_min, x_max, y_max), scene_image, object_width_m=0.0635
        )
        if distance is None:
            return None
        cv2.imwrite("test.png", scene_image)  # save the image for debugging
        return [
            {
                "class_name": "reference-target",
                "distance": float(distance),
                "angle": float(angle),
            }
        ]

    def __detect_objects_yolo(self, scene_image: np.ndarray) -> np.ndarray:
        """Detects target objects in the image and returns the coordinates of the object(s) if any."""
        if scene_image is None:
            return None
        scene_image = cv2.cvtColor(scene_image, cv2.COLOR_RGB2BGR)
        results = self.yolo_model(scene_image)
        detections = []
        for row in results.xyxy[0]:
            bbox = tuple(float(row[i]) for i in range(4))
            confidence = float(row[4])
            class_name = str(results.names[int(row[5])]).lower()
            object_width = 0.066 if class_name == "soda_can" else 0.075
            distance, angle = self.compute_distance_and_angle(bbox, scene_image, object_width)
            if distance is None:
                continue
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": bbox,
                    "distance": float(distance),
                    "angle": float(angle),
                    "source": self.detector_source,
                }
            )
        if self.simulation_can_recognition and "soda_can" not in self.class_names:
            detections.extend(extract_webots_can_detections(
                self.__robot.get_can_recognition_objects(), scene_image.shape[1], self.__fov
            ))
        return detections or None

    def __map(self, x, in_min, in_max, out_min, out_max):
        return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min
