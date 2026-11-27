import math
import uuid

from autoware_perception_msgs.msg import (
    DetectedObject,
    DetectedObjectKinematics,
    DetectedObjects,
    ObjectClassification,
    PredictedObject,
    PredictedObjects,
    PredictedPath,
    Shape,
)
from geometry_msgs.msg import Pose

FRAME_ID = "map"

PREDICTION_HORIZON_S = 5.0
PREDICTION_STEP_S = 0.5
POSE_COVARIANCE_DIAGONAL = (1.0, 1.0, 0.5, 0.1, 0.1, 0.1)
TWIST_COVARIANCE_DIAGONAL = (0.5, 0.5, 0.1, 0.1, 0.1, 0.1)

CLASS_OF_LABEL = {
    "CAR": ObjectClassification.CAR,
    "TRUCK": ObjectClassification.TRUCK,
    "PEDESTRIAN": ObjectClassification.PEDESTRIAN,
}


class UnknownLabelError(ValueError):
    pass


def row_to_record(column_names: list[str], values: list) -> dict:
    return dict(zip(column_names, values))


def classification_of(label: str) -> ObjectClassification:
    try:
        return ObjectClassification(label=CLASS_OF_LABEL[label], probability=1.0)
    except KeyError:
        raise UnknownLabelError(f"unknown object label: {label!r}") from None


def check_labels(record: dict) -> None:
    for obj in record["OBJECTS"]:
        classification_of(obj["LABEL"])


def object_to_detected_object(obj: dict) -> DetectedObject:
    detected = DetectedObject()
    detected.existence_probability = 1.0
    detected.classification = [classification_of(obj["LABEL"])]

    kinematics = detected.kinematics
    pose = kinematics.pose_with_covariance.pose
    position = obj["POSITION"]
    pose.position.x = position["X"]
    pose.position.y = position["Y"]
    pose.position.z = position["Z"]
    orientation = obj["ORIENTATION"]
    pose.orientation.x = orientation["X"]
    pose.orientation.y = orientation["Y"]
    pose.orientation.z = orientation["Z"]
    pose.orientation.w = orientation["W"]
    kinematics.has_position_covariance = False
    kinematics.orientation_availability = DetectedObjectKinematics.AVAILABLE
    kinematics.twist_with_covariance.twist.linear.x = obj["SPEED"]
    kinematics.has_twist = True
    kinematics.has_twist_covariance = False

    detected.shape.type = Shape.BOUNDING_BOX
    dimensions = obj["DIMENSIONS"]
    detected.shape.dimensions.x = dimensions["X"]
    detected.shape.dimensions.y = dimensions["Y"]
    detected.shape.dimensions.z = dimensions["Z"]
    return detected


def object_uuid(obj: dict) -> bytes:
    return uuid.uuid5(uuid.NAMESPACE_DNS, str(obj["ID"])).bytes


def object_to_predicted_object(obj: dict) -> PredictedObject:
    predicted = PredictedObject()
    predicted.object_id.uuid = list(object_uuid(obj))
    predicted.existence_probability = 1.0
    predicted.classification = [classification_of(obj["LABEL"])]

    kinematics = predicted.kinematics
    pose = kinematics.initial_pose_with_covariance.pose
    position = obj["POSITION"]
    pose.position.x = position["X"]
    pose.position.y = position["Y"]
    pose.position.z = position["Z"]
    orientation = obj["ORIENTATION"]
    pose.orientation.x = orientation["X"]
    pose.orientation.y = orientation["Y"]
    pose.orientation.z = orientation["Z"]
    pose.orientation.w = orientation["W"]
    twist = kinematics.initial_twist_with_covariance.twist
    twist.linear.x = obj["SPEED"]
    kinematics.initial_acceleration_with_covariance.accel.linear.x = obj["ACCELERATION"]
    for i, value in enumerate(POSE_COVARIANCE_DIAGONAL):
        kinematics.initial_pose_with_covariance.covariance[i * 7] = value
    for i, value in enumerate(TWIST_COVARIANCE_DIAGONAL):
        kinematics.initial_twist_with_covariance.covariance[i * 7] = value
    kinematics.predicted_paths = [constant_velocity_path(pose, twist.linear.x, twist.linear.y)]

    predicted.shape.type = Shape.BOUNDING_BOX
    dimensions = obj["DIMENSIONS"]
    predicted.shape.dimensions.x = dimensions["X"]
    predicted.shape.dimensions.y = dimensions["Y"]
    predicted.shape.dimensions.z = dimensions["Z"]
    return predicted


def constant_velocity_path(pose, v_forward: float, v_left: float) -> PredictedPath:
    q = pose.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    path = PredictedPath()
    path.confidence = 1.0
    path.time_step.sec = int(PREDICTION_STEP_S)
    path.time_step.nanosec = round((PREDICTION_STEP_S % 1.0) * 1e9)
    n_points = round(PREDICTION_HORIZON_S / PREDICTION_STEP_S) + 1
    for k in range(n_points):
        t = k * PREDICTION_STEP_S
        waypoint = Pose()
        waypoint.position.x = pose.position.x + (v_forward * cos_yaw - v_left * sin_yaw) * t
        waypoint.position.y = pose.position.y + (v_forward * sin_yaw + v_left * cos_yaw) * t
        waypoint.position.z = pose.position.z
        waypoint.orientation = pose.orientation
        path.path.append(waypoint)
    return path


def record_to_predicted_objects(record: dict) -> PredictedObjects:
    message = PredictedObjects()
    message.header.frame_id = FRAME_ID
    message.header.stamp.sec = record["SIM_TIME"]["SEC"]
    message.header.stamp.nanosec = record["SIM_TIME"]["NANOSEC"]
    message.objects = [object_to_predicted_object(obj) for obj in record["OBJECTS"]]
    return message


def record_to_detected_objects(record: dict) -> DetectedObjects:
    message = DetectedObjects()
    message.header.frame_id = FRAME_ID
    message.header.stamp.sec = record["SIM_TIME"]["SEC"]
    message.header.stamp.nanosec = record["SIM_TIME"]["NANOSEC"]
    message.objects = [object_to_detected_object(obj) for obj in record["OBJECTS"]]
    return message


def split_by_range(objects: list[dict], centers: list[tuple[float, float]]) -> list[list[dict]]:
    parts: list[list[dict]] = [[] for _ in centers]
    for obj in objects:
        position = obj["POSITION"]
        nearest = min(range(len(centers)),
                      key=lambda i: (position["X"] - centers[i][0]) ** 2 + (position["Y"] - centers[i][1]) ** 2)
        parts[nearest].append(obj)
    return parts
