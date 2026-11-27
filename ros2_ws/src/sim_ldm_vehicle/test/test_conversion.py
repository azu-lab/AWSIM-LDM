import math
import uuid

import pytest
from autoware_perception_msgs.msg import DetectedObjectKinematics, ObjectClassification, Shape

from sim_ldm_vehicle.conversion import (
    UnknownLabelError,
    object_to_predicted_object,
    record_to_detected_objects,
    record_to_predicted_objects,
    row_to_record,
    object_to_detected_object,
    split_by_range,
)

COLUMN_NAMES = ["SEQ", "SIM_TIME", "T_EXTRACT_START_US", "T_EXTRACT_END_US", "T_LDM_RECV_US", "T_KSQL_MS", "OBJECTS"]


def vehicle(label="CAR", **overrides):
    value = {
        "ID": 17,
        "LABEL": label,
        "POSITION": {"X": 81645.2, "Y": 50421.9, "Z": 41.3},
        "ORIENTATION": {"X": 0.0, "Y": 0.0, "Z": 0.38, "W": 0.925},
        "SPEED": 8.3,
        "ACCELERATION": 0.4,
        "DIMENSIONS": {"X": 4.5, "Y": 1.8, "Z": 1.5},
        "TURN_SIGNAL": "LEFT",
        "BRAKE_LIGHT": False,
    }
    value.update(overrides)
    return value


def row(objects, sec=105, nanosec=250_000_000, seq=1234):
    return [seq, {"SEC": sec, "NANOSEC": nanosec}, 1792412345678901, 1792412345679321, 1792412345679500,
            1792412345681, objects]


def test_row_to_record_pairs_each_column_name_with_its_value():
    record = row_to_record(COLUMN_NAMES, row([]))
    assert record["SEQ"] == 1234
    assert record["SIM_TIME"] == {"SEC": 105, "NANOSEC": 250_000_000}
    assert record["OBJECTS"] == []


def test_message_stamp_is_the_sim_time_of_extraction_and_frame_is_map():
    message = record_to_detected_objects(row_to_record(COLUMN_NAMES, row([vehicle()], sec=105, nanosec=250_000_000)))
    assert (message.header.stamp.sec, message.header.stamp.nanosec) == (105, 250_000_000)
    assert message.header.frame_id == "map"


def test_every_vehicle_of_the_row_becomes_one_object_in_the_same_order():
    vehicles = [vehicle(POSITION={"X": float(i), "Y": 0.0, "Z": 0.0}) for i in range(160)]
    message = record_to_detected_objects(row_to_record(COLUMN_NAMES, row(vehicles)))
    assert [o.kinematics.pose_with_covariance.pose.position.x for o in message.objects] == [float(i) for i in range(160)]


def test_row_without_vehicles_gives_a_message_with_no_objects():
    assert record_to_detected_objects(row_to_record(COLUMN_NAMES, row([]))).objects == []


def test_position_and_orientation_are_copied_in_map_coordinates():
    pose = object_to_detected_object(vehicle()).kinematics.pose_with_covariance.pose
    assert (pose.position.x, pose.position.y, pose.position.z) == (81645.2, 50421.9, 41.3)
    assert (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w) == (0.0, 0.0, 0.38, 0.925)


def test_orientation_is_marked_as_fully_available_without_position_covariance():
    kinematics = object_to_detected_object(vehicle()).kinematics
    assert kinematics.orientation_availability == DetectedObjectKinematics.AVAILABLE
    assert kinematics.has_position_covariance is False


def test_speed_becomes_forward_velocity_in_the_object_frame():
    kinematics = object_to_detected_object(vehicle(SPEED=8.3)).kinematics
    twist = kinematics.twist_with_covariance.twist
    assert (twist.linear.x, twist.linear.y, twist.linear.z) == (8.3, 0.0, 0.0)
    assert kinematics.has_twist is True
    assert kinematics.has_twist_covariance is False


def test_shape_is_a_bounding_box_with_length_width_height_of_the_vehicle():
    shape = object_to_detected_object(vehicle()).shape
    assert shape.type == Shape.BOUNDING_BOX
    assert (shape.dimensions.x, shape.dimensions.y, shape.dimensions.z) == (4.5, 1.8, 1.5)


@pytest.mark.parametrize("label, expected", [("CAR", ObjectClassification.CAR), ("TRUCK", ObjectClassification.TRUCK),
                                             ("PEDESTRIAN", ObjectClassification.PEDESTRIAN)])
def test_label_becomes_a_single_certain_autoware_class(label, expected):
    detected = object_to_detected_object(vehicle(label=label))
    assert [(c.label, c.probability) for c in detected.classification] == [(expected, 1.0)]
    assert detected.existence_probability == 1.0


@pytest.mark.parametrize("label", ["BUS", "car", ""])
def test_unknown_label_is_rejected_rather_than_sent_as_unknown_class(label):
    with pytest.raises(UnknownLabelError):
        object_to_detected_object(vehicle(label=label))


def at(x, y, **overrides):
    return vehicle(POSITION={"X": float(x), "Y": float(y), "Z": 41.0}, **overrides)


def test_objects_are_split_by_the_nearest_ldm_range_centre_in_the_order_of_the_ranges():
    centres = [(1000.0, 0.0), (1150.0, 0.0), (1400.0, 30.0)]
    objects = [at(1010, 5, ID=1), at(1390, 40, ID=2), at(1140, -20, ID=3), at(1002, 0, ID=4)]
    parts = split_by_range(objects, centres)
    assert [[o["ID"] for o in part] for part in parts] == [[1, 4], [3], [2]]


def test_an_object_just_outside_every_range_still_goes_to_the_nearest_one():
    parts = split_by_range([at(1050.3, 0, ID=9)], [(1000.0, 0.0), (1150.0, 0.0)])
    assert [len(part) for part in parts] == [1, 0]


def heading(yaw_rad):
    return {"X": 0.0, "Y": 0.0, "Z": math.sin(yaw_rad / 2), "W": math.cos(yaw_rad / 2)}


def test_predicted_message_has_every_object_of_the_combined_row_in_order_with_the_extraction_stamp():
    objects = [vehicle(ID=2000000), vehicle(label="PEDESTRIAN", ID=3000000), vehicle(label="TRUCK", ID=1000000)]
    message = record_to_predicted_objects(row_to_record(COLUMN_NAMES, row(objects, sec=105, nanosec=250_000_000)))
    assert (message.header.stamp.sec, message.header.stamp.nanosec, message.header.frame_id) == (105, 250_000_000, "map")
    assert [o.classification[0].label for o in message.objects] == [
        ObjectClassification.CAR, ObjectClassification.PEDESTRIAN, ObjectClassification.TRUCK]


def test_object_id_is_the_dns_uuid5_of_the_ldm_id():
    predicted = object_to_predicted_object(vehicle(ID=2000000))
    assert bytes(predicted.object_id.uuid) == uuid.uuid5(uuid.NAMESPACE_DNS, "2000000").bytes


def test_the_same_ldm_object_keeps_its_id_from_cycle_to_cycle_and_other_objects_get_other_ids():
    first = object_to_predicted_object(vehicle(ID=17, POSITION={"X": 1.0, "Y": 2.0, "Z": 0.0}))
    later = object_to_predicted_object(vehicle(ID=17, POSITION={"X": 9.0, "Y": 2.0, "Z": 0.0}))
    other = object_to_predicted_object(vehicle(ID=18))
    assert bytes(first.object_id.uuid) == bytes(later.object_id.uuid) != bytes(other.object_id.uuid)


def test_predicted_object_is_certain_and_keeps_pose_speed_acceleration_and_box():
    predicted = object_to_predicted_object(vehicle(SPEED=8.3, ACCELERATION=0.4))
    kinematics = predicted.kinematics
    pose = kinematics.initial_pose_with_covariance.pose
    assert predicted.existence_probability == 1.0
    assert [(c.label, c.probability) for c in predicted.classification] == [(ObjectClassification.CAR, 1.0)]
    assert (pose.position.x, pose.position.y, pose.position.z) == (81645.2, 50421.9, 41.3)
    assert (pose.orientation.z, pose.orientation.w) == (0.38, 0.925)
    twist = kinematics.initial_twist_with_covariance.twist
    assert (twist.linear.x, twist.linear.y) == (8.3, 0.0)
    assert kinematics.initial_acceleration_with_covariance.accel.linear.x == 0.4
    assert predicted.shape.type == Shape.BOUNDING_BOX
    assert (predicted.shape.dimensions.x, predicted.shape.dimensions.y, predicted.shape.dimensions.z) == (4.5, 1.8, 1.5)


def test_covariances_are_non_zero_diagonals():
    kinematics = object_to_predicted_object(vehicle()).kinematics
    pose_cov = list(kinematics.initial_pose_with_covariance.covariance)
    twist_cov = list(kinematics.initial_twist_with_covariance.covariance)
    assert [pose_cov[i * 7] for i in range(6)] == [1.0, 1.0, 0.5, 0.1, 0.1, 0.1]
    assert [twist_cov[i * 7] for i in range(6)] == [0.5, 0.5, 0.1, 0.1, 0.1, 0.1]
    assert sum(pose_cov) == pytest.approx(2.8) and sum(twist_cov) == pytest.approx(1.4)


def test_one_certain_constant_velocity_path_of_eleven_points_every_half_second_up_to_five_seconds():
    predicted = object_to_predicted_object(
        vehicle(SPEED=2.0, POSITION={"X": 100.0, "Y": 50.0, "Z": 41.0}, ORIENTATION=heading(math.pi / 2)))
    [path] = predicted.kinematics.predicted_paths
    assert path.confidence == 1.0
    assert (path.time_step.sec, path.time_step.nanosec) == (0, 500_000_000)
    assert len(path.path) == 11
    for k, waypoint in enumerate(path.path):
        assert waypoint.position.x == pytest.approx(100.0)
        assert waypoint.position.y == pytest.approx(50.0 + 2.0 * 0.5 * k)
        assert waypoint.position.z == 41.0
        assert waypoint.orientation.z == pytest.approx(math.sin(math.pi / 4))


def test_a_standing_object_is_predicted_to_stay_where_it_is():
    [path] = object_to_predicted_object(vehicle(SPEED=0.0)).kinematics.predicted_paths
    assert {(w.position.x, w.position.y) for w in path.path} == {(81645.2, 50421.9)}


@pytest.mark.parametrize("label", ["BUS", ""])
def test_unknown_label_is_rejected_for_predicted_objects_too(label):
    with pytest.raises(UnknownLabelError):
        object_to_predicted_object(vehicle(label=label))
