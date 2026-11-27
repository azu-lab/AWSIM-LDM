import pytest
from autoware_perception_msgs.msg import DetectedObject, DetectedObjects, PredictedObject, PredictedObjects
from rclpy.serialization import serialize_message

from sim_ldm_vehicle.cdr import stamp_and_count


@pytest.mark.parametrize("frame_id", ["", "m", "ma", "map", "base_link"])
@pytest.mark.parametrize("n_objects", [0, 1, 160])
def test_stamp_and_count_are_read_from_serialized_detected_objects(frame_id, n_objects):
    message = DetectedObjects()
    message.header.stamp.sec = 105
    message.header.stamp.nanosec = 250_000_000
    message.header.frame_id = frame_id
    message.objects = [DetectedObject() for _ in range(n_objects)]
    assert stamp_and_count(serialize_message(message)) == (105, 250_000_000, n_objects)


def test_same_reading_works_for_serialized_predicted_objects():
    message = PredictedObjects()
    message.header.stamp.sec = 7
    message.header.stamp.nanosec = 1
    message.header.frame_id = "map"
    message.objects = [PredictedObject() for _ in range(3)]
    assert stamp_and_count(serialize_message(message)) == (7, 1, 3)
