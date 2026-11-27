import csv
import json
import math
import sys
import time

import pytest
import rclpy
from autoware_perception_msgs.msg import DetectedObjects, ObjectClassification, PredictedObjects
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from sim_ldm_vehicle import link_protocol as lp
from sim_ldm_vehicle.cdr import stamp_and_count
from sim_ldm_vehicle.fake_ns3 import FakeNs3
from sim_ldm_vehicle.push_query import now_us
from sim_ldm_vehicle.relay import EgoState, RsuRange
from sim_ldm_vehicle.request_unit import RequestUnit, merged_payload, parse_rsu_ranges
from test_conversion import COLUMN_NAMES, at, row, vehicle

TEST_DOMAIN_ID = 231
REPRODUCTION_COLUMNS = ["seq", "t_row_recv_us", "t_publish_us", "t_publish_return_us", "t_ksql_ms",
                        "stamp_sec", "stamp_nanosec", "n_objects"]
RELIABLE = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.VOLATILE)


class FakeQuery:
    column_names = COLUMN_NAMES

    def __init__(self, rows: list[list], period_s: float = 0.0, linger_s: float = 0.0):
        self._lines = [json.dumps(r).encode() for r in rows]
        self._period_s = period_s
        self._linger_s = linger_s

    def lines(self):
        for line in self._lines:
            time.sleep(self._period_s)
            yield now_us(), line
        time.sleep(self._linger_s)

    def rows(self):
        for t_recv_us, line in self.lines():
            yield t_recv_us, json.loads(line)


@pytest.fixture
def context():
    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=TEST_DOMAIN_ID)
    switch_interval = sys.getswitchinterval()
    yield ctx
    sys.setswitchinterval(switch_interval)
    rclpy.try_shutdown(context=ctx)


def make_node(context, tmp_path, topic: str, **params) -> RequestUnit:
    overrides = [Parameter("log_dir", value=str(tmp_path)), Parameter("output_topic", value=topic)]
    overrides += [Parameter(name, value=value) for name, value in params.items()]
    return RequestUnit(context=context, parameter_overrides=overrides)


def read_csv(path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def header_of(path) -> list[str]:
    with open(path) as f:
        return next(csv.reader(f))


def wait_until(condition, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def rows_of(n_rows: int, n_vehicles: int = 2) -> list[list]:
    return [row([vehicle() for _ in range(n_vehicles)], sec=105, nanosec=seq, seq=seq) for seq in range(n_rows)]


def test_direct_mode_writes_only_request_unit_csv_with_the_reproduction_columns(context, tmp_path):
    node = make_node(context, tmp_path, "/sim_ldm_test/direct")
    node.start_link()
    node.run(FakeQuery(rows_of(3)))
    node.close()
    node.destroy_node()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["request_unit.csv"]
    assert header_of(tmp_path / "request_unit.csv") == REPRODUCTION_COLUMNS
    rows = read_csv(tmp_path / "request_unit.csv")
    assert [(r["seq"], r["stamp_nanosec"], r["n_objects"]) for r in rows] == [(str(s), str(s), "2") for s in range(3)]


def test_passthrough_publishes_the_converted_rows_and_links_request_unit_csv_to_relay_csv_by_seq(context, tmp_path):
    topic = "/sim_ldm_test/passthrough"
    node = make_node(context, tmp_path, topic, link_mode="passthrough", delay_ms=20)
    receiver = rclpy.create_node("receiver", context=context)
    received = []
    receiver.create_subscription(DetectedObjects, topic, received.append, RELIABLE, raw=True)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(receiver)
    assert wait_until(lambda: node.publisher.get_subscription_count() >= 1)

    node.start_link()
    node.run_relayed(FakeQuery(rows_of(3), period_s=0.01))
    node.close()
    deadline = time.monotonic() + 5.0
    while len(received) < 3 and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.1)
    executor.shutdown()
    receiver.destroy_node()
    node.destroy_node()

    assert [stamp_and_count(raw) for raw in received] == [(105, seq, 2) for seq in range(3)]
    unit_rows = read_csv(tmp_path / "request_unit.csv")
    relay_rows = {r["seq"]: r for r in read_csv(tmp_path / "relay.csv")}
    assert header_of(tmp_path / "request_unit.csv") == REPRODUCTION_COLUMNS
    assert [r["seq"] for r in unit_rows] == ["0", "1", "2"]
    for unit in unit_rows:
        relayed = relay_rows[unit["seq"]]
        assert relayed["status"] == "delivered"
        assert relayed["d_add_us"] == "20000"
        for column in ("t_row_recv_us", "t_publish_us", "t_publish_return_us", "stamp_sec", "stamp_nanosec",
                       "n_objects"):
            assert unit[column] == relayed[column]
        assert int(relayed["row_bytes"]) == len(json.dumps(rows_of(3)[int(unit["seq"])]).encode())
    config = json.loads((tmp_path / "relay_config.json").read_text())
    assert config["link_mode"] == "passthrough"
    assert config["relay"]["delay_us"] == 20000


def test_ns3_mode_sends_the_ego_pose_from_kinematic_state_in_ns3_coordinates(context, tmp_path):
    fake = FakeNs3(port=0, tech="wifi").start()
    state_topic = "/sim_ldm_test/kinematic_state"
    node = make_node(context, tmp_path, "/sim_ldm_test/ns3", link_mode="ns3", ns3_port=fake.port,
                     origin_x=100.0, origin_y=200.0, kinematic_state_topic=state_topic)
    sender = rclpy.create_node("kinematic_state_sender", context=context)
    publisher = sender.create_publisher(Odometry, state_topic, RELIABLE)
    odometry = Odometry()
    odometry.pose.pose.position.x = 130.0
    odometry.pose.pose.position.y = 190.0
    odometry.pose.pose.orientation.z = math.sin(math.pi / 4)
    odometry.pose.pose.orientation.w = math.cos(math.pi / 4)
    odometry.twist.twist.linear.x = 5.0
    try:
        node.start_link()
        assert wait_until(lambda: publisher.get_subscription_count() >= 1)

        def pos_received() -> bool:
            publisher.publish(odometry)
            return bool(fake.pos_log)

        assert wait_until(pos_received)
        config = json.loads((tmp_path / "relay_config.json").read_text())
    finally:
        node.close()
        sender.destroy_node()
        node.destroy_node()
        fake.close()
    assert fake.pos_log[-1][1] == lp.Pos("ego", 30.0, -10.0, 1.5, 0.0, 5.0)
    assert config["ns3_ready"]["tech"] == "wifi"
    assert config["relay"]["origin_x"] == 100.0


def pedestrian_rows_of(n_rows: int, n_pedestrians: int = 1) -> list[list]:
    return [row([vehicle(label="PEDESTRIAN", ID=3000000 + i) for i in range(n_pedestrians)], sec=105, nanosec=seq,
                seq=seq) for seq in range(n_rows)]


def combined_queries(n_rows: int = 3) -> dict:
    return {"vehicle": FakeQuery(rows_of(n_rows), period_s=0.01, linger_s=0.2),
            "pedestrian": FakeQuery(pedestrian_rows_of(n_rows), period_s=0.01, linger_s=0.1)}


def receive_all(context, topic: str, run, count: int, message_type=DetectedObjects) -> list:
    receiver = rclpy.create_node("receiver", context=context)
    received = []
    receiver.create_subscription(message_type, topic, received.append, RELIABLE)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(receiver)
    run(lambda node: wait_until(lambda: node.publisher.get_subscription_count() >= 1))
    deadline = time.monotonic() + 5.0
    while len(received) < count and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.1)
    executor.shutdown()
    receiver.destroy_node()
    return received


def test_combined_direct_mode_publishes_vehicles_and_pedestrians_of_one_stamp_as_one_message(context, tmp_path):
    topic = "/sim_ldm_test/combined_direct"
    node = make_node(context, tmp_path, topic, categories="vehicle,pedestrian")

    def run(wait_subscriber):
        assert wait_subscriber(node)
        node.start_link()
        node.run_combined(combined_queries())
        node.close()

    received = receive_all(context, topic, run, 3)
    node.destroy_node()
    assert [(m.header.stamp.nanosec, [o.classification[0].label for o in m.objects]) for m in received] == \
        [(seq, [ObjectClassification.CAR, ObjectClassification.CAR, ObjectClassification.PEDESTRIAN]) for seq in range(3)]
    rows = read_csv(tmp_path / "request_unit.csv")
    assert header_of(tmp_path / "request_unit.csv")[:len(REPRODUCTION_COLUMNS)] == REPRODUCTION_COLUMNS
    assert [(r["seq"], r["n_objects"], r["n_pedestrians"], r["categories"], r["seq_pedestrian"]) for r in rows] == \
        [(str(s), "3", "1", "vehicle+pedestrian", str(s)) for s in range(3)]
    for r in rows:
        assert int(r["t_row_recv_us"]) == max(int(r["t_row_recv_vehicle_us"]), int(r["t_row_recv_pedestrian_us"]))


def test_combined_passthrough_sends_one_radio_message_sized_for_all_objects(context, tmp_path):
    topic = "/sim_ldm_test/combined_passthrough"
    node = make_node(context, tmp_path, topic, categories="vehicle,pedestrian", link_mode="passthrough", delay_ms=20)

    def run(wait_subscriber):
        assert wait_subscriber(node)
        node.start_link()
        node.run_combined(combined_queries())
        node.close()

    received = receive_all(context, topic, run, 3)
    node.destroy_node()
    assert [len(m.objects) for m in received] == [3, 3, 3]
    relay_rows = read_csv(tmp_path / "relay.csv")
    assert sorted((r["seq"], r["n_objects"], r["radio_bytes"], r["status"]) for r in relay_rows) == \
        [(str(s), "3", str(156 + 35 * 3), "delivered") for s in range(3)]
    expected_bytes = len(json.dumps(rows_of(3)[0]).encode()) + len(json.dumps(pedestrian_rows_of(3)[0]).encode())
    assert {int(r["row_bytes"]) for r in relay_rows} == {expected_bytes}
    unit_rows = read_csv(tmp_path / "request_unit.csv")
    assert [(r["seq"], r["n_pedestrians"]) for r in unit_rows] == [(str(s), "1") for s in range(3)]


def test_combined_mode_releases_vehicles_alone_when_pedestrian_rows_do_not_come(context, tmp_path):
    node = make_node(context, tmp_path, "/sim_ldm_test/combined_timeout", categories="vehicle,pedestrian",
                     combine_timeout_ms=30)
    node.start_link()
    node.run_combined({"vehicle": FakeQuery(rows_of(2), period_s=0.01, linger_s=0.2), "pedestrian": FakeQuery([], linger_s=0.5)})
    node.close()
    node.destroy_node()
    rows = read_csv(tmp_path / "request_unit.csv")
    assert [(r["seq"], r["categories"], r["n_pedestrians"]) for r in rows] == [("0", "vehicle", ""), ("1", "vehicle", "")]
    for r in rows:
        waited_us = int(r["t_row_recv_us"]) - int(r["t_row_recv_vehicle_us"])
        assert 30_000 <= waited_us < 60_000


@pytest.mark.parametrize("categories", ["pedestrian", "vehicle,traffic_light", "vehicle,vehicle"])
def test_categories_must_start_with_vehicle_and_name_known_streams_once(context, tmp_path, categories):
    with pytest.raises(ValueError):
        make_node(context, tmp_path, "/sim_ldm_test/bad_categories", categories=categories)


def test_rsu_ranges_are_read_as_x_y_radius_in_map_coordinates():
    assert parse_rsu_ranges("81394.47:49933.74:50, 81532.2:50006.7:50") == (
        RsuRange(81394.47, 49933.74, 50.0), RsuRange(81532.2, 50006.7, 50.0))
    assert parse_rsu_ranges("") == ()
    with pytest.raises(ValueError):
        parse_rsu_ranges("1:2")


def test_the_merged_payload_holds_the_objects_of_the_given_rsus_under_the_row_stamp():
    from rclpy.serialization import deserialize_message
    record = {"SEQ": 3, "SIM_TIME": {"SEC": 105, "NANOSEC": 7}, "T_KSQL_MS": 0, "OBJECTS": []}
    build = merged_payload(record, [[at(0, 0), at(1, 0)], [], [at(400, 0)]])
    message = deserialize_message(build((0, 2)), DetectedObjects)
    assert (message.header.stamp.sec, message.header.stamp.nanosec, message.header.frame_id) == (105, 7, "map")
    assert [o.kinematics.pose_with_covariance.pose.position.x for o in message.objects] == [0.0, 1.0, 400.0]
    assert deserialize_message(build(()), DetectedObjects).objects == []


def test_ns3_mode_with_rsu_ranges_sends_each_rsu_its_objects_and_publishes_one_message(context, tmp_path):
    fake = FakeNs3(port=0, tech="wifi", air_us=1000, drop_senders={1}).start()
    topic = "/sim_ldm_test/split"
    node = make_node(context, tmp_path, topic, link_mode="ns3", ns3_port=fake.port, origin_x=0.0, origin_y=0.0,
                     rsu_ranges="0:0:50,400:0:50", merge_wait_m=30.0, merge_deadline_ms=40.0)
    rows = [row([at(5, 0, ID=1), at(390, 0, ID=2), at(-10, 3, ID=3)], sec=105, nanosec=seq, seq=seq)
            for seq in range(3)]

    def run(wait_for_subscriber):
        try:
            node.start_link()
            wait_for_subscriber(node)
            node.relay.update_ego(EgoState(0.0, 0.0, 0.0, 0.0, now_us()))
            node.run_relayed(FakeQuery(rows, period_s=0.01))
        finally:
            node.close()

    received = receive_all(context, topic, run, 3)
    node.destroy_node()
    fake.close()
    assert [len(m.objects) for m in received] == [2, 2, 2]
    assert [tx for _, tx in fake.tx_log[:2]] == [lp.Tx(0, 0, 156 + 35 * 2, 2), lp.Tx(0, 1, 156 + 35, 1)]
    unit_rows = read_csv(tmp_path / "request_unit.csv")
    assert [r["n_objects"] for r in unit_rows] == ["2", "2", "2"]
    relay_rows = read_csv(tmp_path / "relay.csv")
    assert {(r["senders_waited"], r["senders_included"], r["by_deadline"]) for r in relay_rows} == {("0", "0", "0")}


def test_predicted_output_puts_vehicles_and_pedestrians_of_one_stamp_into_one_predicted_objects(context, tmp_path):
    topic = "/sim_ldm_test/predicted_direct"
    node = make_node(context, tmp_path, topic, categories="vehicle,pedestrian", output_type="predicted")

    def run(wait_subscriber):
        assert wait_subscriber(node)
        node.start_link()
        node.run_combined(combined_queries())
        node.close()

    received = receive_all(context, topic, run, 3, PredictedObjects)
    node.destroy_node()
    assert [(m.header.stamp.nanosec, [o.classification[0].label for o in m.objects]) for m in received] == \
        [(seq, [ObjectClassification.CAR, ObjectClassification.CAR, ObjectClassification.PEDESTRIAN]) for seq in range(3)]
    assert all(len(o.kinematics.predicted_paths) == 1 for m in received for o in m.objects)
    assert [r["n_objects"] for r in read_csv(tmp_path / "request_unit.csv")] == ["3", "3", "3"]
    assert node.output_type == "predicted"


def test_predicted_output_is_converted_while_waiting_and_sized_for_the_radio_like_detected_objects(context, tmp_path):
    topic = "/sim_ldm_test/predicted_passthrough"
    node = make_node(context, tmp_path, topic, categories="vehicle,pedestrian", link_mode="passthrough", delay_ms=30,
                     output_type="predicted")

    def run(wait_subscriber):
        assert wait_subscriber(node)
        node.start_link()
        node.run_combined(combined_queries())
        node.close()

    received = receive_all(context, topic, run, 3, PredictedObjects)
    node.destroy_node()
    assert [len(m.objects) for m in received] == [3, 3, 3]
    relay_rows = read_csv(tmp_path / "relay.csv")
    assert sorted((r["seq"], r["radio_bytes"], r["status"]) for r in relay_rows) == \
        [(str(s), str(156 + 35 * 3), "delivered") for s in range(3)]
    for r in relay_rows:
        assert int(r["t_converted_us"]) <= int(r["t_publish_us"])
    assert json.loads((tmp_path / "relay_config.json").read_text())["output_type"] == "predicted"


def test_the_merged_payload_of_rsus_can_be_predicted_objects():
    from rclpy.serialization import deserialize_message
    from sim_ldm_vehicle.request_unit import OUTPUT_TYPES
    record = {"SEQ": 3, "SIM_TIME": {"SEC": 105, "NANOSEC": 7}, "T_KSQL_MS": 0, "OBJECTS": []}
    build = merged_payload(record, [[at(0, 0)], [at(400, 0)]], OUTPUT_TYPES["predicted"])
    message = deserialize_message(build((1,)), PredictedObjects)
    assert (message.header.stamp.sec, message.header.stamp.nanosec) == (105, 7)
    assert [o.kinematics.initial_pose_with_covariance.pose.position.x for o in message.objects] == [400.0]


def test_output_type_must_be_detected_or_predicted(context, tmp_path):
    with pytest.raises(ValueError):
        make_node(context, tmp_path, "/sim_ldm_test/bad_output", output_type="tracked")
