import csv
import math
import socket
import threading
import time

import pytest

from sim_ldm_vehicle import link_protocol as lp
from sim_ldm_vehicle.fake_ns3 import FakeNs3
from sim_ldm_vehicle.relay import (
    DELIVERED,
    EXCLUDED,
    LATE,
    LOST,
    UNRESOLVED,
    EgoState,
    Relay,
    RelayConfig,
    RelayError,
    RsuRange,
    ego_state,
    now_us,
    radio_bytes,
    range_distances,
    waited_senders,
    yaw_of_quaternion,
)

LOSS_TIMEOUT_US = 100_000
LATE_HORIZON_US = 300_000
WAIT_TOLERANCE_US = 3_000


class Sink:
    def __init__(self):
        self.published: list[tuple[int, bytes]] = []

    def __call__(self, payload: bytes) -> None:
        self.published.append((now_us(), payload))

    @property
    def payloads(self) -> list[bytes]:
        return [payload for _, payload in self.published]


def read_csv(path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def relay_rows(log_dir) -> dict[int, dict]:
    return {int(row["seq"]): row for row in read_csv(log_dir / "relay.csv")}


def submit(relay: Relay, seq: int, n_objects: int = 10, row_bytes: int = 4000, payload: bytes | None = None):
    message = relay.submit(seq, n_objects, row_bytes, now_us(), 100, seq, {"t_ksql_ms": 0})
    relay.attach(message, payload if payload is not None else b"payload-%d" % seq, now_us())
    return message


def wait_until(condition, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


@pytest.fixture
def fake_ns3():
    fakes = []

    def start(**kwargs) -> FakeNs3:
        fake = FakeNs3(port=0, **kwargs).start()
        fakes.append(fake)
        return fake

    yield start
    for fake in fakes:
        fake.close()


def ns3_config(fake: FakeNs3, **overrides) -> RelayConfig:
    values = dict(mode="ns3", ns3_port=fake.port, loss_timeout_us=LOSS_TIMEOUT_US, late_horizon_us=LATE_HORIZON_US,
                  ready_timeout_s=2.0, hello_period_s=0.05)
    values.update(overrides)
    return RelayConfig(**values)


@pytest.mark.parametrize("n_objects, expected", [(10, 506), (40, 1556), (80, 2956), (160, 5756), (240, 8556)])
def test_cpm_size_is_156_bytes_plus_35_bytes_per_object(n_objects, expected):
    assert radio_bytes("cpm", n_objects, row_bytes=99999) == expected


def test_pad_objects_counts_extra_objects_in_the_cpm_size():
    assert radio_bytes("cpm", 2, row_bytes=1000, pad_objects=80) == 156 + 35 * 82


def test_json_size_is_the_row_bytes_plus_a_fixed_size_for_each_padded_object():
    assert radio_bytes("json", 160, row_bytes=61910) == 61910
    assert radio_bytes("json", 2, row_bytes=1000, pad_objects=80, json_bytes_per_object=385) == 1000 + 80 * 385


@pytest.mark.parametrize("overrides", [
    {"mode": "direct"}, {"size_model": "asn1"}, {"delay_jitter_ratio": 1.5}, {"delay_us": -1},
    {"pad_objects": -1}, {"run_id": "two words"}, {"late_horizon_us": 100, "loss_timeout_us": 200},
])
def test_invalid_settings_are_rejected(overrides):
    values = {"mode": "passthrough", **overrides}
    with pytest.raises(ValueError):
        RelayConfig(**values)


def test_passthrough_holds_each_row_for_the_added_delay_then_publishes_it(tmp_path):
    sink = Sink()
    relay = Relay(RelayConfig(mode="passthrough", delay_us=50_000), sink, str(tmp_path))
    relay.start()
    for seq in range(5):
        submit(relay, seq)
        time.sleep(0.02)
    relay.close()
    rows = relay_rows(tmp_path)
    assert sorted(rows) == list(range(5))
    for row in rows.values():
        wait_error_us = int(row["t_tx_us"]) - int(row["t_row_recv_us"]) - int(row["d_add_us"])
        assert int(row["d_add_us"]) == 50_000
        assert 0 <= wait_error_us <= WAIT_TOLERANCE_US
        assert row["status"] == DELIVERED
        assert int(row["t_publish_us"]) >= int(row["t_tx_us"])
    published_at = [t for t, _ in sink.published]
    received_at = [int(rows[seq]["t_row_recv_us"]) for seq in range(5)]
    assert all(t - r >= 50_000 for t, r in zip(published_at, received_at))


def test_passthrough_records_no_radio_delay_and_rx_at_the_end_of_the_wait(tmp_path):
    relay = Relay(RelayConfig(mode="passthrough", delay_us=10_000), Sink(), str(tmp_path))
    relay.start()
    submit(relay, 1)
    relay.close()
    row = relay_rows(tmp_path)[1]
    assert row["t_rx_us"] == row["t_tx_us"]
    assert row["air_us"] == "0"


def test_rows_are_published_in_the_order_received_when_the_delay_is_fixed(tmp_path):
    sink = Sink()
    relay = Relay(RelayConfig(mode="passthrough", delay_us=30_000), sink, str(tmp_path))
    relay.start()
    for seq in range(20):
        submit(relay, seq)
        time.sleep(0.002)
    relay.close()
    assert sink.payloads == [b"payload-%d" % seq for seq in range(20)]


def test_without_added_delay_a_row_is_published_as_soon_as_it_is_converted(tmp_path):
    sink = Sink()
    relay = Relay(RelayConfig(mode="passthrough"), sink, str(tmp_path))
    relay.start()
    message = relay.submit(1, 10, 4000, now_us(), 100, 0, {})
    assert sink.published == []
    time.sleep(0.01)
    relay.attach(message, b"converted", now_us())
    relay.close()
    row = relay_rows(tmp_path)[1]
    assert sink.payloads == [b"converted"]
    assert int(row["t_tx_us"]) - int(row["t_row_recv_us"]) <= WAIT_TOLERANCE_US
    assert int(row["t_publish_us"]) >= int(row["t_converted_us"])


def test_jitter_draws_each_delay_uniformly_within_the_ratio_and_repeats_with_the_same_seed(tmp_path):
    def delays(log_dir):
        relay = Relay(RelayConfig(mode="passthrough", delay_us=20_000, delay_jitter_ratio=0.2, delay_seed=7), Sink(),
                      str(log_dir))
        relay.start()
        for seq in range(30):
            submit(relay, seq)
        relay.close()
        rows = relay_rows(log_dir)
        return [int(rows[seq]["d_add_us"]) for seq in range(30)]

    first = delays(tmp_path / "a")
    assert all(16_000 <= d <= 24_000 for d in first)
    assert len(set(first)) > 1
    assert delays(tmp_path / "b") == first


def test_duplicate_seq_while_the_first_is_still_held_is_dropped(tmp_path):
    sink = Sink()
    relay = Relay(RelayConfig(mode="passthrough", delay_us=20_000), sink, str(tmp_path))
    relay.start()
    submit(relay, 1, payload=b"first")
    assert relay.submit(1, 10, 4000, now_us(), 100, 0, {}) is None
    relay.close()
    assert sink.payloads == [b"first"]
    assert relay.counts["duplicate_row"] == 1


def test_ns3_mode_says_hello_and_waits_for_ready_before_relaying(tmp_path, fake_ns3):
    fake = fake_ns3(tech="wifi", ready_delay_s=0.2)
    relay = Relay(ns3_config(fake, run_id="run42"), Sink(), str(tmp_path))
    started = time.monotonic()
    relay.start()
    assert time.monotonic() - started >= 0.2
    assert relay.ready.tech == "wifi"
    assert fake.counts["hello"] >= 2
    relay.close()


def test_hello_is_repeated_until_ns3_starts_listening(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    relay = Relay(RelayConfig(mode="ns3", ns3_port=port, ready_timeout_s=3.0, hello_period_s=0.05), Sink(),
                  str(tmp_path))
    late_start = threading.Timer(0.3, lambda: fakes.append(FakeNs3(port=port).start()))
    fakes = []
    late_start.start()
    try:
        relay.start()
        assert relay.ready is not None
    finally:
        late_start.join()
        relay.close()
        for fake in fakes:
            fake.close()


def test_ns3_that_never_answers_makes_start_fail(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    relay = Relay(RelayConfig(mode="ns3", ns3_port=port, ready_timeout_s=0.3, hello_period_s=0.05), Sink(),
                  str(tmp_path))
    with pytest.raises(RelayError):
        relay.start()
    relay.close()


def test_tx_carries_the_seq_the_radio_size_and_the_object_count_including_padding(tmp_path, fake_ns3):
    fake = fake_ns3()
    relay = Relay(ns3_config(fake, pad_objects=80), Sink(), str(tmp_path))
    relay.start()
    submit(relay, 1234, n_objects=2)
    relay.close()
    assert [tx for _, tx in fake.tx_log] == [lp.Tx(1234, 0, 156 + 35 * 82, 82)]
    row = relay_rows(tmp_path)[1234]
    assert (row["n_objects"], row["radio_bytes"], row["n_seg"]) == ("2", str(156 + 35 * 82), "3")


def test_row_is_published_when_its_rx_arrives_with_the_radio_delay_from_ns3(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=3000)
    sink = Sink()
    relay = Relay(ns3_config(fake, delay_us=20_000), sink, str(tmp_path))
    relay.start()
    for seq in range(5):
        submit(relay, seq)
        time.sleep(0.01)
    relay.close()
    rows = relay_rows(tmp_path)
    assert sink.payloads == [b"payload-%d" % seq for seq in range(5)]
    for row in rows.values():
        assert row["status"] == DELIVERED
        assert row["air_us"] == "3000"
        assert int(row["t_rx_us"]) - int(row["t_tx_us"]) >= 3000
        assert int(row["t_publish_us"]) >= int(row["t_rx_us"])
        assert 0 <= int(row["t_tx_us"]) - int(row["t_row_recv_us"]) - 20_000 <= WAIT_TOLERANCE_US


def test_row_without_rx_within_the_timeout_is_lost_and_not_published(tmp_path, fake_ns3):
    fake = fake_ns3(drop_ids={2})
    sink = Sink()
    relay = Relay(ns3_config(fake), sink, str(tmp_path))
    relay.start()
    for seq in range(4):
        submit(relay, seq)
    assert wait_until(lambda: relay.counts[LOST] == 1, timeout_s=1.0)
    relay.close()
    rows = relay_rows(tmp_path)
    assert rows[2]["status"] == LOST
    assert rows[2]["t_tx_us"] != "" and rows[2]["t_rx_us"] == "" and rows[2]["t_publish_us"] == ""
    assert b"payload-2" not in sink.payloads
    assert [rows[seq]["status"] for seq in (0, 1, 3)] == [DELIVERED] * 3


def test_rx_after_the_timeout_is_recorded_as_late_and_not_published(tmp_path, fake_ns3):
    fake = fake_ns3(late_ids={3}, late_us=200_000)
    sink = Sink()
    relay = Relay(ns3_config(fake), sink, str(tmp_path))
    relay.start()
    submit(relay, 3)
    assert wait_until(lambda: relay.counts[LATE] == 1, timeout_s=1.0)
    relay.close()
    row = relay_rows(tmp_path)[3]
    assert row["status"] == LATE
    assert row["air_us"] == "200000"
    assert int(row["t_rx_us"]) - int(row["t_tx_us"]) > LOSS_TIMEOUT_US
    assert row["t_publish_us"] == ""
    assert sink.published == []


def test_rx_after_the_late_horizon_leaves_the_row_lost(tmp_path, fake_ns3):
    fake = fake_ns3(late_ids={5}, late_us=LATE_HORIZON_US + 150_000)
    relay = Relay(ns3_config(fake), Sink(), str(tmp_path))
    relay.start()
    submit(relay, 5)
    assert wait_until(lambda: relay.counts["unmatched_rx"] == 1, timeout_s=1.0)
    relay.close()
    assert relay_rows(tmp_path)[5]["status"] == LOST


def test_rx_before_the_conversion_finishes_publishes_when_the_conversion_finishes(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=1000)
    sink = Sink()
    relay = Relay(ns3_config(fake), sink, str(tmp_path))
    relay.start()
    message = relay.submit(1, 10, 4000, now_us(), 100, 0, {})
    assert wait_until(lambda: message.t_rx_us is not None, timeout_s=1.0)
    time.sleep(0.02)
    relay.attach(message, b"slow", now_us())
    relay.close()
    row = relay_rows(tmp_path)[1]
    assert sink.payloads == [b"slow"]
    assert int(row["t_rx_us"]) < int(row["t_converted_us"]) <= int(row["t_publish_us"])


def test_stat_from_ns3_is_copied_to_ns3_stat_csv(tmp_path, fake_ns3):
    fake = fake_ns3(stat_period_s=0.1)
    relay = Relay(ns3_config(fake), Sink(), str(tmp_path))
    relay.start()
    for seq in range(3):
        submit(relay, seq)
    time.sleep(0.35)
    relay.close()
    rows = read_csv(tmp_path / "ns3_stat.csv")
    assert len(rows) >= 2
    assert sum(int(row["n_probe"]) for row in rows) >= 3
    assert all(int(row["lag_max_us"]) >= int(row["lag_p99_us"]) >= 0 for row in rows)


def test_ping_is_sent_periodically_and_each_pong_is_recorded_with_its_round_trip(tmp_path, fake_ns3):
    fake = fake_ns3()
    relay = Relay(ns3_config(fake, ping_period_us=50_000), Sink(), str(tmp_path))
    relay.start()
    time.sleep(0.28)
    relay.close()
    rows = read_csv(tmp_path / "ns3_ping.csv")
    assert len(rows) >= 4
    assert all(int(row["t_pong_recv_us"]) >= int(row["t_ping_us"]) for row in rows)


def test_close_waits_for_rows_still_held_or_in_flight_then_sends_stop(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=5000)
    sink = Sink()
    relay = Relay(ns3_config(fake, delay_us=100_000), sink, str(tmp_path))
    relay.start()
    submit(relay, 1)
    relay.close()
    assert relay_rows(tmp_path)[1]["status"] == DELIVERED
    assert sink.payloads == [b"payload-1"]
    assert fake.stopped.wait(1.0)


def test_row_that_never_got_its_conversion_is_unresolved_at_close(tmp_path):
    relay = Relay(RelayConfig(mode="passthrough"), Sink(), str(tmp_path))
    relay.start()
    relay.submit(1, 10, 4000, now_us(), 100, 0, {})
    relay.close()
    assert relay_rows(tmp_path)[1]["status"] == UNRESOLVED


def test_relay_csv_has_the_columns_of_design_section_4_8_plus_the_conversion_time_and_the_merge(tmp_path):
    Relay(RelayConfig(mode="passthrough"), Sink(), str(tmp_path)).close()
    with open(tmp_path / "relay.csv") as f:
        assert next(csv.reader(f)) == [
            "seq", "n_objects", "row_bytes", "radio_bytes", "n_seg", "d_add_us", "t_row_recv_us", "t_tx_us",
            "t_rx_us", "air_us", "status", "t_publish_us", "t_publish_return_us", "stamp_sec", "stamp_nanosec",
            "t_converted_us", "n_parts", "senders_waited", "senders_included", "by_deadline", "n_objects_included"]


def test_passthrough_writes_no_ns3_logs(tmp_path):
    Relay(RelayConfig(mode="passthrough"), Sink(), str(tmp_path)).close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["relay.csv"]


@pytest.mark.parametrize("yaw", [0.0, 0.7, math.pi / 2, -2.5, math.pi])
def test_yaw_is_read_from_a_quaternion_about_z(yaw):
    assert yaw_of_quaternion(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)) == pytest.approx(
        math.atan2(math.sin(yaw), math.cos(yaw)))


def test_ego_position_is_the_map_position_minus_the_origin():
    state = ego_state(81700.5, 50100.25, 0.0, 0.0, 0.0, origin_x=81655.5, origin_y=50137.25, t_recv_us=1)
    assert (state.x, state.y) == pytest.approx((45.0, -37.0))


@pytest.mark.parametrize("yaw, v_forward, v_left, expected", [
    (0.0, 8.0, 0.0, (8.0, 0.0)),
    (math.pi / 2, 8.0, 0.0, (0.0, 8.0)),
    (math.pi, 5.0, 0.0, (-5.0, 0.0)),
    (math.pi / 2, 0.0, 1.0, (-1.0, 0.0)),
])
def test_ego_velocity_in_the_vehicle_frame_is_turned_into_the_map_frame(yaw, v_forward, v_left, expected):
    state = ego_state(0.0, 0.0, yaw, v_forward, v_left, 0.0, 0.0, 1)
    assert (state.vx, state.vy) == pytest.approx(expected, abs=1e-9)


def test_pos_is_sent_every_period_with_the_latest_ego_state_at_antenna_height(tmp_path, fake_ns3):
    fake = fake_ns3()
    relay = Relay(ns3_config(fake, pos_period_us=50_000, ego_height_m=1.5), Sink(), str(tmp_path))
    relay.start()
    relay.update_ego(EgoState(10.0, -20.0, 8.33, 0.0, now_us()))
    time.sleep(0.12)
    relay.update_ego(EgoState(11.0, -20.0, 8.33, 0.0, now_us()))
    time.sleep(0.2)
    relay.close()
    sent = [pos for _, pos in fake.pos_log]
    assert sent[0] == lp.Pos("ego", 10.0, -20.0, 1.5, 8.33, 0.0)
    assert sent[-1] == lp.Pos("ego", 11.0, -20.0, 1.5, 8.33, 0.0)
    intervals_ms = [(b - a) / 1000 for (a, _), (b, _) in zip(fake.pos_log, fake.pos_log[1:])]
    assert len(sent) >= 5
    assert all(40 <= interval <= 60 for interval in intervals_ms)
    rows = read_csv(tmp_path / "ego_pos.csv")
    assert len(rows) == len(sent)
    assert (rows[-1]["x"], rows[-1]["y"], rows[-1]["z"], rows[-1]["vx"]) == ("11.000", "-20.000", "1.500", "8.330")


def test_no_pos_is_sent_before_the_ego_state_is_known(tmp_path, fake_ns3):
    fake = fake_ns3()
    relay = Relay(ns3_config(fake, pos_period_us=20_000), Sink(), str(tmp_path))
    relay.start()
    time.sleep(0.1)
    relay.close()
    assert fake.pos_log == []


RANGES = (RsuRange(1000.0, 0.0, 50.0), RsuRange(1150.0, 0.0, 50.0), RsuRange(1400.0, 0.0, 50.0))
MERGE_DEADLINE_US = 30_000


def split_config(fake: FakeNs3, **overrides) -> RelayConfig:
    values = dict(origin_x=1000.0, origin_y=0.0, rsu_ranges=RANGES, merge_wait_m=60.0,
                  merge_deadline_us=MERGE_DEADLINE_US)
    values.update(overrides)
    return ns3_config(fake, **values)


class Builder:

    def __init__(self, seq: int):
        self.seq = seq
        self.calls: list[tuple[int, ...]] = []

    def __call__(self, senders: tuple[int, ...]) -> bytes:
        self.calls.append(senders)
        return b"%d:" % self.seq + b"+".join(b"%d" % s for s in senders)


def submit_split(relay: Relay, seq: int, objects: list[int]) -> tuple:
    message = relay.submit(seq, sum(objects), 4000, now_us(), 100, seq, {"t_ksql_ms": 0}, objects_per_sender=objects)
    builder = Builder(seq)
    relay.attach(message, builder, now_us())
    return message, builder


def part_rows(log_dir) -> dict[tuple[int, int], dict]:
    return {(int(r["seq"]), int(r["sender"])): r for r in read_csv(log_dir / "relay_parts.csv")}


def test_the_range_distance_is_from_the_ego_to_the_edge_of_each_ldm_range():
    ego = EgoState(100.0, 30.0, 0.0, 0.0, 0)
    distances = range_distances(RANGES, ego, origin_x=1000.0, origin_y=0.0)
    assert distances == pytest.approx([math.hypot(100, 30) - 50, math.hypot(50, 30) - 50, math.hypot(300, 30) - 50])


@pytest.mark.parametrize("distances, wait_m, expected", [
    ([-20.0, 40.0, 290.0], 60.0, {0, 1}),
    ([-20.0, 70.0, 290.0], 60.0, {0}),
    ([120.0, 80.0, 300.0], 60.0, {1}),
    ([10.0, 20.0, 30.0], 0.0, {0}),
])
def test_the_relay_waits_for_the_rsus_near_the_ego_and_always_the_nearest(distances, wait_m, expected):
    assert waited_senders(distances, wait_m) == expected


def test_each_rsu_gets_its_own_tx_with_its_number_and_the_size_of_its_objects(tmp_path, fake_ns3):
    fake = fake_ns3()
    relay = Relay(split_config(fake), Sink(), str(tmp_path))
    relay.start()
    submit_split(relay, 7, [3, 0, 12])
    relay.close()
    assert [tx for _, tx in fake.tx_log] == [lp.Tx(7, 0, 156 + 35 * 3, 3), lp.Tx(7, 1, 156, 0),
                                             lp.Tx(7, 2, 156 + 35 * 12, 12)]
    row = relay_rows(tmp_path)[7]
    assert (row["n_objects"], row["n_parts"], row["radio_bytes"]) == ("15", "3", str(156 * 3 + 35 * 15))


def test_once_the_waited_rsus_arrive_their_objects_go_out_as_one_message(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=2000, drop_senders={2})
    sink = Sink()
    relay = Relay(split_config(fake), sink, str(tmp_path))
    relay.start()
    relay.update_ego(EgoState(60.0, 0.0, 8.0, 0.0, now_us()))
    message, builder = submit_split(relay, 1, [4, 2, 9])
    relay.close()
    assert sink.payloads == [b"1:0+1"]
    row = relay_rows(tmp_path)[1]
    assert (row["status"], row["senders_waited"], row["senders_included"], row["by_deadline"]) == (
        DELIVERED, "0+1", "0+1", "0")
    assert row["n_objects_included"] == "6"
    assert int(row["t_rx_us"]) - int(row["t_tx_us"]) < MERGE_DEADLINE_US
    parts = part_rows(tmp_path)
    assert [parts[(1, s)]["status"] for s in range(3)] == [DELIVERED, DELIVERED, LOST]
    assert [parts[(1, s)]["waited"] for s in range(3)] == ["1", "1", "0"]
    assert float(parts[(1, 1)]["range_dist_m"]) == pytest.approx(40.0)
    assert builder.calls == [(0, 1)]


def test_a_waited_rsu_that_never_arrives_holds_the_message_until_the_deadline(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=1000, drop_ids={(3, 1)})
    sink = Sink()
    relay = Relay(split_config(fake), sink, str(tmp_path))
    relay.start()
    relay.update_ego(EgoState(60.0, 0.0, 0.0, 0.0, now_us()))
    submit_split(relay, 3, [4, 2, 9])
    relay.close()
    row = relay_rows(tmp_path)[3]
    assert sink.payloads == [b"3:0+2"]
    assert (row["senders_included"], row["by_deadline"]) == ("0+2", "1")
    assert MERGE_DEADLINE_US <= int(row["t_rx_us"]) - int(row["t_tx_us"]) <= MERGE_DEADLINE_US + WAIT_TOLERANCE_US
    assert part_rows(tmp_path)[(3, 1)]["status"] == LOST


def test_a_part_after_the_message_went_out_is_recorded_but_not_published(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=1000, sender_extra_us={1: 5_000, 2: 60_000}, late_ids={(6, 1)},
                    late_us=LOSS_TIMEOUT_US + 50_000)
    sink = Sink()
    relay = Relay(split_config(fake), sink, str(tmp_path))
    relay.start()
    relay.update_ego(EgoState(0.0, 0.0, 0.0, 0.0, now_us()))
    submit_split(relay, 5, [1, 1, 1])
    submit_split(relay, 6, [1, 1, 1])
    assert wait_until(lambda: relay.part_counts[LATE] == 1, timeout_s=1.5)
    relay.close()
    assert sink.payloads == [b"5:0", b"6:0"]
    parts = part_rows(tmp_path)
    assert [parts[(5, s)]["status"] for s in range(3)] == [DELIVERED, EXCLUDED, EXCLUDED]
    assert parts[(5, 2)]["air_us"] == "61000"
    assert parts[(6, 1)]["status"] == LATE


def test_a_row_without_any_part_by_the_deadline_is_lost_and_never_published(tmp_path, fake_ns3):
    fake = fake_ns3(drop_ids={8})
    sink = Sink()
    relay = Relay(split_config(fake), sink, str(tmp_path))
    relay.start()
    submit_split(relay, 8, [2, 0, 0])
    assert wait_until(lambda: relay.counts[LOST] == 1, timeout_s=1.0)
    relay.close()
    row = relay_rows(tmp_path)[8]
    assert (row["status"], row["t_publish_us"], row["senders_included"]) == (LOST, "", "")
    assert sink.published == []


def test_before_the_ego_is_localized_the_relay_waits_for_every_rsu(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=1000)
    relay = Relay(split_config(fake), Sink(), str(tmp_path))
    relay.start()
    submit_split(relay, 2, [1, 1, 1])
    relay.close()
    row = relay_rows(tmp_path)[2]
    assert (row["senders_waited"], row["senders_included"], row["by_deadline"]) == ("0+1+2", "0+1+2", "0")


def test_split_rows_need_one_object_count_per_rsu(tmp_path, fake_ns3):
    fake = fake_ns3()
    relay = Relay(split_config(fake), Sink(), str(tmp_path))
    relay.start()
    with pytest.raises(ValueError):
        relay.submit(1, 3, 4000, now_us(), 100, 0, {}, objects_per_sender=[3, 0])
    relay.close()


@pytest.mark.parametrize("overrides", [
    {"merge_deadline_us": 600_000}, {"size_model": "json"}, {"merge_wait_m": -1.0},
    {"rsu_ranges": (RsuRange(0, 0, 50), RsuRange(100, 0, 0))},
])
def test_invalid_merge_settings_are_rejected(overrides):
    values = {"mode": "ns3", "rsu_ranges": RANGES, **overrides}
    with pytest.raises(ValueError):
        RelayConfig(**values)


def test_one_rsu_range_keeps_the_single_sender_and_its_500_ms_wait():
    config = RelayConfig(mode="ns3", rsu_ranges=(RsuRange(0, 0, 50),), merge_deadline_us=20_000)
    assert (config.split, config.n_senders, config.group_deadline_us) == (False, 1, 500_000)


def test_without_rsu_ranges_each_row_is_one_part_from_sender_0(tmp_path, fake_ns3):
    fake = fake_ns3(air_us=1000)
    relay = Relay(ns3_config(fake), Sink(), str(tmp_path))
    relay.start()
    submit(relay, 4)
    relay.close()
    assert [tx.sender for _, tx in fake.tx_log] == [0]
    row = relay_rows(tmp_path)[4]
    assert (row["n_parts"], row["senders_waited"], row["senders_included"], row["by_deadline"]) == ("1", "0", "0", "0")
    assert part_rows(tmp_path)[(4, 0)]["status"] == DELIVERED
