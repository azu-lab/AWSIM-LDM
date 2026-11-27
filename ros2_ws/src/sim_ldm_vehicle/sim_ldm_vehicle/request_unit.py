import dataclasses
import json
import logging
import pathlib
import queue
import signal
import sys
import threading
from collections.abc import Callable

import rclpy
from autoware_perception_msgs.msg import DetectedObjects, PredictedObjects
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import serialize_message
from rclpy.signals import SignalHandlerOptions

from sim_ldm_vehicle.combine import RowCombiner, Unit
from sim_ldm_vehicle.conversion import (
    UnknownLabelError,
    check_labels,
    object_to_detected_object,
    object_to_predicted_object,
    record_to_detected_objects,
    record_to_predicted_objects,
    row_to_record,
    split_by_range,
)
from sim_ldm_vehicle.csv_log import CsvLog, log_path
from sim_ldm_vehicle.push_query import PushQuery, now_us, parse_row
from sim_ldm_vehicle.relay import (
    JSON_BYTES_PER_OBJECT,
    LINK_MODES,
    Message,
    Relay,
    RelayConfig,
    RelayError,
    RsuRange,
    ego_state,
    yaw_of_quaternion,
)

SQL = "SELECT * FROM VEHICLES EMIT CHANGES;"
SQL_OF_CATEGORY = {"vehicle": SQL, "pedestrian": "SELECT * FROM PEDESTRIANS EMIT CHANGES;"}

DETECTION_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.VOLATILE)
KINEMATIC_STATE_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                 reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)

LOG_COLUMNS = ["seq", "t_row_recv_us", "t_publish_us", "t_publish_return_us", "t_ksql_ms",
               "stamp_sec", "stamp_nanosec", "n_objects"]
COMBINED_LOG_COLUMNS = LOG_COLUMNS + ["n_pedestrians", "categories", "seq_pedestrian", "t_row_recv_vehicle_us",
                                      "t_row_recv_pedestrian_us", "t_ksql_pedestrian_ms"]

RELAY_SWITCH_INTERVAL_S = 0.0002

NUMBER = ParameterDescriptor(dynamic_typing=True)


@dataclasses.dataclass(frozen=True)
class OutputType:

    message: type
    from_record: Callable[[dict], object]
    from_object: Callable[[dict], object]


OUTPUT_TYPES = {
    "detected": OutputType(DetectedObjects, record_to_detected_objects, object_to_detected_object),
    "predicted": OutputType(PredictedObjects, record_to_predicted_objects, object_to_predicted_object),
}


def parse_rsu_ranges(text: str) -> tuple[RsuRange, ...]:
    ranges = []
    for item in filter(None, (t.strip() for t in text.split(","))):
        fields = item.split(":")
        if len(fields) != 3:
            raise ValueError(f"rsu_ranges: cannot read {item!r} as x:y:r")
        ranges.append(RsuRange(*(float(f) for f in fields)))
    return tuple(ranges)


def merged_payload(record: dict, parts: list[list[dict]], output: OutputType = OUTPUT_TYPES["detected"]):
    header = output.from_record({**record, "OBJECTS": []}).header
    converted = [[output.from_object(o) for o in objects] for objects in parts]

    def build(senders: tuple[int, ...]) -> bytes:
        message = output.message(header=header)
        message.objects = [d for sender in senders for d in converted[sender]]
        return serialize_message(message)

    return build


class RequestUnit(Node):
    def __init__(self, **node_options):
        super().__init__("sim_ldm_request_unit", **node_options)
        self.ksql_host = self.declare_parameter("ksql_host", "127.0.0.1").value
        self.ksql_port = self.declare_parameter("ksql_port", 8088).value
        topic = self.declare_parameter("output_topic", "/perception/object_recognition/detection/objects").value
        self.output_type = self.declare_parameter("output_type", "detected").value
        if self.output_type not in OUTPUT_TYPES:
            raise ValueError(f"output_type must be one of {list(OUTPUT_TYPES)}: {self.output_type!r}")
        self.output = OUTPUT_TYPES[self.output_type]
        self.log_dir = self.declare_parameter("log_dir", "").value
        self.link_mode = self.declare_parameter("link_mode", "direct").value
        if self.link_mode not in ("direct", *LINK_MODES):
            raise ValueError(f"link_mode must be direct, passthrough or ns3: {self.link_mode!r}")
        self.categories = tuple(c.strip() for c in self.declare_parameter("categories", "vehicle").value.split(","))
        if not self.categories or self.categories[0] != "vehicle" or set(self.categories) - set(SQL_OF_CATEGORY) \
                or len(set(self.categories)) != len(self.categories):
            raise ValueError(f"categories must start with vehicle and be among {list(SQL_OF_CATEGORY)}: {self.categories}")
        self.combine_timeout_us = round(self._number("combine_timeout_ms", 50.0) * 1000)
        self.publisher = self.create_publisher(self.output.message, topic, DETECTION_QOS)
        self.log = CsvLog(log_path(self.log_dir, "request_unit.csv"),
                          COMBINED_LOG_COLUMNS if self.combined else LOG_COLUMNS)
        self.relay = None
        self._executor = None
        if self.link_mode != "direct":
            self.relay = Relay(self._relay_config(), self.publisher.publish, self.log_dir, self.on_published)
            if self.link_mode == "ns3":
                topic = self.declare_parameter("kinematic_state_topic", "/localization/kinematic_state").value
                self.create_subscription(Odometry, topic, self.on_kinematic_state, KINEMATIC_STATE_QOS)

    def _number(self, name: str, default: float) -> float:
        return float(self.declare_parameter(name, default, NUMBER).value)

    @property
    def combined(self) -> bool:
        return len(self.categories) > 1

    def _relay_config(self) -> RelayConfig:
        run_id = self.declare_parameter("run_id", "").value or pathlib.Path(self.log_dir).name or "run"
        return RelayConfig(
            mode=self.link_mode,
            delay_us=round(self._number("delay_ms", 0.0) * 1000),
            delay_jitter_ratio=self._number("delay_jitter_ratio", 0.0),
            delay_seed=int(self._number("delay_seed", 0)),
            size_model=self.declare_parameter("size_model", "cpm").value,
            pad_objects=int(self._number("pad_objects", 0)),
            json_bytes_per_object=int(self._number("json_bytes_per_object", JSON_BYTES_PER_OBJECT)),
            loss_timeout_us=round(self._number("loss_timeout_ms", 500.0) * 1000),
            late_horizon_us=round(self._number("late_horizon_ms", 5000.0) * 1000),
            ns3_host=self.declare_parameter("ns3_host", "127.0.0.1").value,
            ns3_port=int(self._number("ns3_port", 50000)),
            run_id="_".join(run_id.split()),
            ready_timeout_s=self._number("ready_timeout_s", 60.0),
            origin_x=self._number("origin_x", 0.0),
            origin_y=self._number("origin_y", 0.0),
            ego_height_m=self._number("ego_height_m", 1.5),
            rsu_ranges=parse_rsu_ranges(self.declare_parameter("rsu_ranges", "").value),
            merge_wait_m=self._number("merge_wait_m", 50.0),
            merge_deadline_us=round(self._number("merge_deadline_ms", 20.0) * 1000),
        )

    def start_link(self) -> None:
        if self.relay is None:
            return
        sys.setswitchinterval(RELAY_SWITCH_INTERVAL_S)
        self.write_relay_config()
        if self.link_mode == "ns3":
            self._executor = SingleThreadedExecutor(context=self.context)
            self._executor.add_node(self)
            threading.Thread(target=self._executor.spin, name="ros-spin", daemon=True).start()
        self.relay.start()
        self.write_relay_config()
        self.get_logger().info(f"link ready: mode={self.link_mode} ns3={self.relay.ready}")

    def write_relay_config(self) -> None:
        path = log_path(self.log_dir, "relay_config.json")
        if path is None:
            return
        ready = self.relay.ready
        path.write_text(json.dumps({
            "link_mode": self.link_mode,
            "output_type": self.output_type,
            "categories": list(self.categories),
            "combine_timeout_us": self.combine_timeout_us,
            "relay": dataclasses.asdict(self.relay.config),
            "ns3_ready": None if ready is None else {"t_recv_us": self.relay.t_ready_us, **ready._asdict()},
            "switch_interval_s": sys.getswitchinterval(),
            "python": sys.version.split()[0],
        }, indent=2))

    def run(self, query: PushQuery) -> None:
        for t_row_recv_us, values in query.rows():
            record = row_to_record(query.column_names, values)
            try:
                message = self.output.from_record(record)
            except UnknownLabelError as exc:
                self.get_logger().error(f"seq={record.get('SEQ')}: {exc}; row skipped")
                continue
            t_publish_us = now_us()
            self.publisher.publish(message)
            t_publish_return_us = now_us()
            self.log.write([record["SEQ"], t_row_recv_us, t_publish_us, t_publish_return_us, record["T_KSQL_MS"],
                            message.header.stamp.sec, message.header.stamp.nanosec, len(message.objects)])

    def run_relayed(self, query: PushQuery) -> None:
        for t_row_recv_us, line in query.lines():
            record = row_to_record(query.column_names, parse_row(line))
            try:
                check_labels(record)
            except UnknownLabelError as exc:
                self.get_logger().error(f"seq={record.get('SEQ')}: {exc}; row skipped")
                continue
            self._relay_record(record, len(line), t_row_recv_us, {"t_ksql_ms": record["T_KSQL_MS"]})

    def run_combined(self, queries: dict[str, PushQuery]) -> None:
        inbox: queue.Queue = queue.Queue()

        def read(category: str, query: PushQuery) -> None:
            try:
                for t_recv_us, line in query.lines():
                    inbox.put((category, t_recv_us, line))
            except OSError as exc:
                self.get_logger().warning(f"push query of {category} failed: {exc}")
            finally:
                inbox.put((category, None, None))

        for category, query in queries.items():
            threading.Thread(target=read, args=(category, query), name=f"push-{category}", daemon=True).start()
        combiner = RowCombiner(self.categories, self.combine_timeout_us)
        try:
            while True:
                deadline = combiner.next_deadline_us()
                try:
                    category, t_recv_us, line = inbox.get(
                        timeout=None if deadline is None else max(0.0, (deadline - now_us()) / 1e6))
                except queue.Empty:
                    self._emit_units(combiner.expire(now_us()))
                    continue
                if line is None:
                    self.get_logger().warning(f"push query of {category} closed by ksqlDB")
                    return
                record = row_to_record(queries[category].column_names, parse_row(line))
                self._emit_units(combiner.add(category, t_recv_us, record, len(line)) + combiner.expire(now_us()))
        finally:
            self._emit_units(combiner.flush(now_us()))
            if combiner.late_rows or combiner.duplicate_rows:
                self.get_logger().warning(f"rows dropped while combining: late={combiner.late_rows} "
                                          f"duplicate={combiner.duplicate_rows}")

    def _emit_units(self, units: list[Unit]) -> None:
        for unit in units:
            record, tail = self._combined_record(unit)
            try:
                check_labels(record)
            except UnknownLabelError as exc:
                self.get_logger().error(f"seq={record['SEQ']}: {exc}; row skipped")
                continue
            if self.relay is None:
                message = self.output.from_record(record)
                t_publish_us = now_us()
                self.publisher.publish(message)
                t_publish_return_us = now_us()
                self.log.write([record["SEQ"], unit.t_ready_us, t_publish_us, t_publish_return_us, record["T_KSQL_MS"],
                                unit.stamp[0], unit.stamp[1], len(message.objects), *tail])
                continue
            self._relay_record(record, unit.row_bytes, unit.t_ready_us,
                               {"t_ksql_ms": record["T_KSQL_MS"], "tail": tail})

    def _relay_record(self, record: dict, row_bytes: int, t_row_recv_us: int, extra: dict) -> None:
        sim_time = record["SIM_TIME"]
        ranges = self.relay.config.rsu_ranges if self.relay.config.split else ()
        parts = split_by_range(record["OBJECTS"], [(r.x, r.y) for r in ranges]) if ranges else None
        relayed = self.relay.submit(record["SEQ"], len(record["OBJECTS"]), row_bytes, t_row_recv_us, sim_time["SEC"],
                                    sim_time["NANOSEC"], extra,
                                    objects_per_sender=None if parts is None else [len(p) for p in parts])
        if relayed is None:
            return
        if parts is None:
            payload = serialize_message(self.output.from_record(record))
        else:
            payload = merged_payload(record, parts, self.output)
        self.relay.attach(relayed, payload, now_us())

    def _combined_record(self, unit: Unit) -> tuple[dict, list]:
        vehicle, pedestrian = unit.row("vehicle"), unit.row("pedestrian")
        main = (vehicle or pedestrian).record
        record = {"SEQ": main["SEQ"], "SIM_TIME": main["SIM_TIME"], "T_KSQL_MS": main["T_KSQL_MS"],
                  "OBJECTS": unit.objects(self.categories)}
        tail = [len(pedestrian.record["OBJECTS"]) if pedestrian else "", "+".join(c for c in self.categories if unit.row(c)),
                pedestrian.record["SEQ"] if pedestrian else "", vehicle.t_recv_us if vehicle else "",
                pedestrian.t_recv_us if pedestrian else "", pedestrian.record["T_KSQL_MS"] if pedestrian else ""]
        return record, tail

    def on_published(self, message: Message) -> None:
        self.log.write([message.seq, message.t_row_recv_us, message.t_publish_us, message.t_publish_return_us,
                        message.extra["t_ksql_ms"], message.stamp_sec, message.stamp_nanosec,
                        message.n_objects_included, *message.extra.get("tail", [])])

    def on_kinematic_state(self, odometry: Odometry) -> None:
        t_recv_us = now_us()
        pose = odometry.pose.pose
        q = pose.orientation
        linear = odometry.twist.twist.linear
        config = self.relay.config
        self.relay.update_ego(ego_state(pose.position.x, pose.position.y, yaw_of_quaternion(q.x, q.y, q.z, q.w),
                                        linear.x, linear.y, config.origin_x, config.origin_y, t_recv_us))

    def close(self) -> None:
        if self.relay is not None:
            self.relay.close()
        if self._executor is not None:
            self._executor.shutdown(timeout_sec=2.0)
        self.log.close()


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] [%(asctime)s] [%(name)s]: %(message)s")
    node = RequestUnit()
    queries = {c: PushQuery(node.ksql_host, node.ksql_port, SQL_OF_CATEGORY[c], {"auto.offset.reset": "latest"})
               for c in node.categories}
    query = queries["vehicle"]
    failed = False
    try:
        node.start_link()
        for q in queries.values():
            q.open()
        node.get_logger().info(f"push query started: {query.column_names} categories={list(node.categories)}")
        if node.combined:
            node.run_combined(queries)
        elif node.relay is None:
            node.run(query)
            node.get_logger().warning("push query closed by ksqlDB")
        else:
            node.run_relayed(query)
            node.get_logger().warning("push query closed by ksqlDB")
    except KeyboardInterrupt:
        pass
    except RelayError as exc:
        node.get_logger().error(str(exc))
        failed = True
    finally:
        for q in queries.values():
            q.close()
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
