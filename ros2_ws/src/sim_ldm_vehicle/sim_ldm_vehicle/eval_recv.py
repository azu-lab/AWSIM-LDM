import signal

import rclpy
from autoware_perception_msgs.msg import DetectedObjects, PredictedObjects
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from sim_ldm_vehicle.cdr import stamp_and_count
from sim_ldm_vehicle.csv_log import CsvLog, log_path
from sim_ldm_vehicle.push_query import now_us

LOG_COLUMNS = ["t_eval_recv_us", "stamp_sec", "stamp_nanosec", "n_objects"]
MESSAGE_TYPES = {"detected": DetectedObjects, "predicted": PredictedObjects}


class EvalRecv(Node):
    def __init__(self):
        super().__init__("sim_ldm_eval_recv")
        topic = self.declare_parameter("topic", "/perception/object_recognition/detection/objects").value
        depth = self.declare_parameter("depth", 100).value
        log_dir = self.declare_parameter("log_dir", "").value
        message_type = self.declare_parameter("message_type", "detected").value
        if message_type not in MESSAGE_TYPES:
            raise ValueError(f"message_type must be one of {list(MESSAGE_TYPES)}: {message_type!r}")
        self.log = CsvLog(log_path(log_dir, "eval_recv.csv"), LOG_COLUMNS)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=depth, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(MESSAGE_TYPES[message_type], topic, self.on_message, qos, raw=True)

    def on_message(self, serialized: bytes) -> None:
        t_eval_recv_us = now_us()
        sec, nanosec, n_objects = stamp_and_count(serialized)
        self.log.write([t_eval_recv_us, sec, nanosec, n_objects])


def main() -> None:
    rclpy.init()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = EvalRecv()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.log.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
