import signal

import rclpy
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState
from autoware_perception_msgs.msg import PredictedObjects, TrackedObjects
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from sim_ldm_vehicle.cdr import stamp_and_count
from sim_ldm_vehicle.csv_log import CsvLog, log_path
from sim_ldm_vehicle.push_query import now_us

OBJECT_TOPICS = {
    "tracking": (TrackedObjects, "/perception/object_recognition/tracking/objects"),
    "prediction": (PredictedObjects, "/perception/object_recognition/objects"),
}
OBJECTS_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
API_STATE_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)


class AutowareMonitor(Node):
    def __init__(self):
        super().__init__("sim_ldm_autoware_monitor")
        log_dir = self.declare_parameter("log_dir", "").value
        self.objects_log = CsvLog(log_path(log_dir, "autoware_objects.csv"),
                                  ["t_recv_us", "stage", "stamp_sec", "stamp_nanosec", "n_objects"])
        self.state_log = CsvLog(log_path(log_dir, "autoware_state.csv"), ["t_recv_us", "localization_state"])
        for stage, (message_type, topic) in OBJECT_TOPICS.items():
            self.create_subscription(message_type, topic, lambda raw, s=stage: self.on_objects(s, raw), OBJECTS_QOS,
                                     raw=True)
        self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                 self.on_localization_state, API_STATE_QOS)

    def on_objects(self, stage: str, serialized: bytes) -> None:
        t_recv_us = now_us()
        self.objects_log.write([t_recv_us, stage, *stamp_and_count(serialized)])

    def on_localization_state(self, message: LocalizationInitializationState) -> None:
        self.state_log.write([now_us(), message.state])

    def close(self) -> None:
        self.objects_log.close()
        self.state_log.close()


def main() -> None:
    rclpy.init()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = AutowareMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
