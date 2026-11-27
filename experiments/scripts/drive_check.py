#!/usr/bin/env python3

import argparse
import csv
import math
import sys
import time

import rclpy
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, OperationModeState, RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoutePoints
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

API_STATE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_to_pose(x: float, y: float, yaw_deg: float) -> Pose:
    pose = Pose()
    pose.position.x = x
    pose.position.y = y
    yaw = math.radians(yaw_deg)
    pose.orientation.z = math.sin(yaw / 2)
    pose.orientation.w = math.cos(yaw / 2)
    return pose


class DriveCheck(Node):
    def __init__(self):
        super().__init__("sim_ldm_drive_check")
        self.localization_state = None
        self.route_state = None
        self.operation_mode = None
        self.odometry = None
        self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                 lambda m: setattr(self, "localization_state", m), API_STATE_QOS)
        self.create_subscription(RouteState, "/api/routing/state", lambda m: setattr(self, "route_state", m), API_STATE_QOS)
        self.create_subscription(OperationModeState, "/api/operation_mode/state",
                                 lambda m: setattr(self, "operation_mode", m), API_STATE_QOS)
        self.create_subscription(Odometry, "/localization/kinematic_state", lambda m: setattr(self, "odometry", m), 10)
        self.clear_route = self.create_client(ClearRoute, "/api/routing/clear_route")
        self.set_route = self.create_client(SetRoutePoints, "/api/routing/set_route_points")
        self.engage = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_autonomous")

    def spin_until(self, condition, timeout_s: float, what: str) -> None:
        deadline = time.monotonic() + timeout_s
        while not condition():
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out after {timeout_s:.0f}s waiting for {what}")
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info(f"ok: {what}")

    def call(self, client, request, what: str):
        self.spin_until(lambda: client.service_is_ready(), 60.0, f"service {what}")
        future = client.call_async(request)
        self.spin_until(future.done, 30.0, f"response of {what}")
        response = future.result()
        if not response.status.success:
            raise RuntimeError(f"{what} failed: {response.status.message}")
        return response


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"), required=True)
    parser.add_argument("--log", default=None, help="CSV file for the position and speed of the ego vehicle")
    parser.add_argument("--timeout", type=float, default=180.0, help="time limit after engaging autonomous driving [s]")
    parser.add_argument("--arrive-radius", type=float, default=3.0)
    args = parser.parse_args()

    rclpy.init()
    node = DriveCheck()
    log_file = None
    try:
        node.spin_until(lambda: node.localization_state is not None
                        and node.localization_state.state == LocalizationInitializationState.INITIALIZED,
                        300.0, "localization initialized")
        node.spin_until(lambda: node.route_state is not None, 60.0, "route state")
        if node.route_state.state != RouteState.UNSET:
            node.call(node.clear_route, ClearRoute.Request(), "clear_route")
            node.spin_until(lambda: node.route_state.state == RouteState.UNSET, 30.0, "route cleared")
        request = SetRoutePoints.Request()
        request.header.frame_id = "map"
        request.goal = yaw_to_pose(*args.goal)
        node.call(node.set_route, request, "set_route_points")
        node.spin_until(lambda: node.operation_mode is not None and node.operation_mode.is_autonomous_mode_available,
                        120.0, "autonomous mode available")
        node.call(node.engage, ChangeOperationMode.Request(), "change_to_autonomous")

        writer = None
        if args.log:
            log_file = open(args.log, "w", newline="")
            writer = csv.writer(log_file)
            writer.writerow(["t_wall_us", "stamp_sec", "stamp_nanosec", "x", "y", "yaw_deg", "speed", "route_state"])
        start = time.monotonic()
        last_stamp = None
        while time.monotonic() - start < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
            odom = node.odometry
            if odom is None or odom.header.stamp == last_stamp:
                continue
            last_stamp = odom.header.stamp
            p = odom.pose.pose.position
            q = odom.pose.pose.orientation
            yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
            speed = odom.twist.twist.linear.x
            route = node.route_state.state if node.route_state else -1
            if writer:
                writer.writerow([time.time_ns() // 1000, odom.header.stamp.sec, odom.header.stamp.nanosec,
                                 f"{p.x:.3f}", f"{p.y:.3f}", f"{yaw:.2f}", f"{speed:.3f}", route])
            if route == RouteState.ARRIVED or (math.hypot(p.x - args.goal[0], p.y - args.goal[1]) < args.arrive_radius
                                               and abs(speed) < 0.1):
                node.get_logger().info(f"arrived after {time.monotonic() - start:.1f}s at ({p.x:.1f}, {p.y:.1f})")
                return 0
        node.get_logger().error(f"did not arrive within {args.timeout:.0f}s")
        return 1
    finally:
        if log_file:
            log_file.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
