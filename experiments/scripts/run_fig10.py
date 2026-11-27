#!/usr/bin/env python3

import argparse
import csv
import datetime
import json
import math
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time

import rclpy
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoutePoints
from diagnostic_msgs.msg import DiagnosticArray

from drive_check import DriveCheck, yaw_to_pose
from run_fig56 import awsim_config
from run_fig89 import (AUTOWARE_SH, AWSIM_SH, LEFTOVER_PATTERN, VEHICLE_BIN, VENV_PYTHON, WS_RAGE, CpuSampler, git_head,
                       start, stop, wait_autoware_loaded, wait_for_line)

GOAL = (81394.2, 50005.8, 98.1)
STOPPED_VEHICLE = {"Prefab": "Taxi", "X": 81401.17, "Y": 49957.47, "Z": 41.0, "YawDeg": 98.6}
STOP_LINE = (81390.1, 49925.4)
STOP_LINE_HEADING_DEG = 33.7

DETECTION_TOPIC = "/perception/object_recognition/detection/objects"
SIDE_TOPIC = "/sim_ldm/detection/objects"

BAG_TOPICS_REGEX = (
    "^(/localization/kinematic_state"
    "|/perception/object_recognition/(objects|objects_fused|tracking/objects|detection/objects)"
    f"|{SIDE_TOPIC}"
    "|/external/v2x/objects"
    "|/perception/traffic_light_recognition/traffic_signals"
    "|/planning/scenario_planning/trajectory"
    "|/planning/planning_factors/.*"
    "|/planning/path_candidate/.*"
    "|/planning/cooperate_status/.*"
    "|/api/planning/(velocity_factors|steering_factors)"
    "|/api/(operation_mode/state|routing/state|motion/state|fail_safe/mrm_state|localization/initialization_state)"
    "|/control/command/control_cmd)$"
)

DIAG_GRAPH_TOPICS_REGEX = "^(/diagnostics_graph/(struct|status)|/system/operation_mode/availability)$"

CONDITIONS = {
    "ldm": {"autoware_args": ["use_object_recognition_detection:=false"], "request_unit_topic": DETECTION_TOPIC},
    "onboard": {"autoware_args": [], "request_unit_topic": SIDE_TOPIC},
}

LEFTOVER_PATTERN_FIG10 = LEFTOVER_PATTERN + r"|[r]os2 bag record|[r]viz2"


def leftovers() -> str:
    return subprocess.run(["pgrep", "-fa", LEFTOVER_PATTERN_FIG10], capture_output=True, text=True).stdout.strip()

AUTOWARE_RVIZ = WS_RAGE / "autoware/install/autoware_launch/share/autoware_launch/rviz/autoware.rviz"
RVIZ_VIEW = {"X": 81392.0, "Y": 49940.0, "Scale": 18.0, "Angle": math.radians(STOP_LINE_HEADING_DEG - 90.0)}


class Fig10Driver(DriveCheck):

    def __init__(self, ego_log: pathlib.Path, aeb_log: pathlib.Path, diag_error_log: pathlib.Path):
        super().__init__()
        self._ego_file = ego_log.open("w", newline="", buffering=1)
        self._ego = csv.writer(self._ego_file)
        self._ego.writerow(["t_wall_us", "stamp_sec", "stamp_nanosec", "x", "y", "yaw_deg", "speed", "route_state",
                            "operation_mode"])
        self._aeb_file = aeb_log.open("w", newline="", buffering=1)
        self._aeb = csv.writer(self._aeb_file)
        self._aeb.writerow(["t_wall_us", "stamp_sec", "stamp_nanosec", "level", "message"])
        self._diag_error_file = diag_error_log.open("w", newline="", buffering=1)
        self._diag_error = csv.writer(self._diag_error_file)
        self._diag_error.writerow(["t_wall_us", "stamp_sec", "stamp_nanosec", "name", "hardware_id", "level", "message"])
        self._last_stamp = None
        self.latest_pose = None
        self.create_subscription(DiagnosticArray, "/diagnostics", self.on_diagnostics, 100)

    def on_diagnostics(self, message: DiagnosticArray) -> None:
        t_wall_us = time.time_ns() // 1000
        for status in message.status:
            level = status.level if isinstance(status.level, int) else int.from_bytes(status.level, "little")
            if "aeb" in status.name or "emergency_braking" in status.name:
                self._aeb.writerow([t_wall_us, message.header.stamp.sec, message.header.stamp.nanosec, level,
                                    status.message])
            if level >= 2:
                self._diag_error.writerow([t_wall_us, message.header.stamp.sec, message.header.stamp.nanosec,
                                           status.name, status.hardware_id, level, status.message])

    def log_ego(self) -> tuple | None:
        odom = self.odometry
        if odom is None or odom.header.stamp == self._last_stamp:
            return None
        self._last_stamp = odom.header.stamp
        p = odom.pose.pose.position
        q = odom.pose.pose.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        speed = odom.twist.twist.linear.x
        route = self.route_state.state if self.route_state else -1
        mode = self.operation_mode.mode if self.operation_mode else -1
        t_wall_us = time.time_ns() // 1000
        self._ego.writerow([t_wall_us, odom.header.stamp.sec, odom.header.stamp.nanosec, f"{p.x:.3f}", f"{p.y:.3f}",
                            f"{yaw:.2f}", f"{speed:.3f}", route, mode])
        self.latest_pose = (t_wall_us, p.x, p.y, yaw, speed)
        return self.latest_pose

    def close(self) -> None:
        self._ego_file.close()
        self._aeb_file.close()
        self._diag_error_file.close()


def write_rviz_config(path: pathlib.Path) -> None:
    text = AUTOWARE_RVIZ.read_text()
    head, sep, rest = text.partition("  Views:\n    Current:\n")
    current, saved_sep, tail = rest.partition("    Saved:\n")
    if not sep or not saved_sep:
        raise RuntimeError(f"unexpected layout of {AUTOWARE_RVIZ}")
    replaced = {"Target Frame": "map", **{k: repr(v) for k, v in RVIZ_VIEW.items()}}
    lines = []
    for line in current.splitlines(keepends=True):
        key = line.strip().split(":", 1)[0]
        lines.append(f"      {key}: {replaced[key]}\n" if line.startswith("      ") and not line.startswith("       ")
                     and key in replaced else line)
    tail = tail.replace("  Hide Left Dock: false\n", "  Hide Left Dock: true\n")
    path.write_text(head + sep + "".join(lines) + saved_sep + tail)


def find_window(name_pattern: str, timeout_s: float) -> str | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        tree = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True).stdout
        for line in tree.splitlines():
            match = re.match(r"\s*(0x[0-9a-f]+) \"([^\"]*)\": \(.*\)\s+(\d+)x(\d+)", line)
            if match and re.search(name_pattern, match.group(2)) and int(match.group(3)) > 800:
                return match.group(1)
        time.sleep(1.0)
    return None


class Screenshotter(threading.Thread):

    def __init__(self, window_id: str, out_dir: pathlib.Path, driver: Fig10Driver, period_s: float):
        super().__init__(daemon=True)
        self._window_id = window_id
        self._out_dir = out_dir
        self._driver = driver
        self._period_s = period_s
        self._stopped = threading.Event()

    def run(self) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        with (self._out_dir / "screens.csv").open("w", newline="", buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow(["index", "t_wall_us", "ego_t_wall_us", "x", "y", "yaw_deg", "speed"])
            index = 0
            while not self._stopped.wait(self._period_s):
                pose = self._driver.latest_pose
                t_wall_us = time.time_ns() // 1000
                path = self._out_dir / f"screen_{index:04d}.png"
                subprocess.run(["import", "-silent", "-window", self._window_id, str(path)], capture_output=True)
                if pose is not None:
                    writer.writerow([index, t_wall_us, pose[0], f"{pose[1]:.3f}", f"{pose[2]:.3f}", f"{pose[3]:.2f}",
                                     f"{pose[4]:.3f}"])
                else:
                    writer.writerow([index, t_wall_us, "", "", "", "", ""])
                index += 1

    def stop(self) -> None:
        self._stopped.set()
        self.join(timeout=5.0)


def drive(driver: Fig10Driver, args, mark, screenshotter_factory) -> str:
    driver.spin_until(lambda: driver.localization_state is not None
                      and driver.localization_state.state == LocalizationInitializationState.INITIALIZED,
                      args.localization_timeout, "localization initialized")
    mark("localization_initialized")
    driver.spin_until(lambda: driver.route_state is not None, 60.0, "route state")
    if driver.route_state.state != RouteState.UNSET:
        driver.call(driver.clear_route, ClearRoute.Request(), "clear_route")
        driver.spin_until(lambda: driver.route_state.state == RouteState.UNSET, 30.0, "route cleared")
    request = SetRoutePoints.Request()
    request.header.frame_id = "map"
    request.goal = yaw_to_pose(*GOAL)
    driver.call(driver.set_route, request, "set_route_points")
    mark("route_set")
    for attempt in range(args.engage_attempts):
        driver.spin_until(lambda: driver.operation_mode is not None
                          and driver.operation_mode.is_autonomous_mode_available, 120.0, "autonomous mode available")
        try:
            driver.call(driver.engage, ChangeOperationMode.Request(), "change_to_autonomous")
            break
        except RuntimeError as exc:
            if attempt == args.engage_attempts - 1:
                raise
            driver.get_logger().warning(f"{exc}; retry")
            driver.spin_until(lambda deadline=time.monotonic() + 1.0: time.monotonic() > deadline, 5.0, "retry wait")
    mark("engaged")
    screenshotter = screenshotter_factory()

    heading = math.radians(STOP_LINE_HEADING_DEG)
    start = time.monotonic()
    stationary_since = None
    try:
        while time.monotonic() - start < args.drive_timeout:
            rclpy.spin_once(driver, timeout_sec=0.05)
            pose = driver.log_ego()
            if pose is None:
                continue
            _, x, y, _, speed = pose
            route = driver.route_state.state if driver.route_state else -1
            if route == RouteState.ARRIVED or (math.hypot(x - GOAL[0], y - GOAL[1]) < 3.0 and abs(speed) < 0.1):
                return "arrived"
            now = time.monotonic()
            if abs(speed) >= args.stationary_speed:
                stationary_since = None
                continue
            stationary_since = stationary_since or now
            past_stop_line = (x - STOP_LINE[0]) * math.cos(heading) + (y - STOP_LINE[1]) * math.sin(heading) > 0
            if now - stationary_since >= (args.stuck_inside_s if past_stop_line else args.stuck_outside_s):
                return "stopped_inside" if past_stop_line else "stopped_before_stop_line"
        return "timeout"
    finally:
        if screenshotter is not None:
            screenshotter.stop()


def run_once(run_dir: pathlib.Path, condition: str, args) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = CONDITIONS[condition]
    (run_dir / "awsim.json").write_text(json.dumps(awsim_config(0, args.seed), indent=2))
    (run_dir / "ldm.json").write_text(json.dumps({
        "Host": "127.0.0.1", "Port": args.port, "Method": "category", "SendMode": "fixed_period",
        "PeriodSec": args.period, "DisableVSync": True, "LogDir": str(run_dir), "StaticVehicles": [STOPPED_VEHICLE],
    }, indent=2))
    result = {"condition": condition, "status": "error", "screenshots": args.screenshots}
    timeline = {}
    t0 = time.monotonic()

    def mark(name: str) -> None:
        timeline[name] = round(time.monotonic() - t0, 1)

    sessions = {}
    sampler = CpuSampler(run_dir / "cpu.csv", sessions)
    sampler.start()
    ingest_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    processes = {}
    driver = None
    try:
        processes["ingest"] = start([VENV_PYTHON, "-m", "ldm_server.ingest", "--port", args.port, "--log-dir", run_dir],
                                    run_dir / "ingest.log", cwd=WS_RAGE / "ldm_server", env=ingest_env)
        processes["request_unit"] = start([VEHICLE_BIN / "request_unit", "--ros-args", "-p", f"log_dir:={run_dir}",
                                           "-p", f"output_topic:={spec['request_unit_topic']}"],
                                          run_dir / "request_unit.log")
        if not wait_for_line(run_dir / "request_unit.log", "push query started", 30.0, processes["request_unit"]):
            result["status"] = "push query did not start"
            return result
        regex = BAG_TOPICS_REGEX + ("|" + DIAG_GRAPH_TOPICS_REGEX if args.record_diag_graph else "")
        processes["bag"] = start(["ros2", "bag", "record", "-s", "mcap", "-o", run_dir / "bag", "-e", regex],
                                 run_dir / "bag.log")
        rviz_args = ["rviz:=false"]
        if args.screenshots:
            write_rviz_config(run_dir / "fig10.rviz")
            rviz_args = ["rviz:=true", f"rviz_config:={run_dir / 'fig10.rviz'}"]
        processes["autoware"] = start([AUTOWARE_SH, *spec["autoware_args"], *rviz_args], run_dir / "autoware.log")
        sessions["autoware"] = processes["autoware"].pid
        if wait_autoware_loaded(run_dir / "autoware.log", processes["autoware"], args.autoware_quiet,
                                args.autoware_timeout) is None:
            result["status"] = "autoware did not finish loading"
            return result
        mark("autoware_loaded")
        window_id = None
        if args.screenshots:
            window_id = find_window(r"RViz", 60.0)
            if window_id is None:
                result["status"] = "rviz window not found"
                return result

        processes["awsim"] = start([AWSIM_SH, "--json_path", run_dir / "awsim.json", "--ldm_config", run_dir / "ldm.json",
                                    "-logFile", run_dir / "awsim_player.log", *args.awsim_args],
                                   run_dir / "awsim_stdout.log")
        sessions["awsim"] = processes["awsim"].pid
        mark("awsim_started")

        driver = Fig10Driver(run_dir / "ego.csv", run_dir / "aeb_diag.csv", run_dir / "diag_errors.csv")

        def screenshotter_factory():
            if window_id is None:
                return None
            shooter = Screenshotter(window_id, run_dir / "screens", driver, args.screenshot_period)
            shooter.start()
            return shooter

        result["status"] = drive(driver, args, mark, screenshotter_factory)
        mark("drive_end")
        dead = [name for name, p in processes.items() if p.poll() is not None]
        if dead:
            result["exited_early"] = dead
    except (TimeoutError, RuntimeError) as exc:
        result["status"] = f"error: {exc}"
    finally:
        for name in ["bag", "awsim", "request_unit", "ingest"]:
            if name in processes:
                stop(processes[name], signal.SIGTERM if name == "awsim" else signal.SIGINT)
        if "autoware" in processes:
            stop(processes["autoware"], signal.SIGINT, timeout_s=40.0)
        if driver is not None:
            driver.close()
            driver.destroy_node()
        sampler.stop()
        mark("stopped")
        result["timeline_s"] = timeline
        (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=["ldm", "onboard"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--screenshots", action="store_true", help="launch RViz and take screenshots (separately from measurement runs)")
    parser.add_argument("--screenshot-period", type=float, default=0.5)
    parser.add_argument("--record-diag-graph", action="store_true", help="also record the state of the diagnostic graph in the rosbag")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--period", type=float, default=0.1, help="sending period of the managers [s]")
    parser.add_argument("--localization-timeout", type=float, default=300.0)
    parser.add_argument("--engage-attempts", type=int, default=10)
    parser.add_argument("--drive-timeout", type=float, default=240.0, help="time limit after engaging autonomous driving [s]")
    parser.add_argument("--stationary-speed", type=float, default=0.05)
    parser.add_argument("--stuck-inside-s", type=float, default=30.0, help="end the run after the ego vehicle stays stopped beyond the stop line this long [s]")
    parser.add_argument("--stuck-outside-s", type=float, default=90.0, help="end the run after the ego vehicle stays stopped before the stop line this long [s]")
    parser.add_argument("--autoware-quiet", type=float, default=10.0)
    parser.add_argument("--autoware-timeout", type=float, default=180.0)
    parser.add_argument("--awsim-args", nargs="*", default=[], help="additional arguments for the AWSIM executable")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if os.environ.get("ROS_DOMAIN_ID") != "117" or not VEHICLE_BIN.exists():
        print("source env.sh first (ROS_DOMAIN_ID=117) and build ros2_ws", file=sys.stderr)
        return 2
    found = leftovers()
    if found:
        print(f"other processes are running; stop them first:\n{found}", file=sys.stderr)
        return 2

    suffix = "_fig10_screens" if args.screenshots else "_fig10"
    out = args.out or WS_RAGE / "experiments/raw" / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + suffix)
    out.mkdir(parents=True, exist_ok=True)
    (out / "conditions.json").write_text(json.dumps({
        "conditions": {c: CONDITIONS[c] for c in args.conditions}, "repeats": args.repeats,
        "screenshots": args.screenshots, "record_diag_graph": args.record_diag_graph, "seed": args.seed, "goal": GOAL, "stopped_vehicle": STOPPED_VEHICLE,
        "max_vehicle_count": 0, "manager": {"Method": "category", "SendMode": "fixed_period", "PeriodSec": args.period},
        "end_conditions": {"drive_timeout_s": args.drive_timeout, "stationary_speed": args.stationary_speed,
                           "stop_line": STOP_LINE, "stuck_inside_s": args.stuck_inside_s,
                           "stuck_outside_s": args.stuck_outside_s},
        "ws_rage": git_head(WS_RAGE), "awsim": git_head(WS_RAGE / "AWSIM_v2"), "awsim_args": args.awsim_args,
    }, indent=2))

    rclpy.init()
    failed = 0
    try:
        for repeat in range(args.repeats):
            for condition in args.conditions:
                result = run_once(out / f"{condition}_{repeat + 1:02d}", condition, args)
                print(json.dumps(result), flush=True)
                failed += result["status"] not in ("arrived", "stopped_inside", "stopped_before_stop_line")
                deadline = time.monotonic() + 60.0
                while leftovers() and time.monotonic() < deadline:
                    time.sleep(2.0)
                if leftovers():
                    print(f"processes left after {condition} #{repeat + 1}; abort:\n{leftovers()}", file=sys.stderr)
                    return 1
    finally:
        rclpy.shutdown()
    print(f"output: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
