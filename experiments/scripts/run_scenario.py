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
import sys
import time

import rclpy
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, MrmState, RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoutePoints
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

from drive_check import yaw_to_pose
from run_fig10 import BAG_TOPICS_REGEX, DETECTION_TOPIC, Fig10Driver, leftovers
from run_fig56 import awsim_config
from run_fig89 import (AUTOWARE_SH, AWSIM_SH, VEHICLE_BIN, VENV_PYTHON, WS_RAGE, CpuSampler, git_head, start, stop,
                       wait_autoware_loaded, wait_for_line)

LOCK = WS_RAGE / "experiments/LOCK"
INTERSECTION_DEBUG_REGEX = "^/planning/scenario_planning/lane_driving/behavior_planning/behavior_velocity_planner/debug/intersection/.*$"
REQUEST_NAME = "run_scenario"
PEDESTRIAN_BOX_M = (0.6, 0.6, 1.8)
API_MRM_QOS = 10
WARN_NAMES = re.compile(r"ndt|localization|concatenate|pose_initializer")
NDT_DIAG_PREFIX = "ndt_scan_matcher: "


class AutowareDied(Exception):
    pass


class ScenarioDriver(Fig10Driver):

    def __init__(self, run_dir: pathlib.Path):
        super().__init__(run_dir / "ego.csv", run_dir / "aeb_diag.csv", run_dir / "diag_errors.csv")
        self._clock_file = (run_dir / "clock.csv").open("w", newline="", buffering=1)
        self._clock = csv.writer(self._clock_file)
        self._clock.writerow(["t_wall_us", "sim_sec", "sim_nanosec"])
        self._last_clock_wall = 0.0
        self._mrm_file = (run_dir / "mrm_state.csv").open("w", newline="", buffering=1)
        self._mrm = csv.writer(self._mrm_file)
        self._mrm.writerow(["t_wall_us", "stamp_sec", "stamp_nanosec", "state", "behavior"])
        self._last_mrm = None
        self.sim_time = None
        self._warn_file = (run_dir / "diag_warns.csv").open("w", newline="", buffering=1)
        self._warn = csv.writer(self._warn_file)
        self._warn.writerow(["t_wall_us", "stamp_sec", "stamp_nanosec", "name", "level", "message"])
        self._ndt_file = (run_dir / "ndt_diag.csv").open("w", newline="", buffering=1)
        self._ndt = csv.writer(self._ndt_file)
        self._ndt.writerow(["t_wall_us", "stamp_sec", "stamp_nanosec", "name", "level", "message", "values"])
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(MrmState, "/api/fail_safe/mrm_state", self.on_mrm, API_MRM_QOS)

    def on_diagnostics(self, message) -> None:
        super().on_diagnostics(message)
        t_wall_us = time.time_ns() // 1000
        for status in message.status:
            level = status.level if isinstance(status.level, int) else int.from_bytes(status.level, "little")
            if level == 1 and WARN_NAMES.search(status.name):
                self._warn.writerow([t_wall_us, message.header.stamp.sec, message.header.stamp.nanosec, status.name,
                                     level, status.message])
            if status.name.startswith(NDT_DIAG_PREFIX):
                self._ndt.writerow([t_wall_us, message.header.stamp.sec, message.header.stamp.nanosec, status.name,
                                    level, status.message, json.dumps({kv.key: kv.value for kv in status.values})])

    def on_clock(self, message: Clock) -> None:
        self.sim_time = message.clock.sec + message.clock.nanosec * 1e-9
        now = time.time()
        if now - self._last_clock_wall < 0.1:
            return
        self._last_clock_wall = now
        self._clock.writerow([int(now * 1e6), message.clock.sec, message.clock.nanosec])

    def on_mrm(self, message: MrmState) -> None:
        key = (message.state, message.behavior)
        if key == self._last_mrm:
            return
        self._last_mrm = key
        self._mrm.writerow([time.time_ns() // 1000, message.stamp.sec, message.stamp.nanosec, message.state,
                            message.behavior])

    def close(self) -> None:
        super().close()
        self._clock_file.close()
        self._mrm_file.close()
        self._warn_file.close()
        self._ndt_file.close()


def scenario_settings(scenario: dict, args) -> tuple[dict, dict, dict]:
    resolved = scenario["resolved"]
    ego = resolved["ego"]
    pose = ego["initial_pose"]
    awsim = awsim_config(scenario["awsim"]["max_vehicle_count"], scenario["awsim"]["seed"])
    awsim["EgoPose"] = {"Position": {"x": pose["x"], "y": pose["y"], "z": pose["z"]},
                        "EulerAngles": {"x": 0.0, "y": 0.0, "z": pose["yaw_deg"]}}
    center = scenario["spec"]["intersection_center"]
    actors = []
    for spec, actor in zip(scenario["spec"]["actors"], resolved["actors"]):
        trigger = spec["trigger"]
        trigger_time = args.trigger_time if args.trigger_time is not None else trigger["time_s"]
        actors.append({
            "Name": spec["name"], "Kind": spec.get("kind", "vehicle"), "Prefab": spec["prefab"],
            "Path": [{"X": x, "Y": y, "Z": z} for x, y, z in actor["path"]],
            "StartS": actor["start_s_m"], "InitialSpeed": spec["initial_speed"],
            "TriggerType": trigger["type"],
            "TriggerPoint": {"X": actor["conflict"]["x"], "Y": actor["conflict"]["y"], "Z": 0.0},
            "TriggerTimeSec": trigger_time, "TriggerMinEgoSpeed": trigger["min_ego_speed"],
            "EgoPath": [{"X": x, "Y": y, "Z": z} for x, y, z in ego["path"]],
            "Acceleration": spec["acceleration"], "TargetSpeed": spec["target_speed"],
        })
    ldm = {
        "Host": "127.0.0.1", "Port": args.port, "Method": "category", "SendMode": "fixed_period",
        "PeriodSec": scenario["awsim"]["period_s"], "DisableVSync": True, "LogDir": "",
        "StaticVehicles": [{k: v[k] for k in ("Prefab", "X", "Y", "Z", "YawDeg")} for v in resolved["static_vehicles"]],
        "ScenarioActors": actors,
        "LdmRange": {"CenterX": center["x"], "CenterY": center["y"],
                     "RadiusM": args.ldm_range if args.ldm_range is not None else scenario["ldm_range_m"]},
        "Pedestrians": {"Enabled": getattr(args, "pedestrians", True), "LengthM": PEDESTRIAN_BOX_M[0],
                        "WidthM": PEDESTRIAN_BOX_M[1], "HeightM": PEDESTRIAN_BOX_M[2]},
    }
    stop_line = ego["stop_line"]
    drive = {"goal": (ego["goal"]["x"], ego["goal"]["y"], ego["goal"]["yaw_deg"]),
             "stop_line": (stop_line["x"], stop_line["y"]), "stop_line_heading_deg": stop_line["yaw_deg"],
             "engage_at_sim_s": scenario["run"]["engage_at_sim_s"]}
    return awsim, ldm, drive


def request_unit_categories(ldm: dict) -> str:
    return "vehicle,pedestrian" if ldm.get("Pedestrians", {}).get("Enabled") else "vehicle"


def died_components(log: pathlib.Path) -> list[str]:
    died = []
    for line in log.read_text(errors="replace").splitlines():
        if "user interrupted with ctrl-c" in line:
            break
        if "process has died" in line:
            match = re.search(r"__node:=(\S+)", line)
            died.append(match.group(1) if match else line[:120])
    return died


def drive(driver: ScenarioDriver, plan: dict, args, mark, autoware_log: pathlib.Path) -> str:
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
    request.goal = yaw_to_pose(*plan["goal"])
    driver.call(driver.set_route, request, "set_route_points")
    mark("route_set")
    driver.spin_until(lambda: driver.sim_time is not None and driver.sim_time >= plan["engage_at_sim_s"],
                      120.0, f"simulation time {plan['engage_at_sim_s']} s")
    died = died_components(autoware_log)
    if died:
        raise AutowareDied(died)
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
    plan["engaged_at_sim_s"] = driver.sim_time

    goal = plan["goal"]
    stop_line = plan["stop_line"]
    heading = math.radians(plan["stop_line_heading_deg"])
    begin = time.monotonic()
    stationary_since = None
    while time.monotonic() - begin < args.drive_timeout:
        rclpy.spin_once(driver, timeout_sec=0.05)
        pose = driver.log_ego()
        if pose is None:
            continue
        _, x, y, _, speed = pose
        route = driver.route_state.state if driver.route_state else -1
        if route == RouteState.ARRIVED or (math.hypot(x - goal[0], y - goal[1]) < 3.0 and abs(speed) < 0.1):
            return "arrived"
        now = time.monotonic()
        if abs(speed) >= args.stationary_speed:
            stationary_since = None
            continue
        stationary_since = stationary_since or now
        past_stop_line = (x - stop_line[0]) * math.cos(heading) + (y - stop_line[1]) * math.sin(heading) > 0
        if now - stationary_since >= (args.stuck_inside_s if past_stop_line else args.stuck_outside_s):
            return "stopped_inside" if past_stop_line else "stopped_before_stop_line"
    return "timeout"


def run_once(run_dir: pathlib.Path, scenario: dict, args) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    awsim, ldm, plan = scenario_settings(scenario, args)
    ldm["LogDir"] = str(run_dir)
    (run_dir / "awsim.json").write_text(json.dumps(awsim, indent=2))
    (run_dir / "ldm.json").write_text(json.dumps(ldm, indent=2))
    (run_dir / "scenario.json").write_text(json.dumps(scenario, indent=2, ensure_ascii=False))
    result = {"scenario": scenario["name"], "link_mode": args.link_mode, "delay_ms": args.delay_ms,
              "trigger_time_s": ldm["ScenarioActors"][0]["TriggerTimeSec"] if ldm["ScenarioActors"] else None,
              "ldm_range_m": ldm["LdmRange"]["RadiusM"], "status": "error"}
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
        request_unit_args = ["-p", f"log_dir:={run_dir}", "-p", f"output_topic:={DETECTION_TOPIC}",
                             "-p", f"link_mode:={args.link_mode}", "-p", f"categories:={request_unit_categories(ldm)}"]
        if args.link_mode != "direct":
            request_unit_args += ["-p", f"delay_ms:={args.delay_ms}"]
        processes["request_unit"] = start([VEHICLE_BIN / "request_unit", "--ros-args", *request_unit_args],
                                          run_dir / "request_unit.log")
        if not wait_for_line(run_dir / "request_unit.log", "push query started", 30.0, processes["request_unit"]):
            result["status"] = "push query did not start"
            return result
        regex = BAG_TOPICS_REGEX + ("|" + INTERSECTION_DEBUG_REGEX if args.record_intersection_debug else "")
        processes["bag"] = start(["ros2", "bag", "record", "-s", "mcap", "-o", run_dir / "bag", "-e", regex],
                                 run_dir / "bag.log")
        processes["autoware"] = start([AUTOWARE_SH, "use_object_recognition_detection:=false", "rviz:=false"],
                                      run_dir / "autoware.log")
        sessions["autoware"] = processes["autoware"].pid
        if wait_autoware_loaded(run_dir / "autoware.log", processes["autoware"], args.autoware_quiet,
                                args.autoware_timeout) is None:
            result["status"] = "autoware did not finish loading"
            return result
        mark("autoware_loaded")
        processes["awsim"] = start([AWSIM_SH, "--json_path", run_dir / "awsim.json", "--ldm_config", run_dir / "ldm.json",
                                    "-logFile", run_dir / "awsim_player.log"], run_dir / "awsim_stdout.log")
        sessions["awsim"] = processes["awsim"].pid
        mark("awsim_started")
        driver = ScenarioDriver(run_dir)
        result["status"] = drive(driver, plan, args, mark, run_dir / "autoware.log")
        died = died_components(run_dir / "autoware.log")
        if died:
            result["status"] = f"error: autoware component died: {' '.join(died)}"
        result["engaged_at_sim_s"] = plan.get("engaged_at_sim_s")
        mark("drive_end")
        dead = [name for name, p in processes.items() if p.poll() is not None]
        if dead:
            result["exited_early"] = dead
    except AutowareDied as exc:
        result["status"] = f"error: autoware component died: {' '.join(exc.args[0])}"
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
    parser.add_argument("scenario", type=pathlib.Path, help="experiments/configs/scenarios/*.json")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--link-mode", choices=["direct", "passthrough"], default="direct",
                        help="use run_eval.py for ns3")
    parser.add_argument("--delay-ms", type=float, default=0.0, help="added delay (passthrough only)")
    parser.add_argument("--trigger-time", type=float, default=None, help="override T_trig of the scenario [s]")
    parser.add_argument("--ldm-range", type=float, default=None, help="override the LDM range R of the scenario [m]")
    parser.add_argument("--record-intersection-debug", action="store_true", help="also record the debug output of the intersection module")
    parser.add_argument("--no-pedestrians", dest="pedestrians", action="store_false",
                        help="do not run the pedestrian manager")
    parser.add_argument("--request-name", default=REQUEST_NAME, help="name written to the first line of experiments/LOCK")
    parser.add_argument("--retries", type=int, default=2, help="number of retries for runs in which an Autoware component crashed")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--localization-timeout", type=float, default=300.0)
    parser.add_argument("--engage-attempts", type=int, default=10)
    parser.add_argument("--drive-timeout", type=float, default=240.0, help="time limit after engaging autonomous driving [s]")
    parser.add_argument("--stationary-speed", type=float, default=0.05)
    parser.add_argument("--stuck-inside-s", type=float, default=30.0, help="end the run after the ego vehicle stays stopped beyond the stop line this long [s]")
    parser.add_argument("--stuck-outside-s", type=float, default=90.0, help="end the run after the ego vehicle stays stopped before the stop line this long [s]")
    parser.add_argument("--autoware-quiet", type=float, default=10.0)
    parser.add_argument("--autoware-timeout", type=float, default=180.0)
    parser.add_argument("--tag", default="", help="suffix of the output directory name")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if os.environ.get("ROS_DOMAIN_ID") != "117" or not VEHICLE_BIN.exists():
        print("source env.sh first (ROS_DOMAIN_ID=117) and build ros2_ws", file=sys.stderr)
        return 2
    if args.link_mode == "direct" and args.delay_ms:
        print("--delay-ms needs --link-mode passthrough", file=sys.stderr)
        return 2
    scenario = json.loads(args.scenario.read_text())
    if "resolved" not in scenario:
        print(f"run lanelet_path.py fill {args.scenario} first", file=sys.stderr)
        return 2
    found = leftovers()
    if found:
        print(f"other processes are running; stop them first:\n{found}", file=sys.stderr)
        return 2
    try:
        with LOCK.open("x") as f:
            f.write(f"{args.request_name}\n{datetime.datetime.now().isoformat(timespec='seconds')}\n")
    except FileExistsError:
        print(f"{LOCK} exists; another measurement is running:\n{LOCK.read_text()}", file=sys.stderr)
        return 2

    try:
        condition = f"{args.link_mode}" + (f"_d{int(args.delay_ms):04d}" if args.link_mode != "direct" else "")
        suffix = f"_{scenario['name']}_{condition}" + (f"_{args.tag}" if args.tag else "")
        out = args.out or WS_RAGE / "experiments/raw" / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + suffix)
        out.mkdir(parents=True, exist_ok=True)
        (out / "conditions.json").write_text(json.dumps({
            "scenario": str(args.scenario.relative_to(WS_RAGE) if args.scenario.is_absolute() else args.scenario),
            "link_mode": args.link_mode, "delay_ms": args.delay_ms, "trigger_time_override": args.trigger_time,
            "ldm_range_override": args.ldm_range, "repeats": args.repeats, "pedestrians": args.pedestrians,
            "end_conditions": {"drive_timeout_s": args.drive_timeout, "stationary_speed": args.stationary_speed,
                               "stuck_inside_s": args.stuck_inside_s, "stuck_outside_s": args.stuck_outside_s},
            "ws_rage": git_head(WS_RAGE), "awsim": git_head(WS_RAGE / "AWSIM_v2"),
        }, indent=2))
        rclpy.init()
        failed = 0
        try:
            index = 0
            for repeat in range(args.repeats):
                for attempt in range(args.retries + 1):
                    index += 1
                    result = run_once(out / f"run_{index:02d}", scenario, args)
                    print(json.dumps(result), flush=True)
                    deadline = time.monotonic() + 60.0
                    while leftovers() and time.monotonic() < deadline:
                        time.sleep(2.0)
                    if leftovers():
                        print(f"processes left after run {index}; abort:\n{leftovers()}", file=sys.stderr)
                        return 1
                    if not result["status"].startswith("error: autoware component died"):
                        break
                failed += result["status"] not in ("arrived", "stopped_inside", "stopped_before_stop_line")
        finally:
            rclpy.shutdown()
        print(f"output: {out}")
        return 1 if failed else 0
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
