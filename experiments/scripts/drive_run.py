from __future__ import annotations

import math
import pathlib
import time

from run_fig56 import EGO_POSE, awsim_config

PERCEPTIONS = ("v2x", "onboard", "fused")
SIDE_TOPIC = "/sim_ldm/detection/objects"
V2X_TOPIC = "/external/v2x/objects"
FUSED_TOPIC = "/perception/object_recognition/objects_fused"
GROUND_TRUTH_EVERY_N_STEPS = 5
GOAL_REACHED_M = 3.0

DRIVE_RUN_DEFAULTS = {"drive_timeout": 480.0, "stuck_s": 120.0, "background_pedestrians": True,
                      "spawn_near_route": True, "ground_truth_every_n_steps": GROUND_TRUTH_EVERY_N_STEPS}


def autoware_args(perception: str, lidar_model: str | None = None) -> list[str]:
    if perception not in PERCEPTIONS:
        raise ValueError(f"perception must be one of {PERCEPTIONS}: {perception}")
    if perception == "v2x":
        if lidar_model:
            raise ValueError(f"lidar_model ({lidar_model}) is used only with perception onboard or fused")
        return ["use_object_recognition_detection:=false"]
    args = [f"lidar_detection_model:={lidar_model}"] if lidar_model else []
    if perception == "fused":
        args += [f"planning_input_objects_topic_name:={FUSED_TOPIC}", f"control_input_objects_topic_name:={FUSED_TOPIC}"]
    return args


def request_unit_topic(perception: str, detection_topic: str) -> str:
    return {"v2x": detection_topic, "onboard": SIDE_TOPIC, "fused": V2X_TOPIC}[perception]


def request_unit_output_type(perception: str) -> str:
    return "predicted" if perception == "fused" else "detected"


def ldm_circles(scenario: dict, radius_m: float | None = None) -> list[dict]:
    return [{"Name": r["Name"], "CenterX": r["CenterX"], "CenterY": r["CenterY"],
             "RadiusM": radius_m if radius_m is not None else r["RadiusM"]}
            for r in scenario["resolved"]["ldm_ranges"]]


def drive_settings(scenario: dict, run_args, vehicles: int, seed: int) -> tuple[dict, dict, dict]:
    from run_scenario import PEDESTRIAN_BOX_M

    resolved = scenario["resolved"]
    ego = resolved["ego"]
    awsim = awsim_config(vehicles, seed)
    pose = ego["initial_pose"]
    if not pose.get("default"):
        awsim["EgoPose"] = {"Position": {"x": pose["x"], "y": pose["y"], "z": pose["z"]},
                            "EulerAngles": {"x": 0.0, "y": 0.0, "z": pose["yaw_deg"]}}
    else:
        awsim["EgoPose"] = EGO_POSE
    pedestrians = getattr(run_args, "pedestrians", True)
    background = pedestrians and getattr(run_args, "background_pedestrians", True)
    ldm = {
        "Host": "127.0.0.1", "Port": run_args.port, "Method": "category", "SendMode": "fixed_period",
        "PeriodSec": scenario["awsim"]["period_s"], "DisableVSync": True, "LogDir": "",
        "StaticVehicles": [], "ScenarioActors": [],
        "LdmRange": {"CenterX": 0.0, "CenterY": 0.0, "RadiusM": 0.0,
                     "Circles": ldm_circles(scenario, getattr(run_args, "ldm_range", None))},
        "Pedestrians": {"Enabled": pedestrians, "LengthM": PEDESTRIAN_BOX_M[0], "WidthM": PEDESTRIAN_BOX_M[1],
                        "HeightM": PEDESTRIAN_BOX_M[2]},
        "BackgroundPedestrians": [{k: w[k] for k in ("Prefab", "X", "Y", "Z", "YawDeg", "SpeedMps", "DurationSec",
                                                     "StartDelaySec", "WaitEtaSec", "Crosswalk") if k in w}
                                  for w in resolved["pedestrians"]]
        if background else [],
        "EgoPath": [{"X": p[0], "Y": p[1], "Z": p[2]} for p in resolved["ego"]["path"]] if background else [],
        "TrafficSpawnLanes": [lane["name"] for lane in resolved.get("traffic_spawn_lanes", [])]
        if getattr(run_args, "spawn_near_route", True) else [],
        "GroundTruth": {"Enabled": True,
                        "EveryNSteps": getattr(run_args, "ground_truth_every_n_steps", GROUND_TRUTH_EVERY_N_STEPS)},
    }
    goal = ego["goal"]
    plan = {"goal": (goal["x"], goal["y"], goal["yaw_deg"]),
            "waypoints": [(w["x"], w["y"], w["yaw_deg"]) for w in ego["waypoints"]],
            "engage_at_sim_s": scenario["run"].get("engage_at_sim_s")}
    return awsim, ldm, plan


def drive(driver, plan: dict, args, mark, autoware_log: pathlib.Path) -> str:
    import rclpy
    from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, RouteState
    from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoutePoints

    from drive_check import yaw_to_pose
    from run_scenario import AutowareDied, died_components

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
    request.waypoints = [yaw_to_pose(*w) for w in plan["waypoints"]]
    driver.call(driver.set_route, request, "set_route_points")
    mark("route_set")
    if plan.get("engage_at_sim_s") is not None:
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
    begin = time.monotonic()
    stationary_since = None
    while time.monotonic() - begin < args.drive_timeout:
        rclpy.spin_once(driver, timeout_sec=0.05)
        pose = driver.log_ego()
        if pose is None:
            continue
        _, x, y, _, speed = pose
        route = driver.route_state.state if driver.route_state else -1
        if route == RouteState.ARRIVED or (math.hypot(x - goal[0], y - goal[1]) < GOAL_REACHED_M and abs(speed) < 0.1):
            plan["arrived_at_sim_s"] = driver.sim_time
            return "arrived"
        now = time.monotonic()
        if abs(speed) >= args.stationary_speed:
            stationary_since = None
            continue
        stationary_since = stationary_since or now
        if now - stationary_since >= args.stuck_s:
            return "stuck"
    return "timeout"
