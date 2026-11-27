#!/usr/bin/env python3

import argparse
import csv
import json
import math
import pathlib
import statistics
import xml.etree.ElementTree as ET
from bisect import bisect_left

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rosbag2_py
from matplotlib.patches import Polygon as PolygonPatch
from PIL import Image
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from shapely.geometry import Point, Polygon

WS_RAGE = pathlib.Path(__file__).resolve().parents[2]
LANELET_MAP = WS_RAGE / "map/Shinjuku-Map/map/lanelet2_map.osm"

CONDITION_ORDER = ["onboard", "ldm"]
CONDITION_LABEL = {"onboard": "without SIM-LDM (onboard perception)", "ldm": "with SIM-LDM (LDM objects)"}
CONDITION_COLOR = {"ldm": "#2a78d6", "onboard": "#eb6834"}
MUTED = "#52514e"
LANE_COLOR = "#c3c2b7"

MATCH_RADIUS_M = 3.0
EGO_FRONT_M = 2.79 + 1.0
EGO_REAR_M = 1.1
EGO_HALF_WIDTH_M = 1.64 / 2 + 0.128
STOP_LINE = (81390.1, 49925.4)
STOP_LINE_HEADING_DEG = 33.7
MAP_VIEW = (81340.0, 49885.0, 81450.0, 50020.0)

OBJECT_TOPICS = {
    "final": "/perception/object_recognition/objects",
    "tracking": "/perception/object_recognition/tracking/objects",
    "detection": "/perception/object_recognition/detection/objects",
    "side": "/sim_ldm/detection/objects",
}
FACTOR_PREFIX = "/planning/planning_factors/"
BEHAVIOR = {0: "UNKNOWN", 1: "NONE", 2: "SLOW_DOWN", 3: "STOP", 4: "SHIFT_LEFT", 5: "SHIFT_RIGHT", 6: "TURN_LEFT",
            7: "TURN_RIGHT"}
LABEL = {0: "UNKNOWN", 1: "CAR", 2: "TRUCK", 3: "BUS", 4: "TRAILER", 5: "MOTORCYCLE", 6: "BICYCLE", 7: "PEDESTRIAN"}
OPERATION_AUTONOMOUS = 2
MRM_NORMAL = 1

KEY_FACTORS = [
    ("traffic_light_stop", "traffic_light: STOP",
     lambda f: f["module"] == "traffic_light" and f["behavior"] == "STOP"),
    ("intersection_stuck_stop", "intersection: STOP (stuck vehicle)",
     lambda f: f["module"] == "intersection" and f["behavior"] == "STOP" and "Stuck" in f["detail"]),
    ("obstacle_stop", "obstacle_stop: STOP",
     lambda f: f["module"] == "obstacle_stop" and f["behavior"] == "STOP"),
    ("avoidance_shift", "static_obstacle_avoidance: SHIFT",
     lambda f: f["module"] == "static_obstacle_avoidance" and f["behavior"].startswith("SHIFT")),
    ("crosswalk", "crosswalk: STOP / SLOW_DOWN",
     lambda f: f["module"] == "crosswalk" and f["behavior"] in ("STOP", "SLOW_DOWN")),
]


def read_bag(path: pathlib.Path, extra_topics: tuple[str, ...] = ()) -> dict[str, list]:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = {name for name in types
              if name in OBJECT_TOPICS.values() or name in extra_topics or name.startswith(FACTOR_PREFIX)
              or name.startswith("/planning/cooperate_status/")
              or name in ("/localization/kinematic_state", "/api/operation_mode/state", "/api/fail_safe/mrm_state",
                          "/api/planning/velocity_factors", "/api/planning/steering_factors")}
    classes = {name: get_message(types[name]) for name in wanted}
    messages = {name: [] for name in wanted}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic in wanted:
            messages[topic].append((t_ns * 1e-9, deserialize_message(data, classes[topic])))
    return messages


def stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def box(cx: float, cy: float, yaw: float, front: float, rear: float, half_width: float) -> Polygon:
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(front, half_width), (front, -half_width), (-rear, -half_width), (-rear, half_width)]
    return Polygon([(cx + c * a - s * b, cy + s * a + c * b) for a, b in corners])


def ego_footprint(x: float, y: float, yaw: float) -> Polygon:
    return box(x, y, yaw, EGO_FRONT_M, EGO_REAR_M, EGO_HALF_WIDTH_M)


class EgoTrack:
    def __init__(self, odometry: list):
        self.t = [t for t, _ in odometry]
        self.rows = []
        for _, m in odometry:
            p = m.pose.pose.position
            self.rows.append((p.x, p.y, yaw_of(m.pose.pose.orientation), m.twist.twist.linear.x,
                              stamp_s(m.header.stamp)))

        self.stamps = [r[4] for r in self.rows]

    def at(self, t: float) -> tuple:
        i = max(0, bisect_left(self.t, t) - 1)
        return self.rows[i]

    def to_map(self, stamp: float, x: float, y: float) -> tuple[float, float]:
        i = min(len(self.rows) - 1, bisect_left(self.stamps, stamp))
        ex, ey, yaw = self.rows[i][:3]
        return ex + math.cos(yaw) * x - math.sin(yaw) * y, ey + math.sin(yaw) * x + math.cos(yaw) * y


def along_stop_line(x: float, y: float) -> float:
    h = math.radians(STOP_LINE_HEADING_DEG)
    return (x - STOP_LINE[0]) * math.cos(h) + (y - STOP_LINE[1]) * math.sin(h)


def object_pose(obj):
    kinematics = obj.kinematics
    pose = kinematics.initial_pose_with_covariance.pose if hasattr(kinematics, "initial_pose_with_covariance") \
        else kinematics.pose_with_covariance.pose
    return pose.position.x, pose.position.y


VEHICLE_LABELS = {1, 2, 3, 4}


def first_match(messages: list, target: tuple, ego: "EgoTrack") -> dict | None:
    first = None
    after, present = 0, 0
    for t, m in messages:
        hit = None
        for obj in m.objects:
            x, y = object_pose(obj)
            if m.header.frame_id == "base_link":
                x, y = ego.to_map(stamp_s(m.header.stamp), x, y)
            if math.hypot(x - target[0], y - target[1]) < MATCH_RADIUS_M:
                hit = obj
                break
        label = max(hit.classification, key=lambda c: c.probability).label if hit and hit.classification else 0
        if first is None and hit is not None:
            first = {"t_abs": t, "label": LABEL.get(label, str(label)), "t_vehicle_label_abs": None}
        if first is not None:
            after += 1
            present += hit is not None
            if hit is not None and label in VEHICLE_LABELS and first["t_vehicle_label_abs"] is None:
                first["t_vehicle_label_abs"] = t
    if first is not None:
        first["presence_after_first"] = present / after
    return first


def factor_intervals(messages: dict, end_t: float) -> list[dict]:
    intervals = []
    for topic, items in messages.items():
        if not topic.startswith(FACTOR_PREFIX):
            continue
        open_ = {}
        for t, m in items:
            now = {}
            for f in m.factors:
                key = (f.module, BEHAVIOR.get(f.behavior, str(f.behavior)), f.detail)
                cp = f.control_points[0] if f.control_points else None
                now.setdefault(key, cp)
            for key, cp in now.items():
                if key not in open_:
                    open_[key] = {"module": key[0], "behavior": key[1], "detail": key[2], "t_start": t,
                                  "cp_distance": cp.distance if cp else None,
                                  "cp_xy": (cp.pose.position.x, cp.pose.position.y) if cp else None}
            for key in [k for k in open_ if k not in now]:
                interval = open_.pop(key)
                interval["t_end"] = t
                intervals.append(interval)
        for interval in open_.values():
            interval["t_end"] = end_t
            intervals.append(interval)
    return sorted(intervals, key=lambda e: e["t_start"])


def first_interval(intervals: list[dict], predicate, after: float = -math.inf) -> dict | None:
    for interval in intervals:
        if interval["t_start"] >= after and predicate(interval):
            return interval
    return None


def analyze_run(run_dir: pathlib.Path) -> dict:
    result = json.loads((run_dir / "result.json").read_text())
    vehicle = json.loads((run_dir / "awsim_static_vehicles.json").read_text())["vehicles"][0]
    target = (vehicle["x"], vehicle["y"])
    target_box = box(vehicle["x"], vehicle["y"], math.radians(vehicle["yaw_deg"]), vehicle["length"] / 2,
                     vehicle["length"] / 2, vehicle["width"] / 2)
    messages = read_bag(run_dir / "bag")
    ego = EgoTrack(messages["/localization/kinematic_state"])
    end_t = ego.t[-1]
    engage_t = next(t for t, m in messages["/api/operation_mode/state"] if m.mode == OPERATION_AUTONOMOUS)

    def ego_state(t: float) -> dict:
        x, y, yaw, speed, _ = ego.at(t)
        return {"t": t - engage_t, "x": x, "y": y, "speed": speed, "s_stop_line": along_stop_line(x, y),
                "gap": ego_footprint(x, y, yaw).distance(target_box)}

    run = {"name": run_dir.name, "condition": result["condition"], "status": result["status"],
           "engage_t": engage_t, "target": target, "target_box": target_box, "vehicle": vehicle}
    driven = [(t, r) for t, r in zip(ego.t, ego.rows) if t >= engage_t]
    run["trajectory"] = [(r[0], r[1]) for _, r in driven]
    run["speed_series"] = [(t - engage_t, r[3]) for t, r in driven]
    gaps = [ego_footprint(r[0], r[1], r[2]).distance(target_box) for _, r in driven]
    run["min_gap"] = min(gaps)
    run["max_speed"] = max(r[3] for _, r in driven)
    last = driven[-1][1]
    run["final"] = ego_state(driven[-1][0])
    run["final_footprint"] = ego_footprint(last[0], last[1], last[2])
    run["sim_wall_ratio"] = (driven[-1][1][4] - driven[0][1][4]) / (driven[-1][0] - driven[0][0])
    stopped_at = next((t for t, r in driven if along_stop_line(r[0], r[1]) > 0 and abs(r[3]) < 0.05), None)
    run["stop_inside"] = ego_state(stopped_at) if stopped_at is not None else None

    run["first"] = {}
    for key, topic in OBJECT_TOPICS.items():
        match = first_match(messages.get(topic, []), target, ego)
        if match is not None:
            match.update(ego_state(match["t_abs"]))
            match["t_vehicle_label"] = (match["t_vehicle_label_abs"] - engage_t
                                        if match["t_vehicle_label_abs"] is not None else None)
        run["first"][key] = match
    run["first"]["ldm_data"] = run["first"]["detection" if run["condition"] == "ldm" else "side"]

    intervals = factor_intervals(messages, end_t)
    for interval in intervals:
        interval["ego_at_start"] = ego_state(interval["t_start"])
        interval["cp_gap"] = target_box.distance(Point(*interval["cp_xy"])) if interval["cp_xy"] else None
    run["intervals"] = intervals
    run["key"] = {}
    for name, _, predicate in KEY_FACTORS:
        run["key"][name] = first_interval(intervals, lambda e, p=predicate: p(e))
    light = run["key"]["traffic_light_stop"]
    run["green_t"] = light["t_end"] - engage_t if light else None

    mrm = [m for _, m in messages.get("/api/fail_safe/mrm_state", []) if m.state != MRM_NORMAL]
    run["mrm"] = sorted({(m.state, m.behavior) for m in mrm})
    aeb_levels = []
    with (run_dir / "aeb_diag.csv").open() as f:
        for row in csv.DictReader(f):
            try:
                aeb_levels.append(int(row["level"]))
            except (TypeError, ValueError):
                continue
    run["aeb_max_level"] = max(aeb_levels) if aeb_levels else None
    run["avoidance_cooperation"] = cooperation_summary(messages)
    return run


def cooperation_summary(messages: dict) -> str:
    seen = set()
    for topic, items in messages.items():
        if not topic.startswith("/planning/cooperate_status/static_obstacle_avoidance"):
            continue
        for _, m in items:
            for s in m.statuses:
                seen.add(f"safe={s.safe} command={s.command_status.type} auto={s.auto_mode}")
    return "; ".join(sorted(seen))


def fmt(value, digits: int = 1) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def summary_row(run: dict) -> dict:
    row = {"run": run["name"], "condition": run["condition"], "status": run["status"],
           "green_light_t_s": fmt(run["green_t"])}
    for key in ["ldm_data", "detection", "tracking", "final"]:
        match = run["first"].get(key)
        row[f"first_{key}_t_s"] = fmt(match["t"]) if match else ""
        row[f"first_{key}_gap_m"] = fmt(match["gap"]) if match else ""
    final = run["first"]["final"]
    row["first_final_label"] = final["label"] if final else ""
    row["first_final_as_vehicle_t_s"] = fmt(final["t_vehicle_label"]) if final else ""
    row["first_final_ego_speed_mps"] = fmt(final["speed"], 2) if final else ""
    row["first_final_s_stop_line_m"] = fmt(final["s_stop_line"]) if final else ""
    row["final_presence_after_first"] = fmt(final["presence_after_first"], 3) if final else ""
    for name, _, _ in KEY_FACTORS:
        interval = run["key"][name]
        row[f"{name}_t_s"] = fmt(interval["t_start"] - run["engage_t"]) if interval else ""
        row[f"{name}_ego_gap_m"] = fmt(interval["ego_at_start"]["gap"]) if interval else ""
        row[f"{name}_cp_distance_m"] = fmt(interval["cp_distance"]) if interval else ""
    stop = run["stop_inside"]
    row["stop_inside_t_s"] = fmt(stop["t"]) if stop else ""
    row["stop_inside_s_stop_line_m"] = fmt(stop["s_stop_line"]) if stop else ""
    row["final_s_stop_line_m"] = fmt(run["final"]["s_stop_line"])
    row["final_gap_m"] = fmt(run["final"]["gap"], 2)
    row["min_gap_m"] = fmt(run["min_gap"], 2)
    row["collision"] = run["min_gap"] <= 0.0
    row["max_speed_mps"] = fmt(run["max_speed"], 2)
    row["aeb_max_level"] = run["aeb_max_level"]
    row["mrm_states"] = " ".join(f"{s}/{b}" for s, b in run["mrm"])
    row["avoidance_rtc"] = run["avoidance_cooperation"]
    row["sim_wall_ratio"] = fmt(run["sim_wall_ratio"], 3)
    return row


def event_rows(run: dict) -> list[dict]:
    rows = []
    for e in run["intervals"]:
        if e["module"] in ("behavior_path_planner",):
            continue
        rows.append({"run": run["name"], "condition": run["condition"], "module": e["module"],
                     "behavior": e["behavior"], "detail": e["detail"],
                     "t_start_s": fmt(e["t_start"] - run["engage_t"], 2), "t_end_s": fmt(e["t_end"] - run["engage_t"], 2),
                     "control_point_distance_m": fmt(e["cp_distance"]),
                     "control_point_gap_to_stopped_vehicle_m": fmt(e["cp_gap"]),
                     "ego_gap_at_start_m": fmt(e["ego_at_start"]["gap"]),
                     "ego_s_stop_line_at_start_m": fmt(e["ego_at_start"]["s_stop_line"])})
    return rows


def condition_rows(runs: list[dict]) -> list[dict]:
    rows = []
    fields = ["green_light_t_s", "first_final_t_s", "first_final_gap_m", "first_ldm_data_t_s",
              "intersection_stuck_stop_t_s", "obstacle_stop_t_s", "obstacle_stop_ego_gap_m",
              "obstacle_stop_cp_distance_m", "avoidance_shift_t_s", "stop_inside_t_s", "stop_inside_s_stop_line_m",
              "final_gap_m", "min_gap_m", "max_speed_mps"]
    summaries = [summary_row(r) for r in runs]
    for condition in CONDITION_ORDER:
        group = [s for s in summaries if s["condition"] == condition]
        if not group:
            continue
        row = {"condition": condition, "runs": len(group), "collisions": sum(s["collision"] for s in group),
               "statuses": " ".join(sorted({s["status"] for s in group}))}
        for field in fields:
            values = [float(s[field]) for s in group if s[field] != ""]
            row[field] = (f"{statistics.median(values):.1f} [{min(values):.1f}, {max(values):.1f}] (n={len(values)})"
                          if values else "")
        rows.append(row)
    return rows


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rotate(x: float, y: float) -> tuple[float, float]:
    h = math.radians(STOP_LINE_HEADING_DEG)
    dx, dy = x - STOP_LINE[0], y - STOP_LINE[1]
    return dx * math.sin(h) - dy * math.cos(h), dx * math.cos(h) + dy * math.sin(h)


def load_lanelet_lines() -> list[tuple[str, list[tuple[float, float]]]]:
    root = ET.parse(LANELET_MAP).getroot()
    nodes = {}
    for node in root.iter("node"):
        tags = {t.get("k"): t.get("v") for t in node.iter("tag")}
        if "local_x" in tags:
            nodes[node.get("id")] = (float(tags["local_x"]), float(tags["local_y"]))
    ways = {}
    for way in root.iter("way"):
        points = [nodes[n.get("ref")] for n in way.iter("nd") if n.get("ref") in nodes]
        tags = {t.get("k"): t.get("v") for t in way.iter("tag")}
        ways[way.get("id")] = (tags.get("type", ""), points)
    x0, y0, x1, y1 = MAP_VIEW
    inside = lambda pts: any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in pts)
    lines, used = [], set()
    for relation in root.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in relation.iter("tag")}
        if tags.get("type") != "lanelet":
            continue
        kind = "crosswalk" if tags.get("subtype") == "crosswalk" else "lane"
        for member in relation.iter("member"):
            ref = member.get("ref")
            if member.get("role") in ("left", "right") and ref in ways and ref not in used and inside(ways[ref][1]):
                used.add(ref)
                lines.append((kind, ways[ref][1]))
    for way_id, (kind, points) in ways.items():
        if kind == "stop_line" and inside(points):
            lines.append(("stop_line", points))
    return lines


def trajectory_plot(runs: list[dict], lanes: list, path: pathlib.Path) -> None:
    conditions = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in runs)]
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.6 * len(conditions), 4.6), sharey=True)
    axes = axes if len(conditions) > 1 else [axes]
    target = runs[0]["target_box"]
    for ax, condition in zip(axes, conditions):
        for kind, points in lanes:
            uv = [rotate(*p) for p in points]
            style = {"lane": dict(color=LANE_COLOR, lw=0.5), "crosswalk": dict(color=LANE_COLOR, lw=0.5, ls=":"),
                     "stop_line": dict(color=MUTED, lw=1.0)}[kind]
            ax.plot([u for u, _ in uv], [v for _, v in uv], **style, zorder=1)
        ax.add_patch(PolygonPatch([rotate(*p) for p in target.exterior.coords], closed=True, facecolor="#0b0b0b",
                                  edgecolor="#0b0b0b", zorder=4))
        tu, tv = rotate(*runs[0]["target"])
        ax.annotate("stopped vehicle", (tu, tv), xytext=(-4, 14), textcoords="offset points", fontsize=7,
                    color="#0b0b0b", ha="center")
        ax.annotate("stop line", rotate(STOP_LINE[0] + 3.0, STOP_LINE[1] - 2.0), fontsize=7, color=MUTED)
        group = [r for r in runs if r["condition"] == condition]
        color = CONDITION_COLOR[condition]
        for i, run in enumerate(group):
            uv = [rotate(x, y) for x, y in run["trajectory"]]
            ax.plot([u for u, _ in uv], [v for _, v in uv], color=color, lw=2, zorder=3,
                    label="ego path" if i == 0 else None)
            ax.add_patch(PolygonPatch([rotate(*p) for p in run["final_footprint"].exterior.coords], closed=True,
                                      fill=False, edgecolor=color, lw=1.0, zorder=3,
                                      label="ego at the end" if i == 0 else None))
            first = run["first"]["final"]
            if first is not None and first["t"] >= 0:
                fu, fv = rotate(first["x"], first["y"])
                ax.plot(fu, fv, "o", ms=8, color=color, mec="white", mew=1.5, zorder=5,
                        label="ego when the vehicle first appeared in objects" if i == 0 else None)
        ax.set_xlim(-28, 12)
        ax.set_ylim(-18, 34)
        ax.set_aspect("equal")
        ax.set_title(f"{CONDITION_LABEL[condition]}\n(runs: {len(group)})", fontsize=8)
        ax.set_xlabel("m, right of the lane at the stop line", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("m, along the lane from the stop line", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def speed_plot(runs: list[dict], path: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for condition in CONDITION_ORDER:
        group = [r for r in runs if r["condition"] == condition]
        for i, run in enumerate(group):
            ts = [t for t, _ in run["speed_series"]]
            vs = [v for _, v in run["speed_series"]]
            ax.plot(ts, vs, color=CONDITION_COLOR[condition], lw=1.5, alpha=0.7,
                    label=CONDITION_LABEL[condition] if i == 0 else None)
            first = run["first"]["final"]
            if first is not None and first["t"] >= 0:
                ax.plot(first["t"], first["speed"], "o", ms=8, color=CONDITION_COLOR[condition],
                        mec="white", mew=1.5, zorder=5,
                        label="stopped vehicle first appears in objects" if condition == "onboard" and i == 0 else None)
    stops = [r["stop_inside"]["t"] for r in runs if r["stop_inside"]]
    ax.set_xlim(-1.0, (max(stops) if stops else max(r["speed_series"][-1][0] for r in runs)) + 5.0)
    ax.set_xlabel("time since engage [s] (lines stay at 0 after the last stop)", fontsize=8)
    ax.set_ylabel("ego speed [m/s]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e8e7e2", lw=0.6)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def decision_plot(runs: list[dict], path: pathlib.Path) -> None:
    rows = [("present", "stopped vehicle in objects")] + [(name, label) for name, label, _ in KEY_FACTORS]
    conditions = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in runs)]
    fig, axes = plt.subplots(len(conditions), 1, figsize=(6.4, 1.0 + 1.6 * len(conditions)), sharex=True)
    axes = axes if len(conditions) > 1 else [axes]
    t_max = max(r["speed_series"][-1][0] for r in runs)
    for ax, condition in zip(axes, conditions):
        group = [r for r in runs if r["condition"] == condition]
        n = len(group)
        for row_index, (name, _) in enumerate(rows):
            for i, run in enumerate(group):
                y = row_index + (i + 0.5) / (n + 1) - 0.5 + 0.5 / (n + 1)
                spans = []
                if name == "present":
                    first = run["first"]["final"]
                    if first is not None:
                        spans = [(first["t"], run["final"]["t"])]
                else:
                    predicate = next(p for k, _, p in KEY_FACTORS if k == name)
                    spans = [(e["t_start"] - run["engage_t"], e["t_end"] - run["engage_t"])
                             for e in run["intervals"] if predicate(e)]
                for start, end in spans:
                    ax.plot([max(start, -5.0), end], [y, y], color=CONDITION_COLOR[condition], lw=2.0,
                            solid_capstyle="butt")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([label for _, label in rows], fontsize=7)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.axvline(0, color=MUTED, lw=0.6, ls=":")
        ax.set_title(f"{CONDITION_LABEL[condition]} (runs: {n}, one line per run)", fontsize=8, loc="left")
        ax.tick_params(axis="x", labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlim(-5.0, t_max)
    axes[-1].set_xlabel("time since engage [s] (dotted: engage; bars before engage are cut at -5 s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


SCREEN_CROP = (760, 220, 1560, 1020)


def pick_frame(screens_dir: pathlib.Path, s_target: float) -> tuple[pathlib.Path, dict] | None:
    with (screens_dir / "screens.csv").open() as f:
        for row in csv.DictReader(f):
            if row["x"] and along_stop_line(float(row["x"]), float(row["y"])) >= s_target:
                return screens_dir / f"screen_{int(row['index']):04d}.png", row
    return None


def last_frame(screens_dir: pathlib.Path) -> tuple[pathlib.Path, dict]:
    with (screens_dir / "screens.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["x"]]
    row = rows[-1]
    return screens_dir / f"screen_{int(row['index']):04d}.png", row


def screens_figure(screens_root: pathlib.Path, out: pathlib.Path, s_target: float) -> list[dict]:
    picked = []
    columns = []
    for condition in CONDITION_ORDER:
        dirs = sorted(screens_root.glob(f"{condition}_*/screens"))
        if not dirs:
            continue
        entering = pick_frame(dirs[0], s_target)
        final = last_frame(dirs[0])
        columns.append((condition, [("entering", entering), ("final stop", final)]))
    if not columns:
        return picked
    fig, axes = plt.subplots(2, len(columns), figsize=(3.4 * len(columns), 6.9))
    for col, (condition, frames) in enumerate(columns):
        for row, (moment, frame) in enumerate(frames):
            ax = axes[row][col] if len(columns) > 1 else axes[row]
            ax.axis("off")
            if frame is None:
                continue
            image_path, info = frame
            image = Image.open(image_path).crop(SCREEN_CROP)
            image.save(out / f"screen_{condition}_{moment.replace(' ', '_')}.png")
            ax.imshow(image)
            s = along_stop_line(float(info["x"]), float(info["y"]))
            ax.set_title(f"{CONDITION_LABEL[condition]}\n{moment}: {s:+.1f} m past the stop line, "
                         f"{float(info['speed']) * 3.6:.0f} km/h", fontsize=7)
            picked.append({"condition": condition, "moment": moment, "frame": str(image_path),
                           "s_stop_line_m": round(s, 2), "speed_mps": info["speed"]})
    fig.tight_layout()
    fig.savefig(out / "fig10_screens.png", dpi=200)
    plt.close(fig)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--screens", type=pathlib.Path, default=None, help="output of run_fig10.py --screenshots")
    parser.add_argument("--screen-s", type=float, default=3.0, help="distance from the stop line at which the ego vehicle is regarded as entering the intersection [m]")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted(d for d in args.raw.iterdir() if (d / "result.json").exists())
    runs = [analyze_run(d) for d in run_dirs]
    write_csv(args.out / "summary.csv", [summary_row(r) for r in runs])
    write_csv(args.out / "summary_by_condition.csv", condition_rows(runs))
    write_csv(args.out / "events.csv", [row for r in runs for row in event_rows(r)])
    trajectory_plot(runs, load_lanelet_lines(), args.out / "fig10_trajectories.png")
    speed_plot(runs, args.out / "fig10_speed.png")
    decision_plot(runs, args.out / "fig10_decisions.png")
    if args.screens is not None:
        picked = screens_figure(args.screens, args.out, args.screen_s)
        write_csv(args.out / "screens_picked.csv", picked)
        screen_runs = [analyze_run(d) for d in sorted(args.screens.iterdir()) if (d / "result.json").exists()]
        write_csv(args.out / "summary_screen_runs.csv", [summary_row(r) for r in screen_runs])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
