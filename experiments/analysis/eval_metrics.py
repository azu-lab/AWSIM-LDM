#!/usr/bin/env python3

import argparse
import bisect
import csv
import json
import math
import pathlib
import statistics
import sys
import uuid

from shapely.ops import unary_union

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fig10 import BEHAVIOR, FACTOR_PREFIX, box, ego_footprint, object_pose, stamp_s
from scenario_check import WallToSim as _WallToSim, mrm_intervals, read_trajectory
from merger_metrics import merger_stats

PET_UNACCEPTABLE_S = 1.0
AEB_ERROR_LEVEL = 2
CRITICAL_BEFORE_TRIGGER_S = 5.0
CRITICAL_STOPPED_S = 10.0
STOPPED_SPEED = 0.05
SIM_WALL_RATIO_MIN = 0.98
SIM_WALL_WINDOW_S = 5.0
NS3_LAG_MAX_US = 10_000
NS3_LAG_OVER_1MS_RATIO = 0.01
LOSS_TIMEOUT_US = 500_000
MRM_NORMAL = 1
DRIVE_OUTCOMES = ("arrived", "stopped_inside", "stopped_before_stop_line", "timeout")

SWEEP_STEP = 5
TTC_HORIZON_S = 10.0
TTC_STEP_S = 0.02
TTC_SAMPLE_EVERY = 10
DECEL_WINDOW = 10

FINAL_TOPIC = "/perception/object_recognition/objects"
TRACKING_TOPIC = "/perception/object_recognition/tracking/objects"
DETECTION_TOPIC = "/perception/object_recognition/detection/objects"
V2X_TOPIC = "/external/v2x/objects"
FUSED_TOPIC = "/perception/object_recognition/objects_fused"
MATCH_RADIUS_M = 4.0


class WallToSim(_WallToSim):

    def to_wall(self, t_sim: float) -> float:
        i = min(max(bisect.bisect_left(self.sim, t_sim), 1), len(self.sim) - 1)
        w0, w1, s0, s1 = self.wall[i - 1], self.wall[i], self.sim[i - 1], self.sim[i]
        return w0 + (t_sim - s0) * ((w1 - w0) / (s1 - s0) if s1 > s0 else 1.0)


def read_rows(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [row for row in csv.DictReader(f) if None not in row.values() and "" not in row.keys()]


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def describe(values: list[float], digits: int = 3) -> dict:
    if not values:
        return {"n": 0}
    return {"n": len(values), "median": round(statistics.median(values), digits),
            "p05": round(quantile(values, 0.05), digits), "p95": round(quantile(values, 0.95), digits),
            "p99": round(quantile(values, 0.99), digits), "min": round(min(values), digits),
            "max": round(max(values), digits)}


def stamp_key(sec, nanosec) -> tuple[int, int]:
    return int(sec), int(nanosec)


class Track:

    def __init__(self, items: list):
        self.items = sorted(items)
        self.t = [item[0] for item in self.items]

    def at(self, t: float):
        i = bisect.bisect_left(self.t, t - 1e-6)
        return self.items[min(i, len(self.items) - 1)]

    def between(self, t_from: float, t_to: float) -> list:
        return self.items[bisect.bisect_left(self.t, t_from - 1e-6):bisect.bisect_right(self.t, t_to + 1e-6)]


def actor_shape(item, length: float, width: float):
    _, x, y, yaw, *_ = item
    return box(x, y, yaw, length / 2, length / 2, width / 2)


def ego_shape(item):
    _, x, y, yaw, *_ = item
    return ego_footprint(x, y, yaw)


def route_footprints(path: list) -> list:
    shapes = []
    for (x0, y0, *_), (x1, y1, *_) in zip(path, path[1:]):
        if (x1, y1) != (x0, y0):
            shapes.append(ego_footprint(x0, y0, math.atan2(y1 - y0, x1 - x0)))
    return shapes


def conflict_area(ego: Track, actor: Track, length: float, width: float, ego_route: list | None = None):
    moving = [item for item in actor.items if item[6]]
    actor_swept = unary_union([actor_shape(item, length, width) for item in moving[::SWEEP_STEP]])
    area = unary_union([ego_shape(item) for item in ego.items[::SWEEP_STEP]]).intersection(actor_swept)
    if area.is_empty and ego_route:
        return unary_union(route_footprints(ego_route)).intersection(actor_swept), "route"
    return area, "trajectory"


def occupancy(items: list, shape_of, area) -> tuple[float | None, float | None]:
    inside = [item[0] for item in items if shape_of(item).intersects(area)]
    return (inside[0], inside[-1]) if inside else (None, None)


def time_to_collision(ego_item, actor_item, length: float, width: float,
                      horizon: float = TTC_HORIZON_S, step: float = TTC_STEP_S) -> float | None:
    _, ex, ey, eyaw, ev, *_ = ego_item
    _, ax, ay, ayaw, av, *_ = actor_item
    evx, evy = ev * math.cos(eyaw), ev * math.sin(eyaw)
    avx, avy = av * math.cos(ayaw), av * math.sin(ayaw)
    n = int(round(horizon / step))
    prev = None
    for k in range(n + 1):
        tau = k * step
        if ego_footprint(ex + evx * tau, ey + evy * tau, eyaw).intersects(
                box(ax + avx * tau, ay + avy * tau, ayaw, length / 2, length / 2, width / 2)):
            if prev is None:
                return 0.0
            lo, hi = prev, tau
            for _ in range(5):
                mid = (lo + hi) / 2
                hit = ego_footprint(ex + evx * mid, ey + evy * mid, eyaw).intersects(
                    box(ax + avx * mid, ay + avy * mid, ayaw, length / 2, length / 2, width / 2))
                lo, hi = (lo, mid) if hit else (mid, hi)
            return hi
        prev = tau
    return None


def critical_end(ego: Track, t0: float, ego_out: float | None, actor_out: float | None,
                 ego_in: float | None) -> tuple[float, str]:
    candidates = []
    if ego_out is not None and actor_out is not None:
        candidates.append((max(ego_out, actor_out), "both_left"))
    stop_start = None
    for item in ego.between(t0, ego.t[-1]):
        if ego_in is not None and item[0] >= ego_in:
            break
        if item[4] < STOPPED_SPEED:
            stop_start = item[0] if stop_start is None else stop_start
            if item[0] - stop_start >= CRITICAL_STOPPED_S:
                candidates.append((stop_start + CRITICAL_STOPPED_S, "ego_stopped_10s"))
                break
        else:
            stop_start = None
    if not candidates:
        return ego.t[-1], "end_of_record"
    return min(candidates)


def conflict_metrics(ego: Track, actor: Track, length: float, width: float, t0: float,
                     ego_route: list | None = None) -> dict:
    out: dict = {}
    area, out["conflict_area_source"] = conflict_area(ego, actor, length, width, ego_route)
    out["conflict_area_m2"] = round(area.area, 3)
    after_ego = ego.between(t0, ego.t[-1])
    after_actor = actor.between(t0, actor.t[-1])
    if area.is_empty:
        ego_in = ego_out = actor_in = actor_out = None
    else:
        ego_in, ego_out = occupancy(after_ego, ego_shape, area)
        actor_in, actor_out = occupancy(after_actor, lambda a: actor_shape(a, length, width), area)
    if ego_out is not None and ego_out >= ego.t[-1] - 1e-6:
        ego_out = None
    if actor_out is not None and actor_out >= actor.t[-1] - 1e-6:
        actor_out = None

    out["pet_s"] = None
    out["pet_lower_bound_s"] = None
    out["first_in_conflict"] = None
    if ego_in is not None and actor_in is not None:
        first_is_actor = actor_in <= ego_in
        out["first_in_conflict"] = "actor" if first_is_actor else "ego"
        first_out = actor_out if first_is_actor else ego_out
        second_in = ego_in if first_is_actor else actor_in
        if first_out is not None:
            out["pet_s"] = round(second_in - first_out, 3)
    elif (ego_in is None) != (actor_in is None):
        first_out = actor_out if ego_in is None else ego_out
        out["first_in_conflict"] = "actor" if ego_in is None else "ego"
        if first_out is not None:
            out["pet_lower_bound_s"] = round(ego.t[-1] - first_out, 3)

    end, end_reason = critical_end(ego, t0, ego_out, actor_out, ego_in)
    out["critical_end_s"] = round(end - t0, 3)
    out["critical_end_reason"] = end_reason
    for name, value in (("ego_in_s", ego_in), ("ego_out_s", ego_out), ("actor_in_s", actor_in),
                        ("actor_out_s", actor_out)):
        out[name] = None if value is None else round(value - t0, 3)

    gaps = []
    for e in after_ego:
        a = actor.at(e[0])
        if abs(a[0] - e[0]) < 0.006:
            gaps.append((e[0], ego_shape(e).distance(actor_shape(a, length, width)), e, a))
    t_min, min_gap, *_ = min(gaps, key=lambda g: g[1])
    out["min_gap_m"] = round(min_gap, 3)
    out["t_min_gap_s"] = round(t_min - t0, 3)
    first_contact = next((g[0] for g in gaps if g[1] <= 0.0), None)
    out["collision"] = first_contact is not None
    out["t_collision_s"] = None if first_contact is None else round(first_contact - t0, 3)

    ttc_end = min(end, first_contact) if first_contact is not None else end
    ttcs = []
    for t, _, e, a in gaps[::TTC_SAMPLE_EVERY]:
        if t > ttc_end:
            break
        ttc = time_to_collision(e, a, length, width)
        if ttc is not None:
            ttcs.append((ttc, t))
    if ttcs:
        ttc, t_ttc = min(ttcs)
        out["min_ttc_s"], out["t_min_ttc_s"] = round(ttc, 3), round(t_ttc - t0, 3)
    else:
        out["min_ttc_s"] = out["t_min_ttc_s"] = None

    window = ego.between(t0, end)
    decel = [(b[4] - a[4]) / (b[0] - a[0]) for a, b in zip(window, window[DECEL_WINDOW:]) if b[0] > a[0]]
    out["ego_max_decel_mps2"] = round(min(decel), 3) if decel else None
    out["ego_min_speed_mps"] = round(min(e[4] for e in window), 3) if window else None
    stopped = next((e for e in window if e[4] < STOPPED_SPEED), None)
    out["ego_stopped_s"] = None if stopped is None else round(stopped[0] - t0, 3)
    return out


def unacceptable(metrics: dict) -> tuple[bool, list[str]]:
    reasons = []
    if metrics.get("collision"):
        reasons.append("collision")
    if metrics.get("aeb_in_critical"):
        reasons.append("aeb")
    pet = metrics.get("pet_s")
    if pet is not None and pet < PET_UNACCEPTABLE_S:
        reasons.append("pet_below_1s")
    return bool(reasons), reasons


SEND_LOG_OF_KIND = {"vehicle": "awsim_send.csv", "pedestrian": "awsim_send_pedestrian.csv"}


def actor_kind(actor_info: dict) -> str:
    return actor_info.get("kind") or "vehicle"


def extract_times(run_dir: pathlib.Path, kind: str = "vehicle") -> dict:
    return {stamp_key(r["sim_sec"], r["sim_nanosec"]): int(r["t_extract_start_us"])
            for r in read_rows(run_dir / SEND_LOG_OF_KIND[kind]) if int(r.get("part_index", 0) or 0) == 0}


def message_ages(run_dir: pathlib.Path, kind: str = "vehicle") -> list[dict]:
    extract = extract_times(run_dir, kind)
    relay = read_rows(run_dir / "relay.csv")
    published = [r for r in relay if r["status"] == "delivered"] if relay else read_rows(run_dir / "request_unit.csv")
    out = []
    for row in published:
        key = stamp_key(row["stamp_sec"], row["stamp_nanosec"])
        if key in extract:
            out.append({"stamp_s": key[0] + key[1] * 1e-9, "t_extract_us": extract[key],
                        "t_publish_us": int(row["t_publish_us"]),
                        "age_ms": (int(row["t_publish_us"]) - extract[key]) / 1000.0})
    out.sort(key=lambda r: r["t_publish_us"])
    return out


def link_counts(run_dir: pathlib.Path) -> dict:
    relay = read_rows(run_dir / "relay.csv")
    counts = {s: 0 for s in ("delivered", "lost", "late", "unresolved")}
    for row in relay:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    decided = counts["delivered"] + counts["lost"] + counts["late"]
    counts["loss_ratio"] = round((counts["lost"] + counts["late"]) / decided, 4) if decided else None
    delivered = sorted((r for r in relay if r["status"] == "delivered"), key=lambda r: int(r["t_publish_us"]))
    newest, out_of_order = (-1, -1), 0
    for r in delivered:
        key = stamp_key(r["stamp_sec"], r["stamp_nanosec"])
        out_of_order += key < newest
        newest = max(newest, key)
    counts["out_of_order"] = out_of_order
    return counts


def classify_objects(objects, t_sim: float, actor: Track, statics: list[dict], base_link: tuple | None = None) -> list:
    a = actor.at(t_sim)
    hits = []
    for o in objects:
        x, y = object_pose(o)
        if base_link is not None:
            ex, ey, eyaw = base_link
            x, y = ex + x * math.cos(eyaw) - y * math.sin(eyaw), ey + x * math.sin(eyaw) + y * math.cos(eyaw)
        d_actor = math.hypot(x - a[1], y - a[2])
        if d_actor < MATCH_RADIUS_M and all(math.hypot(x - s["x"], y - s["y"]) > d_actor for s in statics):
            hits.append(o)
    return hits


def bag_metrics(messages: dict, clock: WallToSim, actor: Track, statics: list[dict], t0: float,
                t_end: float, t_actor_end: float | None = None, extract_us: dict | None = None,
                ego: Track | None = None, actor_id: int | None = None) -> dict:
    out: dict = {}
    events = []
    for topic, items in messages.items():
        if not topic.startswith(FACTOR_PREFIX) or topic.endswith("traffic_light"):
            continue
        for t_wall, m in items:
            t_sim = clock(t_wall)
            for f in m.factors:
                behavior = BEHAVIOR.get(f.behavior, str(f.behavior))
                if behavior in ("STOP", "SLOW_DOWN"):
                    cp = f.control_points[0] if f.control_points else None
                    events.append((t_sim - t0, f.module, behavior, f.detail, cp.distance if cp else None))
    events.sort()
    standing = {(e[1], e[2], e[3]) for e in events if -0.5 <= e[0] < 0.0}
    reactions = [e for e in events if e[0] >= 0.0 and (e[1], e[2], e[3]) not in standing]
    first = reactions[0] if reactions else None
    out["first_reaction_s"] = None if first is None else round(first[0], 3)
    out["first_reaction_module"] = None if first is None else first[1]
    out["first_reaction_behavior"] = None if first is None else first[2]
    out["first_reaction_detail"] = None if first is None else first[3]
    out["first_reaction_distance_m"] = None if first is None or first[4] is None else round(first[4], 3)
    out["reaction_modules"] = sorted({f"{e[1]}:{e[2]}" for e in reactions if e[0] <= t_end - t0})

    def first_seen(topic: str) -> float | None:
        for t_wall, m in messages.get(topic, []):
            t_sim = clock(t_wall)
            if t_sim < t0 - CRITICAL_BEFORE_TRIGGER_S:
                continue
            stamp = stamp_s(m.header.stamp)
            base_link = None
            if m.header.frame_id == "base_link":
                if ego is None:
                    return None
                e = ego.at(stamp)
                base_link = (e[1], e[2], e[3])
            if classify_objects(m.objects, stamp, actor, statics, base_link):
                return round(t_sim - t0, 3)
        return None

    out["actor_first_detection_s"] = first_seen(DETECTION_TOPIC)
    out["actor_first_tracking_s"] = first_seen(TRACKING_TOPIC)
    out["actor_first_final_s"] = first_seen(FINAL_TOPIC)
    out["actor_first_v2x_s"] = first_seen(V2X_TOPIC)
    out.update(fused_appearance(messages, clock, actor, statics, t0, actor_id))
    if None not in (out["actor_first_detection_s"], out["actor_first_tracking_s"]):
        out["tracker_confirm_s"] = round(out["actor_first_tracking_s"] - out["actor_first_detection_s"], 3)
    else:
        out["tracker_confirm_s"] = None

    extract_us = extract_us or {}
    detections = []
    for t_wall, m in messages.get(DETECTION_TOPIC, []):
        key = (m.header.stamp.sec, m.header.stamp.nanosec)
        if key not in extract_us:
            continue
        s = stamp_s(m.header.stamp)
        detections.append((t_wall, extract_us[key] * 1e-6, bool(classify_objects(m.objects, s, actor, statics))))
    detections.sort()
    recv = [d[0] for d in detections]
    ages_any, ages_actor = [], []
    for t_wall, m in messages.get(TRACKING_TOPIC, []):
        t_sim = clock(t_wall)
        if not (t0 - CRITICAL_BEFORE_TRIGGER_S <= t_sim <= t_end):
            continue
        i = bisect.bisect_right(recv, t_wall) - 1
        if i < 0:
            continue
        ages_any.append((t_wall - detections[i][1]) * 1000.0)
        if (t_actor_end is not None and t_sim > t_actor_end) or \
                not classify_objects(m.objects, stamp_s(m.header.stamp), actor, statics):
            continue
        j = next((k for k in range(i, -1, -1) if detections[k][2]), None)
        if j is not None:
            ages_actor.append((t_wall - detections[j][1]) * 1000.0)
    out["effective_age_ms"] = describe(ages_any, 1)
    out["effective_age_actor_ms"] = describe(ages_actor, 1)
    out["_reactions"] = reactions
    return out


def ldm_uuid(ldm_id: int) -> bytes:
    return uuid.uuid5(uuid.NAMESPACE_DNS, str(ldm_id)).bytes


def fused_appearance(messages: dict, clock: WallToSim, actor: Track, statics: list[dict], t0: float,
                     actor_id: int | None) -> dict:
    keys = ("actor_first_fused_s", "actor_first_fused_onboard_s", "actor_first_fused_v2x_s", "actor_first_source")
    if FUSED_TOPIC not in messages:
        return dict.fromkeys(keys)
    v2x_ids = {bytes(o.object_id.uuid) for _, m in messages.get(V2X_TOPIC, []) for o in m.objects}
    actor_v2x_ids = {ldm_uuid(actor_id)} if actor_id is not None else set()
    first_onboard = first_v2x = None
    for t_wall, m in messages[FUSED_TOPIC]:
        t_sim = clock(t_wall)
        if t_sim < t0 - CRITICAL_BEFORE_TRIGGER_S:
            continue
        t_rel = round(t_sim - t0, 3)
        if first_v2x is None and any(bytes(o.object_id.uuid) in actor_v2x_ids for o in m.objects):
            first_v2x = t_rel
        if first_onboard is None:
            onboard = [o for o in m.objects if bytes(o.object_id.uuid) not in v2x_ids]
            if classify_objects(onboard, stamp_s(m.header.stamp), actor, statics):
                first_onboard = t_rel
        if first_onboard is not None and first_v2x is not None:
            break
    seen = [t for t in (first_onboard, first_v2x) if t is not None]
    first = min(seen) if seen else None
    source = None if first is None else \
        "both" if first_onboard == first_v2x else "onboard" if first_onboard == first else "v2x"
    return dict(zip(keys, (first, first_onboard, first_v2x, source)))


def ns3_lag_window(run_dir: pathlib.Path, wall_from_us: int, wall_to_us: int) -> dict | None:
    path = run_dir / "ns3_lag.csv"
    if not path.exists():
        return None
    lags = [int(r["lag_us"]) for r in read_rows(path) if wall_from_us <= int(r["wall_us"]) <= wall_to_us]
    if not lags:
        return None
    return {"max_us": max(lags), "p99_us": quantile(lags, 0.99),
            "over_1ms_ratio": sum(v > 1000 for v in lags) / len(lags), "n_probe": len(lags)}


def lag_invalid(lag: dict | None) -> bool:
    return bool(lag) and (lag["max_us"] is None or lag["max_us"] > NS3_LAG_MAX_US
                          or (lag["over_1ms_ratio"] or 0) > NS3_LAG_OVER_1MS_RATIO)


def _ns3_lag(run_dir: pathlib.Path) -> dict | None:
    path = run_dir / "ns3_summary.json"
    if not path.exists():
        return None
    lag = json.loads(path.read_text()).get("lag") or {}
    return {"max_us": lag.get("max_us"), "over_1ms_ratio": lag.get("over_1ms_ratio"), "p99_us": lag.get("p99_us")}


def judge_run(run_dir: pathlib.Path, use_bag: bool = True) -> dict:
    run_dir = pathlib.Path(run_dir)
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else {}
    out: dict = {"run_dir": str(run_dir), "scenario": result.get("scenario"), "link_mode": result.get("link_mode"),
                 "delay_ms": result.get("delay_ms"), "status": result.get("status")}
    relay_config = run_dir / "relay_config.json"
    if relay_config.exists():
        relay = json.loads(relay_config.read_text()).get("relay", {})
        out["delay_ms"] = relay.get("delay_us", 0) / 1000.0
        out["pad_objects"] = relay.get("pad_objects")
    out["tech"] = ns3_tech(run_dir)
    invalid = []
    events = read_rows(run_dir / "awsim_scenario_events.csv")
    trigger = next((e for e in events if e["event"] == "trigger"), None)
    if trigger is None:
        out.update({"unacceptable": None, "unacceptable_reasons": [], "invalid_reasons": ["not_triggered"]})
        return out
    t0 = float(trigger["t_sim_s"])
    out["t_trigger_sim_s"] = t0
    out["ego_trigger_speed_mps"] = float(trigger["ego_speed"])
    out["ego_trigger_distance_m"] = float(trigger["ego_distance"])

    actor_info = json.loads((run_dir / "awsim_scenario_actors.json").read_text())["actors"][0]
    statics_path = run_dir / "awsim_static_vehicles.json"
    statics = json.loads(statics_path.read_text()).get("vehicles", []) if statics_path.exists() else []
    ego_items, actors = read_trajectory(run_dir / "awsim_trajectory.csv")
    ego, actor = Track(ego_items), Track(actors[actor_info["id"]])
    scenario_path = run_dir / "scenario.json"
    ego_route = json.loads(scenario_path.read_text())["resolved"]["ego"]["path"] if scenario_path.exists() else None
    out.update(conflict_metrics(ego, actor, actor_info["length"], actor_info["width"], t0, ego_route))
    t_end = t0 + out["critical_end_s"]
    critical = (t0 - CRITICAL_BEFORE_TRIGGER_S, t_end)

    aeb = [(float(r["stamp_sec"]) + float(r["stamp_nanosec"]) * 1e-9, int(r["level"]))
           for r in read_rows(run_dir / "aeb_diag.csv") if r["level"].isdigit()]
    aeb_errors = [t for t, level in aeb if level >= AEB_ERROR_LEVEL]
    in_critical = [t for t in aeb_errors if critical[0] <= t <= critical[1]]
    out["aeb_in_critical"] = bool(in_critical)
    out["t_aeb_first_s"] = round(in_critical[0] - t0, 3) if in_critical else None
    out["aeb_outside_critical"] = len(aeb_errors) - len(in_critical)

    out["actor_kind"] = actor_kind(actor_info)
    ages = message_ages(run_dir, out["actor_kind"])
    out["aoi_median_ms"] = round(statistics.median(a["age_ms"] for a in ages), 3) if ages else None
    out["aoi_ms"] = describe([a["age_ms"] for a in ages])
    crit_ages = [a["age_ms"] for a in ages if critical[0] <= a["stamp_s"] <= critical[1]]
    out["aoi_critical_ms"] = describe(crit_ages)
    if (run_dir / "relay.csv").exists():
        out["link"] = link_counts(run_dir)

    clock = WallToSim(run_dir / "clock.csv")
    ratio = clock.min_window_ratio(*critical, window_s=SIM_WALL_WINDOW_S)
    out["sim_wall_ratio_min"] = None if ratio is None else round(ratio, 4)
    if ratio is not None and ratio < SIM_WALL_RATIO_MIN:
        invalid.append("sim_time_lag")
    out["ns3_lag"] = _ns3_lag(run_dir)
    lag = ns3_lag_window(run_dir, int(clock.to_wall(critical[0]) * 1e6), int(clock.to_wall(critical[1]) * 1e6))
    out["ns3_lag_critical"] = lag
    out["merger_critical"] = merger_stats(run_dir / "merger.csv", int(clock.to_wall(critical[0]) * 1e6),
                                          int(clock.to_wall(critical[1]) * 1e6))
    out["merger_run"] = merger_stats(run_dir / "merger.csv")
    if lag_invalid(lag if lag is not None else out["ns3_lag"]):
        invalid.append("ns3_lag")

    if use_bag and (run_dir / "bag").exists():
        from fig10 import read_bag
        t_actor_end = None if out["actor_out_s"] is None else t0 + out["actor_out_s"]
        bag = bag_metrics(read_bag(run_dir / "bag", (V2X_TOPIC, FUSED_TOPIC)), clock, actor, statics, t0, t_end,
                          t_actor_end, extract_times(run_dir, out["actor_kind"]), ego, actor_info["id"])
        out["_reactions"] = bag.pop("_reactions")
        out.update(bag)
    else:
        for key in ("first_reaction_s", "first_reaction_module", "actor_first_detection_s",
                    "actor_first_tracking_s", "actor_first_final_s", "tracker_confirm_s", "actor_first_v2x_s",
                    "actor_first_fused_s", "actor_first_fused_onboard_s", "actor_first_fused_v2x_s",
                    "actor_first_source"):
            out[key] = None

    mrm_path = run_dir / "mrm_state.csv"
    mrm = [(a - t0, b - t0, s, bh) for a, b, s, bh in mrm_intervals(mrm_path, ego.t[-1])] if mrm_path.exists() else []
    cuts = [v for v in (out.get("first_reaction_s"), out["t_aeb_first_s"], out["t_collision_s"]) if v is not None]
    guard_end = min(cuts) if cuts else out["critical_end_s"]
    out["mrm_guard_end_s"] = guard_end
    out["mrm"] = [[round(a, 3), round(b, 3), s, bh] for a, b, s, bh in mrm]
    out["mrm_before_guard"] = [m for m in out["mrm"] if m[1] >= -CRITICAL_BEFORE_TRIGGER_S and m[0] <= guard_end]
    out["mrm_after_guard"] = [m for m in out["mrm"]
                                 if m not in out["mrm_before_guard"] and m[0] <= out["critical_end_s"]
                                 and m[1] >= -CRITICAL_BEFORE_TRIGGER_S]
    if out["mrm_before_guard"]:
        invalid.append("mrm_before_reaction")
    if result.get("status") not in (None, *DRIVE_OUTCOMES):
        invalid.append("start_failed")

    out["unacceptable"], out["unacceptable_reasons"] = unacceptable(out)
    out["invalid_reasons"] = invalid
    out["valid"] = not invalid
    return out


def ns3_tech(run_dir: pathlib.Path) -> str | None:
    path = run_dir / "ns3_config.json"
    return json.loads(path.read_text()).get("tech") if path.exists() else None


EVAL1_SEGMENTS = [
    ("awsim_to_ldm", "AWSIM → LDM server"),
    ("ldm_to_relay", "LDM server → request unit"),
    ("relay_processing", "Relay processing / conversion"),
    ("added_delay", "Added delay"),
    ("coupling", "ns-3 coupling (signals + lag)"),
    ("air", "ns-3 radio delay"),
    ("ros2", "ROS 2 publish → node"),
]
LOCALIZATION_INITIALIZED = 3


def eval1_run(run_dir: pathlib.Path, warmup: int = 100, cycles: int | None = None,
              vehicles: int | None = None) -> dict:
    run_dir = pathlib.Path(run_dir)
    send_rows = [r for r in read_rows(run_dir / "awsim_send.csv") if int(r.get("part_index", 0) or 0) == 0]
    n = vehicles or max(int(r["n_objects"]) for r in send_rows)
    ldm = {int(r["seq"]): r for r in read_rows(run_dir / "ldm_recv.csv") if int(r.get("part_index", 0) or 0) == 0}
    relay = {stamp_key(r["stamp_sec"], r["stamp_nanosec"]): r for r in read_rows(run_dir / "relay.csv")}
    request = {stamp_key(r["stamp_sec"], r["stamp_nanosec"]): r for r in read_rows(run_dir / "request_unit.csv")}
    eval_rows = read_rows(run_dir / "eval_recv.csv")
    eval_by_key = {}
    for i, r in enumerate(eval_rows):
        eval_by_key.setdefault(stamp_key(r["stamp_sec"], r["stamp_nanosec"]), (i, int(r["t_eval_recv_us"])))
    initialized = next((int(r["t_recv_us"]) for r in read_rows(run_dir / "autoware_state.csv")
                        if int(r["localization_state"]) == LOCALIZATION_INITIALIZED), None)
    selected = [r for r in send_rows if int(r["n_objects"]) == n
                and (initialized is None or int(r["t_extract_start_us"]) >= initialized)]
    selected.sort(key=lambda r: int(r["seq"]))
    selected = selected[warmup:] if cycles is None else selected[warmup:warmup + cycles]

    segments = {name: [] for name, _ in EVAL1_SEGMENTS}
    latencies, ages, eval_times, extensions = [], [], [], []
    status = {"delivered": 0, "lost": 0, "late": 0, "unresolved": 0, "missing": 0}
    for s in selected:
        key = stamp_key(s["sim_sec"], s["sim_nanosec"])
        t_extract = int(s["t_extract_start_us"])
        ldm_row = ldm.get(int(s["seq"]))
        rel = relay.get(key)
        req = request.get(key)
        if rel is not None and rel["status"] != "delivered":
            status[rel["status"]] += 1
            continue
        if ldm_row is None or (rel is None and req is None) or key not in eval_by_key:
            status["missing"] += 1
            continue
        status["delivered"] += 1
        t_ldm = int(ldm_row["t_ldm_recv_us"])
        t_eval = eval_by_key[key][1]
        if rel is not None:
            t_row, t_tx, t_rx = int(rel["t_row_recv_us"]), int(rel["t_tx_us"]), int(rel["t_rx_us"])
            d_add, air, t_pub = int(rel["d_add_us"]), int(rel["air_us"]), int(rel["t_publish_us"])
            parts = {"relay_processing": (t_tx - t_row - d_add) + (t_pub - t_rx), "added_delay": d_add,
                     "coupling": t_rx - t_tx - air, "air": air}
            converted = rel.get("t_converted_us")
            extension = None if converted in (None, "") else radio_extension(air, t_rx, int(converted))
        else:
            t_row, t_pub = int(req["t_row_recv_us"]), int(req["t_publish_us"])
            parts = {"relay_processing": t_pub - t_row, "added_delay": 0, "coupling": 0, "air": 0}
            extension = 0
        parts.update({"awsim_to_ldm": t_ldm - t_extract, "ldm_to_relay": t_row - t_ldm, "ros2": t_eval - t_pub})
        for name in segments:
            segments[name].append(parts[name] / 1000.0)
        latencies.append((t_eval - t_extract) / 1000.0)
        ages.append((t_pub - t_extract) / 1000.0)
        eval_times.append(t_eval)
        extensions.append(None if extension is None else extension / 1000.0)
    eval_times.sort()
    intervals = [(b - a) / 1000.0 for a, b in zip(eval_times, eval_times[1:])]
    decided = status["delivered"] + status["lost"] + status["late"] + status["missing"]

    out = {"run_dir": str(run_dir), "vehicles": n, "selected": len(selected), "status": status,
           "delivery_ratio": round(status["delivered"] / decided, 4) if decided else None,
           "latency_ms": describe(latencies), "age_ms": describe(ages), "interval_ms": describe(intervals),
           "segments_ms": {name: describe(values) for name, values in segments.items()},
           "overhead_ms": describe([a + b for a, b in zip(segments["relay_processing"], segments["coupling"])]),
           "_latencies": latencies, "_intervals": intervals, "_segments": segments, "_ages": ages}
    if None in extensions:
        out.update({"framework_ms": {"n": 0}, "air_extension_ms": {"n": 0}, "_framework": None,
                    "_air_extension": None})
    else:
        framework = [total - ext for total, ext in zip(latencies, extensions)]
        out.update({"framework_ms": describe(framework), "air_extension_ms": describe(extensions),
                    "_framework": framework, "_air_extension": extensions})
    out.update(link_condition(run_dir))
    window = measure_window(run_dir)
    out["measure_window_us"] = window
    out["ns3_lag_run"] = _ns3_lag(run_dir)
    out["ns3_lag"] = ns3_lag_window(run_dir, *window) if window else out["ns3_lag_run"]
    out["ns3_lag_ok"] = None if out["ns3_lag"] is None else not lag_invalid(out["ns3_lag"])
    out.update(sim_time_ratio(run_dir, window))
    return out


def radio_extension(air_us: int, t_rx_us: int, t_converted_us: int) -> int:
    return min(air_us, max(0, t_rx_us - t_converted_us))


def measure_window(run_dir: pathlib.Path) -> tuple[int, int] | None:
    path = run_dir / "summary.json"
    if not path.exists():
        return None
    window = (json.loads(path.read_text()).get("metrics") or {}).get("measure_wall_s")
    if not window or None in window:
        return None
    return int(window[0] * 1e6), int(window[1] * 1e6)


def link_condition(run_dir: pathlib.Path) -> dict:
    out = {"link_mode": "direct", "tech": None, "delay_ms": 0.0, "n_bg": None, "size_model": None}
    config = run_dir / "relay_config.json"
    if config.exists():
        relay = json.loads(config.read_text())
        out["link_mode"] = relay.get("link_mode", "direct")
        out["delay_ms"] = relay.get("relay", {}).get("delay_us", 0) / 1000.0
        out["size_model"] = relay.get("relay", {}).get("size_model")
    ns3 = run_dir / "ns3_config.json"
    if ns3.exists():
        c = json.loads(ns3.read_text())
        out["tech"] = c.get("tech")
        out["n_bg"] = c.get("options", {}).get("nBg")
    out["method"] = out["tech"] if out["link_mode"] == "ns3" and out["tech"] else out["link_mode"]
    return out


def sim_time_ratio(run_dir: pathlib.Path, window_us: tuple[int, int] | None = None) -> dict:
    empty = {"sim_wall_ratio_min": None, "sim_lag_onset_s": None, "_ratio_series": []}
    path = run_dir / "clock.csv"
    if not path.exists():
        return empty
    rows = [(int(r["t_wall_us"]) * 1e-6, int(r["sim_sec"]) + int(r["sim_nanosec"]) * 1e-9) for r in read_rows(path)]
    rows = [r for r in rows if r[1] > 0]
    if window_us:
        rows = [r for r in rows if window_us[0] * 1e-6 <= r[0] <= window_us[1] * 1e-6]
    windows = []
    j = 0
    for i in range(len(rows)):
        while j < len(rows) and rows[j][0] - rows[i][0] < SIM_WALL_WINDOW_S:
            j += 1
        if j < len(rows):
            windows.append((rows[i][0], (rows[j][1] - rows[i][1]) / (rows[j][0] - rows[i][0])))
    if not windows:
        return empty
    origin = window_us[0] * 1e-6 if window_us else rows[0][0]
    onset = None
    for k, (t, ratio) in enumerate(windows):
        if ratio < SIM_WALL_RATIO_MIN:
            later = [r for tt, r in windows[k:] if tt - t <= 30.0]
            if all(r < SIM_WALL_RATIO_MIN for r in later) and windows[-1][0] - t >= 30.0:
                onset = round(t - origin, 1)
                break
    return {"sim_wall_ratio_min": round(min(r for _, r in windows), 4), "sim_lag_onset_s": onset,
            "_ratio_series": [(round(t - origin, 2), r) for t, r in windows]}


def ns3_standalone(run_dir: pathlib.Path) -> dict:
    run_dir = pathlib.Path(run_dir)
    config = json.loads((run_dir / "ns3_config.json").read_text())
    options = config.get("options", {})
    sent = {}
    for r in read_rows(run_dir / "ns3_tx.csv"):
        if int(r["seg"]) == 0:
            sent[int(r["msg_id"])] = (int(r["sim_us"]), float(r["dist2d_m"]), int(r["msg_bytes"]))
    delay = {int(r["msg_id"]): int(r["seg_delay_us"]) for r in read_rows(run_dir / "ns3_rx.csv") if r["complete"] == "1"}
    late = sum(1 for m in sent if delay.get(m) is not None and delay[m] > LOSS_TIMEOUT_US)
    messages = [{"msg_id": m, "t_tx_us": t, "dist2d_m": d, "bytes": b,
                 "air_us": delay.get(m) if delay.get(m) is not None and delay[m] <= LOSS_TIMEOUT_US else None}
                for m, (t, d, b) in sorted(sent.items())]
    run_streak, max_streak = 0, 0
    for m in messages:
        run_streak = run_streak + 1 if m["air_us"] is None else 0
        max_streak = max(max_streak, run_streak)
    delivered = [m for m in messages if m["air_us"] is not None]
    tech = config.get("tech")
    anchor_d = statistics.median(m["dist2d_m"] for m in messages) if messages else None
    return {"run_dir": str(run_dir), "tech": tech, "rng_run": (config.get("rng") or {}).get("run"),
            "msg_bytes": options.get("msgBytes"), "msg_objects": options.get("msgObjects"),
            "msg_rate_hz": options.get("msgRate"), "n_bg": options.get("nBg"), "bg_bytes": options.get("bgBytes"),
            "bg_rate_hz": options.get("bgRate"), "fading": options.get("fading"),
            "backhaul_delay_ms": options.get("backhaulDelayMs"), "distance_m": round(anchor_d, 1) if anchor_d else None,
            "sent": len(messages), "delivered": len(delivered), "late": late,
            "delivery_ratio": round(len(delivered) / len(messages), 4) if messages else None,
            "max_consecutive_lost": max_streak,
            "air_ms": describe([m["air_us"] / 1000.0 for m in delivered]), "_messages": messages}


def composite_ages(ns3_messages: list[dict], framework_ms: list[float], seed: int = 1) -> dict:
    import random

    rng = random.Random(seed)
    pool = list(framework_ms)
    rng.shuffle(pool)
    delivered = []
    for k, m in enumerate(ns3_messages):
        if m["air_us"] is None:
            continue
        gen = m["t_tx_us"] / 1000.0
        fw = pool[k % len(pool)]
        delivered.append((gen, gen + fw + m["air_us"] / 1000.0, fw + m["air_us"] / 1000.0))
    delivered.sort(key=lambda d: d[1])
    ages = [d[2] for d in delivered]
    peak = []
    newest_gen = None
    for (gen, _, _), nxt in zip(delivered, delivered[1:]):
        newest_gen = gen if newest_gen is None else max(newest_gen, gen)
        peak.append(nxt[1] - newest_gen)
    return {"age_ms": ages, "peak_age_ms": peak}


def public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("judge", help="evaluation 2: verdicts of hazard scenario runs")
    p.add_argument("runs", type=pathlib.Path, nargs="+", help="run directories (or their parents containing run_*)")
    p.add_argument("--no-bag", action="store_true", help="do not read the rosbags")
    p.add_argument("--write", action="store_true", help="write eval_metrics.json into each run directory")
    p = sub.add_parser("eval1", help="evaluation 1: time breakdown")
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--cycles", type=int, default=None)
    p = sub.add_parser("ns3", help="standalone ns-3 runs")
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    args = parser.parse_args()

    for path in args.runs:
        if args.command == "judge":
            run_dirs = sorted(path.glob("run_*")) if not (path / "result.json").exists() else [path]
            for run_dir in run_dirs:
                metrics = public(judge_run(run_dir, use_bag=not args.no_bag))
                if args.write:
                    (run_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
                print(json.dumps(metrics, ensure_ascii=False))
        elif args.command == "eval1":
            print(json.dumps(public(eval1_run(path, args.warmup, args.cycles)), ensure_ascii=False))
        else:
            print(json.dumps(public(ns3_standalone(path)), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
