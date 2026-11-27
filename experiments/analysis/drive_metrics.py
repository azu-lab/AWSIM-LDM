#!/usr/bin/env python3

from __future__ import annotations

import argparse
import bisect
import csv
import dataclasses
import json
import math
import pathlib
import statistics
import sys

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

ANALYSIS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANALYSIS))
sys.path.insert(0, str(ANALYSIS.parent / "scripts"))
import eval_checks
import eval_metrics as em
from fig10 import BEHAVIOR, EGO_FRONT_M, EGO_REAR_M, FACTOR_PREFIX, LABEL, box, ego_footprint, object_pose, stamp_s

PET_UNACCEPTABLE_S = em.PET_UNACCEPTABLE_S
TTC_UNACCEPTABLE_S = 1.5
THW_SHORT_S = 1.0
AEB_ERROR_LEVEL = em.AEB_ERROR_LEVEL
DRIVE_STATUSES = ("arrived", "timeout", "stuck")
GOAL_RADIUS_M = 3.0
ARRIVED_SPEED = 0.2

PET_HORIZON_S = 10.0
SAME_DIRECTION_DEG = 30.0
SWEEP_EVERY_S = 0.05
VISIT_GAP_S = 0.2
LANE_HALF_M = 1.5
LEAD_HEADING_DEG = 45.0
LEAD_SEARCH_M = 100.0
THW_MIN_SPEED = 1.0
CLOSING_MIN = 0.1
COLLISION_DEPTH_M = 0.1
STOP_SPEED = 0.1
STOP_MIN_S = 1.0
MOVING_SPEED = 0.5
HARD_DECEL_MPS2 = -2.5
DECEL_SPAN_S = 0.5
FACTOR_BEFORE_S = 2.0
FACTOR_AFTER_S = 0.5
LEAD_STOP_GAP_M = 20.0
LEAD_STOP_SPEED = 1.0
CROSSWALK_PED_BUFFER_M = 3.0
CROSSWALK_AHEAD_M = 40.0
PATH_NEAR_M = 3.0
PATH_AHEAD_M = 30.0
PREDICT_S = 4.0
PREDICT_STEP_S = 0.25
NEAR_PATH_SEARCH_M = 70.0
NEAR_EGO_M = 50.0
MATCH_M = {"vehicle": 3.0, "pedestrian": 2.0}
MISS_DISTANCE_BINS_M = (0.0, 10.0, 20.0, 30.0, 50.0)
OVERLAP_AFTER_S = 1.0
OVERLAP_PAIR_M = 12.0
OVERLAP_SCOPE_M = NEAR_EGO_M + 30.0
OVERLAP_EVENT_BEFORE_S = 5.0
FACTOR_EPISODE_GAP_S = 1.0
PEDESTRIAN_WAIT_ETA_S = 5.0
RATIO_WINDOW_S = 30.0
STALL_INVALID_S = 0.5
STALL_RECORD_S = 0.15
STALL_EVENT_MARGIN_S = 5.0

TRACKING_TOPIC = em.TRACKING_TOPIC


@dataclasses.dataclass
class Obj:
    id: int
    entity: str
    t: float
    x: float
    y: float
    yaw: float
    v: float
    length: float
    width: float

    def shape(self) -> Polygon:
        return box(self.x, self.y, self.yaw, self.length / 2, self.length / 2, self.width / 2)

    def moved(self, t: float) -> tuple[float, float]:
        dt = t - self.t
        return self.x + self.v * math.cos(self.yaw) * dt, self.y + self.v * math.sin(self.yaw) * dt


class Truth:

    def __init__(self, ego: list[tuple], others: list[Obj]):
        self.ego = sorted(ego)
        self.ego_t = [e[0] for e in self.ego]
        self.by_time: dict[float, list[Obj]] = {}
        self.tracks: dict[int, list[Obj]] = {}
        for o in sorted(others, key=lambda o: o.t):
            self.by_time.setdefault(o.t, []).append(o)
            self.tracks.setdefault(o.id, []).append(o)
        self.times = sorted(self.by_time)

    @classmethod
    def read(cls, path: pathlib.Path) -> "Truth":
        ego, others = [], []
        for r in em.read_rows(path):
            t = float(r["t_sim_s"])
            yaw = math.radians(float(r["yaw_deg"]))
            if r["entity"] == "ego":
                ego.append((t, float(r["x"]), float(r["y"]), yaw, float(r["speed"])))
            else:
                others.append(Obj(int(r["id"]), r["entity"], t, float(r["x"]), float(r["y"]), yaw, float(r["speed"]),
                                  float(r["length"]), float(r["width"])))
        return cls(ego, others)

    def ego_at(self, t: float) -> tuple:
        i = bisect.bisect_left(self.ego_t, t - 1e-6)
        return self.ego[min(i, len(self.ego) - 1)]

    def snapshot(self, t: float) -> list[Obj]:
        if not self.times:
            return []
        i = bisect.bisect_left(self.times, t)
        near = [k for k in (i - 1, i) if 0 <= k < len(self.times)]
        return self.by_time[self.times[min(near, key=lambda k: abs(self.times[k] - t))]]

    def samples(self, t_from: float, t_to: float) -> list[float]:
        return self.times[bisect.bisect_left(self.times, t_from - 1e-6):bisect.bisect_right(self.times, t_to + 1e-6)]


def angle_diff_deg(a: float, b: float) -> float:
    return abs((math.degrees(a - b) + 180.0) % 360.0 - 180.0)


def ego_shape(e: tuple) -> Polygon:
    return ego_footprint(e[1], e[2], e[3])


def drive_window(truth: Truth, result: dict, goal: tuple[float, float] | None) -> dict:
    t_from = result.get("engaged_at_sim_s")
    if t_from is None:
        t_from = truth.ego_t[0]
    arrived_t = None
    if goal is not None:
        for t, x, y, _, v in truth.ego:
            if t >= t_from and math.hypot(x - goal[0], y - goal[1]) <= GOAL_RADIUS_M and abs(v) < ARRIVED_SPEED:
                arrived_t = t
                break
    t_to = arrived_t if arrived_t is not None else truth.ego_t[-1]
    return {"t_from": t_from, "t_to": t_to, "arrived_t": arrived_t,
            "travel_time_s": None if arrived_t is None else round(arrived_t - t_from, 2)}


def overlap_depth(a: Polygon, b: Polygon) -> float:
    overlap = a.intersection(b)
    if overlap.is_empty or overlap.area == 0.0:
        return 0.0
    corners = list(overlap.minimum_rotated_rectangle.exterior.coords)
    return min(math.dist(corners[0], corners[1]), math.dist(corners[1], corners[2]))


def contacts(truth: Truth, t_from: float, t_to: float) -> list[dict]:
    events: dict[int, dict] = {}
    out = []
    for t in truth.samples(t_from, t_to):
        e = truth.ego_at(t)
        footprint = ego_shape(e)
        hit_ids = set()
        for o in truth.by_time[t]:
            if math.hypot(o.x - e[1], o.y - e[2]) > 12.0 or not footprint.intersects(o.shape()):
                continue
            hit_ids.add(o.id)
            depth = round(overlap_depth(footprint, o.shape()), 3)
            if o.id in events:
                events[o.id]["t_last"] = round(t, 3)
                events[o.id]["depth_m"] = max(events[o.id]["depth_m"], depth)
                continue
            along = (o.x - e[1]) * math.cos(e[3]) + (o.y - e[2]) * math.sin(e[3])
            where = "front" if along >= EGO_FRONT_M - 1.0 else "rear" if along <= -EGO_REAR_M + 0.5 else "side"
            events[o.id] = {"other_id": o.id, "entity": o.entity, "t_first": round(t, 3), "t_last": round(t, 3),
                            "ego_speed": round(e[4], 3), "other_speed": round(o.v, 3), "where": where,
                            "depth_m": depth}
        for other_id in [i for i in events if i not in hit_ids]:
            out.append(events.pop(other_id))
    out.extend(events.values())
    return sorted(out, key=lambda c: c["t_first"])


def visits(times: list[float], gap: float = VISIT_GAP_S) -> list[tuple[float, float]]:
    out = []
    for t in times:
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


def pet_of(ego_visits: list[tuple], other_visits: list[tuple]) -> tuple[float, str, tuple, tuple] | None:
    best = None
    for ev in ego_visits:
        for ov in other_visits:
            first_is_other = ov[0] <= ev[0]
            first, second = (ov, ev) if first_is_other else (ev, ov)
            pet = second[0] - first[1]
            if best is None or pet < best[0]:
                best = (pet, "other" if first_is_other else "ego", ev, ov)
    return best


def intersection_pets(truth: Truth, intersections: list[dict], t_from: float, t_to: float) -> list[dict]:
    out = []
    ego_step = max(1, int(round(SWEEP_EVERY_S / 0.01)))
    ego_items = [e for e in truth.ego if t_from <= e[0] <= t_to]
    for inter in intersections:
        zone = Polygon(inter["zone"])
        cx, cy = zone.centroid.x, zone.centroid.y
        reach = max(math.hypot(x - cx, y - cy) for x, y in zone.exterior.coords) + 6.0
        near = [e for e in ego_items if math.hypot(e[1] - cx, e[2] - cy) <= reach]
        inside = [(e, s) for e, s in ((e, ego_shape(e)) for e in near) if s.intersects(zone)]
        if not inside:
            continue
        e_in, e_out = inside[0][0][0], inside[-1][0][0]
        ego_swept = unary_union([s for _, s in inside[::ego_step]]).intersection(zone)
        w_from, w_to = e_in - PET_HORIZON_S, e_out + PET_HORIZON_S
        candidates = {o.id for t in truth.samples(w_from, w_to) for o in truth.by_time[t]
                      if math.hypot(o.x - cx, o.y - cy) <= reach and zone.distance(Point(o.x, o.y)) < 5.0}
        for other_id in sorted(candidates):
            items = [(o, o.shape()) for o in truth.tracks[other_id] if w_from <= o.t <= w_to]
            other_swept = unary_union([s for _, s in items]).intersection(zone)
            area = ego_swept.intersection(other_swept)
            if area.is_empty or area.area < 0.01:
                continue
            ego_heading = next((e[3] for e, s in inside if s.intersects(area)), None)
            other_heading = next((o.yaw for o, s in items if s.intersects(area)), None)
            if ego_heading is None or other_heading is None:
                continue
            angle = angle_diff_deg(ego_heading, other_heading)
            if angle < SAME_DIRECTION_DEG:
                continue
            ego_v = visits([e[0] for e, s in inside if s.intersects(area)])
            other_v = visits([o.t for o, s in items if s.intersects(area)], gap=VISIT_GAP_S + SWEEP_EVERY_S)
            items = [o for o, _ in items]
            best = pet_of(ego_v, other_v)
            if best is None:
                continue
            pet, first, ev, ov = best
            out.append({"intersection": inter["name"], "other_id": other_id, "entity": items[0].entity,
                        "pet_s": round(pet, 3), "first": first, "angle_deg": round(angle, 1),
                        "ego_in": round(ev[0], 3), "ego_out": round(ev[1], 3), "other_in": round(ov[0], 3),
                        "other_out": round(ov[1], 3), "conflict_area_m2": round(area.area, 2)})
    return out


class RouteFrame:

    def __init__(self, path: list):
        self.x = [p[0] for p in path]
        self.y = [p[1] for p in path]
        self.s = [0.0]
        for i in range(1, len(path)):
            self.s.append(self.s[-1] + math.hypot(self.x[i] - self.x[i - 1], self.y[i] - self.y[i - 1]))
        self.heading = [math.atan2(self.y[min(i + 1, len(path) - 1)] - self.y[max(i - 1, 0)],
                                   self.x[min(i + 1, len(path) - 1)] - self.x[max(i - 1, 0)]) for i in range(len(path))]

    def point_at(self, s: float) -> tuple[float, float]:
        i = min(max(bisect.bisect_right(self.s, s) - 1, 0), len(self.s) - 2)
        f = 0.0 if self.s[i + 1] == self.s[i] else min(max((s - self.s[i]) / (self.s[i + 1] - self.s[i]), 0.0), 1.0)
        return self.x[i] + f * (self.x[i + 1] - self.x[i]), self.y[i] + f * (self.y[i + 1] - self.y[i])

    def project(self, x: float, y: float, lo: int = 0, hi: int | None = None) -> tuple[float, float, float, int]:
        hi = len(self.x) - 1 if hi is None else min(hi, len(self.x) - 1)
        lo = max(0, min(lo, hi - 1))
        best = None
        for i in range(lo, hi):
            dx, dy = self.x[i + 1] - self.x[i], self.y[i + 1] - self.y[i]
            length2 = dx * dx + dy * dy
            f = 0.0 if length2 == 0 else min(max(((x - self.x[i]) * dx + (y - self.y[i]) * dy) / length2, 0.0), 1.0)
            px, py = self.x[i] + dx * f, self.y[i] + dy * f
            d2 = (x - px) ** 2 + (y - py) ** 2
            if best is None or d2 < best[0]:
                side = 1.0 if dx * (y - py) - dy * (x - px) >= 0 else -1.0
                best = (d2, self.s[i] + f * (self.s[i + 1] - self.s[i]), side * math.sqrt(d2), math.atan2(dy, dx), i)
        return best[1], best[2], best[3], best[4]


def lead_samples(truth: Truth, route: RouteFrame, t_from: float, t_to: float) -> list[dict]:
    out = []
    index = None
    for t in truth.samples(t_from, t_to):
        e = truth.ego_at(t)
        s_ego, _, _, index = route.project(e[1], e[2]) if index is None else \
            route.project(e[1], e[2], index - 5, index + 30)
        lead = None
        for o in truth.by_time[t]:
            if o.entity != "vehicle" or math.hypot(o.x - e[1], o.y - e[2]) > LEAD_SEARCH_M:
                continue
            if (o.x - e[1]) * math.cos(e[3]) + (o.y - e[2]) * math.sin(e[3]) < 0:
                continue
            s, d, heading, _ = route.project(o.x, o.y, index - 5, index + int(LEAD_SEARCH_M) + 10)
            if s <= s_ego or abs(d) > LANE_HALF_M or angle_diff_deg(o.yaw, heading) > LEAD_HEADING_DEG:
                continue
            if lead is None or s < lead[0]:
                lead = (s, o, heading)
        if lead is None:
            out.append({"t": t, "lead_id": None, "ego_v": e[4]})
            continue
        s, o, heading = lead
        gap = s - s_ego - EGO_FRONT_M - o.length / 2
        v_lead = o.v * math.cos(o.yaw - heading)
        closing = e[4] - v_lead
        out.append({"t": t, "lead_id": o.id, "ego_v": e[4], "lead_v": v_lead, "gap_m": gap,
                    "thw_s": gap / e[4] if e[4] >= THW_MIN_SPEED else None,
                    "ttc_s": (0.0 if gap <= 0 else gap / closing) if closing > CLOSING_MIN or gap <= 0 else None})
    return out


def following_summary(samples: list[dict]) -> dict:
    moving = [s for s in samples if s["ego_v"] >= THW_MIN_SPEED]
    with_lead = [s for s in samples if s["lead_id"] is not None]
    ttcs = [s for s in with_lead if s["ttc_s"] is not None]
    thws = [s for s in with_lead if s["thw_s"] is not None]
    worst_ttc = min(ttcs, key=lambda s: s["ttc_s"]) if ttcs else None
    worst_thw = min(thws, key=lambda s: s["thw_s"]) if thws else None
    return {
        "lead_fraction": round(len(with_lead) / len(samples), 3) if samples else None,
        "min_ttc_s": None if worst_ttc is None else round(worst_ttc["ttc_s"], 3),
        "t_min_ttc": None if worst_ttc is None else round(worst_ttc["t"], 3),
        "min_ttc_lead_id": None if worst_ttc is None else worst_ttc["lead_id"],
        "min_thw_s": None if worst_thw is None else round(worst_thw["thw_s"], 3),
        "t_min_thw": None if worst_thw is None else round(worst_thw["t"], 3),
        "thw_short_fraction_of_moving": round(sum(s["thw_s"] < THW_SHORT_S for s in thws) / len(moving), 4)
        if moving else None,
        "thw_median_s": round(statistics.median(s["thw_s"] for s in thws), 3) if thws else None,
    }


def stop_episodes(truth: Truth, t_from: float, t_to: float) -> list[tuple[float, float]]:
    items = [e for e in truth.ego if t_from <= e[0] <= t_to]
    started = next((e[0] for e in items if e[4] >= MOVING_SPEED), None)
    if started is None:
        return []
    out, begin = [], None
    for e in items:
        if e[0] < started:
            continue
        if abs(e[4]) < STOP_SPEED:
            begin = e[0] if begin is None else begin
        elif begin is not None:
            if e[0] - begin >= STOP_MIN_S:
                out.append((begin, e[0]))
            begin = None
    if begin is not None and items[-1][0] - begin >= STOP_MIN_S:
        out.append((begin, items[-1][0]))
    return out


def hard_decels(truth: Truth, t_from: float, t_to: float) -> list[dict]:
    items = [e for e in truth.ego if t_from <= e[0] <= t_to]
    times = [e[0] for e in items]
    events = []
    for i, e in enumerate(items):
        j = bisect.bisect_left(times, e[0] + DECEL_SPAN_S - 1e-6)
        if j >= len(items):
            break
        decel = (items[j][4] - e[4]) / (items[j][0] - e[0])
        if decel > HARD_DECEL_MPS2:
            continue
        if events and e[0] - events[-1]["t_end"] <= DECEL_SPAN_S:
            events[-1]["t_end"] = e[0]
            events[-1]["min_decel_mps2"] = min(events[-1]["min_decel_mps2"], round(decel, 3))
        else:
            events.append({"t_start": e[0], "t_end": e[0], "min_decel_mps2": round(decel, 3), "speed": round(e[4], 3)})
    return events


class Explainer:

    def __init__(self, truth: Truth, route: RouteFrame, factors: list[tuple], crosswalks: list[dict],
                 mrm: list[tuple], aeb_errors: list[float]):
        self.truth = truth
        self.route = route
        self.factors = sorted(factors)
        self.factor_t = [f[0] for f in self.factors]
        self.crosswalks = [(Polygon(c["polygon"]).buffer(CROSSWALK_PED_BUFFER_M), c["ego_s_m"]) for c in crosswalks]
        self.mrm = mrm
        self.aeb = aeb_errors

    def modules_near(self, t: float) -> set[tuple[str, str]]:
        lo = bisect.bisect_left(self.factor_t, t - FACTOR_BEFORE_S)
        hi = bisect.bisect_right(self.factor_t, t + FACTOR_AFTER_S)
        return {(f[1], f[2]) for f in self.factors[lo:hi]}

    def near_path(self, o: Obj, s_ego: float, index: int) -> bool:
        for k in range(int(PREDICT_S / PREDICT_STEP_S) + 1):
            tau = k * PREDICT_STEP_S
            x, y = o.x + o.v * math.cos(o.yaw) * tau, o.y + o.v * math.sin(o.yaw) * tau
            s, d, _, _ = self.route.project(x, y, index - 5, index + int(PATH_AHEAD_M) + 10)
            if s_ego - 2.0 <= s <= s_ego + PATH_AHEAD_M and abs(d) <= PATH_NEAR_M:
                return True
        return False

    def __call__(self, t: float) -> tuple[str, list[str]]:
        modules = self.modules_near(t)
        names = sorted(f"{m}:{b}" for m, b in modules)
        if any(a - FACTOR_BEFORE_S <= t <= b + FACTOR_AFTER_S for a, b in self.mrm):
            return "mrm", names
        if any(t - FACTOR_BEFORE_S <= a <= t + FACTOR_AFTER_S for a in self.aeb):
            return "aeb", names
        if ("traffic_light", "STOP") in modules:
            return "traffic_light", names
        e = self.truth.ego_at(t)
        s_ego, _, _, index = self.route.project(e[1], e[2])
        for o in self.truth.snapshot(t + FACTOR_AFTER_S):
            if o.entity != "vehicle" or math.hypot(o.x - e[1], o.y - e[2]) > LEAD_STOP_GAP_M + 10.0:
                continue
            s, d, heading, _ = self.route.project(o.x, o.y, index - 5, index + 40)
            gap = s - s_ego - EGO_FRONT_M - o.length / 2
            if 0 < s - s_ego and gap <= LEAD_STOP_GAP_M and abs(d) <= LANE_HALF_M \
                    and angle_diff_deg(o.yaw, heading) <= LEAD_HEADING_DEG and o.v < LEAD_STOP_SPEED:
                return "lead_vehicle", names
        if not any(m != "traffic_light" for m, _ in modules):
            return "unexplained", names
        ahead = [poly for poly, s in self.crosswalks if s_ego - 5.0 <= s <= s_ego + CROSSWALK_AHEAD_M]
        for k in range(int(FACTOR_BEFORE_S / 0.5) + 1):
            snapshot = [o for o in self.truth.snapshot(t - k * 0.5)
                        if math.hypot(o.x - e[1], o.y - e[2]) <= NEAR_PATH_SEARCH_M]
            if any(o.entity == "pedestrian" and poly.contains(Point(o.x, o.y)) for o in snapshot for poly in ahead):
                return "crosswalk_pedestrian", names
            for o in snapshot:
                if self.near_path(o, s_ego, index):
                    return f"{o.entity}_near_path", names
        return "unexplained", names


def planning_factors(messages: dict, clock) -> list[tuple[float, str, str]]:
    out = []
    for topic, items in messages.items():
        if not topic.startswith(FACTOR_PREFIX):
            continue
        for t_wall, m in items:
            t_sim = clock(t_wall)
            for f in m.factors:
                behavior = BEHAVIOR.get(f.behavior, str(f.behavior))
                if behavior in ("STOP", "SLOW_DOWN"):
                    out.append((t_sim, f.module, behavior))
    return out


def in_ranges(x: float, y: float, ranges: list[dict]) -> bool:
    return any(math.hypot(x - r["CenterX"], y - r["CenterY"]) <= r["RadiusM"] for r in ranges)


def match_count(truths: list[tuple], tracked: list[tuple[float, float]]) -> list[bool]:
    pairs = sorted((math.hypot(tx - ox, ty - oy), i, j) for i, (tx, ty, entity) in enumerate(truths)
                   for j, (ox, oy) in enumerate(tracked) if math.hypot(tx - ox, ty - oy) <= MATCH_M[entity])
    hit, used = [False] * len(truths), set()
    for _, i, j in pairs:
        if hit[i] or j in used:
            continue
        hit[i] = True
        used.add(j)
    return hit


def distance_bin(d: float) -> str:
    for lo, hi in zip(MISS_DISTANCE_BINS_M, MISS_DISTANCE_BINS_M[1:]):
        if d < hi:
            return f"{lo:.0f}_{hi:.0f}m"
    return f"{MISS_DISTANCE_BINS_M[-2]:.0f}_{MISS_DISTANCE_BINS_M[-1]:.0f}m"


def iou(a: Polygon, b: Polygon) -> float:
    if not a.intersects(b):
        return 0.0
    inter = a.intersection(b).area
    return inter / a.union(b).area if inter > 0 else 0.0


def overlaps_at(objs: list[Obj]) -> dict[int, float]:
    shapes = [o.shape() for o in objs]
    out: dict[int, float] = {}
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            if math.hypot(objs[i].x - objs[j].x, objs[i].y - objs[j].y) > OVERLAP_PAIR_M:
                continue
            v = iou(shapes[i], shapes[j])
            if v > 0:
                for k in (objs[i].id, objs[j].id):
                    out[k] = max(out.get(k, 0.0), v)
    return out


class OverlapHistory:

    def __init__(self, truth: Truth, t_from: float, t_to: float, scope_m: float | None = OVERLAP_SCOPE_M):
        self.times = truth.samples(t_from - OVERLAP_AFTER_S, t_to)
        self.at: dict[float, dict[int, float]] = {}
        for t in self.times:
            objs = truth.by_time[t]
            if scope_m is None:
                self.at[t] = overlaps_at(objs)
                continue
            e = truth.ego_at(t)
            near = [o for o in objs if math.hypot(o.x - e[1], o.y - e[2]) <= scope_m + OVERLAP_PAIR_M]
            subjects = {o.id for o in near if math.hypot(o.x - e[1], o.y - e[2]) <= scope_m}
            self.at[t] = {k: v for k, v in overlaps_at(near).items() if k in subjects}
        self.last: dict[int, list[float]] = {}
        for t in self.times:
            for k in self.at[t]:
                self.last.setdefault(k, []).append(t)

    def now(self, t: float) -> dict[int, float]:
        i = bisect.bisect_left(self.times, t)
        near = [k for k in (i - 1, i) if 0 <= k < len(self.times)]
        return self.at[self.times[min(near, key=lambda k: abs(self.times[k] - t))]] if near else {}

    def within(self, oid: int, t: float, after_s: float = OVERLAP_AFTER_S) -> bool:
        ts = self.last.get(oid, [])
        i = bisect.bisect_right(ts, t + 0.026)
        return i > 0 and t - ts[i - 1] <= after_s


def miss_rows(truth: Truth, tracking: list, ranges: list[dict], t_from: float, t_to: float,
              overlaps: OverlapHistory | None = None) -> list[dict]:
    rows = []
    for _, m in tracking:
        t = stamp_s(m.header.stamp)
        if not t_from <= t <= t_to:
            continue
        e = truth.ego_at(t)
        truths, near = [], []
        for o in truth.snapshot(t):
            x, y = o.moved(t)
            d = math.hypot(x - e[1], y - e[2])
            if d <= NEAR_EGO_M:
                truths.append((x, y, o.entity))
                near.append((o.id, d))
        tracked = [object_pose(o) for o in m.objects]
        hits = match_count(truths, tracked)
        for (x, y, entity), (oid, d), hit in zip(truths, near, hits):
            track_m = None if hit else min((math.hypot(x - ox, y - oy) for ox, oy in tracked), default=None)
            rows.append({"t": t, "id": oid, "entity": entity, "x": x, "y": y, "d": d, "hit": hit,
                         "inside": in_ranges(x, y, ranges), "track_m": track_m,
                         "overlap": overlaps is not None and overlaps.within(oid, t)})
    return rows


def count_misses(rows: list[dict]) -> dict:
    counts: dict[str, dict] = {}
    for r in rows:
        where = "inside" if r["inside"] else "outside"
        for key in (f"{where}_{r['entity']}", where, "all", f"{r['entity']}_{distance_bin(r['d'])}"):
            c = counts.setdefault(key, {"n": 0, "missed": 0})
            c["n"] += 1
            c["missed"] += not r["hit"]
    for c in counts.values():
        c["ratio"] = round(c["missed"] / c["n"], 4) if c["n"] else None
    return counts


def miss_ratios(truth: Truth, tracking: list, ranges: list[dict], t_from: float, t_to: float) -> dict:
    return count_misses(miss_rows(truth, tracking, ranges, t_from, t_to))


def overlap_exposure(truth: Truth, overlaps: OverlapHistory, ranges: list[dict], t_from: float, t_to: float) -> dict:
    dt = statistics.median(b - a for a, b in zip(truth.times, truth.times[1:])) if len(truth.times) > 1 else 0.05
    per: dict[str, dict[int, list]] = {"inside": {}, "outside": {}}
    any_n = {"inside": 0, "outside": 0}
    for t in truth.samples(t_from, t_to):
        now = overlaps.at.get(t, {})
        if not now:
            continue
        e = truth.ego_at(t)
        seen = set()
        for o in truth.by_time[t]:
            if o.entity != "vehicle" or o.id not in now or math.hypot(o.x - e[1], o.y - e[2]) > NEAR_EGO_M:
                continue
            where = "inside" if in_ranges(o.x, o.y, ranges) else "outside"
            seen.add(where)
            item = per[where].setdefault(o.id, [t, t, 0, 0.0])
            item[1] = t
            item[2] += 1
            item[3] = max(item[3], now[o.id])
        for where in seen:
            any_n[where] += 1
    out = {}
    for where, items in per.items():
        out[where] = {"n_vehicles": len(items), "vehicle_s": round(sum(v[2] for v in items.values()) * dt, 2),
                      "any_s": round(any_n[where] * dt, 2),
                      "vehicles": [{"id": oid, "seconds": round(v[2] * dt, 2), "t_first": round(v[0], 2),
                                    "t_last": round(v[1], 2), "iou_max": round(v[3], 3)}
                                   for oid, v in sorted(items.items(), key=lambda kv: -kv[1][2])]}
    return out


def tracking_classes(tracking: list, t_from: float, t_to: float) -> dict:
    counts: dict[str, int] = {}
    for _, m in tracking:
        if not t_from <= stamp_s(m.header.stamp) <= t_to:
            continue
        for o in m.objects:
            label = max(o.classification, key=lambda c: c.probability).label if o.classification else 0
            name = LABEL.get(label, str(label))
            counts[name] = counts.get(name, 0) + 1
    n = sum(counts.values())
    return {"n": n, "fractions": {k: round(v / n, 4) for k, v in sorted(counts.items())} if n else {}}


def factor_episodes(factors: list[tuple], t_from: float, t_to: float, gap_s: float = FACTOR_EPISODE_GAP_S) -> dict:
    last: dict[str, float] = {}
    counts: dict[str, int] = {}
    for t, module, behavior in sorted(factors):
        if not t_from <= t <= t_to:
            continue
        key = f"{module}:{behavior}"
        if key not in last or t - last[key] > gap_s:
            counts[key] = counts.get(key, 0) + 1
        last[key] = t
    return dict(sorted(counts.items()))


def pedestrian_crossings(rows: list[dict], truth: Truth, route: "RouteFrame", walkers: list[dict], t_from: float,
                         t_to: float) -> dict:
    entries = {}
    for i, w in enumerate(walkers):
        if w.get("Crosswalk"):
            polygon = Polygon([(c["X"], c["Y"]) for c in w["Crosswalk"]])
            s_in = next((s for s in (k * 0.5 for k in range(int(route.s[-1] / 0.5) + 1))
                         if polygon.covers(Point(*route.point_at(s)))), None)
            if s_in is not None:
                entries[i] = s_in
    crossings, waits = [], []
    for r in rows:
        t = float(r["t_sim_s"])
        if not t_from <= t <= t_to:
            continue
        if r["event"] == "wait":
            waits.append({"t": t, "index": int(r["index"]), "blocker": r["blocker"], "blocker_eta_s": float(r["blocker_eta_s"])})
            continue
        index = int(r["index"])
        e = truth.ego_at(t)
        s_front = route.project(e[1], e[2])[0] + EGO_FRONT_M
        eta = None
        if index in entries and entries[index] > s_front and e[4] >= MOVING_SPEED:
            eta = round((entries[index] - s_front) / e[4], 2)
        crossings.append({"t": t, "index": index, "waited_s": float(r["waited_s"]), "blocker": r["blocker"],
                          "ego_eta_s": eta})
    etas = [c["ego_eta_s"] for c in crossings if c["ego_eta_s"] is not None]
    return {"n_crossings": len(crossings), "n_waits": len(waits),
            "n_crossings_after_wait": sum(c["waited_s"] > 0 for c in crossings),
            "wait_total_s": round(sum(c["waited_s"] for c in crossings), 2),
            "waits_for": {k: sum(w["blocker"] == k for w in waits) for k in ("ego", "vehicle")},
            "min_ego_eta_at_crossing_s": min(etas, default=None),
            "ego_eta_below_s": sum(eta < PEDESTRIAN_WAIT_ETA_S for eta in etas),
            "crossings": crossings, "waits": waits}


def clock_stalls(clock, t_from: float, t_to: float, min_s: float = STALL_RECORD_S) -> list[dict]:
    out = []
    pairs = list(zip(clock.wall, clock.sim))
    for (w0, s0), (w1, s1) in zip(pairs, pairs[1:]):
        if not t_from <= s1 <= t_to:
            continue
        stalled = (w1 - w0) - (s1 - s0)
        if stalled > min_s:
            out.append({"t_sim": round(s1, 3), "t_wall": round(w0, 3), "duration_s": round(stalled, 3)})
    return out


def judged_events(m: dict) -> list[tuple[str, float, float]]:
    events = [("collision", c["t_first"], c["t_last"]) for c in m.get("contacts", [])]
    events += [("pet", min(p["ego_in"], p["other_in"]), max(p["ego_out"], p["other_out"])) for p in m.get("pets", [])]
    events += [("stop", s["t_start"], s["t_start"] + s["duration_s"]) for s in m.get("stops", [])]
    events += [("hard_decel", d["t_start"], d["t_end"]) for d in m.get("hard_decels", [])]
    if m.get("t_min_ttc") is not None:
        events.append(("min_ttc", m["t_min_ttc"], m["t_min_ttc"]))
    if m.get("t_aeb_first") is not None:
        events.append(("aeb", m["t_aeb_first"], m["t_aeb_first"]))
    return events


def verdict_events(m: dict) -> list[tuple[str, float, float]]:
    events = [("collision", c["t_first"], c["t_last"]) for c in m.get("contacts", [])
              if c["depth_m"] >= COLLISION_DEPTH_M]
    events += [("pet", min(p["ego_in"], p["other_in"]), max(p["ego_out"], p["other_out"])) for p in m.get("pets", [])
               if p["pet_s"] < PET_UNACCEPTABLE_S]
    if m.get("min_ttc_s") is not None and m["min_ttc_s"] < TTC_UNACCEPTABLE_S:
        events.append(("min_ttc", m["t_min_ttc"], m["t_min_ttc"]))
    if m.get("t_aeb_first") is not None:
        events.append(("aeb", m["t_aeb_first"], m["t_aeb_first"]))
    return events


def overlap_miss_events(rows: list[dict], events: list[tuple[str, float, float]], truth: Truth, route: RouteFrame,
                        before_s: float = OVERLAP_EVENT_BEFORE_S) -> list[dict]:
    hidden = [r for r in rows if r["overlap"] and not r["hit"]]
    out = []
    for kind, a, b in events:
        ahead: dict[int, list] = {}
        for r in hidden:
            if not a - before_s <= r["t"] <= a:
                continue
            e = truth.ego_at(r["t"])
            s_ego, _, _, index = route.project(e[1], e[2])
            s, d, _, _ = route.project(r["x"], r["y"], index - 5, index + int(NEAR_EGO_M) + 10)
            if 0.0 < s - s_ego <= NEAR_EGO_M and abs(d) <= PATH_NEAR_M:
                item = ahead.setdefault(r["id"], [r["entity"], 0, math.inf, 0, 0])
                item[1] += 1
                item[2] = min(item[2], s - s_ego)
                item[3] += r["inside"]
                item[4] += r["track_m"] is not None and r["track_m"] <= MATCH_M[r["entity"]]
        out.append({"kind": kind, "t_start": round(a, 3), "t_end": round(b, 3), "hidden_ahead": bool(ahead),
                    "hidden_ahead_inside": any(v[3] for v in ahead.values()),
                    "objects": [{"id": oid, "entity": v[0], "n_samples": v[1], "min_ahead_m": round(v[2], 2),
                                 "n_inside": v[3], "n_track_near": v[4]} for oid, v in sorted(ahead.items())]})
    return out


def mark_stalls(stalls: list[dict], events: list[tuple[str, float, float]],
                margin_s: float = STALL_EVENT_MARGIN_S) -> list[dict]:
    for stall in stalls:
        t = stall["t_sim"]
        stall["near_events"] = sorted({kind for kind, a, b in events if a - margin_s <= t <= b + margin_s})
    return stalls


def time_ratio_check(clock, t_from: float, t_to: float) -> dict:
    ratio30 = clock.min_window_ratio(t_from, t_to, window_s=RATIO_WINDOW_S)
    if ratio30 is None:
        ratio30 = clock.ratio(t_from, t_to)
    ratio5 = clock.min_window_ratio(t_from, t_to, window_s=em.SIM_WALL_WINDOW_S)
    stalls = clock_stalls(clock, t_from, t_to)
    long_stalls = [s for s in stalls if s["duration_s"] >= STALL_INVALID_S]
    reasons = []
    if ratio30 is not None and ratio30 < eval_checks.RATIO_MIN:
        reasons.append("ratio30")
    if long_stalls:
        reasons.append("stall")
    return {"sim_wall_ratio_min30s": None if ratio30 is None else round(ratio30, 4),
            "sim_wall_ratio_min5s": None if ratio5 is None else round(ratio5, 4),
            "stalls": stalls, "n_stalls": len(stalls),
            "stall_max_s": max((s["duration_s"] for s in stalls), default=None),
            "stall_total_s": round(sum(s["duration_s"] for s in stalls), 3),
            "time_ratio_reasons": reasons}


def crossings_of(scenario: dict) -> list[dict]:
    resolved = scenario["resolved"]
    if "crossings" in resolved:
        return resolved["crossings"]
    import drive_route
    from lanelet_path import LaneletMap

    graph = drive_route.RoadGraph(LaneletMap(drive_route.DEFAULT_MAP))
    return drive_route.route_crossings(graph, scenario["spec"]["route_lanelets"], resolved["ego"]["path"])


def unacceptable(m: dict) -> tuple[bool, list[str]]:
    reasons = []
    if m.get("collision"):
        reasons.append("collision")
    if m.get("aeb"):
        reasons.append("aeb")
    if m.get("min_pet_s") is not None and m["min_pet_s"] < PET_UNACCEPTABLE_S:
        reasons.append("pet_below_1s")
    if m.get("min_ttc_s") is not None and m["min_ttc_s"] < TTC_UNACCEPTABLE_S:
        reasons.append("ttc_below_1_5s")
    return bool(reasons), reasons


def analyze(run_dir: pathlib.Path, use_bag: bool = True) -> dict:
    run_dir = pathlib.Path(run_dir)
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else {}
    scenario = json.loads((run_dir / "scenario.json").read_text())
    resolved = scenario["resolved"]
    truth = Truth.read(run_dir / "awsim_ground_truth.csv")
    goal = (resolved["ego"]["goal"]["x"], resolved["ego"]["goal"]["y"])
    window = drive_window(truth, result, goal)
    t_from, t_to = window["t_from"], window["t_to"]
    route = RouteFrame(resolved["ego"]["path"])
    out: dict = {"run_dir": str(run_dir), "scenario": scenario.get("name"), "status": result.get("status"),
                 "perception": result.get("perception"), "link_mode": result.get("link_mode"),
                 "delay_ms": result.get("delay_ms"), "vehicles": result.get("vehicles"),
                 "awsim_seed": result.get("awsim_seed"), "window_sim_s": [round(t_from, 3), round(t_to, 3)],
                 "arrived": window["arrived_t"] is not None, "travel_time_s": window["travel_time_s"]}
    end = truth.ego_at(t_to)
    out["progress_m"] = round(route.project(end[1], end[2])[0] - resolved["ego"]["initial_s_m"], 1)
    out["route_length_m"] = resolved["ego"]["route_length_m"]
    out["n_vehicles_seen_max"] = max((sum(o.entity == "vehicle" for o in truth.by_time[t])
                                      for t in truth.samples(t_from, t_to)), default=0)

    touches = contacts(truth, t_from, t_to)
    collisions = [c for c in touches if c["depth_m"] >= COLLISION_DEPTH_M]
    out["contacts"] = touches
    out["collision"] = bool(collisions)
    out["collision_ego_moving"] = any(c["ego_speed"] >= MOVING_SPEED for c in collisions)
    out["shallow_contacts"] = len(touches) - len(collisions)

    aeb = [(float(r["stamp_sec"]) + float(r["stamp_nanosec"]) * 1e-9, int(r["level"]))
           for r in em.read_rows(run_dir / "aeb_diag.csv") if r["level"].isdigit()]
    aeb_errors = [t for t, level in aeb if level >= AEB_ERROR_LEVEL and t_from <= t <= t_to]
    out["aeb"] = bool(aeb_errors)
    out["aeb_errors"] = len(aeb_errors)
    out["t_aeb_first"] = round(aeb_errors[0], 3) if aeb_errors else None

    pets = intersection_pets(truth, resolved["intersections"] + crossings_of(scenario), t_from, t_to)
    out["pets"] = pets
    worst = min(pets, key=lambda p: p["pet_s"]) if pets else None
    out["min_pet_s"] = None if worst is None else worst["pet_s"]
    out["min_pet"] = worst
    out.update(following_summary(lead_samples(truth, route, t_from, t_to)))

    mrm_path = run_dir / "mrm_state.csv"
    mrm = [(a, b) for a, b, *_ in em.mrm_intervals(mrm_path, truth.ego_t[-1])] if mrm_path.exists() else []
    mrm = [(a, b) for a, b in mrm if b >= t_from and a <= t_to]
    out["mrm"] = [[round(a, 3), round(b, 3)] for a, b in mrm]
    out["mrm_count"] = len(mrm)
    out["mrm_total_s"] = round(sum(b - a for a, b in mrm), 3)

    clock = em.WallToSim(run_dir / "clock.csv")
    messages = {}
    if use_bag and (run_dir / "bag").exists():
        from fig10 import read_bag
        messages = read_bag(run_dir / "bag")
    factors = planning_factors(messages, clock)
    explain = Explainer(truth, route, factors, resolved.get("crosswalks", []), mrm, aeb_errors)
    stops = []
    for a, b in stop_episodes(truth, t_from, t_to):
        cause, modules = explain(a) if messages else ("no_bag", [])
        stops.append({"t_start": round(a, 3), "duration_s": round(b - a, 2), "cause": cause, "modules": modules})
    decels = []
    for event in hard_decels(truth, t_from, t_to):
        cause, modules = explain(event["t_start"]) if messages else ("no_bag", [])
        decels.append({**event, "t_start": round(event["t_start"], 3), "t_end": round(event["t_end"], 3),
                       "cause": cause, "modules": modules})
    out["stops"] = stops
    out["hard_decels"] = decels
    out["n_stops"] = len(stops)
    out["n_unexplained_stops"] = sum(s["cause"] == "unexplained" for s in stops)
    out["n_hard_decels"] = len(decels)
    out["n_unexplained_hard_decels"] = sum(d["cause"] == "unexplained" for d in decels)
    ranges = resolved.get("ldm_ranges", [])
    overlaps = OverlapHistory(truth, t_from, t_to)
    out["overlap_exposure"] = overlap_exposure(truth, overlaps, ranges, t_from, t_to)
    rows = miss_rows(truth, messages.get(TRACKING_TOPIC, []), ranges, t_from, t_to, overlaps) if messages else None
    out["miss"] = count_misses(rows) if messages else None
    out["miss_overlap"] = count_misses([r for r in rows if r["overlap"]]) if messages else None
    out["miss_clear"] = count_misses([r for r in rows if not r["overlap"]]) if messages else None
    out["overlap_miss_events"] = overlap_miss_events(rows, verdict_events(out), truth, route) if messages else None
    out["n_overlap_miss_events"] = sum(e["hidden_ahead"] for e in out["overlap_miss_events"]) if messages else None
    out["n_overlap_miss_events_inside"] = sum(e["hidden_ahead_inside"] for e in out["overlap_miss_events"]) \
        if messages else None
    out["tracking_classes"] = tracking_classes(messages.get(TRACKING_TOPIC, []), t_from, t_to) if messages else None
    out["factor_episodes"] = factor_episodes(factors, t_from, t_to) if messages else None

    walkers_log = run_dir / "awsim_background_pedestrians.csv"
    out["background_pedestrians"] = pedestrian_crossings(em.read_rows(walkers_log), truth, route,
                                                         resolved.get("pedestrians", []), t_from, t_to) \
        if walkers_log.exists() else None

    ages = em.message_ages(run_dir, "vehicle")
    out["aoi_median_ms"] = round(statistics.median(a["age_ms"] for a in ages), 3) if ages else None

    invalid = []
    out.update(time_ratio_check(clock, t_from, t_to))
    mark_stalls(out["stalls"], judged_events(out))
    out["n_stalls_near_events"] = sum(bool(s["near_events"]) for s in out["stalls"])
    if out["time_ratio_reasons"]:
        invalid.append("time_ratio")
    wall = (clock.to_wall(t_from), clock.to_wall(t_to))
    out["window_wall_s"] = [round(w, 3) for w in wall]
    if (run_dir / "ns3_lag.csv").exists():
        lag = eval_checks.lag_stats(run_dir / "ns3_lag.csv", *wall)
        out["ns3_lag_measure"] = lag
        if eval_checks.lag_ok(lag) is False:
            invalid.append("ns3_lag")
    hidden = eval_checks.ndt_hidden_warns(run_dir / "diag_warns.csv", t_from, t_to)
    out["ndt_hidden_warns"] = hidden
    if hidden:
        invalid.append("ndt_warn")
    out["unacceptable"], out["unacceptable_reasons"] = unacceptable(out)
    out["invalid_reasons"] = invalid
    return out


def judge_drive(run_dir: pathlib.Path) -> dict:
    return analyze(run_dir)


VERDICT_KEYS = ["unacceptable", "unacceptable_reasons", "collision", "collision_ego_moving", "aeb", "min_pet_s",
                "min_ttc_s", "min_thw_s"]


def assess_drive(run_dir: pathlib.Path, result: dict, judge_spec: str = "") -> dict:
    out = {"invalid_reasons": [], "metrics": {}}
    status = result.get("status", "error")
    if status not in DRIVE_STATUSES:
        out["invalid_reasons"].append(eval_checks.status_reason(status) or "startup")
        return out
    try:
        judge = eval_checks.load_judge(judge_spec) if judge_spec not in ("", "provisional", "drive_metrics:judge_drive") \
            else None
        metrics = judge(run_dir) if judge else analyze(run_dir)
    except Exception as exc:
        out["invalid_reasons"].append("analysis")
        out["analysis_error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["invalid_reasons"] = list(metrics.get("invalid_reasons", []))
    window = metrics.get("window_wall_s")
    metrics.update(eval_checks.common_metrics(run_dir, tuple(window) if window else None))
    out["metrics"] = metrics
    out["verdict"] = {k: metrics.get(k) for k in VERDICT_KEYS}
    return out


TABLE_COLUMNS = ["condition", "repeat", "attempt", "perception", "link_mode", "vehicles", "awsim_seed", "valid",
                 "invalid_reasons", "status", "arrived", "travel_time_s", "progress_m", "unacceptable",
                 "unacceptable_reasons", "collision", "aeb", "min_pet_s", "min_ttc_s", "min_thw_s",
                 "thw_short_fraction_of_moving", "n_stops", "n_unexplained_stops", "n_hard_decels",
                 "n_unexplained_hard_decels", "mrm_count", "miss_inside", "miss_outside", "miss_inside_clear",
                 "miss_outside_clear", "miss_inside_vehicle", "miss_inside_vehicle_clear", "overlap_vehicles_inside",
                 "overlap_vehicle_s_inside", "overlap_any_s_inside", "n_overlap_miss_events",
                 "n_overlap_miss_events_inside", "tracking_unknown_fraction",
                 "aoi_median_ms",
                 "sim_wall_ratio_min30s", "n_stalls", "stall_max_s", "n_stalls_near_events", "sim_wall_ratio_min5s",
                 "run_total_s"]


def unknown_fraction(classes: dict | None) -> float | None:
    if not classes or not classes.get("n"):
        return None
    return classes["fractions"].get("UNKNOWN", 0.0)


def table_row(summary: dict) -> dict:
    m = summary.get("metrics", {})
    miss = m.get("miss") or {}
    clear = m.get("miss_clear") or {}
    exposure = (m.get("overlap_exposure") or {}).get("inside") or {}
    p = summary.get("params", {})
    return {
        "condition": summary["condition"], "repeat": summary["repeat"] + 1, "attempt": summary["attempt"],
        "perception": m.get("perception") or p.get("perception"), "link_mode": summary.get("link_mode"),
        "vehicles": m.get("vehicles") or p.get("vehicles"), "awsim_seed": m.get("awsim_seed"),
        "valid": summary["valid"], "invalid_reasons": ";".join(summary["invalid_reasons"]),
        "status": summary.get("status"), "arrived": m.get("arrived"), "travel_time_s": m.get("travel_time_s"),
        "progress_m": m.get("progress_m"), "unacceptable": summary.get("unacceptable"),
        "unacceptable_reasons": ";".join(m.get("unacceptable_reasons") or []), "collision": m.get("collision"),
        "aeb": m.get("aeb"), "min_pet_s": m.get("min_pet_s"), "min_ttc_s": m.get("min_ttc_s"),
        "min_thw_s": m.get("min_thw_s"), "thw_short_fraction_of_moving": m.get("thw_short_fraction_of_moving"),
        "n_stops": m.get("n_stops"), "n_unexplained_stops": m.get("n_unexplained_stops"),
        "n_hard_decels": m.get("n_hard_decels"), "n_unexplained_hard_decels": m.get("n_unexplained_hard_decels"),
        "mrm_count": m.get("mrm_count"), "miss_inside": (miss.get("inside") or {}).get("ratio"),
        "miss_outside": (miss.get("outside") or {}).get("ratio"),
        "miss_inside_clear": (clear.get("inside") or {}).get("ratio"),
        "miss_outside_clear": (clear.get("outside") or {}).get("ratio"),
        "miss_inside_vehicle": (miss.get("inside_vehicle") or {}).get("ratio"),
        "miss_inside_vehicle_clear": (clear.get("inside_vehicle") or {}).get("ratio"),
        "overlap_vehicles_inside": exposure.get("n_vehicles"), "overlap_vehicle_s_inside": exposure.get("vehicle_s"),
        "overlap_any_s_inside": exposure.get("any_s"), "n_overlap_miss_events": m.get("n_overlap_miss_events"),
        "n_overlap_miss_events_inside": m.get("n_overlap_miss_events_inside"),
        "tracking_unknown_fraction": unknown_fraction(m.get("tracking_classes")),
        "aoi_median_ms": m.get("aoi_median_ms"),
        "sim_wall_ratio_min30s": m.get("sim_wall_ratio_min30s"), "n_stalls": m.get("n_stalls"),
        "stall_max_s": m.get("stall_max_s"), "n_stalls_near_events": m.get("n_stalls_near_events"),
        "sim_wall_ratio_min5s": m.get("sim_wall_ratio_min5s"),
        "run_total_s": (summary.get("durations_s") or {}).get("run_total"),
    }


def write_table(out_dir: pathlib.Path, summaries: list[dict]) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "drive_runs.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        for s in sorted(summaries, key=lambda s: (s["condition"], s["repeat"], s["attempt"])):
            writer.writerow({k: em_fmt(v) for k, v in table_row(s).items()})
    return path


PERCEPTION_COLUMNS = ["run", "perception", "lidar_model", "vehicles", "valid", "unacceptable", "arrived", "travel_time_s",
                      "tracked_objects", "unknown", "car", "truck", "bus", "pedestrian", "bicycle", "miss_vehicle_0_10m",
                      "miss_vehicle_10_20m", "miss_vehicle_20_30m", "miss_vehicle_30_50m", "miss_pedestrian_0_10m",
                      "miss_pedestrian_10_20m", "miss_pedestrian_20_30m", "miss_pedestrian_30_50m",
                      "crosswalk_stop_decisions", "crosswalk_pedestrian_stops", "intersection_stop_decisions",
                      "yield_stops", "min_pet_s", "gpu_mean", "gpu_max", "gpu_memory_mib_max", "cpu_total_mean",
                      "cpu_autoware_mean", "cpu_awsim_mean", "ratio_min30s", "ratio_min5s", "n_stalls", "stall_max_s"]


def perception_row(name: str, summary: dict) -> dict:
    m = summary.get("metrics", {})
    fractions = (m.get("tracking_classes") or {}).get("fractions") or {}
    miss = m.get("miss") or {}
    factors = m.get("factor_episodes") or {}
    stops = m.get("stops") or []
    cpu, gpu = m.get("cpu_window") or {}, m.get("gpu_window") or {}
    row = {"run": name, "perception": m.get("perception"), "lidar_model": (summary.get("params") or {}).get("lidar_model"),
           "vehicles": m.get("vehicles"), "valid": summary.get("valid"), "unacceptable": summary.get("unacceptable"),
           "arrived": m.get("arrived"), "travel_time_s": m.get("travel_time_s"),
           "tracked_objects": (m.get("tracking_classes") or {}).get("n"),
           "crosswalk_stop_decisions": factors.get("crosswalk:STOP", 0),
           "crosswalk_pedestrian_stops": sum(s["cause"] == "crosswalk_pedestrian" for s in stops),
           "intersection_stop_decisions": factors.get("intersection:STOP", 0),
           "yield_stops": sum(s["cause"] in ("vehicle_near_path", "pedestrian_near_path") for s in stops),
           "min_pet_s": m.get("min_pet_s"), "gpu_mean": (gpu.get("gpu") or {}).get("mean"),
           "gpu_max": (gpu.get("gpu") or {}).get("max"), "gpu_memory_mib_max": (gpu.get("memory_mib") or {}).get("max"),
           "cpu_total_mean": (cpu.get("total") or {}).get("mean"), "cpu_autoware_mean": (cpu.get("autoware") or {}).get("mean"),
           "cpu_awsim_mean": (cpu.get("awsim") or {}).get("mean"), "ratio_min30s": m.get("sim_wall_ratio_min30s"),
           "ratio_min5s": m.get("sim_wall_ratio_min5s"), "n_stalls": m.get("n_stalls"), "stall_max_s": m.get("stall_max_s")}
    for label in ("unknown", "car", "truck", "bus", "pedestrian", "bicycle"):
        row[label] = fractions.get(label.upper(), 0.0) if fractions else None
    for entity in ("vehicle", "pedestrian"):
        for lo, hi in zip(MISS_DISTANCE_BINS_M, MISS_DISTANCE_BINS_M[1:]):
            key = f"{entity}_{lo:.0f}_{hi:.0f}m"
            row[f"miss_{key}"] = (miss.get(key) or {}).get("ratio")
    return row


def em_fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


CAUSE_COLORS = {"traffic_light": "#1fa35c", "lead_vehicle": "#2a78d6", "crosswalk_pedestrian": "#9b59b6",
                "vehicle_near_path": "#7f8c8d", "pedestrian_near_path": "#7f8c8d", "mrm": "#eb6834", "aeb": "#c0392b",
                "unexplained": "#c0392b", "no_bag": "#52514e"}


def plot_runs(run_dirs: list[pathlib.Path], out: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(run_dirs), 1, figsize=(10, 2.2 * len(run_dirs)), sharex=True, squeeze=False)
    for ax, run_dir in zip(axes[:, 0], run_dirs):
        cached = run_dir / "drive_metrics.json"
        m = json.loads(cached.read_text()) if cached.exists() else analyze(run_dir)
        scenario = json.loads((run_dir / "scenario.json").read_text())["resolved"]
        route = RouteFrame(scenario["ego"]["path"])
        s0 = scenario["ego"]["initial_s_m"]
        truth = Truth.read(run_dir / "awsim_ground_truth.csv")
        t_from, t_to = m["window_sim_s"]
        items = [e for e in truth.ego if t_from <= e[0] <= t_to][::10]
        index, xs = None, []
        for e in items:
            s, _, _, index = route.project(e[1], e[2]) if index is None else route.project(e[1], e[2], index - 5,
                                                                                            index + 30)
            xs.append(s - s0)
        inside = [in_ranges(x, y, scenario.get("ldm_ranges", [])) for x, y in zip(route.x, route.y)]
        for i in range(len(inside) - 1):
            if inside[i]:
                ax.axvspan(route.s[i] - s0, route.s[i + 1] - s0, color="#2a78d6", alpha=0.08, lw=0)
        ax.plot(xs, [e[4] for e in items], color="#52514e", lw=1.2)
        for kind, marker in (("stops", "o"), ("hard_decels", "v")):
            for event in m.get(kind, []):
                e = truth.ego_at(event["t_start"])
                s = route.project(e[1], e[2])[0] - s0
                ax.scatter([s], [e[4]], marker=marker, s=28, color=CAUSE_COLORS.get(event["cause"], "#52514e"),
                           zorder=3)
        for c in m.get("contacts", []):
            e = truth.ego_at(c["t_first"])
            ax.axvline(route.project(e[1], e[2])[0] - s0, color="#c0392b", lw=1.2)
        title = (f"{run_dir.parent.name}/{run_dir.name}: {m.get('perception') or ''} {m.get('vehicles')} vehicles, "
                 f"{'arrived ' + str(m['travel_time_s']) + ' s' if m.get('arrived') else 'not arrived'}, "
                 f"unacceptable={m.get('unacceptable')} {','.join(m.get('unacceptable_reasons') or [])}")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylabel("speed [m/s]")
        ax.grid(alpha=0.3, lw=0.5)
    axes[-1, 0].set_xlabel("distance along the route from the start [m] (shaded: inside an LDM range)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in CAUSE_COLORS.items()
               if k not in ("pedestrian_near_path", "no_bag")]
    height = fig.get_figheight()
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.35 / height, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def recomputed(run_dir: pathlib.Path, summary: dict) -> dict:
    assessed = assess_drive(run_dir, json.loads((run_dir / "result.json").read_text()))
    verdict = assessed.get("verdict") or {}
    return {**summary, "valid": not assessed["invalid_reasons"], "invalid_reasons": assessed["invalid_reasons"],
            "unacceptable": verdict.get("unacceptable"), "verdict": verdict, "metrics": assessed["metrics"],
            "analysis_error": assessed.get("analysis_error")}


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("judge", help="verdict and metrics of one run")
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    p.add_argument("--no-bag", action="store_true")
    p.add_argument("--write", action="store_true", help="write drive_metrics.json into the run directory")
    p = sub.add_parser("table", help="make the per-run table drive_runs.csv from the output of automated runs (summary.json)")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--to", type=pathlib.Path, default=None, help="directory for the table (default: the output directory)")
    p.add_argument("--recompute", action="store_true",
                   help="recompute the metrics from the logs before making the table (summary.json of the runs is not "
                        "rewritten; the recomputed summaries are written to summaries/ under --to, which is required)")
    p = sub.add_parser("perception", help="table comparing onboard perception models (run directories with summary.json)")
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("plot", help="figure of the speed along the route and the reasons for stops and hard braking for each run")
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.command == "plot":
        plot_runs(args.runs, args.out)
        return 0
    if args.command == "perception":
        rows = [perception_row(f"{r.parent.parent.name}/{r.parent.name}/{r.name}",
                               json.loads((r / "summary.json").read_text())) for r in args.runs]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=PERCEPTION_COLUMNS)
            writer.writeheader()
            writer.writerows({k: em_fmt(v) for k, v in row.items()} for row in rows)
        print(args.out)
        return 0
    if args.command == "judge":
        for run_dir in args.runs:
            metrics = analyze(run_dir, use_bag=not args.no_bag)
            if args.write:
                (run_dir / "drive_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
            print(json.dumps({k: v for k, v in metrics.items() if k not in ("pets", "stops", "hard_decels")},
                             ensure_ascii=False))
    else:
        if args.recompute and args.to is None:
            parser.error("--recompute needs --to (the records are not rewritten)")
        summaries = []
        for path in sorted(args.out.glob("*/r*_a*/summary.json")):
            summary = json.loads(path.read_text())
            if summary.get("kind") != "drive":
                continue
            if args.recompute:
                summary = recomputed(path.parent, summary)
                (args.to / "summaries").mkdir(parents=True, exist_ok=True)
                (args.to / "summaries" / f"{path.parent.parent.name}_{path.parent.name}.json").write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False, default=str))
            summaries.append(summary)
        print(write_table(args.to or args.out, summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
