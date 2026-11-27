#!/usr/bin/env python3

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import sys
from collections import defaultdict

from shapely.geometry import LineString, Polygon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lanelet_path import (DEFAULT_MAP, WS_RAGE, LaneletMap, cumulative, heading_deg, interpolate,
                          point_on, project)

AWSIM_SCENE = WS_RAGE / "AWSIM_v2/Assets/Awsim/Scenes/AutowareSimulationDemo.unity"
POINTCLOUD_MAP = DEFAULT_MAP.parent / "pointcloud_map.pcd"
TRAFFIC_LANE_GUID = "830ab73cebda3db4580ebd3ece935931"
MGRS_ORIGIN = (81655.73, 50137.43)
TRAFFIC_LANE_NEAR_M = 3.0
PCD_CELL_M = 5.0
MIN_COVERAGE = 0.95
START_LANELET = 255
START_POSE = (81377.34, 49916.89, 33.76)
MIN_LENGTH_M = 1000.0
MAX_LENGTH_M = 1500.0
MIN_SIGNALIZED = 3
MAX_SIGNALIZED = 5
SEARCH_MIN_LENGTH_M = 800.0
SEARCH_MAX_SIGNALIZED = 6
CLUSTER_GAP_M = 1.0
GOAL_FROM_END_M = 15.0
MIN_LAST_LANELET_M = 40.0
LDM_RANGE_M = 50.0
PEDESTRIAN_CURB_M = 1.0
PEDESTRIAN_SPEED_MPS = 1.0
ZONE_BUFFER_M = 6.0
CROSSING_JOIN_M = 20.0
CROSSING_END_M = 1.0
CROSSING_BUFFER_M = 10.0
CROSSWALK_HIT_M = -0.5
PEDESTRIAN_WAIT_ETA_S = 5.0
SPAWN_ROUTE_NEAR_M = 1.5
SPAWN_HEADING_DEG = 30.0
SPAWN_ON_ROUTE_SHARE = 0.8
SPAWN_BACK_DEPTH = 3


@dataclasses.dataclass
class Intersection:
    id: int
    lanelets: list[int]
    center: tuple[float, float]
    signalized: bool


class RoadGraph:

    def __init__(self, lanelet_map: LaneletMap):
        self.map = lanelet_map
        self.roads = sorted(i for i, r in lanelet_map.lanelets.items() if r["tags"].get("subtype") == "road")
        starts = defaultdict(list)
        for i in self.roads:
            starts[(lanelet_map.bound_way(i, "left")[0], lanelet_map.bound_way(i, "right")[0])].append(i)
        self.successors = {i: sorted(starts[(lanelet_map.bound_way(i, "left")[-1], lanelet_map.bound_way(i, "right")[-1])])
                           for i in self.roads}
        self.centerlines = {i: lanelet_map.centerline(i) for i in self.roads}
        self.lengths = {i: cumulative(line)[-1] for i, line in self.centerlines.items()}
        lights = {i for i, r in lanelet_map.relations.items() if r["tags"].get("subtype") == "traffic_light"}
        self.has_light = {i: any(role == "regulatory_element" and ref in lights
                                 for role, _, ref in lanelet_map.lanelets[i]["members"]) for i in self.roads}
        self.turn = {i: lanelet_map.lanelets[i]["tags"].get("turn_direction") for i in self.roads}
        self.intersections = cluster_intersections(
            {i: self.centerlines[i] for i in self.roads if self.turn[i]}, self.has_light)
        self.intersection_of = {i: x.id for x in self.intersections for i in x.lanelets}
        self.crosswalks = {i: crosswalk_polygon(lanelet_map, i) for i, r in lanelet_map.lanelets.items()
                           if r["tags"].get("subtype") == "crosswalk"}


def crosswalk_polygon(lanelet_map: LaneletMap, lanelet_id: int) -> Polygon:
    left = lanelet_map.bound(lanelet_id, "left")
    right = lanelet_map.bound(lanelet_id, "right")
    return Polygon([p[:2] for p in left] + [p[:2] for p in reversed(right)])


def cluster_intersections(turn_lines: dict[int, list], has_light: dict[int, bool],
                          gap: float = CLUSTER_GAP_M) -> list[Intersection]:
    ids = sorted(turn_lines)
    parent = {i: i for i in ids}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lines = {i: LineString([p[:2] for p in turn_lines[i]]) for i in ids}
    boxes = {i: lines[i].bounds for i in ids}
    for a_index, a in enumerate(ids):
        ax0, ay0, ax1, ay1 = boxes[a]
        for b in ids[a_index + 1:]:
            bx0, by0, bx1, by1 = boxes[b]
            if bx0 > ax1 + gap or ax0 > bx1 + gap or by0 > ay1 + gap or ay0 > by1 + gap:
                continue
            if lines[a].distance(lines[b]) <= gap:
                parent[find(a)] = find(b)
    groups = defaultdict(list)
    for i in ids:
        groups[find(i)].append(i)
    out = []
    for n, members in enumerate(sorted(groups.values(), key=min)):
        ends = [p for i in members for p in (turn_lines[i][0], turn_lines[i][-1])]
        center = (sum(p[0] for p in ends) / len(ends), sum(p[1] for p in ends) / len(ends))
        out.append(Intersection(id=n, lanelets=sorted(members), center=center,
                                signalized=any(has_light.get(i, False) for i in members)))
    return out


@dataclasses.dataclass
class Route:
    lanelets: list[int]
    length_m: float
    passes: list[dict]

    @property
    def n_signalized(self) -> int:
        return sum(p["signalized"] for p in self.passes)

    @property
    def turns(self) -> list[str]:
        return [p["turn"] for p in self.passes]


def intersection_passes(graph: RoadGraph, lanelets: list[int]) -> list[dict]:
    passes = []
    for i in lanelets:
        x = graph.intersection_of.get(i)
        if x is None:
            continue
        if passes and passes[-1]["intersection"] == x and passes[-1]["lanelets"][-1] in graph.successors and \
                i in graph.successors[passes[-1]["lanelets"][-1]]:
            passes[-1]["lanelets"].append(i)
            if passes[-1]["turn"] == "straight" and graph.turn[i] in ("left", "right"):
                passes[-1]["turn"] = graph.turn[i]
            continue
        passes.append({"intersection": x, "lanelets": [i], "turn": graph.turn[i],
                       "signalized": graph.intersections[x].signalized})
    return passes


def enumerate_routes(graph: RoadGraph, start: int, start_s: float, min_length: float = MIN_LENGTH_M,
                     max_length: float = MAX_LENGTH_M, max_signalized: int = MAX_SIGNALIZED) -> list[Route]:
    routes = []

    def visit(path: list[int], length_before_last: float, seen_x: set, n_signal: int) -> None:
        last = path[-1]
        x = graph.intersection_of.get(last)
        if x is None and len(path) > 1 and graph.lengths[last] >= MIN_LAST_LANELET_M:
            total = length_before_last + graph.lengths[last] - GOAL_FROM_END_M
            if min_length <= total <= max_length:
                routes.append(Route(list(path), round(total, 1), intersection_passes(graph, path)))
        length = length_before_last + graph.lengths[last]
        if length >= max_length:
            return
        for nxt in graph.successors.get(last, []):
            if nxt in path:
                continue
            nx = graph.intersection_of.get(nxt)
            entering = nx is not None and nx != x
            if entering and nx in seen_x:
                continue
            signal = n_signal + (entering and graph.intersections[nx].signalized)
            if signal > max_signalized:
                continue
            visit(path + [nxt], length, seen_x | ({nx} if entering else set()), signal)

    first_x = graph.intersection_of.get(start)
    visit([start], -start_s, {first_x} if first_x is not None else set(), 0)
    return routes


def crosswalks_on(graph: RoadGraph, path: list) -> list[tuple[int, float]]:
    line = LineString([p[:2] for p in path])
    s_list = cumulative(path)
    hits = []
    for i, polygon in graph.crosswalks.items():
        inner = polygon.buffer(CROSSWALK_HIT_M)
        if inner.is_empty or not line.intersects(inner):
            continue
        middle = line.intersection(polygon).centroid
        hits.append((i, project(path, s_list, middle.x, middle.y)[0]))
    return sorted(hits, key=lambda h: h[1])


def route_crossings(graph: RoadGraph, lanelets: list[int], path: list) -> list[dict]:
    route_set = set(lanelets)
    clustered = {i for i in lanelets if graph.intersection_of.get(i) is not None}
    clustered_ids = {graph.intersection_of[i] for i in clustered}
    line = LineString([p[:2] for p in path])
    s_list = cumulative(path)
    points = []
    for i in graph.roads:
        if i in route_set or graph.intersection_of.get(i) in clustered_ids:
            continue
        other = LineString([p[:2] for p in graph.centerlines[i]])
        if not line.intersects(other):
            continue
        hit = line.intersection(other)
        ends = [graph.centerlines[i][0][:2], graph.centerlines[i][-1][:2]]
        for g in getattr(hit, "geoms", [hit]):
            if g.geom_type == "Point" and min(math.dist((g.x, g.y), e) for e in ends) > CROSSING_END_M:
                points.append((project(path, s_list, g.x, g.y)[0], g.x, g.y, i))
    groups: list[list] = []
    for p in sorted(points):
        if groups and p[0] - groups[-1][-1][0] <= CROSSING_JOIN_M:
            groups[-1].append(p)
        else:
            groups.append([p])
    out = []
    for n, group in enumerate(groups):
        from shapely.geometry import MultiPoint

        zone = MultiPoint([(x, y) for _, x, y, _ in group]).convex_hull.buffer(CROSSING_BUFFER_M).simplify(0.5)
        out.append({"name": f"X{n + 1}", "kind": "crossing", "signalized": False, "turn": "straight",
                    "crossing_lanelets": sorted({i for *_, i in group}),
                    "center": {"x": round(zone.centroid.x, 3), "y": round(zone.centroid.y, 3)},
                    "ego_s_in_m": round(group[0][0], 2), "ego_s_out_m": round(group[-1][0], 2),
                    "zone": [[round(c, 2) for c in pt] for pt in zone.exterior.coords]})
    return out


def meets_d41(route: Route) -> bool:
    return MIN_LENGTH_M <= route.length_m <= MAX_LENGTH_M and MIN_SIGNALIZED <= route.n_signalized <= MAX_SIGNALIZED


def route_score(route: Route, coverage: dict | None = None) -> tuple:
    covered = coverage is None or min(coverage.values()) >= MIN_COVERAGE
    turns = route.turns
    both = "left" in turns and "right" in turns
    n_turns = sum(t in ("left", "right") for t in turns)
    return (not covered, not meets_d41(route), not both, -min(n_turns, 3), abs(route.length_m - 1250.0))


@dataclasses.dataclass
class TrafficLane:
    name: str
    points: list[tuple[float, float]]
    intersection: bool
    next: list[str]
    prev: list[str]


def read_awsim_lanes(scene: pathlib.Path = AWSIM_SCENE) -> tuple[dict[str, TrafficLane], list[str]]:
    text = scene.read_text()
    names, raw, spawn_ids = {}, {}, []
    for block in re.split(r"\n--- !u!", text):
        head = re.match(r"(\d+) &(-?\d+)", block)
        if head is None:
            continue
        file_id = int(head.group(2))
        if head.group(1) == "1":
            name = re.search(r"\n  m_Name: (.*)", block)
            if name:
                names[file_id] = name.group(1).strip()
        if f"guid: {TRAFFIC_LANE_GUID}" in block and "_waypoints:" in block:
            body = block.split("_waypoints:")[1].split("_turnDirection")[0]
            points = [(float(z) + MGRS_ORIGIN[0], -float(x) + MGRS_ORIGIN[1])
                      for x, _, z in re.findall(r"- \{x: ([-\d.e]+), y: ([-\d.e]+), z: ([-\d.e]+)\}", body)]

            def refs(key: str) -> list[int]:
                part = block.split(f"{key}:")[1].split("\n  _")[0]
                return [int(i) for i in re.findall(r"\{fileID: (-?\d+)\}", part) if int(i) != 0]

            raw[file_id] = {"game_object": int(re.search(r"m_GameObject: \{fileID: (-?\d+)\}", block).group(1)),
                            "points": points, "intersection": "_intersectionLane: 1" in block,
                            "next": refs("_nextLanes"), "prev": refs("_prevLanes")}
        if "_spawnableTrafficLanes:" in block:
            body = block.split("_spawnableTrafficLanes:")[1].split("_enableSpawnCountLimit")[0]
            spawn_ids += [int(i) for i in re.findall(r"\{fileID: (\d+)\}", body)]
    lane_name = {i: names[r["game_object"]] for i, r in raw.items()}
    lanes = {lane_name[i]: TrafficLane(lane_name[i], r["points"], r["intersection"],
                                       [lane_name[j] for j in r["next"] if j in lane_name],
                                       [lane_name[j] for j in r["prev"] if j in lane_name])
             for i, r in raw.items()}
    return lanes, [lane_name[i] for i in spawn_ids if i in lane_name]


def awsim_traffic_lanes(scene: pathlib.Path = AWSIM_SCENE) -> tuple[list[list[tuple]], list[tuple]]:
    lanes, spawn = read_awsim_lanes(scene)
    return [lane.points for lane in lanes.values()], [lanes[n].points[0] for n in spawn if lanes[n].points]


def densify(points: list[tuple[float, float]], step: float = 1.0) -> list[tuple[float, float]]:
    out = [points[0]]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / step))
        out += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(1, n + 1)]
    return out


def lane_on_route(lane: TrafficLane, route: LineString) -> bool:
    from shapely.geometry import Point

    points = densify(lane.points)
    if len(points) < 2:
        return False
    near = 0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        middle = Point((x0 + x1) / 2, (y0 + y1) / 2)
        if route.distance(middle) > SPAWN_ROUTE_NEAR_M:
            continue
        s = route.project(middle)
        p0, p1 = route.interpolate(max(s - 1.0, 0.0)), route.interpolate(min(s + 1.0, route.length))
        diff = math.degrees(math.atan2(y1 - y0, x1 - x0) - math.atan2(p1.y - p0.y, p1.x - p0.x))
        near += abs((diff + 180.0) % 360.0 - 180.0) <= SPAWN_HEADING_DEG
    return near >= SPAWN_ON_ROUTE_SHARE * (len(points) - 1)


def spawn_lanes(lanes: dict[str, TrafficLane], path: list, depth: int = SPAWN_BACK_DEPTH) -> list[dict]:
    route = LineString([p[:2] for p in path])
    box = route.buffer(SPAWN_ROUTE_NEAR_M + 1.0).bounds
    on_route = {name for name, lane in lanes.items()
                if any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in lane.points)
                and lane_on_route(lane, route)}
    approach, frontier = set(), [(name, 0) for name in on_route]
    while frontier:
        name, k = frontier.pop()
        for prev in lanes[name].prev:
            if prev in on_route or prev in approach or k >= depth:
                continue
            if lanes[prev].intersection:
                frontier.append((prev, k + 1))
            else:
                approach.add(prev)
    from shapely.geometry import Point

    out = []
    for kind, names in (("route", on_route), ("approach", approach)):
        for name in sorted(names, key=lambda n: (route.project(Point(lanes[n].points[0])), n)):
            if lanes[name].intersection:
                continue
            x, y = lanes[name].points[0]
            out.append({"name": name, "kind": kind, "start": [round(x, 2), round(y, 2)],
                        "ego_s_m": round(route.project(Point(x, y)), 1)})
    return out


def pointcloud_cells(pcd: pathlib.Path = POINTCLOUD_MAP, cell: float = PCD_CELL_M) -> set:
    import numpy as np

    with pcd.open("rb") as f:
        while not f.readline().startswith(b"DATA"):
            pass
        points = np.frombuffer(f.read(), dtype=np.float32).reshape(-1, 3)
    return set(map(tuple, np.unique((points[:, :2] // cell).astype(np.int64), axis=0).tolist()))


class Coverage:
    def __init__(self, traffic_lanes: list[list[tuple]], cells: set, cell: float = PCD_CELL_M):
        from shapely.ops import unary_union

        self.traffic = unary_union([LineString(w) for w in traffic_lanes if len(w) > 1]).buffer(TRAFFIC_LANE_NEAR_M)
        self.cells = cells
        self.cell = cell

    def __call__(self, path: list) -> dict:
        from shapely.geometry import Point

        n = len(path)
        return {"awsim_traffic": round(sum(self.traffic.contains(Point(p[:2])) for p in path) / n, 3),
                "pointcloud": round(sum((int(p[0] // self.cell), int(p[1] // self.cell)) in self.cells
                                        for p in path) / n, 3)}


def distinct(routes: list, top: int, key_of=lambda r: r) -> list:
    out, seen = [], set()
    for item in routes:
        route = key_of(item)
        key = tuple((p["intersection"], p["turn"]) for p in route.passes)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) == top:
            break
    return out


def start_s_on(graph: RoadGraph, lanelet_id: int, x: float, y: float) -> float:
    line = graph.centerlines[lanelet_id]
    return project(line, cumulative(line), x, y)[0]


def resolve(scenario: dict, graph: RoadGraph) -> dict:
    spec = scenario["spec"]
    lanelet_map = graph.map
    lanelets = spec["route_lanelets"]
    path = lanelet_map.path(lanelets)
    s_list = cumulative(path)
    initial = spec.get("initial") or {}
    if initial.get("default", True):
        x, y, yaw = START_POSE
        z = interpolate(path, s_list, project(path, s_list, x, y)[0])[2]
        initial_pose = {"x": x, "y": y, "z": round(z, 3), "yaw_deg": yaw, "default": True}
    else:
        initial_pose = point_on(lanelet_map, lanelets, initial)
    goal = point_on(lanelet_map, lanelets, spec["goal"])
    resolved = {"ego": {
        "initial_pose": initial_pose,
        "goal": goal,
        "path": [[round(c, 3) for c in p] for p in path],
        "path_length_m": round(s_list[-1], 2),
        "initial_s_m": round(project(path, s_list, initial_pose["x"], initial_pose["y"])[0], 2),
        "goal_s_m": round(project(path, s_list, goal["x"], goal["y"])[0], 2),
        "waypoints": waypoints(graph, lanelets, spec.get("waypoint_s_from_end_m", 10.0)),
    }}
    resolved["ego"]["route_length_m"] = round(resolved["ego"]["goal_s_m"] - resolved["ego"]["initial_s_m"], 2)
    radius = scenario.get("ldm_range_m", LDM_RANGE_M)
    resolved["intersections"] = []
    for n, p in enumerate(intersection_passes(graph, lanelets)):
        x = graph.intersections[p["intersection"]]
        line = lanelet_map.path(p["lanelets"])
        s_in = project(path, s_list, *line[0][:2])[0]
        s_out = project(path, s_list, *line[-1][:2])[0]
        resolved["intersections"].append({
            "name": f"I{n + 1}", "map_cluster": x.id, "signalized": x.signalized, "turn": p["turn"],
            "route_lanelets": p["lanelets"], "cluster_lanelets": x.lanelets,
            "center": {"x": round(x.center[0], 3), "y": round(x.center[1], 3)},
            "ego_s_in_m": round(s_in, 2), "ego_s_out_m": round(s_out, 2),
            "zone": [[round(c, 2) for c in pt] for pt in intersection_zone(lanelet_map, x.lanelets).exterior.coords],
        })
    resolved["origin"] = dict(resolved["intersections"][0]["center"]) if resolved["intersections"] else None
    resolved["ldm_ranges"] = [{"Name": i["name"], "CenterX": i["center"]["x"], "CenterY": i["center"]["y"],
                               "RadiusM": radius} for i in resolved["intersections"] if i["signalized"]]
    resolved["crossings"] = route_crossings(graph, lanelets, path)
    resolved["crosswalks"] = [{"lanelet": i, "ego_s_m": round(s, 2),
                               "polygon": [[round(c, 3) for c in pt] for pt in graph.crosswalks[i].exterior.coords]}
                              for i, s in crosswalks_on(graph, path)]
    resolved["pedestrians"] = [walker(lanelet_map, w) for w in spec.get("pedestrians", [])]
    resolved["traffic_spawn_lanes"] = spawn_lanes(read_awsim_lanes()[0], path) if spec.get("spawn_near_route") else []
    return resolved


def intersection_zone(lanelet_map: LaneletMap, lanelets: list[int], buffer_m: float = ZONE_BUFFER_M) -> Polygon:
    from shapely.geometry import MultiPoint

    points = [p[:2] for i in lanelets for role in ("left", "right") for p in lanelet_map.bound(i, role)]
    return MultiPoint(points).convex_hull.buffer(buffer_m).simplify(0.5)


def waypoints(graph: RoadGraph, lanelets: list[int], s_from_end: float) -> list[dict]:
    out = []
    for prev, nxt in zip(lanelets, lanelets[1:]):
        if prev == lanelets[0]:
            continue
        if graph.intersection_of.get(prev) is None and graph.intersection_of.get(nxt) is not None:
            s = max(graph.lengths[prev] - s_from_end, graph.lengths[prev] / 2)
            pose = point_on(graph.map, [prev], {"lanelet": prev, "s": s})
            out.append({"lanelet": prev, **pose})
    return out


def walker(lanelet_map: LaneletMap, spec: dict) -> dict:
    line = lanelet_map.centerline(spec["crosswalk"])
    if spec.get("reverse", False):
        line = line[::-1]
    (x0, y0, z0), (x1, y1, _) = line[0], line[-1]
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    curb = spec.get("curb_m", PEDESTRIAN_CURB_M)
    speed = spec.get("speed_mps", PEDESTRIAN_SPEED_MPS)
    walk = length + 2 * curb
    polygon = crosswalk_polygon(lanelet_map, spec["crosswalk"])
    return {"crosswalk": spec["crosswalk"], "Prefab": spec.get("prefab", "humanElegant"), "X": round(x0 - ux * curb, 3), "Y": round(y0 - uy * curb, 3),
            "Z": round(z0, 3), "YawDeg": round(math.degrees(math.atan2(uy, ux)), 2), "SpeedMps": speed,
            "DurationSec": round(walk / speed, 3), "StartDelaySec": spec.get("start_delay_s", 0.0),
            "WaitEtaSec": spec.get("wait_eta_s", PEDESTRIAN_WAIT_ETA_S),
            "Crosswalk": [{"X": round(x, 3), "Y": round(y, 3)} for x, y in polygon.exterior.coords[:-1]],
            "walk_length_m": round(walk, 2)}


def describe(graph: RoadGraph, route: Route, coverage: dict | None = None) -> dict:
    path = graph.map.path(route.lanelets)
    cws = crosswalks_on(graph, path)
    return {"lanelets": route.lanelets, "length_m": route.length_m, "n_signalized": route.n_signalized,
            "meets_d41": meets_d41(route), "coverage": coverage,
            "n_intersections": len(route.passes), "turns": route.turns,
            "intersections": [{"cluster": p["intersection"], "turn": p["turn"], "signalized": p["signalized"],
                               "center": [round(c, 1) for c in graph.intersections[p["intersection"]].center]}
                              for p in route.passes],
            "n_crosswalks": len(cws), "crosswalks": [c for c, _ in cws],
            "drive_time_s_at_30kmh": round(route.length_m / 8.33, 0)}


def plot(graph: RoadGraph, routes: list[Route], out: pathlib.Path, traffic_lanes: list | None = None,
         spawn: list | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1fa35c", "#9b59b6", "#c0392b", "#7f8c8d"]
    fig, ax = plt.subplots(figsize=(9, 9))
    for i in graph.roads:
        line = graph.centerlines[i]
        ax.plot([p[0] for p in line], [p[1] for p in line], color="#c3c2b7", lw=0.6, zorder=1)
    for n, lane in enumerate(traffic_lanes or []):
        ax.plot([p[0] for p in lane], [p[1] for p in lane], color="#52514e", lw=0.4, alpha=0.5, zorder=1,
                label="AWSIM traffic lanes" if n == 0 else None)
    if spawn:
        ax.scatter([p[0] for p in spawn], [p[1] for p in spawn], marker="^", s=18, color="#52514e", zorder=4,
                   label="AWSIM spawn lanes")
    for x in graph.intersections:
        if x.signalized:
            ax.plot(*x.center, marker="s", ms=3, color="#52514e", zorder=2)
    for n, route in enumerate(routes):
        color = colors[n % len(colors)]
        path = graph.map.path(route.lanelets)
        ax.plot([p[0] for p in path], [p[1] for p in path], color=color, lw=2.2, alpha=0.85, zorder=3,
                label=f"#{n + 1}: {route.length_m:.0f} m, {route.n_signalized} signals, {'/'.join(route.turns)}")
        for p in route.passes:
            if p["signalized"]:
                c = graph.intersections[p["intersection"]].center
                ax.add_patch(plt.Circle(c, LDM_RANGE_M, fill=False, color=color, lw=0.8, ls="--", zorder=2))
    ax.plot(*START_POSE[:2], marker="o", color="black", zorder=4)
    ax.annotate("start", START_POSE[:2], textcoords="offset points", xytext=(6, -10))
    ax.set_aspect("equal")
    ax.set_xlabel("map x [m]")
    ax.set_ylabel("map y [m]")
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=pathlib.Path, default=DEFAULT_MAP)
    sub = parser.add_subparsers(dest="command", required=True)
    cand = sub.add_parser("candidates", help="list route candidates")
    cand.add_argument("--top", type=int, default=10)
    cand.add_argument("--plot", type=pathlib.Path, default=None, help="PNG of the top candidates drawn on the map")
    cand.add_argument("--plot-top", type=int, default=5)
    cand.add_argument("--json", type=pathlib.Path, default=None, help="write all candidates to a JSON file")
    fill_parser = sub.add_parser("fill", help="regenerate the resolved section of a scenario JSON")
    fill_parser.add_argument("scenarios", type=pathlib.Path, nargs="+")
    args = parser.parse_args()

    graph = RoadGraph(LaneletMap(args.map))
    if args.command == "candidates":
        start_s = start_s_on(graph, START_LANELET, *START_POSE[:2])
        routes = enumerate_routes(graph, START_LANELET, start_s, SEARCH_MIN_LENGTH_M, MAX_LENGTH_M,
                                  SEARCH_MAX_SIGNALIZED)
        traffic_lanes, spawn = awsim_traffic_lanes()
        coverage_of = Coverage(traffic_lanes, pointcloud_cells())
        scored = sorted(((r, coverage_of(graph.map.path(r.lanelets))) for r in routes),
                        key=lambda rc: route_score(*rc))
        chosen = distinct(scored, args.top, key_of=lambda rc: rc[0])
        print(f"{len(routes)} routes of {SEARCH_MIN_LENGTH_M:.0f}-{MAX_LENGTH_M:.0f} m with at most "
              f"{SEARCH_MAX_SIGNALIZED} signalized intersections from lanelet {START_LANELET}; "
              f"{sum(meets_d41(r) for r in routes)} meet the length criterion ({MIN_LENGTH_M:.0f}-{MAX_LENGTH_M:.0f} m, "
              f"{MIN_SIGNALIZED}-{MAX_SIGNALIZED} signals), "
              f"{sum(meets_d41(r) and min(c.values()) >= MIN_COVERAGE for r, c in scored)} of them on the AWSIM "
              f"traffic lanes and the point cloud map")
        for n, (route, coverage) in enumerate(chosen):
            print(f"#{n + 1} " + json.dumps(describe(graph, route, coverage), ensure_ascii=False))
        if args.json:
            args.json.write_text(json.dumps([describe(graph, r, c) for r, c in chosen], indent=1,
                                            ensure_ascii=False) + "\n")
        if args.plot:
            plot(graph, [r for r, _ in chosen[:args.plot_top]], args.plot, traffic_lanes, spawn)
    else:
        for path in args.scenarios:
            scenario = json.loads(path.read_text())
            scenario["resolved"] = resolve(scenario, graph)
            path.write_text(json.dumps(scenario, indent=2, ensure_ascii=False) + "\n")
            ego = scenario["resolved"]["ego"]
            print(f"{path.name}: route {ego['route_length_m']} m, "
                  f"{len(scenario['resolved']['intersections'])} intersections "
                  f"+ {len(scenario['resolved']['crossings'])} crossings "
                  f"({len(scenario['resolved']['ldm_ranges'])} LDM ranges), "
                  f"{len(scenario['resolved']['crosswalks'])} crosswalks, "
                  f"{len(scenario['resolved']['pedestrians'])} pedestrians")
    return 0


if __name__ == "__main__":
    sys.exit(main())
