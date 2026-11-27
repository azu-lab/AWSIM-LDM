#!/usr/bin/env python3

import argparse
import bisect
import json
import math
import pathlib
import sys
import xml.etree.ElementTree as ET

WS_RAGE = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_MAP = WS_RAGE / "map/Shinjuku-Map/map/lanelet2_map.osm"
BOUND_SAMPLE_M = 0.5
PATH_SPACING_M = 1.0
MAX_JOINT_GAP_M = 0.3


class LaneletMap:
    def __init__(self, path: pathlib.Path):
        root = ET.parse(path).getroot()
        self.nodes = {}
        for node in root.iter("node"):
            tags = {t.get("k"): t.get("v") for t in node.findall("tag")}
            if "local_x" in tags:
                self.nodes[int(node.get("id"))] = (float(tags["local_x"]), float(tags["local_y"]),
                                                   float(tags.get("ele", "0")))
        self.ways = {int(w.get("id")): [int(n.get("ref")) for n in w.findall("nd")] for w in root.iter("way")}
        self.way_tags = {int(w.get("id")): {t.get("k"): t.get("v") for t in w.findall("tag")} for w in root.iter("way")}
        self.relations = {}
        for rel in root.iter("relation"):
            tags = {t.get("k"): t.get("v") for t in rel.findall("tag")}
            members = [(m.get("role"), m.get("type"), int(m.get("ref"))) for m in rel.findall("member")]
            self.relations[int(rel.get("id"))] = {"tags": tags, "members": members}
        self.lanelets = {i: r for i, r in self.relations.items() if r["tags"].get("type") == "lanelet"}

    def bound(self, lanelet_id: int, role: str) -> list[tuple[float, float, float]]:
        members = self.lanelets[lanelet_id]["members"]
        way = next(ref for r, t, ref in members if r == role and t == "way")
        return [self.nodes[n] for n in self.ways[way]]

    def bound_way(self, lanelet_id: int, role: str) -> list[int]:
        members = self.lanelets[lanelet_id]["members"]
        return self.ways[next(ref for r, t, ref in members if r == role and t == "way")]

    def centerline(self, lanelet_id: int) -> list[tuple[float, float, float]]:
        left = self.bound(lanelet_id, "left")
        right = self.bound(lanelet_id, "right")
        n = max(2, int(math.ceil(max(polyline_length(left), polyline_length(right)) / BOUND_SAMPLE_M)) + 1)
        fractions = [i / (n - 1) for i in range(n)]
        return [tuple((a + b) / 2 for a, b in zip(pl, pr))
                for pl, pr in zip(sample_fractions(left, fractions), sample_fractions(right, fractions))]

    def successors(self, lanelet_id: int) -> list[int]:
        end = (self.bound_way(lanelet_id, "left")[-1], self.bound_way(lanelet_id, "right")[-1])
        return sorted(i for i in self.lanelets if i != lanelet_id and self._has_bounds(i)
                      and (self.bound_way(i, "left")[0], self.bound_way(i, "right")[0]) == end)

    def predecessors(self, lanelet_id: int) -> list[int]:
        start = (self.bound_way(lanelet_id, "left")[0], self.bound_way(lanelet_id, "right")[0])
        return sorted(i for i in self.lanelets if i != lanelet_id and self._has_bounds(i)
                      and (self.bound_way(i, "left")[-1], self.bound_way(i, "right")[-1]) == start)

    def neighbors(self, lanelet_id: int) -> dict[str, list[int]]:
        left = self.lanelets[lanelet_id]["members"]
        left_way = next(ref for r, t, ref in left if r == "left")
        right_way = next(ref for r, t, ref in left if r == "right")
        result = {"left": [], "right": []}
        for i, rel in self.lanelets.items():
            if i == lanelet_id:
                continue
            refs = {r: ref for r, t, ref in rel["members"] if t == "way"}
            if refs.get("right") == left_way:
                result["left"].append(i)
            if refs.get("left") == right_way:
                result["right"].append(i)
        return result

    def _has_bounds(self, lanelet_id: int) -> bool:
        roles = {r for r, t, _ in self.lanelets[lanelet_id]["members"] if t == "way"}
        return {"left", "right"} <= roles

    def path(self, lanelet_ids: list[int], spacing: float = PATH_SPACING_M) -> list[tuple[float, float, float]]:
        points = []
        for previous, lanelet_id in zip([None] + lanelet_ids[:-1], lanelet_ids):
            if lanelet_id not in self.lanelets:
                raise ValueError(f"lanelet {lanelet_id} is not in the map")
            line = self.centerline(lanelet_id)
            if points:
                gap = math.dist(points[-1][:2], line[0][:2])
                if gap > MAX_JOINT_GAP_M:
                    raise ValueError(f"lanelet {lanelet_id} does not start where {previous} ends (gap {gap:.2f} m)")
                line = line[1:]
            points.extend(line)
        return resample(points, spacing)


def polyline_length(points) -> float:
    return sum(math.dist(a[:2], b[:2]) for a, b in zip(points, points[1:]))


def cumulative(points) -> list[float]:
    s = [0.0]
    for a, b in zip(points, points[1:]):
        s.append(s[-1] + math.dist(a[:2], b[:2]))
    return s


def interpolate(points, s_list, s: float) -> tuple[float, ...]:
    s = min(max(s, 0.0), s_list[-1])
    i = min(max(bisect.bisect_right(s_list, s) - 1, 0), len(points) - 2)
    span = s_list[i + 1] - s_list[i]
    f = (s - s_list[i]) / span if span > 0 else 0.0
    return tuple(a + (b - a) * f for a, b in zip(points[i], points[i + 1]))


def sample_fractions(points, fractions) -> list[tuple[float, ...]]:
    s_list = cumulative(points)
    return [interpolate(points, s_list, f * s_list[-1]) for f in fractions]


def resample(points, spacing: float) -> list[tuple[float, float, float]]:
    s_list = cumulative(points)
    n = max(1, int(round(s_list[-1] / spacing)))
    return [interpolate(points, s_list, s_list[-1] * i / n) for i in range(n + 1)]


def heading_deg(points, s_list, s: float) -> float:
    a = interpolate(points, s_list, s - 1.0)
    b = interpolate(points, s_list, s + 1.0)
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def project(points, s_list, x: float, y: float) -> tuple[float, float]:
    best = (float("inf"), 0.0)
    for i, (a, b) in enumerate(zip(points, points[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        f = 0.0 if length2 == 0 else min(max(((x - a[0]) * dx + (y - a[1]) * dy) / length2, 0.0), 1.0)
        d = math.hypot(a[0] + dx * f - x, a[1] + dy * f - y)
        if d < best[0]:
            best = (d, s_list[i] + f * (s_list[i + 1] - s_list[i]))
    return best[1], best[0]


def crossing(path_a, path_b) -> tuple[float, float, float, float] | None:
    sa, sb = cumulative(path_a), cumulative(path_b)
    best = None
    for i, (p, q) in enumerate(zip(path_a, path_a[1:])):
        for j, (r, t) in enumerate(zip(path_b, path_b[1:])):
            d1 = (q[0] - p[0], q[1] - p[1])
            d2 = (t[0] - r[0], t[1] - r[1])
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12:
                continue
            u = ((r[0] - p[0]) * d2[1] - (r[1] - p[1]) * d2[0]) / den
            v = ((r[0] - p[0]) * d1[1] - (r[1] - p[1]) * d1[0]) / den
            if 0 <= u <= 1 and 0 <= v <= 1:
                s_a = sa[i] + u * (sa[i + 1] - sa[i])
                if best is None or s_a < best[2]:
                    best = (p[0] + u * d1[0], p[1] + u * d1[1], s_a, sb[j] + v * (sb[j + 1] - sb[j]))
    return best


def pedestrian_path(lanelet_map: LaneletMap, actor: dict, spacing: float = PATH_SPACING_M) -> list[tuple[float, float, float]]:
    crosswalk = actor["crosswalk"]
    lanelet_id = crosswalk["lanelet"]
    if lanelet_map.lanelets[lanelet_id]["tags"].get("subtype") != "crosswalk":
        raise ValueError(f"lanelet {lanelet_id} is not a crosswalk")
    line = lanelet_map.centerline(lanelet_id)
    if crosswalk.get("reverse", False):
        line = line[::-1]
    points = list(line)
    approach = actor.get("approach")
    if approach:
        heading = math.radians(approach["heading_deg"])
        x, y, z = points[0]
        start = (x - approach["length_m"] * math.cos(heading), y - approach["length_m"] * math.sin(heading), z)
        points = [start] + points
    exit_m = actor.get("exit_m", 0.0)
    if exit_m > 0:
        (x0, y0, _), (x1, y1, z1) = points[-2], points[-1]
        length = math.hypot(x1 - x0, y1 - y0)
        points.append((x1 + (x1 - x0) / length * exit_m, y1 + (y1 - y0) / length * exit_m, z1))
    return resample(points, spacing)


def point_on(lanelet_map: LaneletMap, lanelet_ids: list[int], where: dict) -> dict:
    line = lanelet_map.path([where["lanelet"]], spacing=0.25)
    s_list = cumulative(line)
    s = where["s"] if "s" in where else s_list[-1] - where["s_from_end"]
    x, y, z = interpolate(line, s_list, s)
    return {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3),
            "yaw_deg": round(heading_deg(line, s_list, s), 2)}


def fill(scenario_path: pathlib.Path, lanelet_map: LaneletMap) -> dict:
    scenario = json.loads(scenario_path.read_text())
    spec = scenario["spec"]
    resolved = {}
    ego_path = lanelet_map.path(spec["ego"]["route_lanelets"])
    ego_s = cumulative(ego_path)
    ego_initial = point_on(lanelet_map, spec["ego"]["route_lanelets"], spec["ego"]["initial"])
    ego_initial["z"] = round(ego_initial["z"] + spec["ego"].get("initial_height_above_road_m", 0.0), 3)
    resolved["ego"] = {
        "initial_pose": ego_initial,
        "goal": point_on(lanelet_map, spec["ego"]["route_lanelets"], spec["ego"]["goal"]),
        "path": [[round(c, 3) for c in p] for p in ego_path],
        "path_length_m": round(ego_s[-1], 2),
        "initial_s_m": round(project(ego_path, ego_s, ego_initial["x"], ego_initial["y"])[0], 2),
    }
    stop_line_lanelet = spec["ego"]["stop_line_lanelet"]
    stop_line = point_on(lanelet_map, [stop_line_lanelet], {"lanelet": stop_line_lanelet, "s_from_end": 0.0})
    stop_line["s_m"] = round(project(ego_path, ego_s, stop_line["x"], stop_line["y"])[0], 2)
    resolved["ego"]["stop_line"] = stop_line
    resolved["static_vehicles"] = []
    for vehicle in spec.get("static_vehicles", []):
        pose = point_on(lanelet_map, [vehicle["lanelet"]], vehicle)
        resolved["static_vehicles"].append({"Prefab": vehicle["prefab"], "X": pose["x"], "Y": pose["y"],
                                            "Z": pose["z"], "YawDeg": pose["yaw_deg"],
                                            "lanelet": vehicle["lanelet"]})
    resolved["actors"] = []
    for actor in spec["actors"]:
        is_pedestrian = actor.get("kind", "vehicle") == "pedestrian"
        path = pedestrian_path(lanelet_map, actor) if is_pedestrian else lanelet_map.path(actor["lanelets"])
        s_list = cumulative(path)
        cross = crossing(ego_path, path)
        if cross is None:
            raise ValueError(f"the path of actor {actor['name']} does not cross the ego route")
        cx, cy, ego_conflict_s, actor_conflict_s = cross
        if "start_distance_to_conflict_m" in actor:
            start_s = actor_conflict_s - actor["start_distance_to_conflict_m"]
        elif "start_s" in actor:
            start_s = actor["start_s"]
        else:
            start_pose = point_on(lanelet_map, [actor["start"]["lanelet"]], actor["start"])
            start_s, offset = project(path, s_list, start_pose["x"], start_pose["y"])
            if offset > 0.1:
                raise ValueError(f"actor {actor['name']}: start lanelet {actor['start']['lanelet']} is not on its path")
        if start_s < 0:
            raise ValueError(f"actor {actor['name']}: start is {-start_s:.1f} m before the path; add a lanelet")
        start = interpolate(path, s_list, start_s)
        resolved["actors"].append({
            "name": actor["name"],
            "kind": actor.get("kind", "vehicle"),
            "path": [[round(c, 3) for c in p] for p in path],
            "path_length_m": round(s_list[-1], 2),
            "start_s_m": round(start_s, 2),
            "start": {"x": round(start[0], 3), "y": round(start[1], 3), "z": round(start[2], 3),
                      "yaw_deg": round(heading_deg(path, s_list, start_s), 2)},
            "conflict": {"x": round(cx, 3), "y": round(cy, 3), "ego_s_m": round(ego_conflict_s, 2),
                         "actor_s_m": round(actor_conflict_s, 2),
                         "crossing_angle_deg": round(
                             (heading_deg(path, s_list, actor_conflict_s)
                              - heading_deg(ego_path, ego_s, ego_conflict_s) + 180) % 360 - 180, 1)},
        })
    scenario["resolved"] = resolved
    scenario_path.write_text(json.dumps(scenario, indent=2, ensure_ascii=False) + "\n")
    return scenario


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=pathlib.Path, default=DEFAULT_MAP)
    sub = parser.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="attributes, length, and preceding, following, and adjacent lanelets of a lanelet")
    info.add_argument("ids", type=int, nargs="+")
    path = sub.add_parser("path", help="print the centerline points of a sequence of lanelet IDs as JSON")
    path.add_argument("ids", type=int, nargs="+")
    path.add_argument("--spacing", type=float, default=PATH_SPACING_M)
    fill_parser = sub.add_parser("fill", help="regenerate the resolved section of a scenario JSON")
    fill_parser.add_argument("scenarios", type=pathlib.Path, nargs="+")
    args = parser.parse_args()

    lanelet_map = LaneletMap(args.map)
    if args.command == "info":
        for i in args.ids:
            line = lanelet_map.centerline(i)
            s_list = cumulative(line)
            print(f"{i}: {lanelet_map.lanelets[i]['tags']} length={s_list[-1]:.1f} m "
                  f"start=({line[0][0]:.2f}, {line[0][1]:.2f}, {line[0][2]:.2f}) "
                  f"end=({line[-1][0]:.2f}, {line[-1][1]:.2f}) "
                  f"heading {heading_deg(line, s_list, 1.0):.1f} -> {heading_deg(line, s_list, s_list[-1] - 1.0):.1f} deg "
                  f"pred={lanelet_map.predecessors(i)} succ={lanelet_map.successors(i)} "
                  f"neighbors={lanelet_map.neighbors(i)}")
    elif args.command == "path":
        print(json.dumps([[round(c, 3) for c in p] for p in lanelet_map.path(args.ids, args.spacing)]))
    else:
        for scenario_path in args.scenarios:
            scenario = fill(scenario_path, lanelet_map)
            for actor in scenario["resolved"]["actors"]:
                print(f"{scenario_path.name}: {actor['name']} conflict={actor['conflict']} start={actor['start']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
