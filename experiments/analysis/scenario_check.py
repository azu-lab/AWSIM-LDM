#!/usr/bin/env python3

import argparse
import bisect
import csv
import json
import math
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point
from shapely.ops import unary_union

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fig10 import BEHAVIOR, FACTOR_PREFIX, box, ego_footprint, read_bag

FINAL_TOPIC = "/perception/object_recognition/objects"
MRM_NORMAL = 1
MATCH_RADIUS_M = 3.0
PET_UNACCEPTABLE_S = 1.0
STOPPED_SPEED = 0.05
SWEEP_STEP = 5
COLORS = ["#2a78d6", "#eb6834", "#1fa35c", "#9b59b6", "#c0392b", "#7f8c8d"]


def read_trajectory(path: pathlib.Path) -> tuple[list, dict]:
    ego, actors = [], {}
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                item = (float(row["t_sim_s"]), float(row["x"]), float(row["y"]), math.radians(float(row["yaw_deg"])),
                        float(row["speed"]), float(row["s"]) if row["s"] else math.nan, row["triggered"] == "1")
            except (TypeError, ValueError):
                continue
            if row["entity"] == "ego":
                ego.append(item)
            else:
                actors.setdefault(int(row["id"]), []).append(item)
    return ego, actors


class WallToSim:
    def __init__(self, clock_csv: pathlib.Path):
        self.wall, self.sim = [], []
        with clock_csv.open() as f:
            for row in csv.DictReader(f):
                self.wall.append(int(row["t_wall_us"]) * 1e-6)
                self.sim.append(int(row["sim_sec"]) + int(row["sim_nanosec"]) * 1e-9)

    def __call__(self, t_wall: float) -> float:
        i = min(max(bisect.bisect_left(self.wall, t_wall), 1), len(self.wall) - 1)
        w0, w1, s0, s1 = self.wall[i - 1], self.wall[i], self.sim[i - 1], self.sim[i]
        return s0 + (t_wall - w0) * ((s1 - s0) / (w1 - w0) if w1 > w0 else 1.0)

    def ratio(self, sim_from: float, sim_to: float) -> float | None:
        pairs = [(w, s) for w, s in zip(self.wall, self.sim) if sim_from <= s <= sim_to]
        if len(pairs) < 2:
            return None
        return (pairs[-1][1] - pairs[0][1]) / (pairs[-1][0] - pairs[0][0])

    def min_window_ratio(self, sim_from: float, sim_to: float, window_s: float = 5.0) -> float | None:
        pairs = [(w, s) for w, s in zip(self.wall, self.sim) if sim_from <= s <= sim_to]
        ratios = []
        j = 0
        for i in range(len(pairs)):
            while j < len(pairs) and pairs[j][1] - pairs[i][1] < window_s:
                j += 1
            if j < len(pairs):
                ratios.append((pairs[j][1] - pairs[i][1]) / (pairs[j][0] - pairs[i][0]))
        return min(ratios) if ratios else None


def actor_box(item, length: float, width: float):
    _, x, y, yaw, *_ = item
    return box(x, y, yaw, length / 2, length / 2, width / 2)


def ego_box(item):
    _, x, y, yaw, *_ = item
    return ego_footprint(x, y, yaw)


def occupancy(track, shape_of, area) -> tuple[float | None, float | None]:
    inside = [item[0] for item in track if shape_of(item).intersects(area)]
    return (inside[0], inside[-1]) if inside else (None, None)


def mrm_intervals(path: pathlib.Path, end: float) -> list[tuple[float, float, int, int]]:
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f):
            rows.append((int(row["stamp_sec"]) + int(row["stamp_nanosec"]) * 1e-9, int(row["state"]), int(row["behavior"])))
    intervals = []
    for (t, state, behavior), nxt in zip(rows, rows[1:] + [(end, MRM_NORMAL, 0)]):
        if state != MRM_NORMAL:
            intervals.append((t, nxt[0], state, behavior))
    return intervals


def age_of_information(run_dir: pathlib.Path, send_log: str = "awsim_send.csv") -> tuple[float | None, int]:
    extract = {}
    with (run_dir / send_log).open() as f:
        for row in csv.DictReader(f):
            try:
                extract[(int(row["sim_sec"]), int(row["sim_nanosec"]))] = int(row["t_extract_start_us"])
            except (TypeError, ValueError):
                continue
    ages = []
    with (run_dir / "request_unit.csv").open() as f:
        for row in csv.DictReader(f):
            try:
                key = (int(row["stamp_sec"]), int(row["stamp_nanosec"]))
                if key in extract:
                    ages.append((int(row["t_publish_us"]) - extract[key]) / 1000.0)
            except (TypeError, ValueError):
                continue
    return (statistics.median(ages) if ages else None), len(ages)


def analyze(run_dir: pathlib.Path) -> dict:
    result = json.loads((run_dir / "result.json").read_text())
    run = {"run": f"{run_dir.parent.name}/{run_dir.name}", "status": result["status"],
           "trigger_time_s": result.get("trigger_time_s"), "delay_ms": result.get("delay_ms"),
           "link_mode": result.get("link_mode")}
    events = list(csv.DictReader((run_dir / "awsim_scenario_events.csv").open()))
    trigger = next((e for e in events if e["event"] == "trigger"), None)
    if trigger is None:
        run["note"] = "not triggered"
        return run
    t0 = float(trigger["t_sim_s"])
    run.update({"t_trigger_sim": t0, "ego_trigger_x": float(trigger["ego_x"]), "ego_trigger_y": float(trigger["ego_y"]),
                "ego_trigger_speed": float(trigger["ego_speed"]), "ego_trigger_distance": float(trigger["ego_distance"]),
                "ego_trigger_tta": float(trigger["ego_time_to_point"])})
    actor_info = json.loads((run_dir / "awsim_scenario_actors.json").read_text())["actors"][0]
    ego, actors = read_trajectory(run_dir / "awsim_trajectory.csv")
    actor = actors[actor_info["id"]]
    length, width = actor_info["length"], actor_info["width"]

    ego_swept = unary_union([ego_box(item) for item in ego[::SWEEP_STEP]])
    actor_swept = unary_union([actor_box(item, length, width) for item in actor[::SWEEP_STEP] if item[6]])
    area = ego_swept.intersection(actor_swept)
    gaps = [(e[0], ego_box(e).distance(actor_box(a, length, width))) for e, a in zip(ego, actor)]
    after = [(t, g) for t, g in gaps if t >= t0]
    t_min, run["min_gap"] = min(after, key=lambda tg: tg[1])
    run["t_min_gap"] = t_min - t0
    run["collision"] = run["min_gap"] <= 0.0
    ego_in, ego_out = occupancy([e for e in ego if e[0] >= t0], ego_box, area) if not area.is_empty else (None, None)
    actor_in, actor_out = occupancy([a for a in actor if a[0] >= t0], lambda a: actor_box(a, length, width), area) \
        if not area.is_empty else (None, None)
    run.update({"ego_in": ego_in, "ego_out": ego_out, "actor_in": actor_in, "actor_out": actor_out})
    if None not in (ego_in, actor_in):
        first_out, second_in = (actor_out, ego_in) if actor_in <= ego_in else (ego_out, actor_in)
        run["first"] = "actor" if actor_in <= ego_in else "ego"
        run["pet"] = second_in - first_out
    else:
        run["first"] = None
        run["pet"] = None
    for key in ("ego_in", "ego_out", "actor_in", "actor_out"):
        if run[key] is not None:
            run[key] -= t0

    window = [e for e in ego if t0 <= e[0] <= t0 + 15.0]
    run["ego_min_speed_after"] = min(e[4] for e in window)
    decel = []
    for a, b in zip(window[::10], window[10::10]):
        decel.append((b[4] - a[4]) / (b[0] - a[0]))
    run["ego_max_decel"] = min(decel) if decel else None
    stopped = next((e for e in window if e[4] < STOPPED_SPEED), None)
    run["ego_stopped_t"] = stopped[0] - t0 if stopped else None
    run["ego_stopped_distance"] = actor_info["trigger_ego_s"] - stopped[5] if stopped else None

    end = max([v for v in (ego_out, actor_out) if v is not None] or [t0 + 10.0])
    if run["ego_stopped_t"] is not None and (ego_out is None or ego_out > stopped[0] + 10.0):
        end = min(end, stopped[0] + 10.0) if ego_out is not None else stopped[0] + 10.0
    run["critical_end"] = end - t0 if end > t0 else end
    critical = (t0 - 5.0, max(end, t0))

    clock = WallToSim(run_dir / "clock.csv")
    run["sim_wall_ratio_critical_min5s"] = clock.min_window_ratio(*critical)
    mrm = mrm_intervals(run_dir / "mrm_state.csv", ego[-1][0])
    run["mrm"] = [(round(a - t0, 2), round(b - t0, 2), s, bh) for a, b, s, bh in mrm]
    run["mrm_in_critical"] = [m for m in run["mrm"] if m[1] >= -5.0 and m[0] <= critical[1] - t0]

    run["actor_kind"] = actor_info.get("kind") or "vehicle"
    run["aoi_median_ms"], run["aoi_n"] = age_of_information(
        run_dir, "awsim_send_pedestrian.csv" if run["actor_kind"] == "pedestrian" else "awsim_send.csv")
    aeb = [int(r["level"]) for r in csv.DictReader((run_dir / "aeb_diag.csv").open()) if r["level"].isdigit()]
    run["aeb_max_level"] = max(aeb) if aeb else None

    messages = read_bag(run_dir / "bag")
    actor_t = [a[0] for a in actor]
    run["t_first_final"] = None
    for t_wall, m in messages.get(FINAL_TOPIC, []):
        t_sim = clock(t_wall)
        if t_sim < t0 - 5.0:
            continue
        a = actor[min(bisect.bisect_left(actor_t, t_sim), len(actor) - 1)]
        if any(math.hypot(o.kinematics.initial_pose_with_covariance.pose.position.x - a[1],
                          o.kinematics.initial_pose_with_covariance.pose.position.y - a[2]) < MATCH_RADIUS_M
               for o in m.objects):
            run["t_first_final"] = t_sim - t0
            break
    reactions = []
    for topic, items in messages.items():
        if not topic.startswith(FACTOR_PREFIX) or topic.endswith("traffic_light"):
            continue
        for t_wall, m in items:
            t_sim = clock(t_wall)
            if t_sim < t0 - 1.0:
                continue
            for f in m.factors:
                behavior = BEHAVIOR.get(f.behavior, str(f.behavior))
                if behavior in ("STOP", "SLOW_DOWN"):
                    cp = f.control_points[0] if f.control_points else None
                    reactions.append((t_sim - t0, f.module, behavior, f.detail, cp.distance if cp else None))
    reactions.sort()
    run["reactions"] = reactions
    after_trigger = [r for r in reactions if r[0] >= 0.0]
    run["first_reaction"] = after_trigger[0] if after_trigger else None
    run["modules"] = sorted({(r[1], r[2]) for r in after_trigger if r[0] <= (run["critical_end"] or 15.0)})
    run["unacceptable"] = bool(run["collision"] or (run["aeb_max_level"] or 0) >= 2
                               or (run["pet"] is not None and run["pet"] < PET_UNACCEPTABLE_S))
    run["_ego"] = ego
    run["_actor"] = actor
    run["_t0"] = t0
    return run


def actor_alignment(runs: list[dict]) -> float | None:
    tracks = []
    for run in runs:
        if "_actor" not in run:
            continue
        t0 = run["_t0"]
        tracks.append({round((a[0] - t0) * 100): (a[1], a[2]) for a in run["_actor"] if 0 <= a[0] - t0 <= 10.0})
    if len(tracks) < 2:
        return None
    keys = set.intersection(*(set(t) for t in tracks))
    return max(math.dist(tracks[0][k], t[k]) for t in tracks[1:] for k in keys)


def ego_trigger_spread(runs: list[dict]) -> float | None:
    pts = [(r["ego_trigger_x"], r["ego_trigger_y"]) for r in runs if "ego_trigger_x" in r]
    if len(pts) < 2:
        return None
    return max(math.dist(a, b) for a in pts for b in pts)


def fmt(v, digits=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def plot(runs: list[dict], path: pathlib.Path, title: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for i, run in enumerate(r for r in runs if "_ego" in r):
        color = COLORS[i % len(COLORS)]
        t0 = run["_t0"]
        ego = [e for e in run["_ego"] if -8 <= e[0] - t0 <= 15]
        axes[0].plot([e[0] - t0 for e in ego], [e[4] for e in ego], color=color, lw=1.5, label=run["run"])
        actor = [a for a in run["_actor"] if -8 <= a[0] - t0 <= 15]
        trigger_s = json.loads((pathlib.Path(run["dir"]) / "awsim_scenario_actors.json").read_text())["actors"][0]["trigger_ego_s"]
        axes[1].plot([e[0] - t0 for e in ego], [trigger_s - e[5] for e in ego], color=color, lw=1.5)
        if run.get("first_reaction"):
            axes[0].axvline(run["first_reaction"][0], color=color, lw=0.8, ls=":")
        for a, b, *_ in run["mrm"]:
            if -8 <= a <= 15:
                axes[0].axvspan(a, b, color=color, alpha=0.15, lw=0)
    axes[0].set_ylabel("ego speed [m/s]")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].axhline(0, color="#52514e", lw=0.8)
    axes[1].set_ylabel("ego distance to conflict point [m]")
    axes[1].set_xlabel("time from trigger [s] (simulation time)")
    axes[0].set_title(title, fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


COLUMNS = ["run", "status", "link_mode", "delay_ms", "trigger_time_s", "ego_trigger_speed", "ego_trigger_distance",
           "ego_trigger_tta", "t_first_final", "first_reaction", "modules", "ego_min_speed_after", "ego_max_decel",
           "ego_stopped_t", "ego_stopped_distance", "first", "ego_in", "ego_out", "actor_in", "actor_out", "pet",
           "min_gap", "t_min_gap", "collision", "aeb_max_level", "unacceptable", "critical_end",
           "sim_wall_ratio_critical_min5s", "aoi_median_ms", "mrm_in_critical", "mrm"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", type=pathlib.Path, nargs="+", help="output of run_scenario.py (directories containing run_*)")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for d in args.dirs:
        for run_dir in sorted(d.glob("run_*")):
            run = analyze(run_dir)
            run["dir"] = str(run_dir)
            runs.append(run)
    with (args.out / "runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for run in runs:
            writer.writerow([fmt(run.get(c), 3) for c in COLUMNS])
    with (args.out / "reactions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "t_from_trigger_s", "module", "behavior", "detail", "control_point_distance_m"])
        for run in runs:
            for r in run.get("reactions", []):
                writer.writerow([run["run"], f"{r[0]:.2f}", r[1], r[2], r[3], fmt(r[4])])
    summary = {"ego_trigger_spread_m": ego_trigger_spread(runs), "actor_alignment_max_m": actor_alignment(runs),
               "n_runs": len(runs), "n_unacceptable": sum(bool(r.get("unacceptable")) for r in runs)}
    pets = [r["pet"] for r in runs if r.get("pet") is not None]
    if pets:
        summary["pet_median"] = statistics.median(pets)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(runs, args.out / "speed_distance.png", args.title)
    for run in runs:
        print(" | ".join(f"{c}={fmt(run.get(c))}" for c in COLUMNS if c not in ("mrm",)))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
