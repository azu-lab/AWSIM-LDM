#!/usr/bin/env python3

import argparse
import collections
import csv
import json
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIXED_DT_S = 0.01
MAX_DT_S = 1.0 / 3.0
E_CORE_FIRST = 16
STOPPED_SPEED = 0.1
JUMP_FRAME_MS = 100.0
JUMP_HOLD_S = 30
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def read_csv(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [r for r in csv.DictReader(f) if None not in r.values()]


def label_of(run_dir: pathlib.Path) -> str:
    conditions = run_dir / "conditions.json"
    if conditions.exists() and "label" in json.loads(conditions.read_text()):
        return json.loads(conditions.read_text())["label"]
    return f"{run_dir.parent.name}/{run_dir.name}"


def load(run_dir: pathlib.Path) -> dict:
    send = read_csv(run_dir / "awsim_send.csv")
    t0_us = int(send[0]["t_extract_start_us"])
    per_s = collections.defaultdict(lambda: collections.defaultdict(list))
    prev_sim = None
    for r in send:
        t = (int(r["t_extract_start_us"]) - t0_us) / 1e6
        sim = int(r["sim_sec"]) + int(r["sim_nanosec"]) / 1e9
        b = per_s[int(t)]
        b["frame_ms"].append(float(r["frame_time_ms"]))
        b["n_objects"].append(int(r["n_objects"]))
        b["wall"].append(t)
        b["sim"].append(sim)
        if prev_sim is not None:
            b["fixed_steps"].append((sim - prev_sim) / FIXED_DT_S)
        prev_sim = sim

    main_rows = read_csv(run_dir / "awsim_main_thread.csv")
    prev = None
    for r in main_rows:
        t = (int(r["t_wall_us"]) - t0_us) / 1e6
        if t < 0:
            prev = r
            continue
        b = per_s[int(t)]
        b["main_on_e_core"].append(int(r["processor"]) >= E_CORE_FIRST)
        if prev is not None:
            dt = (int(r["t_wall_us"]) - int(prev["t_wall_us"])) / 1e6
            b["main_cpu_percent"].append((int(r["cpu_ticks"]) - int(prev["cpu_ticks"])) / 100.0 / dt * 100.0)
            b["nonvoluntary_per_s"].append((int(r["nonvoluntary_ctxt"]) - int(prev["nonvoluntary_ctxt"])) / dt)
        prev = r

    for r in read_csv(run_dir / "cpu.csv"):
        t = (int(r["t_wall_us"]) - t0_us) / 1e6
        if t >= 0:
            per_s[int(t)]["awsim_cpu"].append(float(r["awsim"]))
            per_s[int(t)]["autoware_cpu"].append(float(r.get("autoware") or 0.0))
            per_s[int(t)]["total_cpu"].append(float(r["total"]))

    snapshots = collections.defaultdict(list)
    for r in read_csv(run_dir / "ldm_snapshots.csv"):
        snapshots[int(r["t_wall_us"])].append(float(r["speed"]))
    for t_us, speeds in snapshots.items():
        t = (t_us - t0_us) / 1e6
        if t >= 0:
            b = per_s[int(t)]
            b["stopped"].append(sum(s < STOPPED_SPEED for s in speeds))
            b["mean_speed"].append(statistics.fmean(speeds))

    pairs = []
    for k in range(1, len(send) - 1):
        steps = ((int(send[k]["sim_sec"]) + int(send[k]["sim_nanosec"]) / 1e9)
                 - (int(send[k - 1]["sim_sec"]) + int(send[k - 1]["sim_nanosec"]) / 1e9)) / FIXED_DT_S
        pairs.append(((int(send[k]["t_extract_start_us"]) - t0_us) / 1e6, steps, float(send[k + 1]["frame_time_ms"])))

    series = []
    for second in sorted(per_s):
        b = per_s[second]
        row = {"t_s": second}
        if b["frame_ms"]:
            row["frame_ms_median"] = round(statistics.median(b["frame_ms"]), 2)
            row["frames"] = len(b["frame_ms"])
            row["n_objects"] = max(b["n_objects"])
        if b["sim"]:
            row["sim_last_s"] = round(b["sim"][-1], 4)
            row["wall_last_s"] = round(b["wall"][-1], 4)
        if len(b["sim"]) >= 2 and b["wall"][-1] > b["wall"][0]:
            row["sim_per_wall"] = round((b["sim"][-1] - b["sim"][0]) / (b["wall"][-1] - b["wall"][0]), 3)
        if b["fixed_steps"]:
            row["fixed_steps_median"] = round(statistics.median(b["fixed_steps"]), 1)
            row["capped_share"] = round(sum(s >= MAX_DT_S / FIXED_DT_S - 0.5 for s in b["fixed_steps"])
                                        / len(b["fixed_steps"]), 3)
        for key in ("main_cpu_percent", "nonvoluntary_per_s", "awsim_cpu", "autoware_cpu", "total_cpu",
                    "stopped", "mean_speed"):
            if b[key]:
                row[key] = round(statistics.fmean(b[key]), 2)
        if b["main_on_e_core"]:
            row["main_e_core_share"] = round(sum(b["main_on_e_core"]) / len(b["main_on_e_core"]), 3)
        series.append(row)
    return {"run_dir": run_dir, "label": label_of(run_dir), "series": series, "pairs": pairs}


def fixed_step_cost(pairs: list[tuple], t_from: float, t_to: float) -> tuple[float, float] | None:
    xs, ys = [], []
    for t, steps, frame_ms in pairs:
        if t_from <= t < t_to and steps < MAX_DT_S / FIXED_DT_S - 0.5:
            xs.append(steps)
            ys.append(frame_ms)
    if len(xs) < 50 or max(xs) - min(xs) < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return slope, my - slope * mx


def capped_step_cost(pairs: list[tuple], t_from: float, t_to: float, c_rest: float) -> float | None:
    frames = [frame_ms for t, steps, frame_ms in pairs if t_from <= t < t_to and steps >= MAX_DT_S / FIXED_DT_S - 0.5]
    if len(frames) < 20:
        return None
    return (statistics.median(frames) - c_rest) / (MAX_DT_S / FIXED_DT_S)


def jump_time(series: list[dict]) -> int | None:
    seconds = sorted(r["t_s"] for r in series if "frame_ms_median" in r)
    frames = {r["t_s"]: r["frame_ms_median"] for r in series if "frame_ms_median" in r}
    starts = [t for t in seconds if t + JUMP_HOLD_S <= seconds[-1] + 1]
    above = [statistics.median([frames[t + k] for k in range(JUMP_HOLD_S) if t + k in frames]) > JUMP_FRAME_MS
             for t in starts]
    if not above or not above[-1]:
        return None
    last_below = max((i for i, a in enumerate(above) if not a), default=-1)
    return next(t for t in seconds if t >= starts[last_below + 1] and frames[t] > JUMP_FRAME_MS)


def mean_of(series: list[dict], key: str, t_from: float, t_to: float):
    values = [r[key] for r in series if key in r and t_from <= r["t_s"] < t_to]
    return round(statistics.fmean(values), 3) if values else ""


def summary_row(run: dict) -> dict:
    s = run["series"]
    jump = jump_time(s)
    end = max(r["t_s"] for r in s)
    n_max = max(r.get("n_objects", 0) for r in s)
    reach = next((r["t_s"] for r in s if r.get("n_objects", 0) >= n_max), None)
    row = {"label": run["label"], "run_dir": str(run["run_dir"]), "duration_s": end, "reach_n_s": reach,
           "jump_s": jump if jump is not None else ""}
    before = (reach or 0, jump if jump is not None else end)
    after = (jump, end) if jump is not None else None
    for key in ("frame_ms_median", "sim_per_wall", "fixed_steps_median", "capped_share", "main_cpu_percent",
                "main_e_core_share", "nonvoluntary_per_s", "awsim_cpu", "autoware_cpu", "total_cpu", "stopped",
                "mean_speed"):
        row[f"{key}_before"] = mean_of(s, key, *before)
        row[f"{key}_after"] = mean_of(s, key, *after) if after else ""
    fit = fixed_step_cost(run["pairs"], *before)
    row["c_fixed_ms_before"] = round(fit[0], 2) if fit else ""
    row["c_rest_ms_before"] = round(fit[1], 2) if fit else ""
    capped = capped_step_cost(run["pairs"], *after, fit[1]) if fit and after else None
    row["c_fixed_ms_after"] = round(capped, 2) if capped is not None else ""
    return row


def cost_windows(run: dict, width: float = 10.0) -> list[dict]:
    end = max(t for t, _, _ in run["pairs"])
    jump = jump_time(run["series"])
    n_max = max(r.get("n_objects", 0) for r in run["series"])
    reach = next((r["t_s"] for r in run["series"] if r.get("n_objects", 0) >= n_max), 0)
    before_fit = fixed_step_cost(run["pairs"], reach, jump if jump is not None else end)
    rows = []
    t = 0.0
    while t < end:
        fit = fixed_step_cost(run["pairs"], t, t + width)
        capped = capped_step_cost(run["pairs"], t, t + width, before_fit[1]) if before_fit else None
        stopped = mean_of(run["series"], "stopped", t, t + width)
        rows.append({"label": run["label"], "t_from_s": t, "c_fixed_ms_fit": round(fit[0], 2) if fit else "",
                     "c_rest_ms_fit": round(fit[1], 2) if fit else "",
                     "c_fixed_ms_capped": round(capped, 2) if capped is not None else "",
                     "frame_ms_median": mean_of(run["series"], "frame_ms_median", t, t + width),
                     "stopped": stopped})
        t += width
    return rows


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(runs: list[dict], path: pathlib.Path) -> None:
    panels = [("frame_ms_median", "Frame time,\n1 s median (ms)", True),
              ("sim_per_wall", "Sim time /\nwall time", False),
              ("main_cpu_percent", "Main thread\nCPU (%)", False),
              ("main_e_core_share", "Main thread on\nE-cores (share)", False),
              ("stopped", "Stopped NPC\nvehicles", False)]
    panels = [p for p in panels if any(p[0] in r for run in runs for r in run["series"])]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 1.55 * len(panels) + 0.6), sharex=True)
    for ax, (key, ylabel, log) in zip(axes, panels):
        for run, color in zip(runs, COLORS):
            xs = [r["t_s"] for r in run["series"] if key in r]
            ys = [r[key] for r in run["series"] if key in r]
            if xs:
                ax.plot(xs, ys, color=color, linewidth=1.5, label=run["label"])
        if log:
            ax.set_yscale("log")
            ax.axhline(MAX_DT_S * 1000, color="#52514e", linestyle="--", linewidth=1)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(axis="y", linestyle=":", color="#c3c2b7")
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    axes[-1].set_xlabel("Time since the first message from AWSIM (s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=pathlib.Path, nargs="+")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    runs = [load(d) for d in args.runs]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "time_series.csv", [{"label": run["label"], **r} for run in runs for r in run["series"]])
    rows = [summary_row(run) for run in runs]
    write_csv(args.out / "summary.csv", rows)
    write_csv(args.out / "fixed_step_cost.csv", [row for run in runs for row in cost_windows(run)])
    for row in rows:
        print(json.dumps(row))
    plot(runs, args.out / "frame_jump.png")


if __name__ == "__main__":
    main()
