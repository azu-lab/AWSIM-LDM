#!/usr/bin/env python3

import argparse
import csv
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOCALIZATION_INITIALIZED = 3

PAPER_FIG8_MEDIAN = {10: 7.0, 20: 8.0, 40: 10.5, 80: 16.5, 160: 26.0}
PAPER_FIG9_MEDIAN = {20: 4.0, 40: 4.0, 60: 5.0, 80: 7.0, 100: 9.0, 120: 19.0, 140: 31.0, 160: 57.0}
FIG9_BASELINE_MS = 50.0
FIG9_YLIM_MS = 150.0
FRAME_SERIES_VEHICLES = [120, 140, 160]

SEGMENTS = [
    ("awsim_extract", "AWSIM: extract vehicles", "t_extract_start_us", "t_extract_end_us"),
    ("awsim_json_send", "AWSIM: JSON + socket write", "t_extract_end_us", "t_send_us"),
    ("tcp", "AWSIM -> LDM server (TCP)", "t_send_us", "t_ldm_recv_us"),
    ("kafka_ksqldb", "LDM server -> Kafka -> ksqlDB -> request unit", "t_ldm_recv_us", "t_row_recv_us"),
    ("convert", "Request unit: JSON -> DetectedObjects", "t_row_recv_us", "t_publish_us"),
    ("ros2", "publish -> eval node (ROS 2)", "t_publish_us", "t_eval_recv_us"),
]
SEGMENT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def read_csv(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        rows = []
        for row in csv.DictReader(f):
            if None in row.values():
                continue
            rows.append(row)
        return rows


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def stats(values: list[float], prefix: str = "") -> dict:
    if not values:
        return {f"{prefix}{k}": "" for k in ["median_ms", "p25_ms", "p75_ms", "p95_ms", "min_ms", "max_ms"]}
    return {
        f"{prefix}median_ms": round(statistics.median(values), 3), f"{prefix}p25_ms": round(quantile(values, 0.25), 3),
        f"{prefix}p75_ms": round(quantile(values, 0.75), 3), f"{prefix}p95_ms": round(quantile(values, 0.95), 3),
        f"{prefix}min_ms": round(min(values), 3), f"{prefix}max_ms": round(max(values), 3),
    }


def load_condition(run_dir: pathlib.Path, warmup: int, cycles: int, window: str) -> dict:
    n_vehicles = int(run_dir.name.split("_")[1])
    send = {int(r["seq"]): r for r in read_csv(run_dir / "awsim_send.csv")}
    ldm = {int(r["seq"]): r for r in read_csv(run_dir / "ldm_recv.csv")}
    request = {int(r["seq"]): r for r in read_csv(run_dir / "request_unit.csv")}
    eval_rows = read_csv(run_dir / "eval_recv.csv")
    eval_times = [int(r["t_eval_recv_us"]) for r in eval_rows]
    eval_index = {}
    duplicates = 0
    for i, r in enumerate(eval_rows):
        key = (int(r["stamp_sec"]), int(r["stamp_nanosec"]))
        duplicates += key in eval_index
        eval_index.setdefault(key, i)
    initialized_us = next((int(r["t_recv_us"]) for r in read_csv(run_dir / "autoware_state.csv")
                           if int(r["localization_state"]) == LOCALIZATION_INITIALIZED), None)

    at_n = sorted(s for s, r in send.items() if int(r["n_objects"]) == n_vehicles)
    first_send_us = int(send[min(send)]["t_extract_start_us"]) if send else 0
    reach_n_us = int(send[at_n[0]]["t_extract_start_us"]) if at_n else None
    if window == "later_of_n_and_localization":
        at_n = [s for s in at_n if initialized_us is not None and int(send[s]["t_extract_start_us"]) >= initialized_us]
    selected = at_n[warmup:warmup + cycles]

    latencies, intervals, frame_ms, send_intervals = [], [], [], []
    segments = {name: [] for name, *_ in SEGMENTS}
    ksql_split = {"ldm_to_ksql_ms_res": [], "ksql_to_request_unit_ms_res": []}
    lost = {"ldm": 0, "request_unit": 0, "eval": 0}
    prev_send_us = {s: int(send[s - 1]["t_extract_start_us"]) for s in selected if s - 1 in send}
    for seq in selected:
        s = send[seq]
        frame_ms.append(float(s["frame_time_ms"]))
        if seq in prev_send_us:
            send_intervals.append((int(s["t_extract_start_us"]) - prev_send_us[seq]) / 1000.0)
        if seq not in ldm:
            lost["ldm"] += 1
            continue
        if seq not in request:
            lost["request_unit"] += 1
            continue
        r = request[seq]
        position = eval_index.get((int(r["stamp_sec"]), int(r["stamp_nanosec"])))
        if position is None:
            lost["eval"] += 1
            continue
        times = {
            "t_extract_start_us": int(s["t_extract_start_us"]), "t_extract_end_us": int(s["t_extract_end_us"]),
            "t_send_us": int(s["t_send_us"]), "t_ldm_recv_us": int(ldm[seq]["t_ldm_recv_us"]),
            "t_row_recv_us": int(r["t_row_recv_us"]), "t_publish_us": int(r["t_publish_us"]),
            "t_eval_recv_us": eval_times[position],
        }
        latencies.append((times["t_eval_recv_us"] - times["t_extract_start_us"]) / 1000.0)
        for name, _, start, end in SEGMENTS:
            segments[name].append((times[end] - times[start]) / 1000.0)
        t_ksql_us = int(r["t_ksql_ms"]) * 1000 + 500
        ksql_split["ldm_to_ksql_ms_res"].append((t_ksql_us - times["t_ldm_recv_us"]) / 1000.0)
        ksql_split["ksql_to_request_unit_ms_res"].append((times["t_row_recv_us"] - t_ksql_us) / 1000.0)
        if position > 0:
            intervals.append((eval_times[position] - eval_times[position - 1]) / 1000.0)

    window_start_us = int(send[selected[0]]["t_extract_start_us"]) if selected else None
    window_end_us = int(send[selected[-1]]["t_extract_start_us"]) if selected else None
    return {
        "run_dir": run_dir, "vehicles": n_vehicles, "requested": cycles, "selected": len(selected),
        "latencies": latencies, "intervals": intervals, "frame_ms": frame_ms, "send_intervals": send_intervals,
        "segments": segments, "ksql_split": ksql_split, "lost": lost, "eval_duplicates": duplicates,
        "first_send_us": first_send_us, "reach_n_us": reach_n_us, "initialized_us": initialized_us,
        "window_start_us": window_start_us, "window_end_us": window_end_us,
    }


def seconds_after_first_send(cond: dict, key: str):
    value = cond[key]
    return "" if value is None else round((value - cond["first_send_us"]) / 1e6, 2)


def fig8_row(cond: dict) -> dict:
    paper = PAPER_FIG8_MEDIAN.get(cond["vehicles"])
    row = {"vehicles": cond["vehicles"], "selected": cond["selected"], "measured": len(cond["latencies"]),
           **{f"lost_before_{k}": v for k, v in cond["lost"].items()}, **stats(cond["latencies"])}
    row["paper_median_ms"] = paper if paper is not None else ""
    row["median_minus_paper_ms"] = round(row["median_ms"] - paper, 3) if paper is not None and cond["latencies"] else ""
    row.update(stats(cond["frame_ms"], "frame_"))
    return row


def fig9_row(cond: dict) -> dict:
    paper = PAPER_FIG9_MEDIAN.get(cond["vehicles"])
    intervals = cond["intervals"]
    row = {"vehicles": cond["vehicles"], "intervals": len(intervals), **stats(intervals)}
    row["over_50ms_share"] = round(sum(v > FIG9_BASELINE_MS for v in intervals) / len(intervals), 4) if intervals else ""
    row["paper_median_ms"] = paper if paper is not None else ""
    row["median_minus_paper_ms"] = round(row["median_ms"] - paper, 3) if paper is not None and intervals else ""
    row.update(stats(cond["send_intervals"], "awsim_send_interval_"))
    row.update(stats(cond["frame_ms"], "frame_"))
    return row


def breakdown_rows(cond: dict) -> list[dict]:
    rows = []
    for name, label, _, _ in SEGMENTS:
        values = cond["segments"][name]
        rows.append({"vehicles": cond["vehicles"], "segment": name, "label": label,
                     "median_ms": round(statistics.median(values), 3) if values else "",
                     "mean_ms": round(statistics.fmean(values), 3) if values else "",
                     "p95_ms": round(quantile(values, 0.95), 3) if values else ""})
    for name, values in cond["ksql_split"].items():
        rows.append({"vehicles": cond["vehicles"], "segment": name,
                     "label": "split of kafka_ksqldb by ksqlDB UNIX_TIMESTAMP() (1 ms resolution)",
                     "median_ms": round(statistics.median(values), 3) if values else "",
                     "mean_ms": round(statistics.fmean(values), 3) if values else "",
                     "p95_ms": round(quantile(values, 0.95), 3) if values else ""})
    return rows


def cpu_row(cond: dict) -> dict:
    samples = [r for r in read_csv(cond["run_dir"] / "cpu.csv")
               if cond["window_start_us"] is not None
               and cond["window_start_us"] <= int(r["t_wall_us"]) <= cond["window_end_us"] + 1_000_000]
    row = {"vehicles": cond["vehicles"], "samples": len(samples)}
    if samples:
        for column in samples[0]:
            if column != "t_wall_us":
                row[f"{column}_cpu_percent"] = round(statistics.fmean(float(r[column]) for r in samples), 1)
    return row


def autoware_row(cond: dict) -> dict:
    objects = read_csv(cond["run_dir"] / "autoware_objects.csv")
    row = {"vehicles": cond["vehicles"],
           "reach_n_s": seconds_after_first_send(cond, "reach_n_us"),
           "localization_initialized_s": seconds_after_first_send(cond, "initialized_us"),
           "window_start_s": seconds_after_first_send(cond, "window_start_us"),
           "window_end_s": seconds_after_first_send(cond, "window_end_us"),
           "eval_duplicate_stamps": cond["eval_duplicates"]}
    states = [r for r in read_csv(cond["run_dir"] / "autoware_state.csv")
              if cond["window_start_us"] is not None
              and cond["window_start_us"] <= int(r["t_recv_us"]) <= cond["window_end_us"]]
    row["localization_changes_in_window"] = ";".join(r["localization_state"] for r in states)
    for stage in ("tracking", "prediction"):
        in_window = [int(r["n_objects"]) for r in objects if r["stage"] == stage and cond["window_start_us"] is not None
                     and cond["window_start_us"] <= int(r["t_recv_us"]) <= cond["window_end_us"]]
        row[f"{stage}_messages"] = len(in_window)
        row[f"{stage}_objects_median"] = statistics.median(in_window) if in_window else ""
        row[f"{stage}_objects_min"] = min(in_window) if in_window else ""
    return row


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def box_plot(conditions: list[dict], key: str, vehicles: list[int], paper: dict, path: pathlib.Path, ylabel: str,
             title: str, baseline_ms: float | None = None, ylim_top: float | None = None) -> None:
    selected = [c for v in vehicles for c in conditions if c["vehicles"] == v and c[key]]
    if not selected:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    positions = list(range(1, len(selected) + 1))
    ax.boxplot([c[key] for c in selected], positions=positions, tick_labels=[str(c["vehicles"]) for c in selected],
               patch_artist=True, boxprops={"facecolor": "skyblue"}, medianprops={"color": "red"},
               flierprops={"marker": ".", "markersize": 2, "markerfacecolor": "#52514e", "markeredgecolor": "none"})
    paper_points = [(p, paper[c["vehicles"]]) for p, c in zip(positions, selected) if c["vehicles"] in paper]
    if paper_points:
        ax.plot(*zip(*paper_points), linestyle="none", marker="x", markersize=8, color="#0b0b0b",
                label="paper median (read from figure)")
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    if baseline_ms is not None:
        ax.axhline(baseline_ms, color="#52514e", linestyle="--", linewidth=1)
        ax.annotate(f"{baseline_ms:.0f} ms", (0.55, baseline_ms), fontsize=7, color="#52514e", va="bottom", ha="left")
    if ylim_top is None:
        top = max(max(max(c[key]) for c in selected), max((v for _, v in paper_points), default=0), baseline_ms or 0)
        ax.set_ylim(0, top * 1.15)
    else:
        ax.set_ylim(0, ylim_top)
        for position, c in zip(positions, selected):
            median = statistics.median(c[key])
            if median > ylim_top:
                ax.annotate(f"median\n{median:.0f} ms\n(off scale)", (position, ylim_top * 0.97), fontsize=6.5,
                            ha="center", va="top", color="#0b0b0b")
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.grid(axis="y", linestyle=":", color="#c3c2b7")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def frame_time_series_plot(conditions: list[dict], vehicles: list[int], path: pathlib.Path) -> None:
    selected = [c for v in vehicles for c in conditions if c["vehicles"] == v]
    if not selected:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for c, color in zip(selected, SEGMENT_COLORS):
        rows = read_csv(c["run_dir"] / "awsim_send.csv")
        times = [(int(r["t_extract_start_us"]) - c["first_send_us"]) / 1e6 for r in rows]
        frames = [float(r["frame_time_ms"]) for r in rows]
        seconds = {}
        for t, f in zip(times, frames):
            seconds.setdefault(int(t), []).append(f)
        xs = sorted(seconds)
        ys = [statistics.median(seconds[x]) for x in xs]
        ax.plot(xs, ys, color=color, linewidth=2, label=f"{c['vehicles']} vehicles")
        ax.annotate(f"{c['vehicles']}", (xs[-1], ys[-1]), fontsize=7, color="#0b0b0b", xytext=(3, 0),
                    textcoords="offset points", va="center")
        if c["window_start_us"] is not None:
            for key in ("window_start_us", "window_end_us"):
                ax.axvline((c[key] - c["first_send_us"]) / 1e6, color=color, linewidth=1, linestyle=":")
    ax.set_yscale("log")
    ax.set_xlabel("Time since the first message from AWSIM (s)")
    ax.set_ylabel("AWSIM frame time, 1 s median (ms)")
    ax.set_title("AWSIM frame time over a run (dotted: start and end of the measured cycles)", fontsize=8)
    ax.grid(axis="y", linestyle=":", color="#c3c2b7")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def breakdown_plot(conditions: list[dict], path: pathlib.Path) -> None:
    selected = sorted((c for c in conditions if c["latencies"]), key=lambda c: c["vehicles"])
    if not selected:
        return
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    labels = [str(c["vehicles"]) for c in selected]
    bottoms = [0.0] * len(selected)
    for (name, label, _, _), color in zip(SEGMENTS, SEGMENT_COLORS):
        heights = [statistics.median(c["segments"][name]) for c in selected]
        ax.bar(labels, heights, bottom=bottoms, color=color, label=label, width=0.6, edgecolor="white", linewidth=1)
        bottoms = [b + h for b, h in zip(bottoms, heights)]
    for x, (total, c) in enumerate(zip(bottoms, selected)):
        ax.annotate(f"{statistics.median(c['latencies']):.1f}", (x, total), ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("Median time per segment (ms)")
    ax.set_title("Breakdown of AWSIM -> Autoware time (stacked medians; label = median of total)", fontsize=8)
    ax.grid(axis="y", linestyle=":", color="#c3c2b7")
    ax.set_axisbelow(True)
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def analyze(raw: pathlib.Path, out: pathlib.Path, warmup: int, cycles: int, window: str) -> None:
    run_dirs = sorted(d for d in raw.iterdir() if d.is_dir() and (d / "awsim_send.csv").exists())
    conditions = sorted((load_condition(d, warmup, cycles, window) for d in run_dirs), key=lambda c: c["vehicles"])
    out.mkdir(parents=True, exist_ok=True)
    fig8_vehicles = sorted(PAPER_FIG8_MEDIAN)
    fig9_vehicles = sorted(PAPER_FIG9_MEDIAN)
    write_csv(out / "fig8_summary.csv", [fig8_row(c) for c in conditions])
    write_csv(out / "fig9_summary.csv", [fig9_row(c) for c in conditions if c["vehicles"] in fig9_vehicles])
    write_csv(out / "breakdown.csv", [row for c in conditions for row in breakdown_rows(c)])
    write_csv(out / "cpu_summary.csv", [cpu_row(c) for c in conditions])
    write_csv(out / "autoware_summary.csv", [autoware_row(c) for c in conditions])
    box_plot(conditions, "latencies", fig8_vehicles, PAPER_FIG8_MEDIAN, out / "fig8_latency.png",
             "Execution time (ms)", "Execution time between AWSIM and Autoware through LDM server")
    box_plot(conditions, "intervals", fig9_vehicles, PAPER_FIG9_MEDIAN, out / "fig9_interval.png",
             "Data transmission interval (ms)", "Interval between AWSIM and Autoware through LDM server",
             baseline_ms=FIG9_BASELINE_MS, ylim_top=FIG9_YLIM_MS)
    box_plot(conditions, "intervals", fig9_vehicles, PAPER_FIG9_MEDIAN, out / "fig9_interval_full_range.png",
             "Data transmission interval (ms)", "Interval (full range)", baseline_ms=FIG9_BASELINE_MS)
    frame_time_series_plot(conditions, FRAME_SERIES_VEHICLES, out / "awsim_frame_time_series.png")
    box_plot(conditions, "latencies", [c["vehicles"] for c in conditions], PAPER_FIG8_MEDIAN,
             out / "latency_all_conditions.png", "Execution time (ms)", "Execution time, all conditions")
    box_plot(conditions, "frame_ms", [c["vehicles"] for c in conditions], {}, out / "awsim_frame_time.png",
             "AWSIM frame time (ms)", "AWSIM frame time (Time.unscaledDeltaTime) in the measured cycles")
    breakdown_plot(conditions, out / "fig8_breakdown.png")
    for c in conditions:
        print(fig8_row(c))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--cycles", type=int, default=1000)
    args = parser.parse_args()
    analyze(args.raw, args.out, args.warmup, args.cycles, "later_of_n_and_localization")
    analyze(args.raw, args.out / "a6_window", args.warmup, args.cycles, "a6")


if __name__ == "__main__":
    main()
