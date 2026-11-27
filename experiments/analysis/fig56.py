#!/usr/bin/env python3

import argparse
import collections
import csv
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_condition(run_dir: pathlib.Path, warmup: int, cycles: int) -> dict:
    method, n_text = run_dir.name.split("_")
    n_vehicles = int(n_text)
    start_us = {}
    frame_ms = {}
    cycle_size = {}
    with (run_dir / "awsim_send.csv").open() as f:
        for row in csv.DictReader(f):
            if int(row["cycle_size"]) * int(row["n_objects"]) != n_vehicles:
                continue
            seq = int(row["seq"])
            start_us[seq] = int(row["t_extract_start_us"])
            frame_ms[seq] = float(row["frame_time_ms"])
            cycle_size[seq] = int(row["cycle_size"])
    received = collections.defaultdict(list)
    with (run_dir / "ldm_recv.csv").open() as f:
        for row in csv.DictReader(f):
            received[int(row["seq"])].append(int(row["t_ldm_recv_us"]))
    seqs = sorted(start_us)[warmup:warmup + cycles]
    latencies = []
    incomplete = 0
    for seq in seqs:
        parts = received.get(seq, [])
        if len(parts) < cycle_size[seq]:
            incomplete += 1
            continue
        latencies.append((max(parts) - start_us[seq]) / 1000.0)
    return {
        "method": method, "vehicles": n_vehicles, "latencies": latencies, "incomplete": incomplete,
        "frame_ms": [frame_ms[s] for s in seqs], "requested": cycles, "available": len(seqs),
    }


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarize(cond: dict) -> dict:
    lat = cond["latencies"]
    return {
        "method": cond["method"], "vehicles": cond["vehicles"], "cycles": len(lat), "incomplete": cond["incomplete"],
        "median_ms": round(statistics.median(lat), 3), "p25_ms": round(quantile(lat, 0.25), 3),
        "p75_ms": round(quantile(lat, 0.75), 3), "p95_ms": round(quantile(lat, 0.95), 3),
        "min_ms": round(min(lat), 3), "max_ms": round(max(lat), 3),
        "frame_median_ms": round(statistics.median(cond["frame_ms"]), 2),
    }


def plot(conditions: list[dict], method: str, path: pathlib.Path, title: str) -> None:
    selected = sorted((c for c in conditions if c["method"] == method), key=lambda c: c["vehicles"])
    if not selected:
        return
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.boxplot([c["latencies"] for c in selected], tick_labels=[str(c["vehicles"]) for c in selected],
               showfliers=False, patch_artist=True, boxprops={"facecolor": "skyblue"},
               medianprops={"color": "red"})
    ax.set_xlabel("Number of Vehicles")
    ax.set_ylabel("Execution time (ms)")
    ax.set_title(title, fontsize=9)
    ax.grid(axis="y", linestyle=":")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--cycles", type=int, default=1000)
    args = parser.parse_args()

    conditions = [load_condition(d, args.warmup, args.cycles)
                  for d in sorted(args.raw.iterdir()) if (d / "awsim_send.csv").exists()]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [summarize(c) for c in conditions if c["latencies"]]
    with (args.out / "fig56_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    plot(conditions, "category", args.out / "fig5_category.png", "Aggregating data by category (method 1)")
    plot(conditions, "object", args.out / "fig6_object.png", "Aggregating data by each object (method 2)")


if __name__ == "__main__":
    main()
