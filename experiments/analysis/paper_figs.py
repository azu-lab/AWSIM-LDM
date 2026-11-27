#!/usr/bin/env python3

import argparse
import csv
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import fig56
import fig89
import frame_jump
from paper_values import read_paper_values

COLUMN_WIDTH_IN = 3.5
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#c3c2b7"
LATENCY_BASELINE_MS = 100.0
INTERVAL_BASELINE_MS = 50.0

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

BOX_STYLE = dict(patch_artist=True, widths=0.32, showfliers=True,
                 medianprops={"color": INK, "linewidth": 1.0},
                 whiskerprops={"linewidth": 0.6}, capprops={"linewidth": 0.6},
                 flierprops={"marker": ".", "markersize": 1.5, "markerfacecolor": INK_SECONDARY,
                             "markeredgecolor": "none", "alpha": 0.5})


def style_axes(ax) -> None:
    ax.grid(axis="y", which="major", linestyle=":", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def boxes(ax, data: list[list[float]], positions: list[float], color: str, width: float) -> None:
    parts = ax.boxplot(data, positions=positions, **{**BOX_STYLE, "widths": width})
    for patch in parts["boxes"]:
        patch.set_facecolor(color)
        patch.set_edgecolor(INK)
        patch.set_linewidth(0.6)


def paper_marks(ax, positions: list[float], rows: list[dict], color: str, marker: str, label: str) -> None:
    med = [r["median_ms"] for r in rows]
    low = [r["median_ms"] - r["q1_ms"] for r in rows]
    high = [r["q3_ms"] - r["median_ms"] for r in rows]
    ax.errorbar(positions, med, yerr=[low, high], fmt=marker, markersize=4.5, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.0, ecolor=color, elinewidth=0.8, capsize=0, label=label,
                zorder=4)


def save(fig, out: pathlib.Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def fig_aggregation(fig56_raw: pathlib.Path, paper: dict, out: pathlib.Path) -> list[dict]:
    conditions = [fig56.load_condition(d, 100, 1000) for d in sorted(fig56_raw.iterdir())
                  if (d / "awsim_send.csv").exists()]
    vehicles = [10, 20, 40, 80, 160]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.35))
    rows = []
    for method, color, offset, paper_key, marker in [("category", SERIES[0], -0.19, "fig5", "o"),
                                                     ("object", SERIES[1], 0.19, "fig6", "s")]:
        selected = [next(c for c in conditions if c["method"] == method and c["vehicles"] == v) for v in vehicles]
        positions = [i + offset for i in range(len(vehicles))]
        boxes(ax, [c["latencies"] for c in selected], positions, color, 0.3)
        paper_rows = {r["vehicles"]: r for r in paper[paper_key]["rows"]}
        paper_marks(ax, positions, [paper_rows[v] for v in vehicles], color, marker, "")
        for c in selected:
            rows.append({"figure": paper_key, "vehicles": c["vehicles"],
                         "median_ms": round(statistics.median(c["latencies"]), 3),
                         "paper_median_ms": paper_rows[c["vehicles"]]["median_ms"]})
    ax.axhline(LATENCY_BASELINE_MS, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.annotate("100 ms", (len(vehicles) - 0.55, LATENCY_BASELINE_MS), fontsize=6.5, color=INK_SECONDARY,
                va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 300)
    ax.set_xticks(range(len(vehicles)), [str(v) for v in vehicles])
    ax.set_xlim(-0.6, len(vehicles) - 0.4)
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("AWSIM → LDM server time (ms)")
    style_axes(ax)
    handles = [Patch(facecolor=SERIES[0], edgecolor=INK, linewidth=0.6, label="Method 1 (per category), this work"),
               Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=SERIES[0],
                      label="Method 1, original paper"),
               Patch(facecolor=SERIES[1], edgecolor=INK, linewidth=0.6, label="Method 2 (per object), this work"),
               Line2D([], [], marker="s", linestyle="none", markerfacecolor="white", markeredgecolor=SERIES[1],
                      label="Method 2, original paper")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=2,
              handlelength=1.2, columnspacing=1.0, borderaxespad=0.0)
    save(fig, out, "fig_aggregation")
    return rows


def fig89_conditions(fig89_raw: pathlib.Path) -> list[dict]:
    run_dirs = sorted(d for d in fig89_raw.iterdir() if d.is_dir() and (d / "awsim_send.csv").exists())
    return sorted((fig89.load_condition(d, 100, 1000, "later_of_n_and_localization") for d in run_dirs),
                  key=lambda c: c["vehicles"])


def fig_latency(conditions: list[dict], paper: dict, out: pathlib.Path) -> list[dict]:
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.2))
    positions = [c["vehicles"] for c in conditions]
    boxes(ax, [c["latencies"] for c in conditions], positions, SERIES[0], 9.0)
    paper_rows = paper["fig8"]["rows"]
    paper_marks(ax, [r["vehicles"] for r in paper_rows], paper_rows, INK_SECONDARY, "D", "")
    ax.set_xlim(0, 170)
    ax.set_xticks(positions, [str(p) for p in positions])
    ax.set_ylim(0, 35)
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("AWSIM → Autoware time (ms)")
    style_axes(ax)
    handles = [Patch(facecolor=SERIES[0], edgecolor=INK, linewidth=0.6, label="This work"),
               Line2D([], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=INK_SECONDARY,
                      markersize=4.5, label="Original paper (median, IQR)")]
    ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.2)
    ax.annotate("Not shown: 6 cycles at 100 vehicles (186–193 ms)", (0.99, 0.02), xycoords="axes fraction",
                fontsize=6, color=INK_SECONDARY, ha="right", va="bottom")
    save(fig, out, "fig_latency")
    paper_by_n = {r["vehicles"]: r["median_ms"] for r in paper_rows}
    return [{"figure": "fig8", "vehicles": c["vehicles"], "median_ms": round(statistics.median(c["latencies"]), 3),
             "paper_median_ms": paper_by_n.get(c["vehicles"], "")} for c in conditions]


BREAKDOWN = [
    ("AWSIM → LDM server", ["awsim_extract", "awsim_json_send", "tcp"]),
    ("LDM server → Kafka → ksqlDB → request unit", ["kafka_ksqldb"]),
    ("Request unit: JSON → DetectedObjects", ["convert"]),
    ("ROS 2 publish → evaluation node", ["ros2"]),
]


def fig_breakdown(conditions: list[dict], out: pathlib.Path) -> list[dict]:
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.3))
    labels = [str(c["vehicles"]) for c in conditions]
    x = list(range(len(conditions)))
    bottoms = [0.0] * len(conditions)
    rows = []
    for (label, segments), color in zip(BREAKDOWN, SERIES):
        heights = [statistics.median([sum(vals) for vals in zip(*(c["segments"][s] for s in segments))])
                   for c in conditions]
        ax.bar(x, heights, bottom=bottoms, width=0.62, color=color, edgecolor="white", linewidth=0.8, label=label)
        for c, h in zip(conditions, heights):
            rows.append({"vehicles": c["vehicles"], "segment": label, "median_ms": round(h, 3)})
        bottoms = [b + h for b, h in zip(bottoms, heights)]
    for xi, c, top in zip(x, conditions, bottoms):
        ax.annotate(f"{statistics.median(c['latencies']):.1f}", (xi, top), ha="center", va="bottom", fontsize=6,
                    color=INK, xytext=(0, 1), textcoords="offset points")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 19)
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("Median time per segment (ms)")
    style_axes(ax)
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc="upper left", frameon=False, handlelength=1.0)
    save(fig, out, "fig_breakdown")
    return rows


def fig_interval(conditions: list[dict], paper: dict, out: pathlib.Path, jump_s: dict) -> list[dict]:
    selected = [c for c in conditions if c["vehicles"] >= 20]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.3))
    x = list(range(len(selected)))
    boxes(ax, [c["intervals"] for c in selected], x, SERIES[0], 0.5)
    paper_rows = {r["vehicles"]: r for r in paper["fig9"]["rows"]}
    paper_marks(ax, x, [paper_rows[c["vehicles"]] for c in selected], INK_SECONDARY, "D", "")
    ax.axhline(INTERVAL_BASELINE_MS, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.annotate("50 ms", (-0.45, INTERVAL_BASELINE_MS), fontsize=6.5, color=INK_SECONDARY, va="bottom", ha="left")
    ax.set_yscale("log")
    ax.set_ylim(1, 1000)
    ax.set_xticks(x, [str(c["vehicles"]) for c in selected])
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("Interval between messages (ms)")
    style_axes(ax)
    handles = [Patch(facecolor=SERIES[0], edgecolor=INK, linewidth=0.6, label="This work"),
               Line2D([], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=INK_SECONDARY,
                      markersize=4.5, label="Original paper (median, IQR)")]
    ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.2)
    if 160 in jump_s:
        ax.annotate(f"AWSIM frame time\njumps after {jump_s[160]:.0f} s", (x[-1] - 0.35, 600), fontsize=6,
                    color=INK_SECONDARY, ha="right", va="center")
    save(fig, out, "fig_interval")
    return [{"figure": "fig9", "vehicles": c["vehicles"], "median_ms": round(statistics.median(c["intervals"]), 3),
             "paper_median_ms": paper_rows[c["vehicles"]]["median_ms"]} for c in selected]


FRAME_BIN_S = 5


def binned(series: list[dict], key: str, reducer) -> tuple[list[float], list[float]]:
    bins: dict[int, list[float]] = {}
    for r in series:
        if key in r:
            bins.setdefault(r["t_s"] // FRAME_BIN_S, []).append(r[key])
    xs = sorted(bins)
    return [x * FRAME_BIN_S + FRAME_BIN_S / 2 for x in xs], [reducer(bins[x]) for x in xs]


def binned_sim_per_wall(series: list[dict]) -> tuple[list[float], list[float]]:
    last: dict[int, tuple[float, float]] = {}
    for r in series:
        if "sim_last_s" in r:
            last[r["t_s"] // FRAME_BIN_S] = (r["sim_last_s"], r["wall_last_s"])
    keys = sorted(last)
    xs, ys = [], []
    for prev, cur in zip(keys, keys[1:]):
        (sim0, wall0), (sim1, wall1) = last[prev], last[cur]
        if wall1 > wall0:
            xs.append(cur * FRAME_BIN_S + FRAME_BIN_S / 2)
            ys.append((sim1 - sim0) / (wall1 - wall0))
    return xs, ys


def fig_frame_time(runs: list[tuple[str, pathlib.Path]], out: pathlib.Path) -> dict:
    loaded = [(label, frame_jump.load(path)) for label, path in runs]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH_IN, 3.1), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1.0]})
    jumps = {}
    for (label, run), color in zip(loaded, SERIES):
        s = run["series"]
        ax1.plot(*binned(s, "frame_ms_median", statistics.median), color=color, linewidth=1.1, label=label)
        ax2.plot(*binned_sim_per_wall(s), color=color, linewidth=1.0)
        jumps[label] = frame_jump.jump_time(s)
    ax1.axhline(frame_jump.MAX_DT_S * 1000, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax1.annotate("Unity maximum allowed timestep (333 ms)", (298, frame_jump.MAX_DT_S * 1000 * 1.55), fontsize=6,
                 color=INK_SECONDARY, va="bottom", ha="right")
    ax1.set_yscale("log")
    ax1.set_ylim(2, 1500)
    ax1.set_xlim(0, 300)
    ax1.set_ylabel(f"Frame time,\n{FRAME_BIN_S} s median (ms)")
    ax2.set_ylim(0.7, 1.05)
    ax2.set_ylabel("Sim. time /\nwall time")
    ax2.set_xlabel("Time since the first message from AWSIM (s)")
    for ax in (ax1, ax2):
        style_axes(ax)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, handlelength=1.5, ncol=2,
               columnspacing=1.0, borderaxespad=0.0, fontsize=6)
    save(fig, out, "fig_frame_time")
    return jumps


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig56", type=pathlib.Path, required=True)
    parser.add_argument("--fig89", type=pathlib.Path, required=True)
    parser.add_argument("--frame-runs", nargs="*", default=[],
                        help="LABEL=RUN_DIR of a run drawn in the frame-time figure (put the 160-vehicle run of Fig. 8/9 first)")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paper = read_paper_values()
    write_csv(args.out / "paper_values.csv",
              [{"figure": name, **row} for name, figure in paper.items() for row in figure["rows"]])
    conditions = fig89_conditions(args.fig89)
    rows = fig_aggregation(args.fig56, paper, args.out)
    rows += fig_latency(conditions, paper, args.out)
    write_csv(args.out / "breakdown_merged.csv", fig_breakdown(conditions, args.out))
    frame_runs = [tuple(item.split("=", 1)) for item in args.frame_runs]
    jumps = fig_frame_time([(label, pathlib.Path(path)) for label, path in frame_runs], args.out) if frame_runs else {}
    fig9_jump = jumps.get(frame_runs[0][0]) if frame_runs else None
    rows += fig_interval(conditions, paper, args.out, {160: fig9_jump} if fig9_jump is not None else {})
    write_csv(args.out / "medians_vs_paper.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
