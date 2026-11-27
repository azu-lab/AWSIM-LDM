#!/usr/bin/env python3

import argparse
import csv
import json
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_figs as ef
import eval_metrics as em
from matplotlib.patches import Patch
from paper_figs import BOX_STYLE, COLUMN_WIDTH_IN, INK, INK_SECONDARY, save, style_axes

WS = pathlib.Path(__file__).resolve().parents[2]
PAPER_VALUES = WS / "experiments/results/20261020_reproduction/paper_values.csv"
REPRO_SUMMARY = WS / "experiments/results/20261019_235618_fig89/fig8_summary.csv"
REPRO_BREAKDOWN = WS / "experiments/results/20261020_reproduction/breakdown_merged.csv"
REPRO_FIG9 = WS / "experiments/results/20261019_235618_fig89/fig9_summary.csv"
RQ_METHODS = ["direct", "passthrough", "wifi", "nr"]
REQUIREMENT_MS = 100.0
PERIOD_MS = 100.0
GAP_MS = 150.0
RAGE_FIG9_CRITERION_MS = 50.0
REPRO_SEGMENTS = {"awsim_to_ldm": "AWSIM → LDM server",
                  "ldm_to_relay": "LDM server → Kafka → ksqlDB → request unit",
                  "relay_processing": "Request unit: JSON → DetectedObjects",
                  "ros2": "ROS 2 publish → evaluation node"}


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"median": None, "p25": None, "p75": None, "p99": None, "n": 0}
    return {"median": round(statistics.median(values), 3), "p25": round(em.quantile(values, 0.25), 3),
            "p75": round(em.quantile(values, 0.75), 3), "p99": round(em.quantile(values, 0.99), 3), "n": len(values)}


def collect(raw: list[pathlib.Path], groups: str | list[str] | None, warmup: int,
            vehicles: list[int] | None = None, methods: list[str] | None = None) -> list[dict]:
    prefixes = (groups,) if isinstance(groups, str) else tuple(groups or ())
    dirs = [d for d in ef.run_dirs(raw, "awsim_send.csv") if ef.measured_run(d)
            and (not prefixes or any(part.startswith(prefixes) for part in d.parts))]
    runs = [em.eval1_run(d, warmup) for d in dirs]
    return [r for r in runs if r["selected"] and r["delay_ms"] == 0
            and (vehicles is None or r["vehicles"] in vehicles) and (methods is None or r["method"] in methods)]


def pooled_conditions(runs: list[dict]) -> dict:
    out = {}
    for r in runs:
        c = out.setdefault((r["method"], r["vehicles"]), {"runs": 0, "latency": [], "interval": [], "delivered": 0,
                                                         "decided": 0, "segments": {k: [] for k, _ in em.EVAL1_SEGMENTS},
                                                         "overhead": [], "framework": [], "air_extension": [],
                                                         "ratio_min": [], "lag_onset": []})
        c["runs"] += 1
        c["latency"] += r["_latencies"]
        c["framework"] += r.get("_framework") or []
        c["air_extension"] += r.get("_air_extension") or []
        c["ratio_min"].append(r.get("sim_wall_ratio_min"))
        c["lag_onset"].append(r.get("sim_lag_onset_s"))
        c["interval"] += r["_intervals"]
        c["delivered"] += r["status"]["delivered"]
        c["decided"] += sum(r["status"][k] for k in ("delivered", "lost", "late", "missing"))
        for k in c["segments"]:
            c["segments"][k] += r["_segments"][k]
        c["overhead"] += [a + b for a, b in zip(r["_segments"]["relay_processing"], r["_segments"]["coupling"])]
    return out


def overhead_table(conditions: dict) -> list[dict]:
    rows = []
    vehicles = sorted({n for _, n in conditions})
    for n in vehicles:
        base = {m: conditions.get((m, n)) for m in ("direct", "passthrough")}
        medians = {m: statistics.median(c["latency"]) if c and c["latency"] else None for m, c in base.items()}
        for method in ef.METHODS:
            c = conditions.get((method, n))
            if not c:
                continue
            total = quantiles(c["latency"])
            row = {"vehicles": n, "method": method, "runs": c["runs"], "messages": total["n"],
                   "latency_median_ms": total["median"], "latency_p25_ms": total["p25"],
                   "latency_p75_ms": total["p75"], "latency_p99_ms": total["p99"],
                   "interval_median_ms": quantiles(c["interval"])["median"],
                   "delivery_ratio": round(c["delivered"] / c["decided"], 4) if c["decided"] else None}
            for k, _ in em.EVAL1_SEGMENTS:
                row[f"{k}_median_ms"] = quantiles(c["segments"][k])["median"]
            row["overhead_median_ms"] = quantiles(c["overhead"])["median"]
            row["overhead_p99_ms"] = quantiles(c["overhead"])["p99"]
            for ref in ("direct", "passthrough"):
                row[f"minus_{ref}_ms"] = None if medians[ref] is None or total["median"] is None \
                    else round(total["median"] - medians[ref], 3)
            rows.append(row)
    return rows


def read_csv(path: pathlib.Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def base_paper_table(conditions: dict) -> list[dict]:
    paper = {int(r["vehicles"]): r for r in read_csv(PAPER_VALUES) if r["figure"] == "fig8"}
    repro = {int(r["vehicles"]): r for r in read_csv(REPRO_SUMMARY)}
    repro_seg = {}
    for r in read_csv(REPRO_BREAKDOWN):
        repro_seg[(int(r["vehicles"]), r["segment"])] = float(r["median_ms"])
    rows = []
    for (method, n), c in sorted(conditions.items(), key=lambda kv: kv[0][1]):
        if method != "direct":
            continue
        total = quantiles(c["latency"])
        row = {"vehicles": n, "paper_median_ms": paper.get(n, {}).get("median_ms"),
               "paper_p25_ms": paper.get(n, {}).get("q1_ms"), "paper_p75_ms": paper.get(n, {}).get("q3_ms"),
               "repro_median_ms": repro.get(n, {}).get("median_ms"), "repro_p25_ms": repro.get(n, {}).get("p25_ms"),
               "repro_p75_ms": repro.get(n, {}).get("p75_ms"),
               "repro_interval_median_ms": repro.get(n, {}).get("frame_median_ms"),
               "direct_median_ms": total["median"], "direct_p25_ms": total["p25"], "direct_p75_ms": total["p75"],
               "direct_interval_median_ms": quantiles(c["interval"])["median"]}
        for k, name in REPRO_SEGMENTS.items():
            row[f"repro_{k}_ms"] = repro_seg.get((n, name))
            row[f"direct_{k}_ms"] = quantiles(c["segments"][k])["median"]
        rows.append(row)
    return rows


def fig_latency_vs_paper(conditions: dict, compare: list[dict], out: pathlib.Path) -> None:
    vehicles = sorted({n for _, n in conditions})
    methods = [m for m in ef.METHODS if any(k[0] == m for k in conditions)]
    series = len(methods) + 2
    width = 0.8 / series
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.5))

    def point(i: int, gi: int, med, lo, hi, **style) -> None:
        x = gi + (i - (series - 1) / 2) * width
        ax.errorbar(x, med, yerr=[[med - lo], [hi - med]], capsize=1.5, elinewidth=0.7, linestyle="none",
                    markersize=3.5, markeredgewidth=0.6, **style)

    ref = {int(r["vehicles"]): r for r in compare}
    for gi, n in enumerate(vehicles):
        r = ref.get(n)
        if r and r["paper_median_ms"]:
            point(0, gi, float(r["paper_median_ms"]), float(r["paper_p25_ms"]), float(r["paper_p75_ms"]),
                  marker="o", color=INK_SECONDARY, markerfacecolor="white")
        if r and r["repro_median_ms"]:
            point(1, gi, float(r["repro_median_ms"]), float(r["repro_p25_ms"]), float(r["repro_p75_ms"]),
                  marker="s", color=INK, markerfacecolor="white")
        for mi, m in enumerate(methods):
            c = conditions.get((m, n))
            if c and c["latency"]:
                q = quantiles(c["latency"])
                point(mi + 2, gi, q["median"], q["p25"], q["p75"], marker=ef.METHOD_MARKER[m],
                      color=ef.METHOD_COLOR[m], markeredgecolor=INK)
    ax.set_xticks(range(len(vehicles)), [str(v) for v in vehicles])
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("AWSIM → Autoware (ms)")
    style_axes(ax)
    handles = [Line2D([], [], marker="o", color=INK_SECONDARY, markerfacecolor="white", linestyle="none",
                      label="Paper (every frame)"),
               Line2D([], [], marker="s", color=INK, markerfacecolor="white", linestyle="none",
                      label="Reproduction (every frame)")]
    handles += [Line2D([], [], marker=ef.METHOD_MARKER[m], color=ef.METHOD_COLOR[m], markeredgecolor=INK,
                       linestyle="none", label=f"{ef.METHOD_LABEL[m]} (10 Hz)") for m in methods]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=5.5, ncol=2, handlelength=1.0,
              columnspacing=0.8)
    save(fig, out, "fig_eval1_vs_paper")


def realtime_table(runs: list[dict]) -> list[dict]:
    rows = []
    for r in sorted(runs, key=lambda r: (r["vehicles"], ef.METHODS.index(r["method"]), r["run_dir"])):
        s = ef.run_summary(r["run_dir"])
        m = s.get("metrics") or {}
        result_path = pathlib.Path(r["run_dir"]) / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        lag = r["ns3_lag"] or {}
        rows.append({"run": r["run_dir"], "method": r["method"], "vehicles": r["vehicles"],
                     "awsim_seed": result.get("awsim_seed"), "rng_run": s.get("rng_run"),
                     "valid": s.get("valid"), "invalid_reasons": ";".join(s.get("invalid_reasons") or []),
                     "n_reached_after_init_s": None if not result.get("n_reached_wall_s")
                     or not result.get("localization_initialized_wall_s")
                     else round(result["n_reached_wall_s"] - result["localization_initialized_wall_s"], 1),
                     "measure_s": None if not m.get("measure_wall_s") else round(m["measure_wall_s"][1]
                                                                              - m["measure_wall_s"][0], 1),
                     "cycles_measured": result.get("measure_cycles_done"),
                     "sim_wall_ratio_min": r["sim_wall_ratio_min"], "sim_lag_onset_s": r["sim_lag_onset_s"],
                     "sim_wall_ratio_mean": round(statistics.mean(p[1] for p in r["_ratio_series"]), 4)
                     if r["_ratio_series"] else None,
                     "latency_median_ms": r["latency_ms"].get("median"), "interval_median_ms":
                     r["interval_ms"].get("median"), "delivery_ratio": r["delivery_ratio"],
                     "ns3_lag_max_ms": None if lag.get("max_us") is None else lag["max_us"] / 1000.0,
                     "ns3_lag_over_1ms_ratio": lag.get("over_1ms_ratio"),
                     **{f"cpu_{k}_mean": ((m.get("cpu_window") or {}).get(k) or {}).get("mean")
                        for k in ef.CPU_COLUMNS},
                     "gpu_mean": ((m.get("gpu_window") or {}).get("gpu") or {}).get("mean"),
                     "run_total_s": (s.get("durations_s") or {}).get("run_total")})
    return rows


def _r(value, digits: int = 3):
    return None if value is None else round(value, digits)


def rq1_row(c: dict) -> dict:
    fw, total = c["framework"], c["latency"]
    q, t = quantiles(fw), quantiles(total)
    return {"runs": c["runs"], "messages": t["n"],
            "framework_median_ms": q["median"], "framework_p25_ms": q["p25"], "framework_p75_ms": q["p75"],
            "framework_p99_ms": q["p99"], "framework_max_ms": _r(max(fw)) if fw else None,
            "framework_over_requirement": sum(v > REQUIREMENT_MS for v in fw) if fw else None,
            "total_median_ms": t["median"], "total_p25_ms": t["p25"], "total_p75_ms": t["p75"],
            "total_p99_ms": t["p99"], "total_max_ms": _r(max(total)) if total else None,
            "air_median_ms": quantiles(c["segments"]["air"])["median"],
            "air_extension_median_ms": quantiles(c["air_extension"])["median"],
            "coupling_median_ms": quantiles(c["segments"]["coupling"])["median"]}


def keep_mark(median: float | None, keep_max_ms: float, lost_min_ms: float) -> str | None:
    if median is None:
        return None
    if median <= keep_max_ms:
        return "yes"
    return "no" if median >= lost_min_ms else "undecided"


def rq2_row(c: dict, keep_max_ms: float, lost_min_ms: float) -> dict:
    iv = c["interval"]
    q = quantiles(iv)
    ratios = [v for v in c["ratio_min"] if v is not None]
    return {"runs": c["runs"], "intervals": q["n"], "interval_median_ms": q["median"], "interval_p25_ms": q["p25"],
            "interval_p75_ms": q["p75"],
            "gap_over_150ms_ratio": round(sum(v > GAP_MS for v in iv) / len(iv), 4) if iv else None,
            "delivery_ratio": round(c["delivered"] / c["decided"], 4) if c["decided"] else None,
            "sim_wall_ratio_min": min(ratios) if ratios else None,
            "sim_wall_ratio_min_runs": ";".join(str(v) for v in c["ratio_min"]),
            "sim_lag_onset_s_runs": ";".join("none" if v is None else str(v) for v in c["lag_onset"]),
            "kept_period": keep_mark(q["median"], keep_max_ms, lost_min_ms)}


def rq_tables(conditions: dict, keep_max_ms: float, lost_min_ms: float) -> tuple[list[dict], list[dict]]:
    rq1, rq2 = [], []
    for n in sorted({n for _, n in conditions}):
        ref = {m: conditions.get((m, n)) for m in ("direct", "passthrough")}
        ref_median = {m: quantiles(c["framework"])["median"] if c else None for m, c in ref.items()}
        for method in ef.METHODS:
            c = conditions.get((method, n))
            if not c:
                continue
            row = {"vehicles": n, "method": method, **rq1_row(c)}
            for m, med in ref_median.items():
                row[f"framework_minus_{m}_ms"] = None if med is None or row["framework_median_ms"] is None \
                    else round(row["framework_median_ms"] - med, 3)
            rq1.append(row)
            rq2.append({"vehicles": n, "method": method, **rq2_row(c, keep_max_ms, lost_min_ms)})
    return rq1, rq2


def rq_run_rows(runs: list[dict], keep_max_ms: float, lost_min_ms: float) -> list[dict]:
    rows = []
    for r in sorted(runs, key=lambda r: (r["vehicles"], ef.METHODS.index(r["method"]), r["run_dir"])):
        c = pooled_conditions([r])[(r["method"], r["vehicles"])]
        rows.append({"run": r["run_dir"], "method": r["method"], "vehicles": r["vehicles"],
                     "awsim_seed": ef.run_awsim_seed(r["run_dir"]), "rng_run": ef.run_summary(r["run_dir"]).get("rng_run"),
                     **rq1_row(c), **{k: v for k, v in rq2_row(c, keep_max_ms, lost_min_ms).items() if k != "runs"}})
    return rows


def rage_table(conditions: dict) -> list[dict]:
    paper8 = {int(r["vehicles"]): r for r in read_csv(PAPER_VALUES) if r["figure"] == "fig8"}
    paper9 = {int(r["vehicles"]): r for r in read_csv(PAPER_VALUES) if r["figure"] == "fig9"}
    repro8 = {int(r["vehicles"]): r for r in read_csv(REPRO_SUMMARY)}
    repro9 = {int(r["vehicles"]): r for r in read_csv(REPRO_FIG9)}
    rows = []
    for (method, n), c in sorted(conditions.items(), key=lambda kv: kv[0][1]):
        if method != "direct":
            continue
        fw, iv = quantiles(c["framework"]), quantiles(c["interval"])
        p8, p9, r8, r9 = paper8.get(n, {}), paper9.get(n, {}), repro8.get(n, {}), repro9.get(n, {})
        rows.append({"vehicles": n,
                     "rage_fig8_median_ms": p8.get("median_ms"), "rage_fig8_q1_ms": p8.get("q1_ms"),
                     "rage_fig8_q3_ms": p8.get("q3_ms"),
                     "repro_fig8_median_ms": r8.get("median_ms"), "repro_fig8_p25_ms": r8.get("p25_ms"),
                     "repro_fig8_p75_ms": r8.get("p75_ms"),
                     "direct_framework_median_ms": fw["median"], "direct_framework_p25_ms": fw["p25"],
                     "direct_framework_p75_ms": fw["p75"],
                     "rage_fig9_median_ms": p9.get("median_ms"), "rage_fig9_q1_ms": p9.get("q1_ms"),
                     "rage_fig9_q3_ms": p9.get("q3_ms"),
                     "repro_fig9_median_ms": r9.get("median_ms"), "repro_fig9_p25_ms": r9.get("p25_ms"),
                     "repro_fig9_p75_ms": r9.get("p75_ms"), "repro_fig9_over_50ms_share": r9.get("over_50ms_share"),
                     "direct_interval_median_ms": iv["median"], "direct_interval_p25_ms": iv["p25"],
                     "direct_interval_p75_ms": iv["p75"],
                     "direct_gap_over_150ms_ratio": round(sum(v > GAP_MS for v in c["interval"]) / len(c["interval"]), 4)
                     if c["interval"] else None})
    return rows


def _boxes(ax, conditions: dict, key: str, vehicles: list[int], methods: list[str]) -> None:
    width = 0.8 / len(methods)
    for mi, method in enumerate(methods):
        data, positions = [], []
        for gi, n in enumerate(vehicles):
            c = conditions.get((method, n))
            if c and c[key]:
                data.append(c[key])
                positions.append(gi + (mi - (len(methods) - 1) / 2) * width)
        if not data:
            continue
        parts = ax.boxplot(data, positions=positions, **{**BOX_STYLE, "widths": width * 0.8})
        for patch in parts["boxes"]:
            patch.set_facecolor(ef.METHOD_COLOR[method])
            patch.set_edgecolor(INK)
            patch.set_linewidth(0.6)
    ax.set_xticks(range(len(vehicles)), [str(v) for v in vehicles])
    ax.set_xlim(-0.5, len(vehicles) - 0.5)
    ax.set_xlabel("Number of vehicles")
    ax.set_yscale("log")
    style_axes(ax)


def _box_legend(ax, methods: list[str], line_label: str) -> None:
    handles = [Patch(facecolor=ef.METHOD_COLOR[m], edgecolor=INK, linewidth=0.6, label=ef.METHOD_LABEL[m])
               for m in methods]
    handles.append(Line2D([], [], color=INK_SECONDARY, linestyle="--", linewidth=0.8, label=line_label))
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=3, handlelength=1.2, fontsize=6,
              columnspacing=0.8)


def fig_rq1_framework(conditions: dict, out: pathlib.Path) -> None:
    vehicles = sorted({n for _, n in conditions})
    methods = [m for m in ef.METHODS if any(k[0] == m for k in conditions)]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.3))
    _boxes(ax, conditions, "framework", vehicles, methods)
    ax.axhline(REQUIREMENT_MS, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.set_ylim(top=REQUIREMENT_MS * 4)
    ax.set_ylabel("Processing time (ms)")
    _box_legend(ax, methods, "Requirement (100 ms)")
    save(fig, out, "fig_rq1_framework")


RQ1_BREAKDOWN = [
    ("AWSIM → LDM server", "awsim_to_ldm", ef.SEGMENT_COLORS[0], None),
    ("LDM server → request unit", "ldm_to_relay", ef.SEGMENT_COLORS[1], None),
    ("Relay processing / conversion", "relay_processing", ef.SEGMENT_COLORS[2], None),
    ("ns-3 coupling (signals + lag)", "coupling", ef.SEGMENT_COLORS[3], None),
    ("Radio delay overlapped with conversion", "air_overlap", ef.SEGMENT_COLORS[4], "...."),
    ("ROS 2 publish → evaluation node", "ros2", ef.SEGMENT_COLORS[5], None),
    ("Radio delay extending the publish", "air_extension", ef.SEGMENT_COLORS[4], "////"),
]


def breakdown_values(c: dict) -> dict:
    seg = c["segments"]
    values = {k: seg[k] for k in ("awsim_to_ldm", "ldm_to_relay", "relay_processing", "coupling", "ros2")}
    values["air_extension"] = c["air_extension"]
    values["air_overlap"] = [a - e for a, e in zip(seg["air"], c["air_extension"])]
    values["conversion"] = [r + o for r, o in zip(seg["relay_processing"], values["air_overlap"])]
    return values


def fig_rq1_breakdown(conditions: dict, out: pathlib.Path, segments: list[tuple] = RQ1_BREAKDOWN,
                      legend_first_on_top: bool = False) -> list[dict]:
    vehicles = sorted({n for _, n in conditions})
    methods = [m for m in ef.METHODS if any(k[0] == m for k in conditions)]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.6))
    width = 0.8 / len(methods)
    rows, tallest = [], 0.0
    for gi, n in enumerate(vehicles):
        for mi, method in enumerate(methods):
            c = conditions.get((method, n))
            if not c or not c["framework"]:
                continue
            x = gi + (mi - (len(methods) - 1) / 2) * width
            values = breakdown_values(c)
            bottom = 0.0
            for label, key, color, hatch in segments:
                h = statistics.median(values[key]) if values[key] else 0.0
                ax.bar(x, h, bottom=bottom, width=width * 0.9, color=color, edgecolor="white", linewidth=0.4,
                       hatch=hatch)
                rows.append({"vehicles": n, "method": method, "segment": label, "median_ms": round(h, 3)})
                bottom += h
            tallest = max(tallest, bottom)
            rows.append({"vehicles": n, "method": method, "segment": "processing time (median)",
                         "median_ms": quantiles(c["framework"])["median"]})
            rows.append({"vehicles": n, "method": method, "segment": "total (median)",
                         "median_ms": quantiles(c["latency"])["median"]})
            ax.annotate(ef.METHOD_SHORT[method], (x, 0), xytext=(0, -7), textcoords="offset points", ha="center",
                        va="top", fontsize=5.5, color=INK_SECONDARY)
    ax.set_xticks(range(len(vehicles)), [str(v) for v in vehicles])
    ax.tick_params(axis="x", pad=9)
    ax.set_xlabel("Number of vehicles\n(" + ", ".join(f"{ef.METHOD_SHORT[m]}: {ef.METHOD_LABEL[m]}"
                                                       for m in methods) + ")", fontsize=6.5)
    ax.set_ylabel("Median time per segment (ms)")
    ax.set_ylim(0, tallest * (1.75 if len(vehicles) > 1 else 2.2))
    style_axes(ax)
    handles = [Patch(facecolor=color, edgecolor="white", hatch=hatch, label=label)
               for label, _, color, hatch in segments]
    ax.legend(handles=handles if legend_first_on_top else handles[::-1], loc="upper left", frameon=False,
              handlelength=1.0, fontsize=6)
    save(fig, out, "fig_rq1_breakdown")
    return rows


def fig_rq2_interval(conditions: dict, out: pathlib.Path) -> None:
    vehicles = sorted({n for _, n in conditions})
    methods = [m for m in ef.METHODS if any(k[0] == m for k in conditions)]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.3))
    _boxes(ax, conditions, "interval", vehicles, methods)
    ax.axhline(PERIOD_MS, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.set_ylabel("Interval between received messages (ms)")
    _box_legend(ax, methods, "Update period (100 ms)")
    save(fig, out, "fig_rq2_interval")


def rq_outputs(runs: list[dict], out: pathlib.Path, keep_max_ms: float, lost_min_ms: float) -> None:
    missing = [r["run_dir"] for r in runs if r.get("_framework") is None]
    if missing:
        raise SystemExit(f"runs without t_converted_us in relay.csv, for which the processing time is unavailable: {missing}")
    conditions = pooled_conditions(runs)
    rq1, rq2 = rq_tables(conditions, keep_max_ms, lost_min_ms)
    ef.write_csv(out / "rq1_framework.csv", rq1)
    ef.write_csv(out / "rq2_interval.csv", rq2)
    ef.write_csv(out / "rq_runs.csv", rq_run_rows(runs, keep_max_ms, lost_min_ms))
    rage = rage_table(conditions)
    if rage:
        ef.write_csv(out / "rq_vs_rage.csv", rage)
    fig_rq1_framework(conditions, out)
    ef.write_csv(out / "rq1_breakdown.csv", fig_rq1_breakdown(conditions, out))
    fig_rq2_interval(conditions, out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=pathlib.Path, nargs="+")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--groups", nargs="+", help="only runs of conditions with one of these prefixes (e.g., 1a_)")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--vehicles", type=int, nargs="+", help="only runs with these numbers of vehicles")
    parser.add_argument("--methods", nargs="+", choices=ef.METHODS,
                        help=f"only runs with these methods (default with --rq: {' '.join(RQ_METHODS)})")
    parser.add_argument("--rq", action="store_true", help="output the tables and figures for RQ1 and RQ2")
    parser.add_argument("--keep-max-ms", type=float, default=105.0,
                        help="regard the period as kept (yes) when the median interval is at most this value")
    parser.add_argument("--lost-min-ms", type=float, default=GAP_MS,
                        help="regard the period as not kept (no) when the median interval is at least this value; undecided in between")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rq:
        runs = collect(args.raw, args.groups, args.warmup, args.vehicles, args.methods or RQ_METHODS)
        rq_outputs(runs, args.out, args.keep_max_ms, args.lost_min_ms)
        return 0
    runs = collect(args.raw, args.groups, args.warmup, args.vehicles, args.methods)
    conditions = pooled_conditions(runs)
    ef.write_csv(args.out / "eval1_overhead.csv", overhead_table(conditions))
    compare = base_paper_table(conditions)
    if compare:
        ef.write_csv(args.out / "eval1_vs_paper.csv", compare)
    fig_latency_vs_paper(conditions, compare, args.out)
    ef.write_csv(args.out / "eval1_realtime_runs.csv", realtime_table(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
