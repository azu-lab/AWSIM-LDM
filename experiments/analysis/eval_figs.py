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
from matplotlib.patches import Patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_metrics as em
from paper_figs import BOX_STYLE, COLUMN_WIDTH_IN, GRID, INK, INK_SECONDARY, save, style_axes

SEGMENT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
METHODS = ["direct", "passthrough", "wifi", "nr", "lte", "ns3"]
METHOD_LABEL = {"direct": "Direct", "passthrough": "Relay only", "wifi": "802.11p", "nr": "5G NR", "lte": "LTE",
                "ns3": "ns-3 stand-in", "none": "No radio model"}
METHOD_SHORT = {"direct": "D", "passthrough": "R", "wifi": "W", "nr": "N", "lte": "L", "ns3": "S"}
METHOD_COLOR = {"direct": SEGMENT_COLORS[0], "passthrough": SEGMENT_COLORS[1], "wifi": SEGMENT_COLORS[2],
                "nr": SEGMENT_COLORS[3], "lte": SEGMENT_COLORS[4], "ns3": SEGMENT_COLORS[5],
                "none": SEGMENT_COLORS[1]}
METHOD_MARKER = {"direct": "o", "passthrough": "s", "wifi": "^", "nr": "D", "lte": "v", "ns3": "P", "none": "s"}
METHOD_LINESTYLE = {"none": "-", "wifi": "--", "nr": ":", "lte": "-."}
TRACKER_EXPIRY_MS = 1000.0


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_dirs(paths: list[pathlib.Path], marker: str) -> list[pathlib.Path]:
    found = set()
    for p in paths:
        if (p / marker).exists():
            found.add(p)
        else:
            found.update(q.parent for q in p.rglob(marker))
    return sorted(found)


EVAL1_GROUPS = [
    ("AWSIM → LDM server", ["awsim_to_ldm"]),
    ("LDM server → request unit", ["ldm_to_relay"]),
    ("Relay processing / conversion", ["relay_processing"]),
    ("ns-3 coupling (signals + lag)", ["coupling"]),
    ("ns-3 radio delay", ["air"]),
    ("ROS 2 publish → evaluation node", ["ros2"]),
]


def measured_run(run_dir: pathlib.Path) -> bool:
    path = run_dir / "summary.json"
    return not path.exists() or json.loads(path.read_text()).get("status") == "measured"


def run_summary(run_dir: str) -> dict:
    path = pathlib.Path(run_dir) / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def run_awsim_seed(run_dir: str):
    path = pathlib.Path(run_dir) / "result.json"
    return json.loads(path.read_text()).get("awsim_seed") if path.exists() else None


CPU_COLUMNS = ["total", "awsim", "autoware", "request_unit", "ksqldb", "kafka", "ns3"]


def eval1(paths: list[pathlib.Path], out: pathlib.Path, warmup: int, cycles: int | None,
          ratio_min_vehicles: int = 160) -> None:
    runs = [em.eval1_run(d, warmup, cycles) for d in run_dirs(paths, "awsim_send.csv") if measured_run(d)]
    runs = [r for r in runs if r["selected"]]
    rows = []
    for r in runs:
        summary = run_summary(r["run_dir"])
        cpu = (summary.get("metrics") or {}).get("cpu_window") or {}
        run_lag = r["ns3_lag_run"] or {}
        row = {"run": r["run_dir"], "method": r["method"], "vehicles": r["vehicles"], "delay_ms": r["delay_ms"],
               "n_bg": r["n_bg"], "size_model": r["size_model"], "selected": r["selected"], "delivery_ratio": r["delivery_ratio"],
               **{f"n_{k}": v for k, v in r["status"].items()},
               "latency_median_ms": r["latency_ms"].get("median"), "latency_p99_ms": r["latency_ms"].get("p99"),
               "age_median_ms": r["age_ms"].get("median"), "interval_median_ms": r["interval_ms"].get("median"),
               "interval_p99_ms": r["interval_ms"].get("p99"), "overhead_median_ms": r["overhead_ms"].get("median"),
               "ns3_lag_max_ms": None if not r["ns3_lag"] or r["ns3_lag"]["max_us"] is None
               else r["ns3_lag"]["max_us"] / 1000.0,
               "ns3_lag_over_1ms_ratio": (r["ns3_lag"] or {}).get("over_1ms_ratio"), "ns3_lag_ok": r["ns3_lag_ok"],
               "ns3_lag_run_max_ms": None if run_lag.get("max_us") is None else run_lag["max_us"] / 1000.0,
               "sim_wall_ratio_min": r["sim_wall_ratio_min"], "sim_lag_onset_s": r["sim_lag_onset_s"],
               "awsim_seed": run_awsim_seed(r["run_dir"]), "rng_run": summary.get("rng_run"),
               "valid": summary.get("valid"), "invalid_reasons": ";".join(summary.get("invalid_reasons") or []),
               **{f"cpu_{k}_mean": (cpu.get(k) or {}).get("mean") for k in CPU_COLUMNS}}
        for name, _ in em.EVAL1_SEGMENTS:
            row[f"{name}_median_ms"] = r["segments_ms"][name].get("median")
        rows.append(row)
    write_csv(out / "eval1_runs.csv", rows)
    plotted = [r for r in runs if r["delay_ms"] == 0 and r["size_model"] in (None, "cpm")]
    fig_eval1_breakdown(plotted, out)
    fig_eval1_interval(plotted, out)
    fig_eval1_realtime(plotted, out)
    fig_eval1_ratio_series(plotted, out, ratio_min_vehicles)
    for row in rows:
        print({k: row[k] for k in ("method", "vehicles", "latency_median_ms", "overhead_median_ms", "delivery_ratio")})


def by_condition(runs: list[dict]) -> tuple[list[int], list[str]]:
    vehicles = sorted({r["vehicles"] for r in runs})
    methods = [m for m in METHODS if any(r["method"] == m for r in runs)]
    return vehicles, methods


def pooled(runs: list[dict], method: str, vehicles: int, key: str) -> list:
    values = []
    for r in runs:
        if r["method"] == method and r["vehicles"] == vehicles:
            values += r[key] if not isinstance(r[key], dict) else []
    return values


def fig_eval1_breakdown(runs: list[dict], out: pathlib.Path) -> None:
    vehicles, methods = by_condition(runs)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.6))
    width = 0.8 / len(methods)
    rows = []
    tallest = 0.0
    for gi, n in enumerate(vehicles):
        for mi, method in enumerate(methods):
            group = [r for r in runs if r["method"] == method and r["vehicles"] == n]
            if not group:
                continue
            x = gi + (mi - (len(methods) - 1) / 2) * width
            bottom = 0.0
            for (label, names), color in zip(EVAL1_GROUPS, SEGMENT_COLORS):
                per_message = []
                for r in group:
                    per_message += [sum(vals) for vals in zip(*(r["_segments"][s] for s in names))]
                h = statistics.median(per_message) if per_message else 0.0
                ax.bar(x, h, bottom=bottom, width=width * 0.9, color=color, edgecolor="white", linewidth=0.4,
                       hatch="////" if names == ["air"] else None, label=label if gi == 0 and mi == 0 else None)
                rows.append({"vehicles": n, "method": method, "segment": label, "median_ms": round(h, 3)})
                bottom += h
            tallest = max(tallest, bottom)
            latency = statistics.median(pooled(runs, method, n, "_latencies"))
            rows.append({"vehicles": n, "method": method, "segment": "total (median of sums)",
                         "median_ms": round(latency, 3)})
            ax.annotate(METHOD_SHORT[method], (x, 0), xytext=(0, -7), textcoords="offset points", ha="center",
                        va="top", fontsize=5.5, color=INK_SECONDARY)
    ax.set_xticks(range(len(vehicles)), [str(v) for v in vehicles])
    ax.tick_params(axis="x", pad=9)
    ax.set_xlabel("Number of vehicles\n(" + ", ".join(f"{METHOD_SHORT[m]}: {METHOD_LABEL[m]}" for m in methods) + ")",
                  fontsize=6.5)
    ax.set_ylabel("Median time per segment (ms)")
    ax.set_ylim(0, tallest * 1.6)
    style_axes(ax)
    handles = [Patch(facecolor=c, edgecolor="white", hatch="////" if names == ["air"] else None, label=label)
               for (label, names), c in zip(EVAL1_GROUPS, SEGMENT_COLORS)]
    ax.legend(handles=handles[::-1], loc="upper left", frameon=False, handlelength=1.0, fontsize=6)
    save(fig, out, "fig_eval1_breakdown")
    write_csv(out / "eval1_breakdown.csv", rows)


def fig_eval1_interval(runs: list[dict], out: pathlib.Path) -> None:
    vehicles, methods = by_condition(runs)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.3))
    width = 0.8 / len(methods)
    for mi, method in enumerate(methods):
        data, positions = [], []
        for gi, n in enumerate(vehicles):
            values = pooled(runs, method, n, "_intervals")
            if values:
                data.append(values)
                positions.append(gi + (mi - (len(methods) - 1) / 2) * width)
        if not data:
            continue
        parts = ax.boxplot(data, positions=positions, **{**BOX_STYLE, "widths": width * 0.8})
        for patch in parts["boxes"]:
            patch.set_facecolor(METHOD_COLOR[method])
            patch.set_edgecolor(INK)
            patch.set_linewidth(0.6)
    ax.axhline(100.0, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(vehicles)), [str(v) for v in vehicles])
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("Interval between received messages (ms)")
    style_axes(ax)
    handles = [Patch(facecolor=METHOD_COLOR[m], edgecolor=INK, linewidth=0.6, label=METHOD_LABEL[m]) for m in methods]
    handles.append(Line2D([], [], color=INK_SECONDARY, linestyle="--", linewidth=0.8, label="Sending period (100 ms)"))
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=3, handlelength=1.2, fontsize=6,
              columnspacing=0.8)
    save(fig, out, "fig_eval1_interval")


def fig_eval1_realtime(runs: list[dict], out: pathlib.Path) -> None:
    lag = [r for r in runs if r["ns3_lag"] and r["ns3_lag"]["max_us"] is not None]
    ratio = [r for r in runs if r["sim_wall_ratio_min"] is not None]
    if not lag and not ratio:
        print("fig_eval1_realtime: skipped because neither ns3_summary.json nor clock.csv exists")
        return
    vehicles, methods = by_condition(runs)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH_IN, 3.0), sharex=True)
    width = 0.8 / len(methods)
    for mi, method in enumerate(methods):
        for r in runs:
            if r["method"] != method:
                continue
            x = vehicles.index(r["vehicles"]) + (mi - (len(methods) - 1) / 2) * width
            style = dict(marker=METHOD_MARKER[method], color=METHOD_COLOR[method], markersize=4,
                         markeredgecolor=INK, markeredgewidth=0.4, linestyle="none")
            if r in lag:
                ax1.plot(x, r["ns3_lag"]["max_us"] / 1000.0, **style)
            if r in ratio:
                ax2.plot(x, r["sim_wall_ratio_min"], **style)
    ax1.axhline(em.NS3_LAG_MAX_US / 1000.0, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax1.annotate("Validity threshold (10 ms)", (0.99, em.NS3_LAG_MAX_US / 1000.0),
                 xycoords=("axes fraction", "data"), fontsize=6, color=INK_SECONDARY, va="bottom", ha="right")
    ax1.set_yscale("log")
    ax1.set_ylabel("ns-3 max. lag (ms)")
    ax2.axhline(em.SIM_WALL_RATIO_MIN, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax2.annotate("0.98", (0.99, em.SIM_WALL_RATIO_MIN), xycoords=("axes fraction", "data"), fontsize=6,
                 color=INK_SECONDARY, va="top", ha="right")
    ax2.set_xlim(-0.5, len(vehicles) - 0.5)
    ax2.set_ylabel("Min. sim. time /\nwall time (5 s)")
    ax2.set_xticks(range(len(vehicles)), [str(v) for v in vehicles])
    ax2.set_xlabel("Number of vehicles")
    for ax in (ax1, ax2):
        style_axes(ax)
    ax1.legend(handles=[Line2D([], [], marker=METHOD_MARKER[m], color=METHOD_COLOR[m], markeredgecolor=INK,
                               markeredgewidth=0.4, linestyle="none", label=METHOD_LABEL[m]) for m in methods],
               loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=len(methods), fontsize=6,
               handlelength=1.0, borderaxespad=0.0)
    save(fig, out, "fig_eval1_realtime")


def fig_eval1_ratio_series(runs: list[dict], out: pathlib.Path, min_vehicles: int = 160) -> None:
    series = [r for r in runs if r["vehicles"] >= min_vehicles and r["_ratio_series"]]
    if not series:
        return
    vehicles = sorted({r["vehicles"] for r in series})
    fig, axes = plt.subplots(len(vehicles), 1, figsize=(COLUMN_WIDTH_IN, 1.5 * len(vehicles) + 0.5), sharex=True,
                             squeeze=False)
    rows = []
    for ax, n in zip(axes[:, 0], vehicles):
        for r in series:
            if r["vehicles"] != n:
                continue
            t = [p[0] for p in r["_ratio_series"]]
            ratio = [p[1] for p in r["_ratio_series"]]
            ax.plot(t, ratio, color=METHOD_COLOR[r["method"]], linewidth=0.6, alpha=0.8,
                    linestyle=METHOD_LINESTYLE.get(r["method"], "-"))
            if r["sim_lag_onset_s"] is not None:
                ax.plot(r["sim_lag_onset_s"], em.SIM_WALL_RATIO_MIN, marker="|", color=METHOD_COLOR[r["method"]],
                        markersize=6)
            rows += [{"run": r["run_dir"], "method": r["method"], "vehicles": n, "t_from_measure_s": a,
                      "ratio": round(b, 4)} for a, b in r["_ratio_series"][::10]]
        ax.axhline(em.SIM_WALL_RATIO_MIN, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        ax.set_ylabel(f"{n} vehicles\nsim. / wall (5 s)", fontsize=7)
        style_axes(ax)
    methods = [m for m in METHODS if any(r["method"] == m for r in series)]
    axes[0, 0].legend(handles=[Line2D([], [], color=METHOD_COLOR[m], linestyle=METHOD_LINESTYLE.get(m, "-"),
                                      label=METHOD_LABEL[m]) for m in methods],
                      loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=len(methods), fontsize=6,
                      handlelength=1.6, borderaxespad=0.0)
    axes[-1, 0].set_xlabel("Time from the start of measurement (s)")
    save(fig, out, "fig_eval1_ratio_series")
    write_csv(out / "eval1_ratio_series.csv", rows)


def link_series(run: dict, run_dir: pathlib.Path) -> str:
    if run.get("link_mode") != "ns3":
        return "none"
    result = json.loads((run_dir / "result.json").read_text())
    tag = result.get("condition_tag")
    if not tag:
        options = json.loads((run_dir / "ns3_config.json").read_text()).get("options", {})
        tag = f"bg{options.get('nBg')}x{options.get('bgBytes')}B@{options.get('bgRate')}Hz"
        if run.get("tech") in ("nr", "lte"):
            d = ((options.get("bsX", 0) - options.get("originX", 0)) ** 2
                 + (options.get("bsY", 0) - options.get("originY", 0)) ** 2) ** 0.5
            tag += f"_bs{d:.0f}m"
    return f"{run.get('tech')}:{tag}"


def series_method(series: str) -> str:
    return series.split(":")[0]


def find_limit(conditions: list[dict], k: int) -> dict:
    ordered = sorted(conditions, key=lambda c: c["delay_ms"])
    no_valid = [c["delay_ms"] for c in ordered if c["n_valid"] == 0]
    ordered = [c for c in ordered if c["n_valid"] > 0]
    limit, first_bad, insufficient = None, None, []
    for c in ordered:
        if c["n_unacceptable"] > 0:
            first_bad = c
            break
        if c["n_valid"] < k:
            insufficient.append(c["delay_ms"])
        limit = c
    nonmonotonic = first_bad is not None and any(
        c["delay_ms"] > first_bad["delay_ms"] and c["n_unacceptable"] == 0 and c["n_valid"] >= k for c in ordered)
    return {"limit_delay_ms": None if limit is None else limit["delay_ms"],
            "limit_aoi_ms": None if limit is None else limit["aoi_median_ms"],
            "first_unacceptable_delay_ms": None if first_bad is None else first_bad["delay_ms"],
            "first_unacceptable_aoi_ms": None if first_bad is None else first_bad["aoi_median_ms"],
            "insufficient_runs_at_delay_ms": insufficient, "no_valid_runs_at_delay_ms": no_valid,
            "nonmonotonic": nonmonotonic, "provisional": bool(insufficient)}


def eval2(paths: list[pathlib.Path], out: pathlib.Path, k: int, use_cache: bool) -> dict:
    runs = []
    for d in run_dirs(paths, "awsim_scenario_events.csv"):
        cached = d / "eval_metrics.json"
        run = json.loads(cached.read_text()) if use_cache and cached.exists() else em.public(em.judge_run(d))
        run["series"] = link_series(run, d)
        runs.append(run)
    columns = ["run_dir", "scenario", "series", "link_mode", "tech", "delay_ms", "valid", "invalid_reasons",
               "unacceptable", "unacceptable_reasons", "aoi_median_ms", "pet_s", "pet_lower_bound_s", "min_gap_m",
               "min_ttc_s", "ego_max_decel_mps2", "first_reaction_s", "first_reaction_module",
               "actor_first_detection_s", "actor_first_tracking_s", "tracker_confirm_s", "collision", "aeb_in_critical",
               "critical_end_s", "sim_wall_ratio_min"]
    rows = []
    for r in runs:
        row = {c: r.get(c) for c in columns}
        row["effective_age_actor_median_ms"] = (r.get("effective_age_actor_ms") or {}).get("median")
        row["effective_age_actor_max_ms"] = (r.get("effective_age_actor_ms") or {}).get("max")
        row["loss_ratio"] = (r.get("link") or {}).get("loss_ratio")
        rows.append(row)
    write_csv(out / "eval2_runs.csv", rows)

    conditions = []
    for key in sorted({(r["scenario"], r["series"], r["delay_ms"]) for r in runs},
                      key=lambda k: (str(k[0]), str(k[1]), float(k[2]))):
        group = [r for r in runs if (r["scenario"], r["series"], r["delay_ms"]) == key]
        valid = [r for r in group if r.get("valid")]
        aois = [r["aoi_median_ms"] for r in valid if r.get("aoi_median_ms") is not None]
        conditions.append({"scenario": key[0], "series": key[1], "delay_ms": key[2], "n_runs": len(group),
                           "n_valid": len(valid), "n_unacceptable": sum(bool(r["unacceptable"]) for r in valid),
                           "unacceptable_ratio": round(sum(bool(r["unacceptable"]) for r in valid) / len(valid), 3)
                           if valid else None,
                           "aoi_median_ms": round(statistics.median(aois), 3) if aois else None,
                           "pet_median_s": statistics.median([r["pet_s"] for r in valid if r.get("pet_s") is not None])
                           if any(r.get("pet_s") is not None for r in valid) else None,
                           "invalid_reasons": sorted({x for r in group for x in r.get("invalid_reasons", [])})})
    write_csv(out / "eval2_conditions.csv", conditions)
    limits = {}
    for scenario, series in sorted({(c["scenario"], c["series"]) for c in conditions}):
        group = [c for c in conditions if c["scenario"] == scenario and c["series"] == series]
        limits.setdefault(scenario, {})[series] = {**find_limit(group, k), "k": k}
    (out / "limits.json").write_text(json.dumps(limits, indent=2, ensure_ascii=False))
    fig_eval2_unacceptable(conditions, limits, out)
    fig_eval2_pet(runs, out)
    print(json.dumps(limits, ensure_ascii=False))
    return limits


def series_label(series: str) -> str:
    method = series_method(series)
    tag = series.split(":", 1)[1] if ":" in series else ""
    return METHOD_LABEL[method] + (f" ({tag})" if tag and tag != "default" else "")


def fig_eval2_unacceptable(conditions: list[dict], limits: dict, out: pathlib.Path) -> None:
    scenarios = sorted({c["scenario"] for c in conditions})
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(COLUMN_WIDTH_IN, 1.45 * len(scenarios) + 0.5),
                             sharex=True, squeeze=False)
    all_series = sorted({c["series"] for c in conditions}, key=lambda s: (METHODS + ["none"]).index(series_method(s))
                        if series_method(s) in METHODS else -1)
    n_delays = {}
    for c in conditions:
        n_delays.setdefault((c["scenario"], c["series"]), set()).add(c["delay_ms"])
    for ax, scenario in zip(axes[:, 0], scenarios):
        for series in all_series:
            pts = sorted((c["aoi_median_ms"], c["unacceptable_ratio"], c["n_valid"]) for c in conditions
                         if c["scenario"] == scenario and c["series"] == series and c["aoi_median_ms"] is not None
                         and c["unacceptable_ratio"] is not None)
            if not pts:
                continue
            method = series_method(series)
            widest = max(len(v) for (s, name), v in n_delays.items() if s == scenario and series_method(name) == method)
            partial = len(n_delays[(scenario, series)]) < widest
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=METHOD_COLOR[method],
                    linestyle=METHOD_LINESTYLE.get(method, "-"), linewidth=0.7 if partial else 1.0,
                    marker=METHOD_MARKER[method], markersize=4.5 if partial else 4,
                    markerfacecolor="white" if partial else METHOD_COLOR[method],
                    markeredgecolor=METHOD_COLOR[method] if partial else INK, markeredgewidth=0.8 if partial else 0.4,
                    label=series_label(series), zorder=3 if partial else 2)
            lim = limits[scenario][series]
            if lim["limit_aoi_ms"] is not None:
                ax.axvline(lim["limit_aoi_ms"], color=METHOD_COLOR[method], linestyle=":", linewidth=0.8)
        ax.axvline(TRACKER_EXPIRY_MS, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        ax.annotate("Tracker drops\nobjects (1.0 s)", (TRACKER_EXPIRY_MS, 0.5), xytext=(-3, 0),
                    textcoords="offset points", fontsize=6, color=INK_SECONDARY, ha="right", va="center")
        ax.set_ylim(-0.08, 1.08)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylabel(f"{scenario}: unacceptable\nratio of runs")
        style_axes(ax)
    axes[-1, 0].set_xlabel("Median age of objects at Autoware (ms)")
    axes[-1, 0].set_xlim(0, max([TRACKER_EXPIRY_MS * 1.25] + [c["aoi_median_ms"] * 1.05 for c in conditions
                                                               if c["aoi_median_ms"] is not None]))
    handles, _ = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK_SECONDARY, linestyle=":", linewidth=0.8,
                          label="Limit (all K runs acceptable)"))
    axes[0, 0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False, ncol=2,
                      fontsize=6, handlelength=2.0, borderaxespad=0.0)
    save(fig, out, "fig_eval2_unacceptable")


def fig_eval2_pet(runs: list[dict], out: pathlib.Path) -> None:
    scenarios = sorted({r["scenario"] for r in runs})
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(COLUMN_WIDTH_IN, 1.45 * len(scenarios) + 0.5),
                             sharex=True, squeeze=False)
    floor = -1.5
    for ax, scenario in zip(axes[:, 0], scenarios):
        for r in runs:
            if r["scenario"] != scenario or not r.get("valid") or r.get("aoi_median_ms") is None:
                continue
            method = series_method(r["series"])
            color = METHOD_COLOR[method]
            if r.get("collision"):
                ax.plot(r["aoi_median_ms"], floor, marker="x", color=color, markersize=5, linestyle="none")
                continue
            pet = r.get("pet_s")
            if pet is None:
                pet = r.get("pet_lower_bound_s")
            if pet is None:
                continue
            ax.plot(r["aoi_median_ms"], max(pet, floor + 0.5), marker=METHOD_MARKER[method], linestyle="none",
                    markersize=4, markeredgecolor=color, markeredgewidth=0.9,
                    markerfacecolor=color if r.get("unacceptable") else "white")
        ax.axhline(em.PET_UNACCEPTABLE_S, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        ax.axhspan(floor - 0.4, floor + 0.4, color=GRID, alpha=0.35, linewidth=0)
        ax.annotate("collision", (0.99, floor), xycoords=("axes fraction", "data"), fontsize=6,
                    color=INK_SECONDARY, ha="right", va="center")
        ax.annotate("PET = 1.0 s", (0.99, em.PET_UNACCEPTABLE_S), xycoords=("axes fraction", "data"), fontsize=6,
                    color=INK_SECONDARY, ha="right", va="bottom")
        ax.set_ylim(floor - 0.5, 6.5)
        ax.set_ylabel(f"{scenario}: PET (s)")
        style_axes(ax)
    axes[-1, 0].set_xlabel("Median age of objects at Autoware (ms)")
    axes[-1, 0].set_xlim(0, max([TRACKER_EXPIRY_MS * 1.25] + [r["aoi_median_ms"] * 1.05 for r in runs
                                                               if r.get("aoi_median_ms") is not None]))
    methods = sorted({series_method(r["series"]) for r in runs}, key=lambda m: list(METHOD_COLOR).index(m))
    handles = [Line2D([], [], marker=METHOD_MARKER[m], color=METHOD_COLOR[m], linestyle="none",
                      markerfacecolor="white", label=METHOD_LABEL[m]) for m in methods]
    handles += [Line2D([], [], marker="o", color=INK_SECONDARY, linestyle="none", markerfacecolor=INK_SECONDARY,
                       label="filled: unacceptable")]
    axes[0, 0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False, ncol=3,
                      fontsize=6, handlelength=1.0, borderaxespad=0.0)
    save(fig, out, "fig_eval2_pet")


def eval3_key(r: dict) -> tuple:
    nakagami = None
    if r["tech"] == "wifi":
        config = json.loads((pathlib.Path(r["run_dir"]) / "ns3_config.json").read_text())
        nakagami = (config.get("radio") or {}).get("nakagami", {}).get("m0") if r["fading"] else "off"
    bg_mbps = round((r["n_bg"] or 0) * (r["bg_bytes"] or 0) * 8 * (r["bg_rate_hz"] or 0) / 1e6, 2)
    return (r["tech"], round(r["distance_m"] / 25) * 25, r["msg_bytes"], r["n_bg"], bg_mbps, nakagami,
            r["backhaul_delay_ms"])


def eval3_label(key: tuple) -> str:
    tech, dist, size, n_bg, bg_mbps, nakagami, _ = key
    label = f"{METHOD_LABEL[tech]}, {dist:.0f} m, {size:,} B"
    if n_bg:
        label += f", bg {n_bg}×{bg_mbps / n_bg:g} Mb/s" if bg_mbps >= 1 else f", bg {n_bg}"
    if nakagami == "off":
        label += ", no fading"
    return label


def eval3(ns3_paths: list[pathlib.Path], framework: list[pathlib.Path], limits_path: pathlib.Path | None,
          out: pathlib.Path, seed: int) -> None:
    fw = []
    for d in framework:
        fw += [a["age_ms"] for a in em.message_ages(d)]
    if not fw:
        raise SystemExit("cannot read the object age from the --framework runs")
    limits = json.loads(limits_path.read_text()) if limits_path else {}
    runs = [em.ns3_standalone(d) for d in run_dirs(ns3_paths, "ns3_tx.csv")]
    groups: dict = {}
    for r in runs:
        groups.setdefault(eval3_key(r), []).append(r)
    rows, plotted = [], []
    for key, group in sorted(groups.items(), key=lambda kv: (METHODS.index(kv[0][0]), *kv[0][1:5],
                                                                str(kv[0][5]), str(kv[0][6]))):
        ages, peaks = [], []
        for i, r in enumerate(group):
            c = em.composite_ages(r["_messages"], fw, seed=seed + i)
            ages += c["age_ms"]
            peaks += c["peak_age_ms"]
        sent = sum(r["sent"] for r in group)
        row = {"condition": eval3_label(key), "tech": key[0], "distance_m": key[1], "msg_bytes": key[2],
               "n_bg": key[3], "bg_mbps": key[4], "nakagami_m": key[5], "backhaul_delay_ms": key[6],
               "n_runs": len(group), "sent": sent,
               "delivery_ratio": round(sum(r["delivered"] for r in group) / sent, 4) if sent else None,
               "late_over_500ms": sum(r["late"] for r in group),
               "max_consecutive_lost": max(r["max_consecutive_lost"] for r in group),
               "air_median_ms": statistics.median([m["air_us"] / 1000.0 for r in group for m in r["_messages"]
                                                   if m["air_us"] is not None]) if ages else None,
               **{f"age_{k}_ms": v for k, v in em.describe(ages).items() if k != "n"},
               **{f"peak_age_{k}_ms": v for k, v in em.describe(peaks).items() if k != "n"}}
        period_ms = 1000.0 / (group[0]["msg_rate_hz"] or 10.0)
        for scenario, limit in scenario_limits(limits).items():
            if ages:
                row[f"{scenario}_limit_ms"] = limit["aoi_ms"]
                row[f"{scenario}_median_within_limit"] = statistics.median(ages) <= limit["aoi_ms"]
                row[f"{scenario}_share_peak_over_limit_plus_period"] = round(
                    sum(p > limit["aoi_ms"] + period_ms for p in peaks) / len(peaks), 4) if peaks else None
        rows.append(row)
        if ages:
            plotted.append((key, ages, peaks))
    write_csv(out / "eval3_conditions.csv", rows)
    fig_eval3_age(plotted, limits, out)
    for row in rows:
        print({k: row.get(k) for k in ("condition", "delivery_ratio", "age_median_ms", "peak_age_p95_ms")})


def scenario_limits(limits: dict) -> dict:
    out = {}
    for scenario, by_series in sorted(limits.items()):
        found = [(v["limit_aoi_ms"], s, v.get("provisional", False)) for s, v in by_series.items()
                 if v.get("limit_aoi_ms") is not None]
        if found:
            aoi, series, provisional = min(found)
            out[scenario] = {"aoi_ms": aoi, "series": series, "provisional": provisional}
    return out


def fig_eval3_age(plotted: list, limits: dict, out: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 0.24 * len(plotted) + 1.0))
    ys = list(range(len(plotted)))[::-1]
    for y, (key, ages, peaks) in zip(ys, plotted):
        parts = ax.boxplot([ages], positions=[y], vert=False, **{**BOX_STYLE, "widths": 0.5, "showfliers": False,
                                                                 "whis": (5, 95)})
        for patch in parts["boxes"]:
            patch.set_facecolor(METHOD_COLOR[key[0]])
            patch.set_edgecolor(INK)
            patch.set_linewidth(0.6)
        if peaks:
            ax.plot(em.quantile(peaks, 0.95), y, marker="D", markersize=3.5, markerfacecolor="white",
                    markeredgecolor=INK, linestyle="none")
    styles = ["--", ":", "-."]
    handles = [Line2D([], [], marker="D", markersize=3.5, markerfacecolor="white", markeredgecolor=INK,
                      linestyle="none", label="95th pct. of age before next delivery")]
    for (scenario, limit), ls in zip(scenario_limits(limits).items(), styles):
        ax.axvline(limit["aoi_ms"], color=INK_SECONDARY, linestyle=ls, linewidth=0.9)
        handles.append(Line2D([], [], color=INK_SECONDARY, linestyle=ls, label=f"{scenario} limit"
                              + (" (provisional)" if limit["provisional"] else "")))
    ax.set_yticks(ys, [eval3_label(k) for k, *_ in plotted], fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("Age of objects at Autoware (ms)")
    style_axes(ax)
    ax.grid(axis="x", which="major", linestyle=":", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=2, fontsize=6,
              handlelength=1.6, borderaxespad=0.0)
    save(fig, out, "fig_eval3_age")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("eval1")
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--cycles", type=int, default=None)
    p.add_argument("--ratio-min-vehicles", type=int, default=160,
                   help="minimum number of vehicles in the time-series figure of the time ratio (use 100 to see the lag at 100 to 140 vehicles)")
    p = sub.add_parser("eval2")
    p.add_argument("runs", type=pathlib.Path, nargs="+")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--k", type=int, default=3, help="number of valid acceptable runs required for a limit")
    p.add_argument("--use-cache", action="store_true", help="do not recompute when a run has eval_metrics.json")
    p = sub.add_parser("eval3")
    p.add_argument("--ns3", type=pathlib.Path, nargs="+", required=True)
    p.add_argument("--framework", type=pathlib.Path, nargs="+", required=True,
                   help="runs that give the object age caused by processing (e.g., passthrough with zero delay in evaluation 1)")
    p.add_argument("--limits", type=pathlib.Path, default=None)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "eval1":
        eval1(args.runs, args.out, args.warmup, args.cycles, args.ratio_min_vehicles)
    elif args.command == "eval2":
        eval2(args.runs, args.out, args.k, args.use_cache)
    else:
        eval3(args.ns3, args.framework, args.limits, args.out, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
