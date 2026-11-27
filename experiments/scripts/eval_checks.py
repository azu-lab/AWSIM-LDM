from __future__ import annotations

import bisect
import csv
import importlib
import json
import math
import pathlib
import statistics
import sys

ANALYSIS = pathlib.Path(__file__).resolve().parents[1] / "analysis"
if str(ANALYSIS) not in sys.path:
    sys.path.insert(0, str(ANALYSIS))

LAG_MAX_MS = 10.0
LAG_OVER_MS = 1.0
LAG_OVER_FRACTION = 0.01
RATIO_MIN = 0.98
RATIO_WINDOW_S = 5.0
RATIO_ONSET_HOLD_S = 30.0
CRITICAL_BEFORE_TRIGGER_S = 5.0
AEB_ERROR = 2
NDT_SCAN_STATUS = "ndt_scan_matcher: scan_matching_status"
NDT_BENIGN_WARNS = ("The number of iterations has reached its upper limit", "There is a possibility of oscillation")
OK_STATUSES = ("arrived", "stopped_inside", "stopped_before_stop_line", "timeout", "measured")


def read_clock(path: pathlib.Path) -> list[tuple[float, float]]:
    pairs = []
    if not path.exists():
        return pairs
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                pairs.append((int(row["t_wall_us"]) * 1e-6, int(row["sim_sec"]) + int(row["sim_nanosec"]) * 1e-9))
            except (TypeError, ValueError):
                continue
    return pairs


def sim_to_wall(pairs: list[tuple[float, float]], t_sim: float) -> float | None:
    if len(pairs) < 2:
        return None
    sims = [s for _, s in pairs]
    i = min(max(bisect.bisect_left(sims, t_sim), 1), len(pairs) - 1)
    (w0, s0), (w1, s1) = pairs[i - 1], pairs[i]
    return w0 + (t_sim - s0) * ((w1 - w0) / (s1 - s0) if s1 > s0 else 1.0)


def ratio_windows(pairs: list[tuple[float, float]], window_s: float = RATIO_WINDOW_S,
                  wall_from: float = -math.inf, wall_to: float = math.inf) -> list[tuple[float, float]]:
    points = [(w, s) for w, s in pairs if wall_from <= w <= wall_to]
    out = []
    j = 0
    for i, (w, s) in enumerate(points):
        j = max(j, i)
        while j < len(points) and points[j][0] - w < window_s:
            j += 1
        if j < len(points):
            out.append((w, (points[j][1] - s) / (points[j][0] - w)))
    return out


def ratio_onset(windows: list[tuple[float, float]], hold_s: float = RATIO_ONSET_HOLD_S) -> float | None:
    for i, (w, r) in enumerate(windows):
        if r >= RATIO_MIN:
            continue
        later = [r2 for w2, r2 in windows[i:] if w2 <= w + hold_s]
        if windows[-1][0] >= w + hold_s and all(r2 < RATIO_MIN for r2 in later):
            return w
    return None


def lag_stats(path: pathlib.Path, wall_from: float = -math.inf, wall_to: float = math.inf) -> dict | None:
    if not path.exists():
        return None
    lags = []
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                if wall_from <= int(row["wall_us"]) * 1e-6 <= wall_to:
                    lags.append(int(row["lag_us"]) / 1000.0)
            except (TypeError, ValueError):
                continue
    if not lags:
        return {"n": 0}
    over = sum(lag > LAG_OVER_MS for lag in lags)
    return {"n": len(lags), "max_ms": max(lags), "p99_ms": sorted(lags)[int(0.99 * (len(lags) - 1))],
            "over_1ms_fraction": over / len(lags)}


def lag_ok(stats: dict | None) -> bool | None:
    if not stats or not stats.get("n"):
        return None
    return stats["max_ms"] <= LAG_MAX_MS and stats["over_1ms_fraction"] <= LAG_OVER_FRACTION


def relay_counts(path: pathlib.Path) -> dict:
    counts = {}
    if not path.exists():
        return counts
    by_deadline = 0
    with path.open() as f:
        for row in csv.DictReader(f):
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            by_deadline += row.get("by_deadline") == "1"
    resolved = sum(v for k, v in counts.items() if k != "unresolved")
    if resolved:
        counts["loss_fraction"] = (counts.get("lost", 0) + counts.get("late", 0)) / resolved
    if by_deadline:
        counts["by_deadline"] = by_deadline
    return counts


def relay_part_counts(path: pathlib.Path) -> dict:
    if not path.exists():
        return {}
    senders: dict[str, dict] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            counts = senders.setdefault(row["sender"], {})
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            if row["waited"] == "1":
                counts["waited"] = counts.get("waited", 0) + 1
                counts["waited_delivered"] = counts.get("waited_delivered", 0) + (row["status"] == "delivered")
    for counts in senders.values():
        if counts.get("waited"):
            counts["waited_delivery_ratio"] = counts["waited_delivered"] / counts["waited"]
    return senders


def cpu_summary(path: pathlib.Path, wall_from: float = -math.inf, wall_to: float = math.inf) -> dict:
    columns = {}
    if not path.exists():
        return {}
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                t = int(row["t_wall_us"]) * 1e-6
            except (TypeError, ValueError):
                continue
            if not wall_from <= t <= wall_to:
                continue
            for k, v in row.items():
                if k != "t_wall_us" and v not in (None, ""):
                    columns.setdefault(k, []).append(float(v))
    return {k: {"mean": round(statistics.fmean(v), 1), "max": round(max(v), 1)} for k, v in columns.items() if v}


def gpu_summary(path: pathlib.Path, wall_from: float = -math.inf, wall_to: float = math.inf) -> dict:
    import datetime

    columns = {}
    if not path.exists():
        return {}
    with path.open() as f:
        for row in csv.reader(f):
            try:
                t = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                values = {"gpu": float(row[1]), "encoder": float(row[2]), "memory_mib": float(row[3])}
            except (ValueError, IndexError):
                continue
            if wall_from <= t <= wall_to:
                for k, v in values.items():
                    columns.setdefault(k, []).append(v)
    return {k: {"mean": round(statistics.fmean(v), 1), "max": round(max(v), 1)} for k, v in columns.items() if v}


def first_aeb_error(path: pathlib.Path, since_sim: float) -> float | None:
    if not path.exists():
        return None
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                t = int(row["stamp_sec"]) + int(row["stamp_nanosec"]) * 1e-9
                if t >= since_sim and int(row["level"]) >= AEB_ERROR:
                    return t
            except (TypeError, ValueError):
                continue
    return None


def ndt_hidden_warns(path: pathlib.Path, sim_from: float, sim_to: float) -> list[tuple[float, str]]:
    if not path.exists():
        return []
    found = []
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                t = int(row["stamp_sec"]) + int(row["stamp_nanosec"]) * 1e-9
            except (TypeError, ValueError):
                continue
            if row["name"] != NDT_SCAN_STATUS or not sim_from <= t <= sim_to:
                continue
            others = [part for part in row["message"].split("; ") if not part.startswith(NDT_BENIGN_WARNS)]
            if others:
                found.append((round(t, 3), "; ".join(others)))
    return found


def status_reason(status: str) -> str | None:
    if status in OK_STATUSES:
        return None
    if "component died" in status:
        return "autoware_died"
    if "localization" in status:
        return "localization"
    if "change_to_autonomous" in status or "autonomous mode available" in status or "simulation time" in status:
        return "engage"
    if "ns-3" in status:
        return "ns3_start"
    return "startup"


def provisional_judge(metrics: dict) -> dict:
    collision = bool(metrics.get("collision"))
    aeb = (metrics.get("aeb_max_level") or 0) >= AEB_ERROR
    return {"unacceptable": collision or aeb, "judge": "provisional(collision|aeb)", "collision": collision, "aeb": aeb}


def load_judge(spec: str):
    if spec in ("", "provisional"):
        return None
    module, _, function = spec.partition(":")
    return getattr(importlib.import_module(module), function)


def mrm_window_end(run: dict, aeb_rel: float | None) -> tuple[float, str]:
    candidates = []
    if run.get("first_reaction"):
        candidates.append((run["first_reaction"][0], "reaction"))
    if aeb_rel is not None:
        candidates.append((aeb_rel, "aeb"))
    if run.get("collision") and run.get("t_min_gap") is not None:
        candidates.append((run["t_min_gap"], "collision"))
    if run.get("critical_end") is not None:
        candidates.append((run["critical_end"], "critical_end"))
    return min(candidates) if candidates else (math.inf, "none")


JSON_METRICS = ["status", "t_trigger_sim", "ego_trigger_speed", "ego_trigger_distance", "t_first_final",
                "first_reaction", "modules", "ego_min_speed_after", "ego_max_decel", "ego_stopped_t",
                "ego_stopped_distance", "first", "ego_in", "ego_out", "actor_in", "actor_out", "pet", "min_gap",
                "t_min_gap", "collision", "aeb_max_level", "critical_end", "sim_wall_ratio_critical_min5s",
                "aoi_median_ms", "aoi_n", "mrm", "mrm_in_critical"]


def assess_scenario(run_dir: pathlib.Path, result: dict, judge_spec: str, evaluation: int) -> dict:
    out = {"invalid_reasons": [], "metrics": {}}
    reason = status_reason(result.get("status", "error"))
    if reason:
        out["invalid_reasons"].append(reason)
        return out
    import scenario_check

    try:
        run = scenario_check.analyze(run_dir)
    except Exception as exc:
        out["invalid_reasons"].append("analysis")
        out["analysis_error"] = f"{type(exc).__name__}: {exc}"
        return out
    if "t_trigger_sim" not in run:
        out["invalid_reasons"].append("not_triggered")
        return out
    metrics = {k: run.get(k) for k in JSON_METRICS}
    t0 = run["t_trigger_sim"]
    pairs = read_clock(run_dir / "clock.csv")
    critical_sim = (t0 - CRITICAL_BEFORE_TRIGGER_S, t0 + max(run["critical_end"] or 0.0, 0.0))
    critical_wall = (sim_to_wall(pairs, critical_sim[0]), sim_to_wall(pairs, critical_sim[1]))
    metrics["critical_sim_s"] = critical_sim
    metrics["critical_wall_s"] = critical_wall

    aeb_sim = first_aeb_error(run_dir / "aeb_diag.csv", critical_sim[0])
    aeb_rel = aeb_sim - t0 if aeb_sim is not None else None
    window_end, closed_by = mrm_window_end(run, aeb_rel)
    blocking = [m for m in run["mrm"] if m[1] >= -CRITICAL_BEFORE_TRIGGER_S and m[0] <= window_end]
    metrics["aeb_first_error_rel_s"] = aeb_rel
    metrics["mrm_window_rel_s"] = (-CRITICAL_BEFORE_TRIGGER_S, window_end if math.isfinite(window_end) else None)
    metrics["mrm_window_closed_by"] = closed_by
    metrics["mrm_blocking"] = blocking
    if blocking:
        out["invalid_reasons"].append("mrm_critical")

    engaged = result.get("engaged_at_sim_s")
    hidden = ndt_hidden_warns(run_dir / "diag_warns.csv", engaged if engaged is not None else critical_sim[0],
                              critical_sim[1])
    metrics["ndt_hidden_warns"] = hidden
    if hidden:
        out["invalid_reasons"].append("ndt_warn")

    ratio = run.get("sim_wall_ratio_critical_min5s")
    if ratio is not None and ratio < RATIO_MIN:
        out["invalid_reasons"].append("time_ratio")

    if (run_dir / "ns3_lag.csv").exists():
        window = lag_stats(run_dir / "ns3_lag.csv", *critical_wall) if None not in critical_wall else None
        metrics["ns3_lag_critical"] = window
        if lag_ok(window) is False:
            out["invalid_reasons"].append("ns3_lag")
    metrics.update(common_metrics(run_dir, critical_wall if None not in critical_wall else None))

    judge = load_judge(judge_spec)
    verdict = judge(run_dir) if judge else provisional_judge(metrics)
    metrics["unacceptable_d11_reference"] = run.get("unacceptable")
    out["metrics"] = metrics
    out["verdict"] = verdict
    return out


def assess_load(run_dir: pathlib.Path, result: dict) -> dict:
    out = {"invalid_reasons": [], "metrics": {}}
    reason = status_reason(result.get("status", "error"))
    if reason:
        out["invalid_reasons"].append(reason)
        return out
    window = (result.get("measure_from_wall_s"), result.get("measure_to_wall_s"))
    if None in window:
        out["invalid_reasons"].append("analysis")
        return out
    pairs = read_clock(run_dir / "clock.csv")
    windows = ratio_windows(pairs, wall_from=window[0], wall_to=window[1])
    onset = ratio_onset(windows)
    metrics = {"status": result["status"], "measure_wall_s": window,
               "sim_wall_ratio_min5s": min((r for _, r in windows), default=None),
               "sim_wall_ratio_onset_from_measure_start_s": onset - window[0] if onset is not None else None}
    if (run_dir / "ns3_lag.csv").exists():
        stats = lag_stats(run_dir / "ns3_lag.csv", *window)
        metrics["ns3_lag_measure"] = stats
        if lag_ok(stats) is False:
            out["invalid_reasons"].append("ns3_lag")
    metrics.update(common_metrics(run_dir, window))
    out["metrics"] = metrics
    return out


def common_metrics(run_dir: pathlib.Path, wall_window: tuple | None) -> dict:
    metrics = {"relay": relay_counts(run_dir / "relay.csv")}
    if (run_dir / "relay_parts.csv").exists():
        metrics["relay_parts"] = relay_part_counts(run_dir / "relay_parts.csv")
    summary = run_dir / "ns3_summary.json"
    if summary.exists():
        ns3 = json.loads(summary.read_text())
        metrics["ns3_whole_run"] = {k: ns3.get(k) for k in ("stop_reason", "lag", "link", "tech", "ready_sim_us")}
    metrics["cpu_run"] = cpu_summary(run_dir / "cpu.csv")
    metrics["gpu_run"] = gpu_summary(run_dir / "gpu.csv")
    if wall_window:
        metrics["cpu_window"] = cpu_summary(run_dir / "cpu.csv", *wall_window)
        metrics["gpu_window"] = gpu_summary(run_dir / "gpu.csv", *wall_window)
    return metrics
