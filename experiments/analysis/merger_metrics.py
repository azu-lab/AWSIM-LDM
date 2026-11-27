import csv
import pathlib
import statistics


def _int(value: str) -> int | None:
    return int(value) if value not in ("", None) else None


def _describe(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "median": round(statistics.median(values), 3),
            "p99": round(ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))], 3),
            "max": round(ordered[-1], 3)}


def merger_stats(path: pathlib.Path, wall_from_us: int | None = None, wall_to_us: int | None = None) -> dict | None:
    path = pathlib.Path(path)
    if not path.exists():
        return None
    with path.open() as f:
        rows = [r for r in csv.DictReader(f)
                if (wall_from_us is None or int(r["t_wall_us"]) >= wall_from_us)
                and (wall_to_us is None or int(r["t_wall_us"]) <= wall_to_us)]
    cycles = [r for r in rows if r["event"] == "fused"]
    with_v2x = [r for r in cycles if (_int(r["n_appended"]) or 0) > 0]
    longest_ns, gap_start = 0, None
    for r in cycles:
        t = int(r["t_now_ns"])
        if (_int(r["n_appended"]) or 0) > 0:
            if gap_start is not None:
                longest_ns = max(longest_ns, t - gap_start)
            gap_start = None
        elif gap_start is None:
            gap_start = t
    if gap_start is not None and cycles:
        longest_ns = max(longest_ns, int(cycles[-1]["t_now_ns"]) - gap_start)
    return {
        "cycles": len(cycles),
        "cycles_with_v2x": len(with_v2x),
        "cycles_without_v2x": len(cycles) - len(with_v2x),
        "stale_drops": sum(r["dropped_stale"] == "1" for r in cycles),
        "fallback_cycles": sum(r["event"] == "fallback" for r in rows),
        "external_messages": sum(r["event"] == "external" for r in rows),
        "longest_without_v2x_s": round(longest_ns * 1e-9, 3),
        "appended_age_ms": _describe([float(r["external_age_ms"]) for r in with_v2x]),
        "n_internal": _describe([float(r["n_internal"]) for r in cycles]),
        "proc_us": _describe([float(r["proc_us"]) for r in cycles if r["proc_us"]]),
    }
