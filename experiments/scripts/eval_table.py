from __future__ import annotations

import copy
import dataclasses
import pathlib
from typing import Callable

import yaml

NO_DATA_REASONS = {"startup", "autoware_died", "localization", "engage", "not_triggered", "ns3_start", "analysis"}
QUALITY_REASONS = {"ns3_lag", "time_ratio", "mrm_critical", "ndt_warn"}

KINDS = ("scenario", "load", "drive")
POLICIES = ("retry", "mark")


@dataclasses.dataclass
class Condition:

    id: str
    kind: str
    params: dict
    delay_ms: float
    repeats: int
    group: str

    @property
    def link_mode(self) -> str:
        return self.params.get("link_mode", "direct")

    def run_name(self, repeat: int, attempt: int) -> str:
        return f"{self.id}/r{repeat + 1}_a{attempt}"


@dataclasses.dataclass
class Group:

    id: str
    kind: str
    params: dict
    repeats: int
    delays_ms: list | None = None
    sweep: dict | None = None
    limit_of: dict | None = None

    def condition(self, delay_ms: float) -> Condition:
        params = copy.deepcopy(self.params)
        params["delay_ms"] = delay_ms
        if delay_ms and params.get("link_mode", "direct") == "direct":
            raise ValueError(f"{self.id}: delay {delay_ms} ms needs link_mode passthrough or ns3")
        return Condition(id=f"{self.id}_d{int(round(delay_ms)):04d}", kind=self.kind, params=params,
                         delay_ms=float(delay_ms), repeats=self.repeats, group=self.id)


@dataclasses.dataclass
class Table:
    name: str
    request: str
    evaluation: int
    kind: str
    policy: str
    max_retries: int
    max_no_data_retries: int
    judge: str
    groups: list
    source: dict


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


GROUP_KEYS = {"id", "delays_ms", "sweep", "limit_of", "repeats", "kind", "matrix"}


def load_table(path: pathlib.Path) -> Table:
    source = yaml.safe_load(path.read_text())
    return parse_table(source)


def set_path(params: dict, dotted: str, value) -> None:
    *parents, last = dotted.split(".")
    for key in parents:
        params = params.setdefault(key, {})
    params[last] = value


def expand_matrix(item: dict) -> list[dict]:
    if "matrix" not in item:
        return [item]
    items = [{k: v for k, v in item.items() if k != "matrix"}]
    for dotted, values in item["matrix"].items():
        short = dotted.split(".")[-1]
        expanded = []
        for base in items:
            for value in values:
                new = copy.deepcopy(base)
                new["id"] = f"{base['id']}_{short}{value}"
                set_path(new, dotted, value)
                expanded.append(new)
        items = expanded
    return items


def parse_table(source: dict) -> Table:
    kind = source.get("kind", "scenario")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}: {kind}")
    policy = source.get("policy", {})
    invalid = policy.get("invalid", "retry")
    if invalid not in POLICIES:
        raise ValueError(f"policy.invalid must be one of {POLICIES}: {invalid}")
    defaults = source.get("defaults", {})
    groups = []
    seen = set()
    items = [expanded for item in source["conditions"] for expanded in expand_matrix(item)]
    for item in items:
        if item["id"] in seen:
            raise ValueError(f"duplicate condition id {item['id']}")
        seen.add(item["id"])
        params = deep_merge(defaults, {k: v for k, v in item.items() if k not in GROUP_KEYS})
        kinds = [k for k in ("delays_ms", "sweep", "limit_of") if k in item]
        if len(kinds) > 1:
            raise ValueError(f"{item['id']}: use only one of delays_ms, sweep, limit_of")
        group = Group(id=item["id"], kind=item.get("kind", kind), params=params,
                      repeats=int(item.get("repeats", defaults.get("repeats", 1))))
        if "sweep" in item:
            sweep = item["sweep"]
            coarse = sorted(float(d) for d in sweep["coarse_ms"])
            group.sweep = {"coarse_ms": coarse, "refine_ms": [float(s) for s in sweep.get("refine_ms", [])]}
        elif "limit_of" in item:
            ref = item["limit_of"]
            ref = {"id": ref} if isinstance(ref, str) else dict(ref)
            if ref["id"] not in seen or ref["id"] == item["id"]:
                raise ValueError(f"{item['id']}: limit_of must name a sweep written above it: {ref['id']}")
            ref.setdefault("pick", ["limit", "previous"])
            group.limit_of = ref
        else:
            group.delays_ms = [float(d) for d in item.get("delays_ms", params.get("delays_ms", [params.get("delay_ms", 0.0)]))]
        params.pop("delays_ms", None)
        params.pop("repeats", None)
        params.pop("delay_ms", None)
        groups.append(group)
    sweeps = {g.id for g in groups if g.sweep}
    for g in groups:
        if g.limit_of and g.limit_of["id"] not in sweeps:
            raise ValueError(f"{g.id}: limit_of {g.limit_of['id']} is not a sweep")
    return Table(name=source["name"], request=source.get("request", ""), evaluation=int(source.get("evaluation", 0)),
                 kind=kind, policy=invalid, max_retries=int(policy.get("max_retries", 3)),
                 max_no_data_retries=int(policy.get("max_no_data_retries", 3)),
                 judge=source.get("judge", "provisional"), groups=groups, source=source)


def should_retry(summary: dict, policy: str) -> bool:
    if summary["valid"]:
        return False
    reasons = set(summary["invalid_reasons"])
    return bool(reasons & NO_DATA_REASONS) or (policy == "retry" and bool(reasons & QUALITY_REASONS))


RunFn = Callable[[Condition, int, int], dict]


def run_condition(condition: Condition, run: RunFn, policy: str, max_retries: int,
                  max_no_data_retries: int = 3) -> list[dict]:
    summaries = []
    for repeat in range(condition.repeats):
        attempt = quality = no_data = 0
        while True:
            summary = run(condition, repeat, attempt)
            summary["retries"] = attempt
            summaries.append(summary)
            if not should_retry(summary, policy):
                break
            if set(summary["invalid_reasons"]) & NO_DATA_REASONS:
                no_data += 1
                if no_data > max_no_data_retries:
                    break
            else:
                quality += 1
                if quality > max_retries:
                    break
            attempt += 1
    return summaries


def outcome(summaries: list[dict]) -> dict:
    final = {}
    for s in summaries:
        final[s["repeat"]] = s
    valid = [s for s in final.values() if s["valid"]]
    unacceptable = [s for s in valid if s.get("unacceptable")]
    return {"n_runs": len(summaries), "n_valid": len(valid), "n_unacceptable": len(unacceptable),
            "n_repeats": len(final), "incomplete": len(valid) < len(final),
            "acceptable": bool(valid) and not unacceptable}


def run_sweep(group: Group, test: Callable[[float], dict]) -> dict:
    results = {}
    for delay in group.sweep["coarse_ms"]:
        results[delay] = test(delay)
    failing = [d for d in sorted(results) if not results[d]["acceptable"]]
    record = {"coarse": {str(d): results[d] for d in sorted(results)}, "refine": []}
    if not failing:
        record.update({"limit_ms": max(results), "first_unacceptable_ms": None, "limit_is_lower_bound": True})
        return record
    d_ng = failing[0]
    below = [d for d in results if d < d_ng]
    record["non_monotonic_ms"] = [d for d in sorted(results) if d > d_ng and results[d]["acceptable"]]
    if not below:
        record.update({"limit_ms": None, "first_unacceptable_ms": d_ng, "limit_is_lower_bound": False})
        return record
    d_ok = max(below)
    for step in group.sweep["refine_ms"]:
        mid = d_ok + step
        if mid >= d_ng:
            continue
        result = results.get(mid) or test(mid)
        results[mid] = result
        record["refine"].append({"step_ms": step, "delay_ms": mid, **result})
        if result["acceptable"]:
            d_ok = mid
        else:
            d_ng = mid
    record.update({"limit_ms": d_ok, "first_unacceptable_ms": d_ng, "limit_is_lower_bound": False,
                   "tested_ms": sorted(results)})
    return record


def limit_delays(ref: dict, sweep_record: dict) -> list[float]:
    limit = sweep_record.get("limit_ms")
    if limit is None:
        return []
    tested = sorted(float(d) for d in sweep_record.get("tested_ms", [float(k) for k in sweep_record["coarse"]]))
    delays = []
    for pick in ref["pick"]:
        if pick == "limit":
            delays.append(limit)
        elif pick == "previous":
            lower = [d for d in tested if d < limit]
            if lower:
                delays.append(max(lower))
        else:
            delays.append(float(pick))
    return sorted(set(delays))
