#!/usr/bin/env python3

import argparse
import json
import math
import pathlib
import re
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_figs as ef
import eval_metrics as em
from paper_figs import COLUMN_WIDTH_IN, INK, INK_SECONDARY, save, style_axes

EVAL3_RE = re.compile(r"^(S\d)_(onboard|fused_(?:direct|wifi|nr)(?:_heavy)?)$")
REFERENCE_RE = re.compile(r"^(S\d)_(direct|wifi|nr)$")
SERIES = ["onboard", "fused_direct", "fused_wifi", "fused_nr", "fused_wifi_heavy", "fused_nr_heavy",
          "v2x_direct", "v2x_wifi", "v2x_nr"]
SLOTS = ["onboard", "direct", "wifi", "nr", "wifi_heavy", "nr_heavy"]
SLOT_LABEL = {"onboard": "On-board\nonly", "direct": "Ideal\n(direct)", "wifi": "802.11p", "nr": "5G NR",
              "wifi_heavy": "802.11p\n(heavy)", "nr_heavy": "5G NR\n(heavy)"}
SLOT_COLOR = {"onboard": INK_SECONDARY, "direct": ef.METHOD_COLOR["none"], "wifi": ef.METHOD_COLOR["wifi"],
              "nr": ef.METHOD_COLOR["nr"], "wifi_heavy": ef.METHOD_COLOR["wifi"], "nr_heavy": ef.METHOD_COLOR["nr"]}
SLOT_MARKER = {"onboard": "s", "direct": "o", "wifi": "^", "nr": "D", "wifi_heavy": "^", "nr_heavy": "D"}
REASONS = ["collision", "aeb_only", "pet_only"]
REASON_HATCH = {"collision": None, "aeb_only": "////", "pet_only": "xxxx"}
REASON_LABEL = {"collision": "collision", "aeb_only": "AEB (no collision)", "pet_only": "PET < 1.0 s only"}


def parse_group(group: str, evaluation: int) -> tuple[str, str] | None:
    if evaluation == 3:
        m = EVAL3_RE.match(group)
        return None if not m else (m.group(1), m.group(2))
    m = REFERENCE_RE.match(group)
    return None if not m else (m.group(1), f"v2x_{m.group(2)}")


def slot_of(series: str) -> str:
    return series.split("_", 1)[1] if series.startswith(("fused_", "v2x_")) else series


def is_reference(series: str) -> bool:
    return series.startswith("v2x_")


def primary_reason(reasons: list[str]) -> str | None:
    if "collision" in reasons:
        return "collision"
    if "aeb" in reasons:
        return "aeb_only"
    if "pet_below_1s" in reasons:
        return "pet_only"
    return None


def run_row(summary: dict, run_dir: pathlib.Path, scenario: str, series: str) -> dict:
    v = summary.get("verdict") or {}
    lag = v.get("ns3_lag_critical") or {}
    mc, mr = v.get("merger_critical") or {}, v.get("merger_run") or {}
    reasons = v.get("unacceptable_reasons") or []
    return {
        "run": f"{run_dir.parent.parent.name}/{run_dir.parent.name}/{run_dir.name}",
        "source": "eval2_reference" if is_reference(series) else "eval3", "group": summary["group"],
        "scenario": scenario, "series": series, "repeat": summary["repeat"] + 1, "attempt": summary["attempt"],
        "status": summary.get("status"), "valid": summary["valid"],
        "invalid_reasons": ";".join(summary.get("invalid_reasons") or []), "unacceptable": summary.get("unacceptable"),
        "unacceptable_reasons": ";".join(reasons), "primary_reason": primary_reason(reasons),
        "collision": v.get("collision"), "aeb": v.get("aeb_in_critical"), "t_collision_s": v.get("t_collision_s"),
        "t_aeb_first_s": v.get("t_aeb_first_s"), "pet_s": v.get("pet_s"), "pet_lower_bound_s": v.get("pet_lower_bound_s"),
        "min_gap_m": v.get("min_gap_m"), "min_ttc_s": v.get("min_ttc_s"), "ego_max_decel_mps2": v.get("ego_max_decel_mps2"),
        "ego_min_speed_mps": v.get("ego_min_speed_mps"),
        "first_reaction_s": v.get("first_reaction_s"), "first_reaction_module": v.get("first_reaction_module"),
        "first_reaction_distance_m": v.get("first_reaction_distance_m"),
        **{k: v.get(k) for k in ("actor_first_detection_s", "actor_first_tracking_s", "actor_first_final_s",
                                 "tracker_confirm_s", "actor_first_v2x_s", "actor_first_fused_onboard_s",
                                 "actor_first_fused_v2x_s", "actor_first_source", "aoi_median_ms")},
        "aoi_critical_median_ms": (v.get("aoi_critical_ms") or {}).get("median"),
        "loss_ratio": (v.get("link") or {}).get("loss_ratio"),
        "merger_critical_cycles": mc.get("cycles"), "merger_critical_without_v2x": mc.get("cycles_without_v2x"),
        "merger_critical_stale_drops": mc.get("stale_drops"),
        "merger_critical_longest_without_v2x_s": mc.get("longest_without_v2x_s"),
        "merger_critical_appended_age_max_ms": (mc.get("appended_age_ms") or {}).get("max"),
        "merger_run_cycles": mr.get("cycles"), "merger_run_without_v2x": mr.get("cycles_without_v2x"),
        "merger_run_stale_drops": mr.get("stale_drops"),
        "merger_run_longest_without_v2x_s": mr.get("longest_without_v2x_s"),
        "merger_run_fallback_cycles": mr.get("fallback_cycles"),
        "mrm_after_reaction": len(v.get("mrm_after_guard") or []),
        "sim_wall_ratio_min": v.get("sim_wall_ratio_min"),
        "ns3_lag_max_ms": None if lag.get("max_us") is None else lag["max_us"] / 1000.0,
        "ns3_lag_over_1ms_ratio": lag.get("over_1ms_ratio"),
        "run_total_s": (summary.get("durations_s") or {}).get("run_total"),
        "ws_rage_head": ((summary.get("versions") or {}).get("ws_rage") or {}).get("head"),
    }


def slots_of(series: list[str]) -> list[str]:
    return [s for s in SLOTS if any(slot_of(x) == s for x in series)]


def load_runs(eval3: list[pathlib.Path], reference: list[pathlib.Path],
              series: list[str] | None = None) -> list[dict]:
    rows = []
    for paths, evaluation in ((eval3, 3), (reference, 2)):
        for d in ef.run_dirs(paths, "summary.json"):
            summary = json.loads((d / "summary.json").read_text())
            if summary.get("evaluation") != evaluation or summary.get("kind") != "scenario":
                continue
            if evaluation == 2 and summary.get("delay_ms") != 0.0:
                continue
            parsed = parse_group(summary["group"], evaluation)
            if parsed is None or (series is not None and parsed[1] not in series):
                continue
            rows.append(run_row(summary, d, *parsed))
    return sorted(rows, key=lambda r: (r["scenario"], SERIES.index(r["series"]), r["repeat"], r["attempt"]))


def _median(values: list) -> float | None:
    values = [x for x in values if x is not None]
    return round(statistics.median(values), 3) if values else None


def _min(values: list) -> float | None:
    values = [x for x in values if x is not None]
    return round(min(values), 3) if values else None


def _max(values: list) -> float | None:
    values = [x for x in values if x is not None]
    return round(max(values), 3) if values else None


def _sum(values: list) -> int | None:
    values = [x for x in values if x is not None]
    return sum(values) if values else None


def pet_or_bound(r: dict) -> float | None:
    if r.get("collision"):
        return None
    return r["pet_s"] if r.get("pet_s") is not None else r.get("pet_lower_bound_s")


def _count(values: list) -> str:
    present = [x for x in values if x is not None]
    return ";".join(f"{k}:{present.count(k)}" for k in sorted(set(present), key=str))


def condition_table(runs: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["scenario"], r["series"]) for r in runs}, key=lambda k: (k[0], SERIES.index(k[1])))
    for scenario, series in keys:
        group = [r for r in runs if (r["scenario"], r["series"]) == (scenario, series)]
        valid = [r for r in group if r["valid"]]
        invalid = [x for r in group if not r["valid"] for x in r["invalid_reasons"].split(";") if x]
        reasons = [x for r in valid for x in r["unacceptable_reasons"].split(";") if x]
        n_unacc = sum(bool(r["unacceptable"]) for r in valid)
        out.append({
            "scenario": scenario, "series": series, "source": group[0]["source"],
            "n_attempts": len(group), "n_valid": len(valid), "n_unacceptable": n_unacc,
            "unacceptable_ratio": round(n_unacc / len(valid), 3) if valid else None,
            "n_collision": reasons.count("collision"), "n_aeb": reasons.count("aeb"),
            "n_pet_below_1s": reasons.count("pet_below_1s"),
            **{f"n_primary_{k}": sum(r["primary_reason"] == k for r in valid) for k in REASONS},
            "invalid_reasons": ";".join(f"{k}:{invalid.count(k)}" for k in sorted(set(invalid))),
            "pet_median_s": _median([pet_or_bound(r) for r in valid]),
            "pet_min_s": _min([pet_or_bound(r) for r in valid]),
            "pet_max_s": _max([pet_or_bound(r) for r in valid]),
            "min_gap_median_m": _median([r["min_gap_m"] for r in valid]),
            "min_gap_min_m": _min([r["min_gap_m"] for r in valid]),
            "ego_max_decel_median_mps2": _median([r["ego_max_decel_mps2"] for r in valid]),
            "first_reaction_median_s": _median([r["first_reaction_s"] for r in valid]),
            "first_reaction_min_s": _min([r["first_reaction_s"] for r in valid]),
            "first_reaction_max_s": _max([r["first_reaction_s"] for r in valid]),
            "n_no_reaction": sum(r["first_reaction_s"] is None for r in valid),
            "first_reaction_modules": _count([r["first_reaction_module"] for r in valid]),
            "actor_first_final_median_s": _median([r["actor_first_final_s"] for r in valid]),
            "actor_first_fused_onboard_median_s": _median([r["actor_first_fused_onboard_s"] for r in valid]),
            "actor_first_fused_v2x_median_s": _median([r["actor_first_fused_v2x_s"] for r in valid]),
            "actor_first_sources": _count([r["actor_first_source"] for r in valid]),
            "aoi_median_ms": _median([r["aoi_median_ms"] for r in valid]),
            "aoi_critical_median_ms": _median([r["aoi_critical_median_ms"] for r in valid]),
            "loss_ratio_median": _median([r["loss_ratio"] for r in valid]),
            "loss_ratio_max": _max([r["loss_ratio"] for r in valid]),
            "merger_critical_without_v2x_sum": _sum([r["merger_critical_without_v2x"] for r in valid]),
            "merger_critical_stale_drops_sum": _sum([r["merger_critical_stale_drops"] for r in valid]),
            "merger_critical_longest_without_v2x_max_s": _max([r["merger_critical_longest_without_v2x_s"]
                                                              for r in valid]),
            "merger_critical_appended_age_max_ms": _max([r["merger_critical_appended_age_max_ms"] for r in valid]),
            "merger_run_without_v2x_sum": _sum([r["merger_run_without_v2x"] for r in valid]),
            "merger_run_stale_drops_sum": _sum([r["merger_run_stale_drops"] for r in valid]),
            "merger_run_longest_without_v2x_max_s": _max([r["merger_run_longest_without_v2x_s"] for r in valid]),
            "mrm_after_reaction_runs": sum(r["mrm_after_reaction"] > 0 for r in valid),
            "sim_wall_ratio_min": _min([r["sim_wall_ratio_min"] for r in valid]),
            "ns3_lag_max_ms": _max([r["ns3_lag_max_ms"] for r in valid]),
        })
    return out


def fused_vs_reference_table(conditions: list[dict]) -> list[dict]:
    keys = ["n_valid", "n_unacceptable", "first_reaction_median_s", "pet_median_s", "min_gap_median_m",
            "aoi_median_ms", "loss_ratio_median"]
    rows = []
    for c in conditions:
        if not c["series"].startswith("fused_") or c["series"].endswith("_heavy"):
            continue
        ref = next((r for r in conditions if (r["scenario"], r["series"]) ==
                    (c["scenario"], "v2x_" + slot_of(c["series"]))), None)
        row = {"scenario": c["scenario"], "link": slot_of(c["series"]),
               "fused_modules": c["first_reaction_modules"], "v2x_only_modules": None if ref is None
               else ref["first_reaction_modules"]}
        for k in keys:
            row[f"fused_{k}"] = c[k]
            row[f"v2x_only_{k}"] = None if ref is None else ref[k]
        for k in ("first_reaction_median_s", "pet_median_s", "min_gap_median_m"):
            row[f"{k}_fused_minus_v2x_only"] = (None if ref is None or c[k] is None or ref[k] is None
                                                else round(c[k] - ref[k], 3))
        rows.append(row)
    return rows


def ideal_vs_real_table(conditions: list[dict]) -> list[dict]:
    keys = ["first_reaction_median_s", "pet_median_s", "min_gap_median_m", "aoi_median_ms"]
    rows = []
    for c in conditions:
        if not c["series"].startswith("fused_"):
            continue
        base = next((b for b in conditions if (b["scenario"], b["series"]) == (c["scenario"], "fused_direct")), None)
        row = {"scenario": c["scenario"], "series": c["series"], "n_valid": c["n_valid"],
               "n_unacceptable": c["n_unacceptable"], "loss_ratio_median": c["loss_ratio_median"],
               "first_reaction_modules": c["first_reaction_modules"],
               "merger_critical_without_v2x_sum": c["merger_critical_without_v2x_sum"],
               "merger_critical_stale_drops_sum": c["merger_critical_stale_drops_sum"],
               "merger_run_longest_without_v2x_max_s": c["merger_run_longest_without_v2x_max_s"]}
        for k in keys:
            row[k] = c[k]
            row[f"{k}_minus_direct"] = (None if base is None or c[k] is None or base[k] is None
                                        else round(c[k] - base[k], 3))
        rows.append(row)
    return rows


def validity_table(runs: list[dict]) -> list[dict]:
    rows = []
    for group in dict.fromkeys(r["group"] for r in runs if r["source"] == "eval3"):
        items = [r for r in runs if r["group"] == group and r["source"] == "eval3"]
        reasons = [x for r in items if not r["valid"] for x in r["invalid_reasons"].split(";") if x]
        rows.append({"group": group, "attempts": len(items), "valid": sum(r["valid"] for r in items),
                     "invalid": sum(not r["valid"] for r in items),
                     "invalid_reasons": ";".join(f"{k}:{reasons.count(k)}" for k in sorted(set(reasons))),
                     "valid_with_mrm_after_reaction": sum(r["valid"] and r["mrm_after_reaction"] > 0 for r in items),
                     "run_total_median_s": _median([r["run_total_s"] for r in items])})
    return rows


VERDICT_REASONS = {"collision": "n_collision", "aeb": "n_aeb", "pet_below_1s": "n_pet_below_1s"}


def verdict_condition_table(runs: list[dict]) -> list[dict]:
    out = []
    for c in condition_table(runs):
        out.append({k: c[k] for k in ("scenario", "series", "n_attempts", "n_valid")}
                   | {"n_acceptable": c["n_valid"] - c["n_unacceptable"], "n_unacceptable": c["n_unacceptable"]}
                   | {k: c[k] for k in VERDICT_REASONS.values()}
                   | {f"n_primary_{k}": c[f"n_primary_{k}"] for k in REASONS}
                   | {"invalid_reasons": c["invalid_reasons"]})
    return out


def verdict_run_table(runs: list[dict]) -> list[dict]:
    return [{"scenario": r["scenario"], "series": r["series"], "repeat": r["repeat"], "attempt": r["attempt"],
             "run": r["run"], "acceptable": not r["unacceptable"], "unacceptable_reasons": r["unacceptable_reasons"],
             "primary_reason": r["primary_reason"], "collision": r["collision"], "aeb": r["aeb"],
             "pet_s": r["pet_s"], "pet_lower_bound_s": r["pet_lower_bound_s"], "min_gap_m": r["min_gap_m"]}
            for r in runs if r["valid"]]


def _x(slot: str, reference: bool, has_reference: bool, k: int, n: int, slots: list[str] = SLOTS) -> float:
    base = slots.index(slot) + ((0.17 if reference else -0.17) if has_reference else 0.0)
    return base + (k - (n - 1) / 2) * 0.07


def _slots_with_reference(runs: list[dict], scenario: str) -> set[str]:
    return {slot_of(r["series"]) for r in runs if r["scenario"] == scenario and is_reference(r["series"])}


def _legend_handles(with_reasons: bool, series: list[str] = SERIES) -> list:
    slots = slots_of(series)
    handles = [Line2D([], [], marker=SLOT_MARKER[s], color=SLOT_COLOR[s], linestyle="none", markersize=4,
                      label=SLOT_LABEL[s].replace("\n", " ")) for s in ("onboard", "direct", "wifi", "nr")
               if s in slots or f"{s}_heavy" in slots]
    if any(is_reference(x) for x in series):
        handles += [Line2D([], [], marker="o", color=INK_SECONDARY, markerfacecolor=INK_SECONDARY, linestyle="none",
                           markersize=4, label="filled: eval. 3 (on-board / fused)"),
                    Line2D([], [], marker="o", color=INK_SECONDARY, markerfacecolor="white", linestyle="none",
                           markersize=4, label="hollow: V2X only (eval. 2, ref.)")]
    if with_reasons:
        handles += [Patch(facecolor="white", edgecolor=INK, hatch=REASON_HATCH[k] or "", linewidth=0.6,
                          label=REASON_LABEL[k]) if REASON_HATCH[k] else
                    Patch(facecolor=INK_SECONDARY, edgecolor=INK, linewidth=0.6, label=REASON_LABEL[k])
                    for k in REASONS]
    return handles


def fig_outcome(runs: list[dict], conditions: list[dict], out: pathlib.Path, series_list: list[str] = SERIES,
                name: str = "fig_eval3_outcome") -> None:
    slots = slots_of(series_list)
    scenarios = sorted({r["scenario"] for r in runs})
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(2 * COLUMN_WIDTH_IN, 1.6 * len(scenarios) + 0.9),
                             sharex=True, squeeze=False, gridspec_kw={"width_ratios": [1.35, 1]})
    floor = -1.5
    for i, scenario in enumerate(scenarios):
        ax, bx = axes[i]
        refs = _slots_with_reference(runs, scenario)
        for series in series_list:
            items = [r for r in runs if r["scenario"] == scenario and r["series"] == series and r["valid"]]
            slot, ref = slot_of(series), is_reference(series)
            color = SLOT_COLOR[slot]
            for k, r in enumerate(items):
                x = _x(slot, ref, slot in refs, k, len(items), slots)
                if r["collision"]:
                    ax.plot(x, floor, marker="x", color=color, markersize=4.5, markeredgewidth=1.0, linestyle="none")
                    continue
                pet = pet_or_bound(r)
                if pet is None:
                    continue
                ax.plot(x, pet, marker=SLOT_MARKER[slot], linestyle="none", markersize=4, markeredgecolor=color,
                        markeredgewidth=0.9, markerfacecolor="white" if ref else color)
                if r["aeb"]:
                    ax.annotate("AEB", (x, pet), xytext=(-4, 0), textcoords="offset points", fontsize=5,
                                color=INK_SECONDARY, ha="right", va="center")
            row = next((c for c in conditions if (c["scenario"], c["series"]) == (scenario, series)), None)
            if row is None or not row["n_valid"]:
                continue
            x = _x(slot, ref, slot in refs, 0, 1, slots)
            bottom = 0.0
            for reason in REASONS:
                h = row[f"n_primary_{reason}"] / row["n_valid"]
                if h <= 0:
                    continue
                bx.bar(x, h, width=0.3, bottom=bottom, color="white" if ref or REASON_HATCH[reason] else color,
                       edgecolor=color, hatch=REASON_HATCH[reason], linewidth=0.8)
                bottom += h
            if bottom == 0.0:
                bx.plot([x - 0.15, x + 0.15], [0, 0], color=color, linewidth=1.6, solid_capstyle="butt")
            bx.annotate(f"{row['n_unacceptable']}/{row['n_valid']}", (x, bottom), xytext=(0, 2),
                        textcoords="offset points", fontsize=5.5, color=INK, ha="center", va="bottom")
        ax.axhline(em.PET_UNACCEPTABLE_S, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
        ax.axhspan(floor - 0.4, floor + 0.4, color=ef.GRID, alpha=0.35, linewidth=0)
        ax.annotate("collision", (0.995, floor), xycoords=("axes fraction", "data"), fontsize=5.5,
                    color=INK_SECONDARY, ha="right", va="center")
        ax.annotate("PET = 1.0 s", (0.995, em.PET_UNACCEPTABLE_S), xycoords=("axes fraction", "data"), fontsize=5.5,
                    color=INK_SECONDARY, ha="right", va="bottom")
        ax.set_ylim(floor - 0.5, 6.5)
        ax.set_ylabel(f"{scenario}: PET (s)")
        bx.set_ylim(0, 1.25)
        bx.set_yticks([0, 0.5, 1.0])
        bx.set_ylabel("Unacceptable ratio")
        for a in (ax, bx):
            style_axes(a)
    for a in axes[-1]:
        a.set_xticks(range(len(slots)), [SLOT_LABEL[s] for s in slots], fontsize=6)
        a.set_xlim(-0.6, len(slots) - 0.4)
    handles = _legend_handles(True, series_list)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles) if len(handles) <= 6 else 5, frameon=False,
               fontsize=6, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    save(fig, out, name)


def fig_reaction(runs: list[dict], out: pathlib.Path, series_list: list[str] = SERIES) -> None:
    slots = slots_of(series_list)
    scenarios = sorted({r["scenario"] for r in runs})
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(2 * COLUMN_WIDTH_IN, 1.5 * len(scenarios) + 0.7),
                             sharex=True, squeeze=False)
    for ax, scenario in zip(axes[:, 0], scenarios):
        refs = _slots_with_reference(runs, scenario)
        items_all = [r for r in runs if r["scenario"] == scenario and r["valid"]]
        values = [r[k] for r in items_all for k in ("first_reaction_s", "actor_first_final_s",
                                                     "actor_first_fused_onboard_s")
                  if r[k] is not None and not (k == "actor_first_final_s" and r["series"] != "onboard")]
        top = max(values + [1.0]) * 1.15
        for series in series_list:
            items = [r for r in items_all if r["series"] == series]
            slot, ref = slot_of(series), is_reference(series)
            color = SLOT_COLOR[slot]
            for k, r in enumerate(items):
                x = _x(slot, ref, slot in refs, k, len(items), slots)
                seen = r["actor_first_final_s"] if series == "onboard" else r["actor_first_fused_onboard_s"]
                if seen is not None:
                    ax.plot(x, seen, marker="_", color=INK_SECONDARY, markersize=7, markeredgewidth=1.2,
                            linestyle="none")
                if r["first_reaction_s"] is None:
                    ax.plot(x, top, marker="x", color=color, markersize=4.5, linestyle="none")
                    continue
                ax.plot(x, r["first_reaction_s"], marker=SLOT_MARKER[slot], linestyle="none", markersize=4,
                        markeredgecolor=color, markeredgewidth=0.9, markerfacecolor="white" if ref else color)
        ax.set_ylim(bottom=min([0.0] + [v for v in values if v < 0]) - 0.3, top=top * 1.05)
        ax.set_ylabel(f"{scenario}: time from\ntrigger (s)", fontsize=7)
        style_axes(ax)
    axes[-1, 0].set_xticks(range(len(slots)), [SLOT_LABEL[s] for s in slots], fontsize=6)
    axes[-1, 0].set_xlim(-0.6, len(slots) - 0.4)
    handles = _legend_handles(False, series_list) + [
        Line2D([], [], marker="_", color=INK_SECONDARY, linestyle="none", markersize=7, markeredgewidth=1.2,
               label="actor first in on-board output"),
        Line2D([], [], marker="x", color=INK_SECONDARY, linestyle="none", markersize=4.5, label="no reaction")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=6, handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    save(fig, out, "fig_eval3_reaction")


class RunContext:

    def __init__(self, run_dir: pathlib.Path):
        self.run_dir = run_dir
        summary = json.loads((run_dir / "summary.json").read_text())
        self.verdict = summary.get("verdict") or {}
        self.t0 = self.verdict["t_trigger_sim_s"]
        self.t_end = self.t0 + self.verdict["critical_end_s"]
        self.actor_info = json.loads((run_dir / "awsim_scenario_actors.json").read_text())["actors"][0]
        statics_path = run_dir / "awsim_static_vehicles.json"
        self.statics = json.loads(statics_path.read_text()).get("vehicles", []) if statics_path.exists() else []
        ego_items, actors = em.read_trajectory(run_dir / "awsim_trajectory.csv")
        self.ego, self.actor = em.Track(ego_items), em.Track(actors[self.actor_info["id"]])
        self.clock = em.WallToSim(run_dir / "clock.csv")
        trigger = next(e for e in em.read_rows(run_dir / "awsim_scenario_events.csv") if e["event"] == "trigger")
        self.ego_s_trigger = float(trigger["ego_s"])
        self.ego_distance_trigger = float(trigger["ego_distance"])
        scenario = json.loads((run_dir / "scenario.json").read_text())
        self.stop_line_s = ((scenario["resolved"]["ego"].get("stop_line") or {}).get("s_m"))

    def in_critical(self, t_sim: float) -> bool:
        return self.t0 - em.CRITICAL_BEFORE_TRIGGER_S <= t_sim <= self.t_end

    def ego_at(self, t_rel: float) -> dict:
        _, _, _, _, speed, s, _ = self.ego.at(self.t0 + t_rel)
        return {"speed_mps": round(speed, 3), "to_conflict_m": round(self.ego_distance_trigger - (s - self.ego_s_trigger), 2),
                "to_stop_line_m": None if self.stop_line_s is None else round(self.stop_line_s - s, 2)}


def duplicate_cycles(messages: dict, ctx: RunContext) -> dict:
    v2x_ids = {bytes(o.object_id.uuid) for _, m in messages.get(em.V2X_TOPIC, []) for o in m.objects}
    actor_uuid = em.ldm_uuid(ctx.actor_info["id"])
    counts = dict.fromkeys(("cycles", "both", "v2x_only", "onboard_only", "neither"), 0)
    first_both = last_both = None
    separations, both_before_reaction = [], 0
    reaction = ctx.verdict.get("first_reaction_s")
    for t_wall, m in messages.get(em.FUSED_TOPIC, []):
        t_sim = ctx.clock(t_wall)
        if not ctx.in_critical(t_sim):
            continue
        counts["cycles"] += 1
        v2x = [o for o in m.objects if bytes(o.object_id.uuid) == actor_uuid]
        onboard = em.classify_objects([o for o in m.objects if bytes(o.object_id.uuid) not in v2x_ids],
                                      em.stamp_s(m.header.stamp), ctx.actor, ctx.statics)
        key = "both" if v2x and onboard else "v2x_only" if v2x else "onboard_only" if onboard else "neither"
        counts[key] += 1
        if key == "both":
            t_rel = round(t_sim - ctx.t0, 3)
            first_both = t_rel if first_both is None else first_both
            last_both = t_rel
            if reaction is not None and t_rel <= reaction:
                both_before_reaction += 1
            pv = em.object_pose(v2x[0])
            separations.append(min(math.hypot(pv[0] - em.object_pose(o)[0], pv[1] - em.object_pose(o)[1])
                                   for o in onboard))
    return {**counts, "both_first_s": first_both, "both_last_s": last_both,
            "both_before_reaction": both_before_reaction,
            "both_separation_median_m": _median(separations), "both_separation_max_m": _max(separations)}


LABELS = {0: "UNKNOWN", 1: "CAR", 2: "TRUCK", 3: "BUS", 4: "TRAILER", 5: "MOTORCYCLE", 6: "BICYCLE", 7: "PEDESTRIAN"}


def _label(o) -> str:
    if not o.classification:
        return "none"
    best = max(o.classification, key=lambda c: c.probability)
    return LABELS.get(best.label, str(best.label))


def _speed(o) -> float:
    k = o.kinematics
    twist = k.twist_with_covariance if hasattr(k, "twist_with_covariance") else k.initial_twist_with_covariance
    return round(math.hypot(twist.twist.linear.x, twist.twist.linear.y), 2)


TARGET_LABELS = {"vehicle": {"CAR", "TRUCK", "BUS"}, "pedestrian": {"PEDESTRIAN"}}
COOPERATE_MODULES = ("intersection", "crosswalk")


def _module_distances(messages: dict, module: str, ctx: RunContext) -> list[tuple[float, float, bool]]:
    out = []
    for t_wall, m in messages.get(f"/planning/cooperate_status/{module}", []):
        if m.statuses:
            out.append((ctx.clock(t_wall) - ctx.t0, min(s.start_distance for s in m.statuses),
                        all(s.safe for s in m.statuses)))
    return out


def _distance_at(series: list[tuple[float, float, bool]], t_rel: float) -> float | None:
    before = [d for t, d, _ in series if t <= t_rel]
    return None if not before or not math.isfinite(before[-1]) else round(before[-1], 2)


def onboard_trace(messages: dict, ctx: RunContext) -> dict:
    out: dict = {}
    targets = TARGET_LABELS[em.actor_kind(ctx.actor_info)]
    modules = {name: _module_distances(messages, name, ctx) for name in COOPERATE_MODULES}
    events = {}
    for name, topic in (("tracking", em.TRACKING_TOPIC), ("final", em.FINAL_TOPIC)):
        first = first_target = None
        labels = []
        for t_wall, m in messages.get(topic, []):
            t_sim = ctx.clock(t_wall)
            if not ctx.in_critical(t_sim):
                continue
            hits = em.classify_objects(m.objects, em.stamp_s(m.header.stamp), ctx.actor, ctx.statics)
            if not hits:
                continue
            labels.append(_label(hits[0]))
            t_rel = round(t_sim - ctx.t0, 3)
            first = first or (t_rel, hits[0])
            if first_target is None and _label(hits[0]) in targets:
                first_target = (t_rel, hits[0])
        out[f"{name}_labels"] = _count(labels)
        events[f"{name}_first"], events[f"{name}_target_first"] = first, first_target
    reaction = ctx.verdict.get("first_reaction_s")
    events["reaction"] = None if reaction is None else (reaction, None)
    for key, event in events.items():
        out[f"{key}_s"] = None if event is None else event[0]
        if event is None:
            continue
        if event[1] is not None:
            out[f"{key}_label"], out[f"{key}_speed_mps"] = _label(event[1]), _speed(event[1])
        ego = ctx.ego_at(event[0])
        out[f"{key}_ego_speed_mps"], out[f"{key}_ego_to_conflict_m"] = ego["speed_mps"], ego["to_conflict_m"]
        for name, series in modules.items():
            out[f"{key}_{name}_distance_m"] = _distance_at(series, event[0])
    unsafe = [t for t, _, safe in modules["intersection"] if 0.0 <= t <= ctx.t_end - ctx.t0 and not safe]
    out["intersection_unsafe_first_s"] = round(unsafe[0], 3) if unsafe else None
    out["ego_in_conflict_s"] = ctx.verdict.get("ego_in_s")
    return out


def bag_tables(runs: list[dict], raw_root: pathlib.Path) -> tuple[list[dict], list[dict]]:
    from fig10 import read_bag
    dup_rows, trace_rows = [], []
    for r in runs:
        if r["source"] != "eval3" or not r["valid"]:
            continue
        run_dir = raw_root.parent / r["run"]
        if not (run_dir / "bag").exists():
            continue
        ctx = RunContext(run_dir)
        messages = read_bag(run_dir / "bag", (em.V2X_TOPIC, em.FUSED_TOPIC))
        base = {"run": r["run"], "scenario": r["scenario"], "series": r["series"],
                "first_reaction_s": r["first_reaction_s"], "first_reaction_module": r["first_reaction_module"],
                "unacceptable_reasons": r["unacceptable_reasons"]}
        if r["series"] == "onboard":
            trace_rows.append({**base, **onboard_trace(messages, ctx)})
        else:
            dup_rows.append({**base, **duplicate_cycles(messages, ctx)})
    return dup_rows, trace_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=pathlib.Path, nargs="+", help="raw data of evaluation 3")
    parser.add_argument("--reference", type=pathlib.Path, nargs="*", default=[],
                        help="raw data of the hazard scenarios in evaluation 2 (V2X only with zero delay is added as a reference column)")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--bags", action="store_true", help="also read the rosbags (duplicate cycles and tracking by onboard perception)")
    parser.add_argument("--series", nargs="+", choices=SERIES, default=None,
                        help="series to use (default: all); the tables and figures contain only these series")
    parser.add_argument("--verdict-only", action="store_true",
                        help="output only the verdict tables (eval3_verdict_*.csv), the table of invalid runs and retries, and the verdict figure (fig_rq3_verdict)")
    args = parser.parse_args()
    if args.verdict_only and args.bags:
        parser.error("--verdict-only cannot be combined with --bags (the rosbag tables are not used for the verdicts)")
    series = SERIES if args.series is None else [s for s in SERIES if s in args.series]
    args.out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.raw, args.reference, None if args.series is None else series)
    conditions = condition_table(runs)
    if args.verdict_only:
        ef.write_csv(args.out / "eval3_verdict_conditions.csv", verdict_condition_table(runs))
        ef.write_csv(args.out / "eval3_verdict_runs.csv", verdict_run_table(runs))
        ef.write_csv(args.out / "eval3_report_validity.csv", validity_table(runs))
        fig_outcome(runs, conditions, args.out, series, "fig_rq3_verdict")
        print(f"{len(runs)} runs ({sum(r['valid'] for r in runs)} valid, series: {' '.join(series)}) -> {args.out}")
        return 0
    ef.write_csv(args.out / "eval3_report_runs.csv", runs)
    ef.write_csv(args.out / "eval3_report_conditions.csv", conditions)
    ef.write_csv(args.out / "eval3_report_fused_vs_v2x_only.csv", fused_vs_reference_table(conditions))
    ef.write_csv(args.out / "eval3_report_ideal_vs_real.csv", ideal_vs_real_table(conditions))
    ef.write_csv(args.out / "eval3_report_validity.csv", validity_table(runs))
    fig_outcome(runs, conditions, args.out, series)
    fig_reaction(runs, args.out, series)
    if args.bags:
        dup_rows, trace_rows = bag_tables(runs, args.raw[0])
        if dup_rows:
            ef.write_csv(args.out / "eval3_report_duplicates.csv", dup_rows)
        if trace_rows:
            ef.write_csv(args.out / "eval3_report_onboard_trace.csv", trace_rows)
    print(f"{len(runs)} runs ({sum(r['source'] == 'eval3' for r in runs)} eval3) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
