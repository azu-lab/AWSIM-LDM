import json
import math
import pathlib
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import eval3_report as er
import eval_metrics as em


def run(scenario: str, series: str, *, valid: bool = True, reasons: str = "", invalid: str = "",
        reaction: float | None = 1.5, module: str | None = "run_out", pet: float | None = 4.0,
        collision: bool = False, aeb: bool = False, aoi: float | None = 10.0, loss: float | None = 0.1,
        without_v2x: int | None = 0, stale: int | None = 0, longest: float | None = 0.2) -> dict:
    reason_list = [x for x in reasons.split(";") if x]
    return {"run": f"x/{scenario}_{series}/r1_a0", "source": "eval2_reference" if er.is_reference(series) else "eval3",
            "group": f"{scenario}_{series}", "scenario": scenario, "series": series, "repeat": 1, "attempt": 0,
            "valid": valid, "invalid_reasons": invalid, "unacceptable": bool(reason_list),
            "unacceptable_reasons": reasons, "primary_reason": er.primary_reason(reason_list),
            "collision": collision, "aeb": aeb, "pet_s": pet, "pet_lower_bound_s": None, "min_gap_m": 5.0,
            "ego_max_decel_mps2": -2.0, "first_reaction_s": reaction, "first_reaction_module": module,
            "actor_first_final_s": 7.4, "actor_first_fused_onboard_s": 7.4, "actor_first_fused_v2x_s": -5.0,
            "actor_first_source": "v2x" if series.startswith("fused_") else None, "aoi_median_ms": aoi,
            "aoi_critical_median_ms": aoi, "loss_ratio": loss, "merger_critical_without_v2x": without_v2x,
            "merger_critical_stale_drops": stale, "merger_critical_longest_without_v2x_s": longest,
            "merger_critical_appended_age_max_ms": 100.0, "merger_run_without_v2x": without_v2x,
            "merger_run_stale_drops": stale, "merger_run_longest_without_v2x_s": longest,
            "mrm_after_reaction": 0, "sim_wall_ratio_min": 0.99, "ns3_lag_max_ms": 1.0, "run_total_s": 190.0}


def test_eval3_groups_and_the_eval2_v2x_only_groups_map_to_their_series():
    assert er.parse_group("S1_onboard", 3) == ("S1", "onboard")
    assert er.parse_group("S2_fused_nr_heavy", 3) == ("S2", "fused_nr_heavy")
    assert er.parse_group("S3_wifi", 2) == ("S3", "v2x_wifi")
    assert er.parse_group("S3_wifi_heavy", 2) is None
    assert er.parse_group("S3_wifi", 3) is None
    assert er.slot_of("fused_wifi_heavy") == "wifi_heavy" and er.slot_of("v2x_nr") == "nr"


def test_the_primary_reason_puts_collision_before_aeb_before_pet():
    assert er.primary_reason(["collision", "aeb", "pet_below_1s"]) == "collision"
    assert er.primary_reason(["aeb", "pet_below_1s"]) == "aeb_only"
    assert er.primary_reason(["pet_below_1s"]) == "pet_only"
    assert er.primary_reason([]) is None


def test_condition_rows_use_only_valid_runs_and_split_the_unacceptable_reasons():
    rows = er.condition_table([
        run("S2", "onboard", reasons="aeb", aeb=True, reaction=2.3),
        run("S2", "onboard", reasons="collision;aeb;pet_below_1s", collision=True, aeb=True, pet=-0.5, reaction=2.6),
        run("S2", "onboard", reaction=2.0),
        run("S2", "onboard", valid=False, invalid="autoware_died", reaction=None),
    ])
    assert len(rows) == 1
    row = rows[0]
    assert (row["n_attempts"], row["n_valid"], row["n_unacceptable"]) == (4, 3, 2)
    assert row["unacceptable_ratio"] == pytest.approx(2 / 3, abs=1e-3)
    assert (row["n_collision"], row["n_aeb"], row["n_pet_below_1s"]) == (1, 2, 1)
    assert (row["n_primary_collision"], row["n_primary_aeb_only"], row["n_primary_pet_only"]) == (1, 1, 0)
    assert row["invalid_reasons"] == "autoware_died:1"
    assert row["pet_min_s"] == pytest.approx(4.0)
    assert row["first_reaction_median_s"] == pytest.approx(2.3)


def test_merger_columns_add_up_the_cycles_without_v2x_and_take_the_longest_gap():
    rows = er.condition_table([run("S3", "fused_wifi", without_v2x=3, stale=1, longest=0.6),
                               run("S3", "fused_wifi", without_v2x=2, stale=0, longest=0.3)])
    assert rows[0]["merger_critical_without_v2x_sum"] == 5
    assert rows[0]["merger_critical_stale_drops_sum"] == 1
    assert rows[0]["merger_run_longest_without_v2x_max_s"] == pytest.approx(0.6)


def test_fused_rows_sit_beside_the_v2x_only_reference_of_the_same_scenario_and_link():
    conditions = er.condition_table([run("S2", "fused_direct", reaction=1.3), run("S2", "v2x_direct", reaction=1.7),
                                     run("S2", "fused_wifi_heavy", reaction=1.4), run("S1", "v2x_direct", reaction=5.4)])
    rows = er.fused_vs_reference_table(conditions)
    assert [(r["scenario"], r["link"]) for r in rows] == [("S2", "direct")]
    assert rows[0]["first_reaction_median_s_fused_minus_v2x_only"] == pytest.approx(-0.4)


def test_each_fused_link_is_compared_with_fused_direct_in_the_same_scenario():
    conditions = er.condition_table([run("S3", "fused_direct", reaction=1.15, aoi=4.0),
                                     run("S3", "fused_wifi_heavy", reaction=1.35, aoi=14.0),
                                     run("S3", "onboard", reaction=5.9)])
    rows = {r["series"]: r for r in er.ideal_vs_real_table(conditions)}
    assert set(rows) == {"fused_direct", "fused_wifi_heavy"}
    assert rows["fused_wifi_heavy"]["first_reaction_median_s_minus_direct"] == pytest.approx(0.2)
    assert rows["fused_wifi_heavy"]["aoi_median_ms_minus_direct"] == pytest.approx(10.0)


def test_the_validity_rows_count_only_eval3_runs():
    rows = er.validity_table([run("S1", "onboard"), run("S1", "onboard", valid=False, invalid="time_ratio"),
                              run("S1", "v2x_direct", valid=False, invalid="time_ratio")])
    assert rows == [{"group": "S1_onboard", "attempts": 2, "valid": 1, "invalid": 1, "invalid_reasons": "time_ratio:1",
                     "valid_with_mrm_after_reaction": 0, "run_total_median_s": 190.0}]


def test_a_module_distance_is_the_last_one_reported_at_or_before_the_time():
    series = [(-1.0, 40.0, True), (5.0, 8.6, False), (7.3, 1.9, True), (9.0, -math.inf, True)]
    assert er._distance_at(series, 7.4) == pytest.approx(1.9)
    assert er._distance_at(series, -2.0) is None
    assert er._distance_at(series, 9.5) is None


def _obj(uid: bytes, x: float, y: float):
    pose = SimpleNamespace(position=SimpleNamespace(x=x, y=y))
    return SimpleNamespace(object_id=SimpleNamespace(uuid=list(uid)),
                           kinematics=SimpleNamespace(initial_pose_with_covariance=SimpleNamespace(pose=pose)))


def test_duplicate_cycles_count_the_actor_entered_both_by_the_onboard_perception_and_by_v2x():
    actor_id = 2000000
    actor_uuid, other_uuid, onboard_uuid = em.ldm_uuid(actor_id), em.ldm_uuid(3000000), b"\x01" * 16
    ctx = SimpleNamespace(t0=10.0, clock=lambda t_wall: t_wall, in_critical=lambda t: 5.0 <= t <= 20.0,
                          actor_info={"id": actor_id}, statics=[], verdict={"first_reaction_s": 2.5},
                          actor=em.Track([(t, 100.0, 50.0, 0.0, 0.0, 0.0, False) for t in range(0, 30)]))
    header = SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=0))

    def fused(*objects):
        return SimpleNamespace(header=header, objects=list(objects))

    messages = {
        em.V2X_TOPIC: [(0.0, fused(_obj(actor_uuid, 100.0, 50.0), _obj(other_uuid, 0.0, 0.0)))],
        em.FUSED_TOPIC: [
            (4.0, fused(_obj(actor_uuid, 100.0, 50.0), _obj(onboard_uuid, 100.2, 50.0))),
            (11.0, fused(_obj(actor_uuid, 100.0, 50.0))),
            (12.0, fused(_obj(onboard_uuid, 100.3, 50.0), _obj(actor_uuid, 100.0, 50.0))),
            (13.0, fused(_obj(onboard_uuid, 100.0, 50.4), _obj(actor_uuid, 100.0, 50.0))),
            (14.0, fused(_obj(onboard_uuid, 100.1, 50.0))),
            (15.0, fused(_obj(other_uuid, 100.0, 50.0))),
        ]}
    out = er.duplicate_cycles(messages, ctx)
    assert (out["cycles"], out["both"], out["v2x_only"], out["onboard_only"], out["neither"]) == (5, 2, 1, 1, 1)
    assert (out["both_first_s"], out["both_last_s"], out["both_before_reaction"]) == (2.0, 3.0, 1)
    assert out["both_separation_max_m"] == pytest.approx(0.4)


def _write_summary(root: pathlib.Path, group: str, *, evaluation: int = 3, valid: bool = True,
                   reasons: list[str] | None = None) -> None:
    d = root / f"{group}_d0000" / "r1_a0"
    d.mkdir(parents=True)
    reasons = reasons or []
    (d / "summary.json").write_text(json.dumps({
        "evaluation": evaluation, "kind": "scenario", "group": group, "repeat": 0, "attempt": 0, "delay_ms": 0.0,
        "valid": valid, "invalid_reasons": [] if valid else ["autoware_died"], "unacceptable": bool(reasons),
        "verdict": {"unacceptable_reasons": reasons, "collision": "collision" in reasons,
                    "aeb_in_critical": "aeb" in reasons, "pet_s": 4.0, "min_gap_m": 5.0}}))


def test_without_a_series_selection_every_series_is_loaded(tmp_path):
    for group in ("S1_onboard", "S1_fused_direct", "S1_fused_wifi"):
        _write_summary(tmp_path, group)
    assert {r["series"] for r in er.load_runs([tmp_path], [])} == {"onboard", "fused_direct", "fused_wifi"}
    assert er.slots_of(er.SERIES) == er.SLOTS


def test_a_series_selection_drops_the_other_series_including_their_invalid_runs(tmp_path):
    _write_summary(tmp_path, "S1_onboard", reasons=["collision", "pet_below_1s"])
    _write_summary(tmp_path, "S1_fused_direct")
    _write_summary(tmp_path / "x", "S1_fused_direct", valid=False)
    _write_summary(tmp_path, "S1_fused_nr_heavy")
    runs = er.load_runs([tmp_path], [], ["onboard", "fused_wifi", "fused_nr", "fused_wifi_heavy", "fused_nr_heavy"])
    assert [r["series"] for r in runs] == ["onboard", "fused_nr_heavy"]
    assert [r["group"] for r in er.validity_table(runs)] == ["S1_onboard", "S1_fused_nr_heavy"]


def test_the_columns_of_the_figure_follow_the_selected_series_without_the_ideal_link():
    rq3 = ["onboard", "fused_wifi", "fused_nr", "fused_wifi_heavy", "fused_nr_heavy"]
    assert er.slots_of(rq3) == ["onboard", "wifi", "nr", "wifi_heavy", "nr_heavy"]
    assert er._x("wifi", False, False, 0, 1, er.slots_of(rq3)) == pytest.approx(1.0)
    labels = [h.get_label() for h in er._legend_handles(True, rq3)]
    assert "Ideal (direct)" not in labels and "On-board only" in labels and "802.11p" in labels
    assert not any(label.startswith(("filled", "hollow")) for label in labels)
    assert any(label.startswith("hollow") for label in (h.get_label() for h in er._legend_handles(True)))


def test_the_verdict_table_counts_acceptable_runs_and_both_overlapping_and_primary_reasons():
    rows = er.verdict_condition_table([
        run("S1", "onboard", reasons="collision;pet_below_1s", collision=True, pet=-7.7),
        run("S2", "onboard", reasons="aeb;pet_below_1s", aeb=True, pet=0.41),
        run("S2", "onboard", reasons="aeb", aeb=True),
        run("S2", "onboard"),
        run("S2", "onboard", valid=False, invalid="autoware_died"),
    ])
    s1, s2 = rows
    assert (s1["n_valid"], s1["n_acceptable"], s1["n_unacceptable"]) == (1, 0, 1)
    assert (s1["n_collision"], s1["n_aeb"], s1["n_pet_below_1s"], s1["n_primary_collision"]) == (1, 0, 1, 1)
    assert (s2["n_attempts"], s2["n_valid"], s2["n_acceptable"], s2["n_unacceptable"]) == (4, 3, 1, 2)
    assert (s2["n_aeb"], s2["n_pet_below_1s"]) == (2, 1)
    assert (s2["n_primary_collision"], s2["n_primary_aeb_only"], s2["n_primary_pet_only"]) == (0, 2, 0)


def test_the_verdict_run_table_lists_valid_runs_with_the_recorded_pet():
    rows = er.verdict_run_table([run("S3", "onboard", reasons="collision;pet_below_1s", collision=True, pet=-0.47),
                                 run("S3", "fused_wifi"), run("S3", "fused_wifi", valid=False)])
    assert [(r["series"], r["acceptable"], r["primary_reason"], r["pet_s"]) for r in rows] == [
        ("onboard", False, "collision", -0.47), ("fused_wifi", True, None, 4.0)]
