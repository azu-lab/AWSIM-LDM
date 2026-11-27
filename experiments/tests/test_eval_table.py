import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import eval_table
import run_eval

CONFIGS = pathlib.Path(__file__).resolve().parents[1] / "configs"


def table(conditions, **top):
    source = {"name": "t", "request": "req", "evaluation": 2, "kind": "scenario",
              "policy": {"invalid": "retry", "max_retries": 3},
              "defaults": {"repeats": 3, "link_mode": "ns3", "ns3": {"tech": "wifi", "site": "rsu", "nBg": 50}},
              "conditions": conditions}
    source.update(top)
    return eval_table.parse_table(source)


def summary(cond, repeat, attempt, valid=True, reasons=(), unacceptable=False):
    return {"condition": cond.id, "group": cond.group, "delay_ms": cond.delay_ms, "repeat": repeat,
            "attempt": attempt, "valid": valid, "invalid_reasons": list(reasons), "unacceptable": unacceptable}


class TestParse:
    def test_defaults_are_merged_into_each_condition_and_overridden_per_key(self):
        t = table([{"id": "a", "scenario": "S1.json", "ns3": {"nBg": 0}, "delays_ms": [0, 600]}])
        conds = [t.groups[0].condition(d) for d in t.groups[0].delays_ms]
        assert [c.id for c in conds] == ["a_d0000", "a_d0600"]
        assert conds[1].params["ns3"] == {"tech": "wifi", "site": "rsu", "nBg": 0}
        assert conds[1].delay_ms == 600.0 and conds[1].params["delay_ms"] == 600.0
        assert conds[0].repeats == 3

    def test_repeats_and_delays_in_defaults_apply_when_the_condition_does_not_set_them(self):
        t = table([{"id": "a"}], defaults={"repeats": 2, "link_mode": "passthrough", "delays_ms": [0, 200]})
        assert t.groups[0].repeats == 2 and t.groups[0].delays_ms == [0.0, 200.0]
        assert "delays_ms" not in t.groups[0].params and "repeats" not in t.groups[0].params

    def test_matrix_makes_the_cartesian_product_with_suffixed_ids(self):
        t = table([{"id": "1a", "matrix": {"vehicles": [10, 40], "ns3.nBg": [0, 50]}}], kind="load")
        assert [g.id for g in t.groups] == ["1a_vehicles10_nBg0", "1a_vehicles10_nBg50", "1a_vehicles40_nBg0",
                                            "1a_vehicles40_nBg50"]
        assert t.groups[3].params["vehicles"] == 40 and t.groups[3].params["ns3"]["nBg"] == 50
        assert t.groups[0].kind == "load"

    def test_a_delay_with_direct_link_mode_is_rejected(self):
        t = table([{"id": "a", "link_mode": "direct", "delays_ms": [100]}])
        with pytest.raises(ValueError):
            t.groups[0].condition(100)

    def test_limit_of_must_name_a_sweep_above_it(self):
        with pytest.raises(ValueError):
            table([{"id": "h", "limit_of": "s"}, {"id": "s", "sweep": {"coarse_ms": [0]}}])
        with pytest.raises(ValueError):
            table([{"id": "s", "delays_ms": [0]}, {"id": "h", "limit_of": "s"}])

    def test_only_one_of_delays_sweep_limit(self):
        with pytest.raises(ValueError):
            table([{"id": "s", "delays_ms": [0], "sweep": {"coarse_ms": [0]}}])

    def test_duplicate_ids_are_rejected(self):
        with pytest.raises(ValueError):
            table([{"id": "a"}, {"id": "a"}])

    @pytest.mark.parametrize("name", ["eval1", "eval3"])
    def test_the_templates_parse(self, name):
        t = eval_table.load_table(CONFIGS / f"{name}.yaml")
        assert t.groups and t.request

    @pytest.mark.parametrize("name", ["eval1", "eval3"])
    def test_the_tables_use_the_decided_backgrounds(self, name):
        expected = {("wifi", False): (25, 600, 10), ("wifi", True): (25, 1200, 20), ("nr", False): (5, 300, 10),
                    ("lte", False): (20, 300, 10)}
        for group in eval_table.load_table(CONFIGS / f"{name}.yaml").groups:
            ns3 = group.params.get("ns3")
            if not ns3 or ns3.get("site") == "bs_400":
                continue
            got = (ns3.get("nBg"), ns3.get("bgBytes", 300), ns3.get("bgRate", 10))
            assert got == expected[(ns3["tech"], group.id.endswith("_heavy"))], group.id
            assert group.params["run"]["ns3_cpus"] == "10,11", group.id


class TestRetry:
    def run_with(self, outcomes, policy, max_retries=3, repeats=1):
        cond = table([{"id": "a"}]).groups[0].condition(0)
        cond.repeats = repeats
        calls = []

        def fake(c, repeat, attempt):
            calls.append((repeat, attempt))
            valid, reasons = outcomes[len(calls) - 1]
            return summary(c, repeat, attempt, valid, reasons)

        return eval_table.run_condition(cond, fake, policy, max_retries), calls

    def test_retry_policy_redoes_a_quality_invalid_run_until_valid(self):
        summaries, calls = self.run_with([(False, ["mrm_critical"]), (False, ["ns3_lag"]), (True, [])], "retry")
        assert calls == [(0, 0), (0, 1), (0, 2)]
        assert [s["retries"] for s in summaries] == [0, 1, 2]

    def test_retry_policy_stops_after_max_retries(self):
        _, calls = self.run_with([(False, ["time_ratio"])] * 10, "retry", max_retries=3)
        assert calls == [(0, 0), (0, 1), (0, 2), (0, 3)]

    def test_retry_policy_redoes_a_run_with_a_hidden_ndt_warn(self):
        _, calls = self.run_with([(False, ["ndt_warn"]), (True, [])], "retry")
        assert calls == [(0, 0), (0, 1)]

    def test_mark_policy_keeps_a_quality_invalid_run(self):
        _, calls = self.run_with([(False, ["ns3_lag"])], "mark")
        assert calls == [(0, 0)]

    def test_runs_without_data_do_not_use_up_the_quality_retries(self):
        outcomes = [(False, ["mrm_critical"]), (False, ["autoware_died"]), (False, ["autoware_died"]), (True, [])]
        _, calls = self.run_with(outcomes, "retry", max_retries=1)
        assert calls == [(0, 0), (0, 1), (0, 2), (0, 3)]

    def test_runs_without_data_have_their_own_limit(self):
        cond = table([{"id": "a"}]).groups[0].condition(0)
        calls = []

        def fake(c, repeat, attempt):
            calls.append(attempt)
            return summary(c, repeat, attempt, False, ["startup"])

        eval_table.run_condition(cond.__class__(**{**cond.__dict__, "repeats": 1}), fake, "retry", 3, 2)
        assert calls == [0, 1, 2]

    def test_mark_policy_still_redoes_a_run_without_data(self):
        _, calls = self.run_with([(False, ["autoware_died"]), (False, ["localization"]), (True, [])], "mark")
        assert calls == [(0, 0), (0, 1), (0, 2)]

    def test_each_repeat_is_collected_separately(self):
        _, calls = self.run_with([(True, []), (False, ["mrm_critical"]), (True, []), (True, [])], "retry", repeats=3)
        assert calls == [(0, 0), (1, 0), (1, 1), (2, 0)]

    def test_outcome_uses_the_last_attempt_of_each_repeat(self):
        cond = table([{"id": "a"}]).groups[0].condition(0)
        items = [summary(cond, 0, 0, False, ["mrm_critical"], True), summary(cond, 0, 1, True, [], False),
                 summary(cond, 1, 0, True, [], False)]
        o = eval_table.outcome(items)
        assert o == {"n_runs": 3, "n_valid": 2, "n_unacceptable": 0, "n_repeats": 2, "incomplete": False,
                     "acceptable": True}

    def test_outcome_is_not_acceptable_when_one_valid_run_is_unacceptable(self):
        cond = table([{"id": "a"}]).groups[0].condition(0)
        o = eval_table.outcome([summary(cond, 0, 0), summary(cond, 1, 0, unacceptable=True)])
        assert not o["acceptable"] and o["n_unacceptable"] == 1

    def test_outcome_without_valid_runs_is_incomplete_and_not_acceptable(self):
        cond = table([{"id": "a"}]).groups[0].condition(0)
        o = eval_table.outcome([summary(cond, 0, 3, False, ["ns3_lag"])])
        assert o["incomplete"] and not o["acceptable"]


def sweep_group(coarse=(0, 200, 400, 600, 800, 1000, 1200), refine=(100, 50)):
    return table([{"id": "s", "sweep": {"coarse_ms": list(coarse), "refine_ms": list(refine)}}]).groups[0]


def threshold(limit):
    tested = []

    def test(delay):
        tested.append(delay)
        return {"acceptable": delay <= limit}

    return test, tested


class TestSweep:
    def test_two_stage_bisection_finds_the_limit_at_50_ms(self):
        test, tested = threshold(520)
        record = eval_table.run_sweep(sweep_group(), test)
        assert tested == [0, 200, 400, 600, 800, 1000, 1200, 500, 550]
        assert record["limit_ms"] == 500 and record["first_unacceptable_ms"] == 550

    def test_bisection_moves_down_when_the_100_ms_point_fails(self):
        test, tested = threshold(460)
        record = eval_table.run_sweep(sweep_group(), test)
        assert tested[7:] == [500, 450]
        assert record["limit_ms"] == 450 and record["first_unacceptable_ms"] == 500

    def test_no_failure_gives_the_largest_delay_as_a_lower_bound(self):
        test, tested = threshold(5000)
        record = eval_table.run_sweep(sweep_group(), test)
        assert len(tested) == 7 and record["limit_ms"] == 1200 and record["limit_is_lower_bound"]

    def test_failure_at_zero_gives_no_limit(self):
        test, tested = threshold(-1)
        record = eval_table.run_sweep(sweep_group(), test)
        assert len(tested) == 7 and record["limit_ms"] is None and record["first_unacceptable_ms"] == 0

    def test_non_monotonic_results_keep_the_limit_below_the_first_failure(self):
        results = {0: True, 200: True, 400: False, 600: True, 800: False, 1000: False, 1200: False, 300: True, 350: True}
        record = eval_table.run_sweep(sweep_group(), lambda d: {"acceptable": results[d]})
        assert record["limit_ms"] == 350 and record["non_monotonic_ms"] == [600]

    def test_limit_delays_pick_the_limit_and_the_tested_delay_below_it(self):
        test, _ = threshold(520)
        record = eval_table.run_sweep(sweep_group(), test)
        assert eval_table.limit_delays({"pick": ["limit", "previous"]}, record) == [400.0, 500.0]
        assert eval_table.limit_delays({"pick": ["limit"]}, {"limit_ms": None, "coarse": {}}) == []


def test_execute_runs_the_sweep_then_the_heavy_condition_at_the_limit_and_the_one_below():
    t = table([{"id": "s", "sweep": {"coarse_ms": [0, 200, 400, 600], "refine_ms": [100, 50]}},
               {"id": "h", "ns3": {"bgRate": 20}, "limit_of": "s"}], defaults={"repeats": 1, "link_mode": "passthrough"})
    calls = []

    def fake(cond, repeat, attempt):
        calls.append(cond.id)
        unacceptable = cond.group == "s" and cond.delay_ms > 300
        return summary(cond, repeat, attempt, unacceptable=unacceptable)

    sweeps = run_eval.execute(t, fake, "retry", 3)
    assert calls == ["s_d0000", "s_d0200", "s_d0400", "s_d0600", "s_d0300", "s_d0350", "h_d0200", "h_d0300"]
    assert sweeps["s"]["limit_ms"] == 300


EVAL1_1A_KEYS = ("link_mode", "request_unit", "ns3", "sites_from", "awsim_seed", "ldm_reset", "rosbag", "run", "repeats")


def eval1_1a_by_method(vehicles: int) -> dict:
    return {g.id.removesuffix(f"_vehicles{vehicles}"): {k: g.params.get(k) for k in EVAL1_1A_KEYS}
            for g in eval_table.load_table(CONFIGS / "eval1.yaml").groups
            if g.id.startswith(("1a_direct", "1a_wifi", "1a_nr")) and g.params["vehicles"] == vehicles}


def test_the_additional_table_adds_20_100_120_and_140_vehicles_to_the_direct_80211p_and_nr_1a_conditions():
    added = eval_table.load_table(CONFIGS / "additional/eval1_add.yaml")
    evaluation = eval_table.load_table(CONFIGS / "eval1.yaml")
    assert (added.kind, added.policy, added.max_retries, added.max_no_data_retries) == \
        (evaluation.kind, evaluation.policy, evaluation.max_retries, evaluation.max_no_data_retries)
    assert sorted((g.id.rsplit("_vehicles", 1)[0], g.params["vehicles"]) for g in added.groups) == \
        sorted((m, n) for m in ("1a_direct", "1a_wifi", "1a_nr") for n in (20, 100, 120, 140))
    assert sum(g.repeats for g in added.groups) == 12
    for n in (20, 100, 120, 140):
        same_count = {g.id.removesuffix(f"_vehicles{n}"): {k: g.params.get(k) for k in EVAL1_1A_KEYS}
                      for g in added.groups if g.params["vehicles"] == n}
        assert same_count == eval1_1a_by_method(10)


@pytest.mark.parametrize("path", ["additional/eval1_add.yaml"])
def test_the_tables_under_additional_point_to_the_same_site_file_as_eval1(path):
    for g in eval_table.load_table(CONFIGS / path).groups:
        assert g.params["sites_from"] == "experiments/configs/scenarios/S1.json"
        assert (run_eval.WS_RAGE / g.params["sites_from"]).is_file()


DRIVE_SCENARIO = {
    "radio_sites": {"rsus": [{"name": "A", "x": 10.0, "y": 0.0, "height_m": 5.0},
                             {"name": "B", "x": 300.0, "y": 0.0, "height_m": 5.0}],
                    "bs": {"x": 150.0, "y": 200.0, "height_m": 25.0}},
    "resolved": {"ldm_ranges": [{"Name": "A", "CenterX": 0.0, "CenterY": 0.0, "RadiusM": 50.0},
                                {"Name": "B", "CenterX": 310.0, "CenterY": 5.0, "RadiusM": 50.0}],
                 "ego": {"path": [[-10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [200.0, 0.0, 0.0], [400.0, 0.0, 0.0]],
                         "initial_s_m": 5.0, "goal_s_m": 300.0}},
}


def drive_condition(ns3: dict):
    return table([{"id": "w", "scenario": "x.json", "vehicles": 20, "link_mode": "ns3", "ns3": ns3}], kind="drive",
                 defaults={"repeats": 1}).groups[0].condition(0)


def test_rsu_sites_go_to_ns3_in_order_and_their_ldm_ranges_to_the_request_unit():
    sites = run_eval.drive_sites(DRIVE_SCENARIO)
    cond = drive_condition({"tech": "wifi", "site": "rsus", "nBg": 25, "bgLayout": "route"})
    cmd = run_eval.ns3_command(pathlib.Path("RUN"), cond.params["ns3"], sites, {"x": 0.0, "y": 0.0}, 2)
    assert "--rsuSites=10.0:0.0,300.0:0.0" in cmd and "--rsuHeight=5.0" in cmd
    assert "--bgRouteFile=RUN/ns3_bg_route.csv" in cmd and "--RngRun=2" in cmd
    args = run_eval.request_unit_args(pathlib.Path("RUN"), cond, {"x": 0.0, "y": 0.0}, "/d", sites=sites)
    assert "rsu_ranges:=0.0:0.0:50.0,310.0:5.0:50.0" in args


def test_the_background_route_runs_from_the_initial_pose_to_the_goal():
    assert run_eval.drive_sites(DRIVE_SCENARIO)["route"] == [[0.0, 0.0], [200.0, 0.0]]


def test_one_base_station_site_keeps_the_single_sender_form():
    sites = run_eval.drive_sites(DRIVE_SCENARIO)
    cond = drive_condition({"tech": "nr", "site": "bs", "nBg": 5})
    cmd = run_eval.ns3_command(pathlib.Path("RUN"), cond.params["ns3"], sites, {"x": 0.0, "y": 0.0}, 1)
    assert ["--bsX=150.0", "--bsY=200.0", "--bsHeight=25.0"] == [c for c in cmd if c.startswith("--bs")]
    args = run_eval.request_unit_args(pathlib.Path("RUN"), cond, {"x": 0.0, "y": 0.0}, "/d", sites=sites)
    assert not any(a.startswith("rsu_ranges") for a in args)


def test_drive_and_scenario_runs_take_the_perception_condition_but_load_runs_do_not():
    onboard = table([{"id": "d", "perception": "onboard", "scenario": "x.json", "vehicles": 40}], kind="drive",
                    defaults={"repeats": 1, "link_mode": "direct"}).groups[0].condition(0)
    scenario = table([{"id": "s", "perception": "onboard"}], defaults={"repeats": 1, "link_mode": "direct"})
    load = table([{"id": "l", "perception": "onboard", "sites_from": "x.json", "vehicles": 10}], kind="load",
                 defaults={"repeats": 1, "link_mode": "direct"})
    assert run_eval.perception_of(onboard) == "onboard"
    assert run_eval.perception_of(scenario.groups[0].condition(0)) == "onboard"
    assert run_eval.perception_of(load.groups[0].condition(0)) == "v2x"
    args = run_eval.request_unit_args(pathlib.Path("RUN"), onboard, None, "/detection")
    assert args[args.index("-p") + 1] == "log_dir:=RUN"
    assert "output_topic:=/sim_ldm/detection/objects" in args


def scenario_condition(**params):
    return table([{"id": "s", "scenario": "x.json", **params}], defaults={"repeats": 1, "link_mode": "direct"}) \
        .groups[0].condition(0)


def test_scenario_runs_default_to_v2x_with_the_same_request_unit_and_eval_recv_arguments_as_before():
    cond = scenario_condition()
    assert run_eval.perception_of(cond) == "v2x" and run_eval.lidar_model_of(cond) is None
    args = run_eval.request_unit_args(pathlib.Path("RUN"), cond, None, "/detection", "vehicle,pedestrian")
    assert args == ["--ros-args", "-p", "log_dir:=RUN", "-p", "output_topic:=/detection", "-p", "link_mode:=direct",
                    "-p", "categories:=vehicle,pedestrian"]
    assert run_eval.eval_recv_args(pathlib.Path("RUN"), cond) == ["--ros-args", "-p", "log_dir:=RUN"]


def test_fused_scenario_runs_send_predicted_objects_to_the_v2x_topic_and_record_them():
    cond = scenario_condition(perception="fused", lidar_model="centerpoint/centerpoint")
    assert run_eval.lidar_model_of(cond) == "centerpoint/centerpoint"
    args = run_eval.request_unit_args(pathlib.Path("RUN"), cond, None, "/detection")
    assert "output_topic:=/external/v2x/objects" in args and "output_type:=predicted" in args
    assert run_eval.eval_recv_args(pathlib.Path("RUN"), cond) == [
        "--ros-args", "-p", "log_dir:=RUN", "-p", "topic:=/external/v2x/objects", "-p", "message_type:=predicted"]


def test_onboard_scenario_runs_keep_the_request_unit_on_the_side_topic_as_in_the_drive_runs():
    cond = scenario_condition(perception="onboard", lidar_model="centerpoint/centerpoint")
    args = run_eval.request_unit_args(pathlib.Path("RUN"), cond, None, "/detection")
    assert "output_topic:=/sim_ldm/detection/objects" in args and not any(a.startswith("output_type") for a in args)
    assert run_eval.eval_recv_args(pathlib.Path("RUN"), cond)[-2:] == ["-p", "message_type:=detected"]


def test_drive_runs_keep_the_eval_recv_on_the_detection_topic():
    cond = table([{"id": "d", "perception": "fused", "scenario": "x.json", "vehicles": 40}], kind="drive",
                 defaults={"repeats": 1, "link_mode": "direct"}).groups[0].condition(0)
    assert run_eval.eval_recv_args(pathlib.Path("RUN"), cond) == ["--ros-args", "-p", "log_dir:=RUN"]


def test_the_merger_counts_the_500_ms_on_the_awsim_clock_and_logs_into_the_run():
    args = run_eval.merger_args(pathlib.Path("RUN"))
    assert args[0].endswith("ros2_ws/install/sim_ldm_fusion/lib/sim_ldm_fusion/v2x_object_merger")
    assert args[1:] == ["--ros-args", "-p", "use_sim_time:=true", "-p", "log_dir:=RUN"]

