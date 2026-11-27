import csv
import json
import math
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import eval_metrics as em
from fig10 import EGO_FRONT_M, EGO_HALF_WIDTH_M, EGO_REAR_M

DT = 0.01
T0 = 2.0
L, W = 4.64, 1.94
ACTOR_Y0, ACTOR_V = -30.0, 10.0
ACTOR_IN = T0 + (-EGO_HALF_WIDTH_M - L / 2 - ACTOR_Y0) / ACTOR_V
ACTOR_OUT = T0 + (EGO_HALF_WIDTH_M + L / 2 - ACTOR_Y0) / ACTOR_V
TOL = 0.021


def ego_in_time(x0: float, v: float) -> float:
    return (-W / 2 - EGO_FRONT_M - x0) / v


def actor_y(t: float) -> float:
    return ACTOR_Y0 + ACTOR_V * max(0.0, t - T0)


def make_tracks(ego_x, ego_v, t_end: float = 20.0):
    ego, actor = [], []
    for k in range(int(round(t_end / DT)) + 1):
        t = k * DT
        ego.append((t, ego_x(t), 0.0, 0.0, ego_v(t), ego_x(t), False))
        moving = t >= T0 - 1e-9
        actor.append((t, 0.0, actor_y(t), math.pi / 2, ACTOR_V if moving else 0.0, actor_y(t), moving))
    return em.Track(ego), em.Track(actor)


def constant(x0: float, v: float):
    return (lambda t: x0 + v * t), (lambda t: v)


def analytic_ttc(ego_item, actor_item) -> float | None:
    _, ex, _, _, ev, *_ = ego_item
    _, _, ay, _, av, *_ = actor_item

    def window(lo0, hi0, v, lo_target, hi_target):
        if v == 0:
            return (0.0, math.inf) if hi0 >= lo_target and lo0 <= hi_target else None
        return ((lo_target - hi0) / v, (hi_target - lo0) / v)

    wx = window(ex - EGO_REAR_M, ex + EGO_FRONT_M, ev, -W / 2, W / 2)
    wy = window(ay - L / 2, ay + L / 2, av, -EGO_HALF_WIDTH_M, EGO_HALF_WIDTH_M)
    if wx is None or wy is None:
        return None
    start, end = max(wx[0], wy[0], 0.0), min(wx[1], wy[1])
    return start if start <= end and start <= em.TTC_HORIZON_S else None



def test_collision_when_both_reach_the_conflict_area_together():
    x0 = -W / 2 - EGO_FRONT_M - 8.0 * ACTOR_IN
    ego, actor = make_tracks(*constant(x0, 8.0))
    m = em.conflict_metrics(ego, actor, L, W, T0)
    assert m["collision"] is True
    assert m["min_gap_m"] == 0.0
    assert m["t_collision_s"] == pytest.approx(ACTOR_IN - T0, abs=TOL)
    assert em.time_to_collision(ego.at(T0), actor.at(T0), L, W) == pytest.approx(ACTOR_IN - T0, abs=0.002)
    assert m["min_ttc_s"] < 0.11
    assert em.unacceptable({**m, "aeb_in_critical": False}) == (True, ["collision", "pet_below_1s"])


@pytest.mark.parametrize("pet", [0.5, 2.0])
def test_pet_when_the_actor_passes_first(pet):
    x0 = -W / 2 - EGO_FRONT_M - 8.0 * (ACTOR_OUT + pet)
    ego, actor = make_tracks(*constant(x0, 8.0))
    m = em.conflict_metrics(ego, actor, L, W, T0)
    assert m["collision"] is False
    assert m["first_in_conflict"] == "actor"
    assert m["actor_in_s"] == pytest.approx(ACTOR_IN - T0, abs=TOL)
    assert m["actor_out_s"] == pytest.approx(ACTOR_OUT - T0, abs=TOL)
    assert m["ego_in_s"] == pytest.approx(ACTOR_OUT + pet - T0, abs=TOL)
    assert m["pet_s"] == pytest.approx(pet, abs=2 * TOL)
    assert m["min_ttc_s"] is None
    t_gap = m["t_min_gap_s"] + T0
    assert m["min_gap_m"] > 0.0
    assert m["critical_end_reason"] == "both_left"
    expected = (pet < 1.0, ["pet_below_1s"] if pet < 1.0 else [])
    assert em.unacceptable({**m, "aeb_in_critical": False}) == expected
    assert t_gap >= T0


def test_pet_when_the_ego_passes_first():
    ego_out_target = ACTOR_IN - 1.5
    v = 8.0
    x0 = W / 2 + EGO_REAR_M - v * ego_out_target
    ego, actor = make_tracks(*constant(x0, v))
    m = em.conflict_metrics(ego, actor, L, W, T0)
    assert m["first_in_conflict"] == "ego"
    assert m["pet_s"] == pytest.approx(1.5, abs=2 * TOL)
    assert m["collision"] is False


def test_yield_and_stop_before_the_conflict_area():
    v0, decel, t_brake = 8.0, -2.5, 3.0
    t_stop = t_brake + v0 / -decel
    x_stop_front = -W / 2 - 5.0
    x0 = x_stop_front - EGO_FRONT_M - v0 * t_brake - v0 ** 2 / (2 * -decel)

    def ego_v(t):
        return v0 if t < t_brake else max(0.0, v0 + decel * (t - t_brake))

    def ego_x(t):
        if t < t_brake:
            return x0 + v0 * t
        tau = min(t, t_stop) - t_brake
        return x0 + v0 * t_brake + v0 * tau + decel * tau ** 2 / 2

    t_end = 30.0
    ego, actor = make_tracks(ego_x, ego_v, t_end)
    route = [(x, 0.0) for x in range(-80, 40)]
    m = em.conflict_metrics(ego, actor, L, W, T0, route)
    assert m["conflict_area_source"] == "route"
    assert m["conflict_area_m2"] == pytest.approx(W * 2 * EGO_HALF_WIDTH_M, rel=0.01)
    assert m["collision"] is False
    assert m["ego_in_s"] is None
    assert m["pet_s"] is None
    assert m["pet_lower_bound_s"] == pytest.approx(t_end - ACTOR_OUT, abs=TOL)
    stop_seen = t_stop - em.STOPPED_SPEED / -decel
    assert m["ego_stopped_s"] == pytest.approx(stop_seen - T0, abs=TOL)
    assert m["ego_max_decel_mps2"] == pytest.approx(decel, abs=0.01)
    assert m["ego_min_speed_mps"] == 0.0
    assert m["critical_end_reason"] == "ego_stopped_10s"
    assert m["critical_end_s"] == pytest.approx(stop_seen + em.CRITICAL_STOPPED_S - T0, abs=TOL)
    expected = [analytic_ttc(ego.at(t), actor.at(t)) for t in (T0 + 0.1 * k for k in range(int(12 / 0.1)))]
    expected = [v for v in expected if v is not None]
    assert m["min_ttc_s"] == pytest.approx(min(expected), abs=0.002)
    assert em.unacceptable({**m, "aeb_in_critical": False}) == (False, [])


@pytest.mark.parametrize("t", [2.0, 2.5, 3.0, 4.0])
def test_ttc_matches_the_analytic_value(t):
    x0 = -W / 2 - EGO_FRONT_M - 9.0 * (ACTOR_IN + 0.2)
    ego, actor = make_tracks(*constant(x0, 9.0))
    expected = analytic_ttc(ego.at(t), actor.at(t))
    assert expected is not None
    assert em.time_to_collision(ego.at(t), actor.at(t), L, W) == pytest.approx(expected, abs=0.002)


def test_ttc_is_none_when_paths_do_not_meet():
    ego, actor = make_tracks(*constant(-200.0, 5.0))
    assert em.time_to_collision(ego.at(T0), actor.at(T0), L, W) is None



def write_csv(path: pathlib.Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


WALL0_US = 1_800_000_000_000_000


def sim_stamp(t: float) -> tuple[int, int]:
    ns = int(round(t * 1e9))
    return ns // 1_000_000_000, ns % 1_000_000_000


def make_run(tmp_path: pathlib.Path, pet: float, aeb_at: float | None = None, mrm: list | None = None,
             sim_per_wall: float = 1.0, relay_status: list[str] | None = None, delay_ms: float = 0.0) -> pathlib.Path:
    run = tmp_path / f"run_pet{pet}"
    run.mkdir()
    x0 = -W / 2 - EGO_FRONT_M - 8.0 * (ACTOR_OUT + pet)
    ego, actor = make_tracks(*constant(x0, 8.0))
    rows = []
    for e, a in zip(ego.items, actor.items):
        t = e[0]
        sec, nsec = sim_stamp(t)
        wall = WALL0_US + int(t / sim_per_wall * 1e6)
        rows.append([f"{t:.3f}", sec, nsec, wall, "ego", 0, e[1], e[2], 0, math.degrees(e[3]), e[4], e[5], 0])
        rows.append([f"{t:.3f}", sec, nsec, wall, "actor", 7, a[1], a[2], 0, math.degrees(a[3]), a[4], a[5],
                     int(a[6])])
    write_csv(run / "awsim_trajectory.csv", ["t_sim_s", "stamp_sec", "stamp_nanosec", "t_wall_us", "entity", "id",
                                             "x", "y", "z", "yaw_deg", "speed", "s", "triggered"], rows)
    write_csv(run / "awsim_scenario_events.csv",
              ["t_sim_s", "stamp_sec", "stamp_nanosec", "t_wall_us", "event", "id", "name", "actor_s", "ego_x",
               "ego_y", "ego_yaw_deg", "ego_speed", "ego_s", "ego_distance", "ego_time_to_point"],
              [[f"{T0:.3f}", 2, 0, WALL0_US, "trigger", 7, "a", 0, ego.at(T0)[1], 0, 0, 8.0, 0, 40.0, 5.0]])
    (run / "awsim_scenario_actors.json").write_text(json.dumps(
        {"actors": [{"id": 7, "name": "a", "length": L, "width": W, "trigger_ego_s": 0.0}]}))
    (run / "result.json").write_text(json.dumps({"scenario": "T", "link_mode": "passthrough" if relay_status
                                                 else "direct", "delay_ms": delay_ms, "status": "arrived"}))
    aeb = [[WALL0_US, *sim_stamp(t), 2 if aeb_at is not None and abs(t - aeb_at) < 0.05 else 0, ""]
           for t in [k * 0.1 for k in range(200)]]
    write_csv(run / "aeb_diag.csv", ["t_wall_us", "stamp_sec", "stamp_nanosec", "level", "message"], aeb)
    mrm_rows = [[WALL0_US, 0, 0, 1, 1]]
    for start, end in mrm or []:
        mrm_rows += [[WALL0_US, *sim_stamp(start), 2, 2], [WALL0_US, *sim_stamp(end), 1, 1]]
    write_csv(run / "mrm_state.csv", ["t_wall_us", "stamp_sec", "stamp_nanosec", "state", "behavior"], mrm_rows)
    write_csv(run / "clock.csv", ["t_wall_us", "sim_sec", "sim_nanosec"],
              [[WALL0_US + int(k * 0.1 / sim_per_wall * 1e6), *sim_stamp(k * 0.1)] for k in range(201)])
    send, request, relay = [], [], []
    for k in range(200):
        t = k * 0.1
        sec, nsec = sim_stamp(t)
        t_ex = WALL0_US + int(t / sim_per_wall * 1e6)
        send.append([k, 0, 1, t_ex, t_ex + 50, t_ex + 100, sec, nsec, 2, 600, 10.0])
        t_pub = t_ex + 3000 + int(delay_ms * 1000)
        request.append([k, t_ex + 2000, t_pub, t_pub + 100, 0, sec, nsec, 2])
        if relay_status:
            status = relay_status[k % len(relay_status)]
            relay.append([k, 2, 600, 226, 1, int(delay_ms * 1000), t_ex + 2000, t_pub, t_pub, 0, status,
                          t_pub if status == "delivered" else "", "", sec, nsec, t_ex + 2500])
    write_csv(run / "awsim_send.csv", ["seq", "part_index", "cycle_size", "t_extract_start_us", "t_extract_end_us",
                                       "t_send_us", "sim_sec", "sim_nanosec", "n_objects", "bytes", "frame_time_ms"],
              send)
    write_csv(run / "request_unit.csv", ["seq", "t_row_recv_us", "t_publish_us", "t_publish_return_us", "t_ksql_ms",
                                         "stamp_sec", "stamp_nanosec", "n_objects"], request)
    if relay_status:
        write_csv(run / "relay.csv", ["seq", "n_objects", "row_bytes", "radio_bytes", "n_seg", "d_add_us",
                                      "t_row_recv_us", "t_tx_us", "t_rx_us", "air_us", "status", "t_publish_us",
                                      "t_publish_return_us", "stamp_sec", "stamp_nanosec", "t_converted_us"], relay)
    return run


def test_judge_run_pet_below_one_second_is_unacceptable(tmp_path):
    out = em.judge_run(make_run(tmp_path, 0.5), use_bag=False)
    assert out["unacceptable"] is True
    assert out["unacceptable_reasons"] == ["pet_below_1s"]
    assert out["valid"] is True
    assert out["aoi_median_ms"] == pytest.approx(3.0)


def test_judge_run_pet_two_seconds_is_acceptable(tmp_path):
    out = em.judge_run(make_run(tmp_path, 2.0), use_bag=False)
    assert out["unacceptable"] is False
    assert out["pet_s"] == pytest.approx(2.0, abs=2 * TOL)


def test_aeb_inside_the_critical_interval_is_unacceptable(tmp_path):
    out = em.judge_run(make_run(tmp_path, 2.0, aeb_at=5.0), use_bag=False)
    assert out["unacceptable_reasons"] == ["aeb"]
    assert out["t_aeb_first_s"] == pytest.approx(3.0, abs=0.06)


def test_aeb_outside_the_critical_interval_is_only_counted(tmp_path):
    out = em.judge_run(make_run(tmp_path, 2.0, aeb_at=18.0), use_bag=False)
    assert out["unacceptable"] is False
    assert out["aeb_outside_critical"] == 1


def test_mrm_before_the_guard_end_invalidates_the_run(tmp_path):
    out = em.judge_run(make_run(tmp_path, 2.0, mrm=[(3.0, 3.1)]), use_bag=False)
    assert out["invalid_reasons"] == ["mrm_before_reaction"]
    assert out["valid"] is False


def test_mrm_after_aeb_does_not_invalidate_the_run(tmp_path):
    out = em.judge_run(make_run(tmp_path, 2.0, aeb_at=5.0, mrm=[(5.2, 6.5)]), use_bag=False)
    assert out["mrm_guard_end_s"] == pytest.approx(3.0, abs=0.06)
    assert out["valid"] is True
    assert out["mrm_after_guard"]
    assert out["unacceptable_reasons"] == ["aeb"]


def test_mrm_starting_before_the_window_but_overlapping_it_invalidates(tmp_path):
    out = em.judge_run(make_run(tmp_path, 2.0, mrm=[(T0 - 5.05, T0 - 4.95)]), use_bag=False)
    assert out["invalid_reasons"] == ["mrm_before_reaction"]


def test_slow_simulation_time_invalidates_the_run(tmp_path):
    out = em.judge_run(make_run(tmp_path, 2.0, sim_per_wall=0.9), use_bag=False)
    assert "sim_time_lag" in out["invalid_reasons"]
    assert out["sim_wall_ratio_min"] == pytest.approx(0.9, abs=0.01)


def test_age_and_loss_from_the_relay_record(tmp_path):
    run = make_run(tmp_path, 2.0, relay_status=["delivered"] * 7 + ["lost", "late", "unresolved"], delay_ms=200)
    out = em.judge_run(run, use_bag=False)
    assert out["aoi_median_ms"] == pytest.approx(203.0)
    assert out["aoi_ms"]["n"] == 140
    assert out["link"]["lost"] == 20 and out["link"]["late"] == 20 and out["link"]["unresolved"] == 20
    assert out["link"]["loss_ratio"] == pytest.approx(40 / 180, abs=1e-4)
    assert out["delay_ms"] == 200


def test_age_of_a_pedestrian_actor_counts_from_the_pedestrian_manager_extraction(tmp_path):
    run = make_run(tmp_path, 2.0)
    info = json.loads((run / "awsim_scenario_actors.json").read_text())
    info["actors"][0]["kind"] = "pedestrian"
    (run / "awsim_scenario_actors.json").write_text(json.dumps(info))
    rows = em.read_rows(run / "awsim_send.csv")
    write_csv(run / "awsim_send_pedestrian.csv", list(rows[0].keys()),
              [[*r.values()][:3] + [int(r["t_extract_start_us"]) + 1000] + [*r.values()][4:] for r in rows])
    out = em.judge_run(run, use_bag=False)
    assert out["actor_kind"] == "pedestrian"
    assert out["aoi_median_ms"] == pytest.approx(2.0)


def test_ns3_lag_over_the_threshold_invalidates_the_run(tmp_path):
    run = make_run(tmp_path, 2.0)
    (run / "ns3_summary.json").write_text(json.dumps({"lag": {"max_us": 12000, "over_1ms_ratio": 0.001}}))
    assert "ns3_lag" in em.judge_run(run, use_bag=False)["invalid_reasons"]
    (run / "ns3_summary.json").write_text(json.dumps({"lag": {"max_us": 3000, "over_1ms_ratio": 0.02}}))
    assert "ns3_lag" in em.judge_run(run, use_bag=False)["invalid_reasons"]
    (run / "ns3_summary.json").write_text(json.dumps({"lag": {"max_us": 3000, "over_1ms_ratio": 0.005}}))
    assert em.judge_run(run, use_bag=False)["valid"] is True


def test_ns3_lag_is_judged_inside_the_critical_interval(tmp_path):
    run = make_run(tmp_path, 2.0)
    (run / "ns3_summary.json").write_text(json.dumps({"lag": {"max_us": 3000, "over_1ms_ratio": 0.0}}))

    def write_lag(spike_at_s: float) -> None:
        rows = [[k * 1000, WALL0_US + k * 1000, 50_000 if spike_at_s <= k / 1000 < spike_at_s + 0.01 else 100]
                for k in range(20_000)]
        write_csv(run / "ns3_lag.csv", ["sim_us", "wall_us", "lag_us"], rows)

    write_lag(15.0)
    out = em.judge_run(run, use_bag=False)
    assert out["critical_end_s"] + T0 < 15.0
    assert out["ns3_lag_critical"]["max_us"] == 100
    assert out["valid"] is True
    write_lag(4.0)
    assert "ns3_lag" in em.judge_run(run, use_bag=False)["invalid_reasons"]


def test_not_triggered_run_is_invalid(tmp_path):
    run = make_run(tmp_path, 2.0)
    (run / "awsim_scenario_events.csv").write_text("t_sim_s,event\n")
    out = em.judge_run(run, use_bag=False)
    assert out["invalid_reasons"] == ["not_triggered"]
    assert out["unacceptable"] is None



def test_composite_age_adds_framework_and_radio_delay_and_stretches_with_losses():
    messages = [{"t_tx_us": k * 100_000, "air_us": None if k in (3, 4) else 5_000} for k in range(10)]
    out = em.composite_ages(messages, [2.0])
    assert out["age_ms"] == [7.0] * 8
    assert max(out["peak_age_ms"]) == pytest.approx(307.0)
    assert sorted(out["peak_age_ms"])[0] == pytest.approx(107.0)


def test_standalone_counts_messages_later_than_500_ms_as_lost(tmp_path):
    run = tmp_path / "ns3"
    run.mkdir()
    (run / "ns3_config.json").write_text(json.dumps({"tech": "lte", "options": {"msgRate": 10}, "rng": {"run": 1}}))
    tx_header = ["msg_id", "seg", "n_seg", "seg_bytes", "msg_bytes", "n_objects", "sim_us", "wall_us", "cmd_wall_us",
                 "anchor_x", "anchor_y", "anchor_z", "ego_x", "ego_y", "ego_z", "dist2d_m", "dist3d_m"]
    write_csv(run / "ns3_tx.csv", tx_header, [[k, 0, 1, 506, 506, 10, k * 100_000, 0, 0, 0, 0, 25, 300, 0, 1.5, 300,
                                               301] for k in range(4)])
    write_csv(run / "ns3_rx.csv", ["msg_id", "seg", "n_seg", "sim_us", "wall_us", "seg_delay_us", "complete", "ego_x",
                                   "ego_y", "ego_z", "dist2d_m", "dist3d_m"],
              [[0, 0, 1, 0, 0, 5_000, 1, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 600_000, 1, 0, 0, 0, 0, 0],
               [3, 0, 1, 0, 0, 7_000, 1, 0, 0, 0, 0, 0]])
    out = em.ns3_standalone(run)
    assert (out["sent"], out["delivered"], out["late"]) == (4, 2, 1)
    assert out["max_consecutive_lost"] == 2
    assert out["air_ms"]["median"] == pytest.approx(6.0)


def write_clock(run_dir: pathlib.Path, points: list[tuple[float, float]]) -> None:
    with (run_dir / "clock.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_wall_us", "sim_sec", "sim_nanosec"])
        for wall, sim in points:
            w.writerow([int(wall * 1e6), int(sim), int(round((sim - int(sim)) * 1e9))])


def test_time_ratio_of_a_load_run_ignores_the_slow_start_outside_the_measurement_window(tmp_path):
    points = [(t * 0.1, t * 0.05) for t in range(201)]
    points += [(20.0 + t * 0.1, 10.0 + t * 0.1) for t in range(1, 801)]
    write_clock(tmp_path, points)
    whole = em.sim_time_ratio(tmp_path)
    measured = em.sim_time_ratio(tmp_path, (int(20e6), int(100e6)))
    assert whole["sim_wall_ratio_min"] == pytest.approx(0.5, abs=0.01)
    assert measured["sim_wall_ratio_min"] == pytest.approx(1.0, abs=0.01)
    assert measured["sim_lag_onset_s"] is None


def test_lag_onset_of_a_load_run_counts_from_the_start_of_measurement(tmp_path):
    points = [(t * 0.1, t * 0.1) for t in range(301)]
    points += [(30.0 + t * 0.1, 30.0 + t * 0.08) for t in range(1, 901)]
    write_clock(tmp_path, points)
    out = em.sim_time_ratio(tmp_path, (int(10e6), int(120e6)))
    assert out["sim_wall_ratio_min"] == pytest.approx(0.8, abs=0.01)
    assert 15.0 <= out["sim_lag_onset_s"] <= 20.0
    assert out["_ratio_series"][0][0] == pytest.approx(0.0, abs=0.11)


def test_measurement_window_comes_from_the_summary_of_the_automatic_run(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"metrics": {"measure_wall_s": [100.5, 340.25]}}))
    assert em.measure_window(tmp_path) == (100_500_000, 340_250_000)
    assert em.measure_window(tmp_path / "missing") is None


def write_load_run(run_dir: pathlib.Path, relay: list[dict] | None, n_objects: int = 10) -> pathlib.Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = WALL0_US
    write_csv(run_dir / "awsim_send.csv", ["seq", "part_index", "t_extract_start_us", "sim_sec", "sim_nanosec",
                                           "n_objects"], [[0, 0, t0, 1, 0, n_objects]])
    write_csv(run_dir / "ldm_recv.csv", ["seq", "part_index", "t_ldm_recv_us"], [[0, 0, t0 + 1_000]])
    t_row = t0 + 5_000
    if relay is None:
        t_pub = t_row + 4_000
        write_csv(run_dir / "request_unit.csv", ["seq", "t_row_recv_us", "t_publish_us", "stamp_sec",
                                                 "stamp_nanosec"], [[0, t_row, t_pub, 1, 0]])
    else:
        t_pub = t0 + relay["t_publish"]
        write_csv(run_dir / "relay.csv",
                  ["seq", "n_objects", "d_add_us", "t_row_recv_us", "t_tx_us", "t_rx_us", "air_us", "status",
                   "t_publish_us", "stamp_sec", "stamp_nanosec", "t_converted_us"],
                  [[0, n_objects, 0, t_row, t0 + relay["t_tx"], t0 + relay["t_rx"], relay["air"], "delivered",
                    t_pub, 1, 0, t0 + relay["t_converted"]]])
    write_csv(run_dir / "eval_recv.csv", ["t_eval_recv_us", "stamp_sec", "stamp_nanosec"], [[t_pub + 500, 1, 0]])
    return run_dir


def framework_and_total(run_dir: pathlib.Path) -> tuple[float, float]:
    out = em.eval1_run(run_dir, warmup=0)
    assert len(out["_framework"]) == 1
    return out["_framework"][0], out["_latencies"][0]


def test_radio_delay_hidden_under_the_conversion_is_part_of_the_processing_time(tmp_path):
    run = write_load_run(tmp_path, {"t_tx": 5_200, "t_rx": 6_400, "air": 1_000, "t_converted": 9_000,
                                    "t_publish": 9_050})
    framework, total = framework_and_total(run)
    assert total == pytest.approx(9.55)
    assert framework == pytest.approx(total)


def test_only_the_radio_delay_that_pushes_the_publish_past_the_conversion_is_subtracted(tmp_path):
    run = write_load_run(tmp_path, {"t_tx": 5_200, "t_rx": 9_400, "air": 4_000, "t_converted": 6_000,
                                    "t_publish": 9_450})
    framework, total = framework_and_total(run)
    assert total == pytest.approx(9.95)
    assert framework == pytest.approx(9.95 - 3.4)


def test_the_coupling_stays_in_the_processing_time(tmp_path):
    run = write_load_run(tmp_path, {"t_tx": 5_200, "t_rx": 8_700, "air": 2_000, "t_converted": 5_300,
                                    "t_publish": 8_750})
    framework, total = framework_and_total(run)
    assert framework == pytest.approx(total - 2.0)
    coupling = em.eval1_run(run, warmup=0)["_segments"]["coupling"][0]
    assert coupling == pytest.approx(1.5)
    assert framework == pytest.approx(5.0 + 0.2 + 1.5 + 0.05 + 0.5)


def test_direct_and_passthrough_processing_time_equals_the_whole_time(tmp_path):
    direct = write_load_run(tmp_path / "direct", None)
    framework, total = framework_and_total(direct)
    assert framework == pytest.approx(total)
    passthrough = write_load_run(tmp_path / "passthrough", {"t_tx": 5_200, "t_rx": 5_200, "air": 0,
                                                            "t_converted": 8_000, "t_publish": 8_050})
    framework, total = framework_and_total(passthrough)
    assert framework == pytest.approx(total)


def test_relay_records_without_the_conversion_time_give_no_processing_time(tmp_path):
    run = write_load_run(tmp_path, {"t_tx": 5_200, "t_rx": 6_400, "air": 1_000, "t_converted": 9_000,
                                    "t_publish": 9_050})
    rows = (run / "relay.csv").read_text().splitlines()
    (run / "relay.csv").write_text("\n".join(",".join(r.split(",")[:-1]) for r in rows) + "\n")
    out = em.eval1_run(run, warmup=0)
    assert out["_framework"] is None
    assert out["latency_ms"]["n"] == 1


def predicted(stamp: float, objects: list[tuple[bytes, float, float]]):
    from autoware_perception_msgs.msg import PredictedObject, PredictedObjects
    m = PredictedObjects()
    m.header.stamp.sec = int(stamp)
    m.header.stamp.nanosec = round((stamp - int(stamp)) * 1e9)
    for uid, x, y in objects:
        o = PredictedObject()
        o.object_id.uuid = list(uid)
        o.kinematics.initial_pose_with_covariance.pose.position.x = x
        o.kinematics.initial_pose_with_covariance.pose.position.y = y
        m.objects.append(o)
    return m


ACTOR_LDM_ID = 2000000
ACTOR_ID = em.ldm_uuid(ACTOR_LDM_ID)
OTHER_V2X_ID = bytes([7] * 16)
ONBOARD_ID = bytes([9] * 16)


def fused_case(v2x: list, fused: list) -> dict:
    _, actor = make_tracks(*constant(-50.0, 0.0))
    messages = {em.V2X_TOPIC: v2x, em.FUSED_TOPIC: fused}
    return em.fused_appearance(messages, lambda t: t, actor, [], T0, ACTOR_LDM_ID)


def test_the_actor_is_credited_to_v2x_when_its_v2x_object_reaches_objects_fused_first():
    t_v2x = T0 + 0.5
    v2x = [(t_v2x, predicted(t_v2x, [(ACTOR_ID, 0.0, actor_y(t_v2x)), (OTHER_V2X_ID, 30.0, 30.0)]))]
    fused = [
        (T0 + 0.6, predicted(T0 + 0.6, [(ONBOARD_ID, 40.0, 0.0), (ACTOR_ID, 0.0, actor_y(t_v2x) - 6.0)])),
        (T0 + 1.2, predicted(T0 + 1.2, [(ONBOARD_ID, 0.0, actor_y(T0 + 1.2)), (ACTOR_ID, 0.0, actor_y(T0 + 1.1))])),
    ]
    out = fused_case(v2x, fused)
    assert (out["actor_first_fused_v2x_s"], out["actor_first_fused_onboard_s"]) == (0.6, 1.2)
    assert (out["actor_first_fused_s"], out["actor_first_source"]) == (0.6, "v2x")


def test_the_actor_is_credited_to_the_onboard_perception_when_it_is_found_there_first():
    fused = [(T0 + 0.3, predicted(T0 + 0.3, [(ONBOARD_ID, 0.0, actor_y(T0 + 0.3))])),
             (T0 + 0.8, predicted(T0 + 0.8, [(ONBOARD_ID, 0.0, actor_y(T0 + 0.8)), (ACTOR_ID, 0.0, actor_y(T0 + 0.7))]))]
    v2x = [(T0 + 0.7, predicted(T0 + 0.7, [(ACTOR_ID, 0.0, actor_y(T0 + 0.7))]))]
    out = fused_case(v2x, fused)
    assert (out["actor_first_fused_onboard_s"], out["actor_first_fused_v2x_s"], out["actor_first_source"]) == \
        (0.3, 0.8, "onboard")


def test_a_v2x_object_at_the_actor_position_is_not_counted_as_the_onboard_perception():
    v2x = [(T0 + 0.4, predicted(T0 + 0.4, [(ACTOR_ID, 0.0, actor_y(T0 + 0.4))]))]
    fused = [(T0 + 0.4, predicted(T0 + 0.4, [(ACTOR_ID, 0.0, actor_y(T0 + 0.4))]))]
    out = fused_case(v2x, fused)
    assert (out["actor_first_fused_onboard_s"], out["actor_first_fused_v2x_s"], out["actor_first_source"]) == \
        (None, 0.4, "v2x")


def test_both_sources_in_the_same_message_are_reported_as_both():
    t = T0 + 0.5
    v2x = [(t, predicted(t, [(ACTOR_ID, 0.0, actor_y(t))]))]
    fused = [(t, predicted(t, [(ONBOARD_ID, 0.0, actor_y(t)), (ACTOR_ID, 0.0, actor_y(t))]))]
    assert fused_case(v2x, fused)["actor_first_source"] == "both"


def test_appearances_long_before_the_trigger_are_not_counted():
    early = T0 - em.CRITICAL_BEFORE_TRIGGER_S - 0.5
    fused = [(early, predicted(0.0, [(ONBOARD_ID, 0.0, actor_y(0.0))])),
             (T0 + 0.2, predicted(T0 + 0.2, [(ONBOARD_ID, 0.0, actor_y(T0 + 0.2))]))]
    assert fused_case([], fused)["actor_first_fused_onboard_s"] == 0.2


def test_runs_without_objects_fused_have_no_fused_appearance():
    _, actor = make_tracks(*constant(-50.0, 0.0))
    assert set(em.fused_appearance({}, lambda t: t, actor, [], T0, ACTOR_LDM_ID).values()) == {None}


def test_another_v2x_object_passing_by_the_actor_is_not_taken_for_the_actor():
    walker = em.ldm_uuid(3000000)
    t_pass = T0 + 0.5
    v2x = [(T0 - 1.0, predicted(T0 - 1.0, [(walker, 20.0, 20.0)])),
           (t_pass, predicted(t_pass, [(walker, 0.5, actor_y(t_pass))]))]
    fused = [(T0 - 1.0, predicted(T0 - 1.0, [(walker, 20.0, 20.0)])),
             (t_pass, predicted(t_pass, [(walker, 0.5, actor_y(t_pass))]))]
    assert set(fused_case(v2x, fused).values()) == {None}


def test_the_v2x_object_id_of_the_actor_is_the_one_the_request_unit_gives_its_ldm_id():
    from sim_ldm_vehicle.conversion import object_uuid
    assert em.ldm_uuid(ACTOR_LDM_ID) == object_uuid({"ID": ACTOR_LDM_ID})


def test_objects_in_base_link_are_matched_after_turning_them_into_map_coordinates():
    _, actor = make_tracks(*constant(-50.0, 0.0))
    t = T0 + 0.5
    obj = predicted(t, [(ONBOARD_ID, actor_y(t) + 5.0, -10.0)]).objects
    assert em.classify_objects(obj, t, actor, [], base_link=(-10.0, -5.0, math.pi / 2))
    assert not em.classify_objects(obj, t, actor, [])
