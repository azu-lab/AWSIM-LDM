import csv
import json
import math
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import drive_metrics as dm
from fig10 import EGO_FRONT_M, EGO_HALF_WIDTH_M

EGO_DT = 0.01
OBJ_DT = 0.05
L, W = 4.64, 1.94
ROUTE = [[float(x), 0.0, 0.0] for x in range(-50, 401)]


def ego_rows(x_of, v_of, t_end, t0=0.0):
    rows = []
    for k in range(int(round((t_end - t0) / EGO_DT)) + 1):
        t = t0 + k * EGO_DT
        rows.append((t, x_of(t), 0.0, 0.0, v_of(t)))
    return rows


def obj_track(oid, entity, xy_of, yaw, v_of, t_end, length=L, width=W, t0=0.0):
    out = []
    for k in range(int(round((t_end - t0) / OBJ_DT)) + 1):
        t = round(t0 + k * OBJ_DT, 3)
        x, y = xy_of(t)
        out.append(dm.Obj(oid, entity, t, x, y, yaw, v_of(t), length, width))
    return out


def truth_of(ego, *tracks):
    return dm.Truth(ego, [o for track in tracks for o in track])


def square_zone(cx, cy, half):
    return [[cx - half, cy - half], [cx + half, cy - half], [cx + half, cy + half], [cx - half, cy + half],
            [cx - half, cy - half]]



def test_driving_into_a_stopped_car_is_a_front_collision_while_moving():
    ego = ego_rows(lambda t: 5.0 * t, lambda t: 5.0, 4.0)
    gap_x = 15.0 + EGO_FRONT_M + L / 2
    car = obj_track(7, "vehicle", lambda t: (gap_x, 0.0), 0.0, lambda t: 0.0, 4.0)
    events = dm.contacts(truth_of(ego, car), 0.0, 4.0)
    assert len(events) == 1
    assert events[0]["where"] == "front" and events[0]["ego_speed"] == pytest.approx(5.0)
    assert events[0]["t_first"] == pytest.approx(3.0, abs=OBJ_DT + 1e-6)


def test_a_pedestrian_walking_through_the_stopped_ego_is_a_contact_with_the_ego_stopped():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 6.0)
    ped = obj_track(3000000, "pedestrian", lambda t: (1.0, -5.0 + 1.0 * t), math.pi / 2, lambda t: 1.0, 6.0, 0.6, 0.6)
    events = dm.contacts(truth_of(ego, ped), 0.0, 6.0)
    assert [e["entity"] for e in events] == ["pedestrian"]
    assert events[0]["ego_speed"] == 0.0
    assert events[0]["where"] == "side"


def test_each_contact_keeps_how_deep_the_boxes_overlapped():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 1.0)
    side = obj_track(8, "vehicle", lambda t: (0.0, W / 2 + EGO_HALF_WIDTH_M - 0.05), 0.0, lambda t: 8.0, 1.0)
    events = dm.contacts(truth_of(ego, side), 0.0, 1.0)
    assert events[0]["depth_m"] == pytest.approx(0.05, abs=1e-3)


def test_a_shallow_graze_is_kept_as_a_contact_but_only_an_overlap_of_10_cm_or_more_is_a_collision():
    a = dm.Polygon([(0, 0), (4, 0), (4, 2), (0, 2)])
    assert dm.overlap_depth(a, dm.Polygon([(1, 1.95), (3, 1.95), (3, 4), (1, 4)])) == pytest.approx(0.05)
    assert dm.overlap_depth(a, dm.Polygon([(1, 1.7), (3, 1.7), (3, 4), (1, 4)])) == pytest.approx(0.3)
    assert dm.overlap_depth(a, dm.Polygon([(4, 0), (5, 0), (5, 1), (4, 1)])) == 0.0
    assert dm.COLLISION_DEPTH_M == 0.1



def crossing_case(ego_v, actor_y0, actor_v, t_end=12.0):
    ego = ego_rows(lambda t: -40.0 + ego_v * t, lambda t: ego_v, t_end)
    actor = obj_track(5, "vehicle", lambda t: (0.0, actor_y0 + actor_v * t), math.pi / 2, lambda t: actor_v, t_end)
    inter = {"name": "I1", "zone": square_zone(0.0, 0.0, 15.0)}
    return truth_of(ego, actor), inter


def test_pet_of_a_crossing_car_that_passes_first_is_the_time_from_its_exit_to_the_ego_entry():
    truth, inter = crossing_case(ego_v=8.0, actor_y0=-30.0, actor_v=10.0)
    pets = dm.intersection_pets(truth, [inter], 0.0, 12.0)
    assert len(pets) == 1
    p = pets[0]
    actor_out = (EGO_HALF_WIDTH_M + L / 2 + 30.0) / 10.0
    ego_in = (40.0 - W / 2 - EGO_FRONT_M) / 8.0
    assert p["first"] == "other"
    assert p["pet_s"] == pytest.approx(ego_in - actor_out, abs=OBJ_DT + 0.02)
    assert p["angle_deg"] == pytest.approx(90.0)


def test_a_car_going_the_same_way_through_the_intersection_is_not_a_pet_counterpart():
    ego = ego_rows(lambda t: -40.0 + 8.0 * t, lambda t: 8.0, 12.0)
    follower = obj_track(6, "vehicle", lambda t: (-55.0 + 8.0 * t, 0.0), 0.0, lambda t: 8.0, 12.0)
    pets = dm.intersection_pets(truth_of(ego, follower), [{"name": "I1", "zone": square_zone(0, 0, 15)}], 0.0, 12.0)
    assert pets == []


def test_simultaneous_occupancy_gives_a_negative_pet():
    ego_in = (40.0 - W / 2 - EGO_FRONT_M) / 8.0
    actor_y0 = -(EGO_HALF_WIDTH_M + L / 2) - 10.0 * ego_in
    truth, inter = crossing_case(ego_v=8.0, actor_y0=actor_y0, actor_v=10.0)
    assert dm.intersection_pets(truth, [inter], 0.0, 12.0)[0]["pet_s"] < 0


def test_a_pedestrian_walking_back_and_forth_uses_the_pass_closest_in_time():
    ego_in, ego_out = 5.0, 6.0
    p = dm.pet_of([(ego_in, ego_out)], [(0.0, 1.0), (7.5, 8.0), (20.0, 21.0)])
    assert p[0] == pytest.approx(1.5) and p[1] == "ego"


def test_visits_split_where_the_object_stays_out_longer_than_the_gap():
    assert dm.visits([0.0, 0.05, 0.1, 1.0, 1.05]) == [(0.0, 0.1), (1.0, 1.05)]



def test_ttc_and_time_headway_to_a_slower_car_ahead_in_the_lane():
    ego = ego_rows(lambda t: 8.0 * t, lambda t: 8.0, 2.0)
    lead_x0 = 30.0
    lead = obj_track(9, "vehicle", lambda t: (lead_x0 + 4.0 * t, 0.3), 0.0, lambda t: 4.0, 2.0)
    samples = dm.lead_samples(truth_of(ego, lead), dm.RouteFrame(ROUTE), 0.0, 2.0)
    first = samples[0]
    gap0 = lead_x0 - EGO_FRONT_M - L / 2
    assert first["lead_id"] == 9
    assert first["gap_m"] == pytest.approx(gap0, abs=1e-6)
    assert first["thw_s"] == pytest.approx(gap0 / 8.0, abs=1e-6)
    assert first["ttc_s"] == pytest.approx(gap0 / 4.0, abs=1e-6)
    summary = dm.following_summary(samples)
    gap_end = gap0 - 4.0 * 2.0
    assert summary["min_ttc_s"] == pytest.approx(gap_end / 4.0, abs=1e-3)
    assert summary["min_thw_s"] == pytest.approx(gap_end / 8.0, abs=1e-3)


def test_cars_in_the_next_lane_behind_or_oncoming_are_not_the_lead():
    ego = ego_rows(lambda t: 8.0 * t, lambda t: 8.0, 1.0)
    next_lane = obj_track(1, "vehicle", lambda t: (20.0, 3.2), 0.0, lambda t: 0.0, 1.0)
    behind = obj_track(2, "vehicle", lambda t: (-15.0, 0.0), 0.0, lambda t: 8.0, 1.0)
    oncoming = obj_track(3, "vehicle", lambda t: (40.0 - 8.0 * t, 0.0), math.pi, lambda t: 8.0, 1.0)
    samples = dm.lead_samples(truth_of(ego, next_lane, behind, oncoming), dm.RouteFrame(ROUTE), 0.0, 1.0)
    assert all(s["lead_id"] is None for s in samples)


def test_ttc_below_1_5_s_and_pet_below_1_s_are_unacceptable_but_a_short_headway_alone_is_not():
    assert dm.unacceptable({"min_ttc_s": 1.4}) == (True, ["ttc_below_1_5s"])
    assert dm.unacceptable({"min_ttc_s": 1.6, "min_thw_s": 0.3}) == (False, [])
    assert dm.unacceptable({"min_pet_s": 0.9, "aeb": True})[1] == ["aeb", "pet_below_1s"]
    assert dm.unacceptable({"collision": True})[0] is True



def speed_profile(t):
    if t < 2.0:
        return 4.0 * t
    if t < 5.0:
        return 8.0
    if t < 7.0:
        return 8.0 - 4.0 * (t - 5.0)
    if t < 10.0:
        return 0.0
    return min(8.0, 2.0 * (t - 10.0))


def integrate(v_of, t_end):
    xs, x = {}, 0.0
    for k in range(int(round(t_end / EGO_DT)) + 1):
        t = k * EGO_DT
        xs[round(t, 2)] = x
        x += v_of(t) * EGO_DT
    return lambda t: xs[round(t, 2)]


def test_a_stop_after_moving_is_one_episode_and_the_hard_braking_one_event():
    truth = truth_of(ego_rows(integrate(speed_profile, 14.0), speed_profile, 14.0))
    stops = dm.stop_episodes(truth, 0.0, 14.0)
    assert len(stops) == 1
    assert stops[0][0] == pytest.approx(7.0 - 0.1 / 4.0, abs=0.02)
    assert stops[0][1] == pytest.approx(10.0 + 0.1 / 2.0, abs=0.02)
    events = dm.hard_decels(truth, 0.0, 14.0)
    assert len(events) == 1 and events[0]["min_decel_mps2"] == pytest.approx(-4.0, abs=0.05)


def test_a_stop_lasting_to_the_end_of_the_window_is_counted():
    profile = lambda t: 5.0 if t < 3.0 else 0.0
    truth = truth_of(ego_rows(integrate(profile, 10.0), profile, 10.0))
    stops = dm.stop_episodes(truth, 0.0, 10.0)
    assert len(stops) == 1 and stops[0][1] == pytest.approx(10.0)


def test_braking_at_2_m_per_s2_is_not_hard():
    profile = lambda t: max(0.0, 8.0 - 2.0 * t)
    truth = truth_of(ego_rows(integrate(profile, 6.0), profile, 6.0))
    assert dm.hard_decels(truth, 0.0, 6.0) == []


def test_the_stop_before_the_ego_first_moves_is_not_counted():
    profile = lambda t: 0.0 if t < 5.0 else 3.0
    truth = truth_of(ego_rows(integrate(profile, 8.0), profile, 8.0))
    assert dm.stop_episodes(truth, 0.0, 8.0) == []


CROSSWALK = {"lanelet": 1, "ego_s_m": 120.0, "polygon": [[68, -6], [72, -6], [72, 6], [68, 6], [68, -6]]}


def explainer(truth, factors=(), mrm=(), aeb=()):
    return dm.Explainer(truth, dm.RouteFrame(ROUTE), list(factors), [CROSSWALK], list(mrm), list(aeb))


def stopped_ego_truth(*tracks):
    return truth_of(ego_rows(lambda t: 60.0, lambda t: 0.0, 4.0), *tracks)


def test_a_stop_with_a_traffic_light_factor_is_explained_by_the_light():
    explain = explainer(stopped_ego_truth(), factors=[(1.5, "traffic_light", "STOP")])
    assert explain(2.0)[0] == "traffic_light"


def test_a_stop_behind_a_stopped_car_is_explained_by_the_lead():
    car = obj_track(4, "vehicle", lambda t: (60.0 + EGO_FRONT_M + L / 2 + 6.0, 0.0), 0.0, lambda t: 0.0, 4.0)
    explain = explainer(stopped_ego_truth(car), factors=[(1.5, "obstacle_stop", "STOP")])
    assert explain(2.0)[0] == "lead_vehicle"


def test_a_crosswalk_stop_needs_a_real_pedestrian_on_the_crosswalk():
    ped = obj_track(3000001, "pedestrian", lambda t: (70.0, 2.0), math.pi / 2, lambda t: 1.0, 4.0, 0.6, 0.6)
    assert explainer(stopped_ego_truth(ped), factors=[(1.8, "crosswalk", "STOP")])(2.0)[0] == "crosswalk_pedestrian"
    cause, modules = explainer(stopped_ego_truth(), factors=[(1.8, "crosswalk", "STOP")])(2.0)
    assert cause == "unexplained" and modules == ["crosswalk:STOP"]


def test_a_stop_for_a_car_about_to_cross_the_path_ahead_is_explained():
    crossing = obj_track(8, "vehicle", lambda t: (80.0, -24.0 + 8.0 * t), math.pi / 2, lambda t: 8.0, 4.0)
    explain = explainer(stopped_ego_truth(crossing), factors=[(0.8, "intersection", "STOP")])
    assert explain(1.0)[0] == "vehicle_near_path"


def test_a_stop_for_a_car_that_never_comes_near_the_path_is_unexplained():
    parallel = obj_track(8, "vehicle", lambda t: (80.0 + 8.0 * t, 10.0), 0.0, lambda t: 8.0, 4.0)
    cause, modules = explainer(stopped_ego_truth(parallel), factors=[(0.8, "obstacle_stop", "STOP")])(1.0)
    assert cause == "unexplained" and modules == ["obstacle_stop:STOP"]


def test_mrm_and_aeb_explain_a_stop_before_the_planning_factors():
    truth = stopped_ego_truth()
    assert explainer(truth, factors=[(1.8, "traffic_light", "STOP")], mrm=[(1.0, 2.5)])(2.0)[0] == "mrm"
    assert explainer(truth, aeb=[1.9])(2.0)[0] == "aeb"



def tracking_message(t, positions):
    objects = [types.SimpleNamespace(kinematics=types.SimpleNamespace(
        pose_with_covariance=types.SimpleNamespace(pose=types.SimpleNamespace(position=types.SimpleNamespace(x=x, y=y)))))
        for x, y in positions]
    sec = int(t)
    return (0.0, types.SimpleNamespace(header=types.SimpleNamespace(stamp=types.SimpleNamespace(
        sec=sec, nanosec=int(round((t - sec) * 1e9)))), objects=objects))


def test_miss_ratio_counts_objects_within_50_m_split_by_the_ldm_ranges():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 1.0)
    inside = obj_track(1, "vehicle", lambda t: (20.0, 0.0), 0.0, lambda t: 0.0, 1.0)
    outside = obj_track(2, "vehicle", lambda t: (-30.0, 0.0), 0.0, lambda t: 0.0, 1.0)
    far = obj_track(3, "vehicle", lambda t: (80.0, 0.0), 0.0, lambda t: 0.0, 1.0)
    ranges = [{"CenterX": 25.0, "CenterY": 0.0, "RadiusM": 10.0}]
    messages = [tracking_message(0.1 * k, [(21.0, 0.0)]) for k in range(10)]
    counts = dm.miss_ratios(truth_of(ego, inside, outside, far), messages, ranges, 0.0, 1.0)
    assert counts["inside"] == {"n": 10, "missed": 0, "ratio": 0.0}
    assert counts["outside"] == {"n": 10, "missed": 10, "ratio": 1.0}
    assert counts["all"]["n"] == 20


def test_miss_ratio_is_also_split_by_kind_and_distance_from_the_ego():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 1.0)
    near_ped = obj_track(3000000, "pedestrian", lambda t: (5.0, 2.0), 0.0, lambda t: 0.0, 1.0, 0.6, 0.6)
    car = obj_track(1, "vehicle", lambda t: (25.0, 0.0), 0.0, lambda t: 0.0, 1.0)
    messages = [tracking_message(0.1 * k, [(25.5, 0.0)]) for k in range(10)]
    counts = dm.miss_ratios(truth_of(ego, near_ped, car), messages, [], 0.0, 1.0)
    assert counts["pedestrian_0_10m"] == {"n": 10, "missed": 10, "ratio": 1.0}
    assert counts["vehicle_20_30m"] == {"n": 10, "missed": 0, "ratio": 0.0}



def still_track(oid, x, y, t_end, entity="vehicle", length=L, width=W):
    return obj_track(oid, entity, lambda t: (x, y), 0.0, lambda t: 0.0, t_end, length, width)


def split_rows(truth, messages, ranges, t_from, t_to):
    overlaps = dm.OverlapHistory(truth, t_from, t_to)
    return dm.miss_rows(truth, messages, ranges, t_from, t_to, overlaps)


def test_a_car_overlapping_another_is_left_out_of_the_clear_misses():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 1.0)
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 1.0), still_track(2, 20.3, 0.0, 1.0), still_track(3, 30.0, 8.0, 1.0))
    messages = [tracking_message(0.1 * k, [(20.0, 0.0), (30.0, 8.0)]) for k in range(10)]
    rows = split_rows(truth, messages, [], 0.0, 1.0)
    assert dm.count_misses([r for r in rows if not r["overlap"]])["all"] == {"n": 10, "missed": 0, "ratio": 0.0}
    assert dm.count_misses([r for r in rows if r["overlap"]])["all"] == {"n": 20, "missed": 10, "ratio": 0.5}


def test_the_overall_miss_ratio_does_not_change_with_the_split():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 1.0)
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 1.0), still_track(2, 20.3, 0.0, 1.0), still_track(3, 30.0, 8.0, 1.0),
                     still_track(3000000, 5.0, 2.0, 1.0, "pedestrian", 0.6, 0.6))
    ranges = [{"CenterX": 25.0, "CenterY": 0.0, "RadiusM": 10.0}]
    messages = [tracking_message(0.1 * k, [(20.0, 0.0)]) for k in range(10)]
    rows = split_rows(truth, messages, ranges, 0.0, 1.0)
    whole = dm.count_misses(rows)
    assert whole == dm.miss_ratios(truth, messages, ranges, 0.0, 1.0)
    clear = dm.count_misses([r for r in rows if not r["overlap"]])
    overlap = dm.count_misses([r for r in rows if r["overlap"]])
    for key in ("inside", "outside", "inside_vehicle", "all"):
        assert clear.get(key, {"n": 0})["n"] + overlap.get(key, {"n": 0})["n"] == whole[key]["n"]
        assert clear.get(key, {"missed": 0})["missed"] + overlap.get(key, {"missed": 0})["missed"] == whole[key]["missed"]


def test_a_car_returns_to_the_clear_misses_once_1_s_has_passed_after_the_overlap():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 4.0)
    car2 = obj_track(2, "vehicle", lambda t: (22.0 if t <= 1.0 else 40.0, 0.0), 0.0, lambda t: 0.0, 4.0)
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 4.0), car2)
    messages = [tracking_message(t, [(20.0, 0.0)]) for t in (0.5, 1.5, 1.9, 2.5, 3.5)]
    rows = split_rows(truth, messages, [], 0.0, 4.0)
    assert [(r["t"], r["overlap"]) for r in rows if r["id"] == 2] == [
        (0.5, True), (1.5, True), (1.9, True), (2.5, False), (3.5, False)]


def test_a_car_touched_by_a_pedestrian_is_an_overlapping_car():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 1.0)
    car = still_track(1, 20.0, 0.0, 1.0)
    walker = still_track(3000000, 20.0 + L / 2 + 0.1, 0.0, 1.0, "pedestrian", 0.6, 0.6)
    rows = split_rows(truth_of(ego, car, walker), [tracking_message(0.5, [])], [], 0.0, 1.0)
    assert {r["id"]: r["overlap"] for r in rows} == {1: True, 3000000: True}


def test_cars_side_by_side_without_touching_stay_in_the_clear_misses():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 1.0)
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 1.0), still_track(2, 20.0, 3.2, 1.0))
    rows = split_rows(truth, [tracking_message(0.5, [(20.0, 0.0)])], [], 0.0, 1.0)
    assert [r["overlap"] for r in rows] == [False, False]


def test_an_overlapping_car_hidden_ahead_on_the_route_before_an_event_is_marked():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 10.0)
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 10.0), still_track(2, 20.3, 0.0, 10.0),
                     still_track(3, -20.0, 0.0, 10.0), still_track(4, -20.3, 0.0, 10.0))
    messages = [tracking_message(0.1 * k, [(20.0, 0.0)]) for k in range(1, 30)]
    rows = split_rows(truth, messages, [{"CenterX": 20.0, "CenterY": 0.0, "RadiusM": 10.0}], 0.0, 10.0)
    events = [("collision", 4.0, 4.5), ("aeb", 9.0, 9.0)]
    marks = dm.overlap_miss_events(rows, events, truth, dm.RouteFrame(ROUTE))
    assert marks[0]["hidden_ahead"] is True and marks[0]["hidden_ahead_inside"] is True
    assert [o["id"] for o in marks[0]["objects"]] == [2]
    hidden = marks[0]["objects"][0]
    assert hidden["min_ahead_m"] == pytest.approx(20.3, abs=0.01)
    assert hidden["n_inside"] == hidden["n_samples"] == hidden["n_track_near"] == 29
    assert marks[1]["hidden_ahead"] is False


def test_an_overlapping_car_ahead_outside_the_ldm_ranges_is_not_marked_as_hidden_inside():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 2.0)
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 2.0), still_track(2, 20.3, 0.0, 2.0))
    messages = [tracking_message(0.1 * k, []) for k in range(1, 20)]
    rows = split_rows(truth, messages, [{"CenterX": -40.0, "CenterY": 0.0, "RadiusM": 10.0}], 0.0, 2.0)
    mark = dm.overlap_miss_events(rows, [("collision", 1.5, 1.6)], truth, dm.RouteFrame(ROUTE))[0]
    assert mark["hidden_ahead"] is True and mark["hidden_ahead_inside"] is False
    assert {o["id"]: (o["n_inside"], o["n_track_near"]) for o in mark["objects"]} == {1: (0, 0), 2: (0, 0)}


def test_a_car_hidden_only_after_a_long_collision_started_is_not_marked():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 4.0)
    car2 = obj_track(2, "vehicle", lambda t: (20.3 if t >= 2.0 else 40.0, 0.0), 0.0, lambda t: 0.0, 4.0)
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 4.0), car2)
    messages = [tracking_message(0.1 * k, [(20.0, 0.0)] + ([] if k >= 20 else [(40.0, 0.0)])) for k in range(1, 40)]
    rows = split_rows(truth, messages, [], 0.0, 4.0)
    mark = dm.overlap_miss_events(rows, [("collision", 1.0, 3.5)], truth, dm.RouteFrame(ROUTE))[0]
    assert mark["hidden_ahead"] is False


def test_only_events_that_make_a_run_unacceptable_are_checked_for_hidden_cars():
    m = {"contacts": [{"t_first": 1.0, "t_last": 1.2, "depth_m": 0.03}, {"t_first": 5.0, "t_last": 5.5, "depth_m": 0.3}],
         "pets": [{"pet_s": 0.4, "ego_in": 7.0, "other_in": 6.5, "ego_out": 8.0, "other_out": 7.2},
                  {"pet_s": 2.0, "ego_in": 9.0, "other_in": 11.0, "ego_out": 10.0, "other_out": 12.0}],
         "min_ttc_s": 3.0, "t_min_ttc": 2.0, "t_aeb_first": 20.0}
    assert dm.verdict_events(m) == [("collision", 5.0, 5.5), ("pet", 6.5, 8.0), ("aeb", 20.0, 20.0)]
    m.update({"min_ttc_s": 1.2, "t_aeb_first": None})
    assert ("min_ttc", 2.0, 2.0) in dm.verdict_events(m)


def test_overlapping_cars_near_the_ego_are_counted_with_their_time_inside_and_outside_the_ranges():
    ego = ego_rows(lambda t: 0.0, lambda t: 0.0, 2.0)
    ranges = [{"CenterX": 20.0, "CenterY": 0.0, "RadiusM": 10.0}]
    truth = truth_of(ego, still_track(1, 20.0, 0.0, 2.0), still_track(2, 20.3, 0.0, 2.0),
                     still_track(3, -20.0, 0.0, 2.0), still_track(4, -20.3, 0.0, 2.0),
                     still_track(5, 70.0, 0.0, 2.0), still_track(6, 70.3, 0.0, 2.0))
    out = dm.overlap_exposure(truth, dm.OverlapHistory(truth, 0.0, 2.0), ranges, 0.0, 2.0)
    assert out["inside"]["n_vehicles"] == 2 and out["outside"]["n_vehicles"] == 2
    assert out["inside"]["vehicle_s"] == pytest.approx(2 * 41 * OBJ_DT)
    assert out["inside"]["any_s"] == pytest.approx(41 * OBJ_DT)
    assert {v["id"] for v in out["inside"]["vehicles"]} == {1, 2}


def labelled(label, probability=0.9):
    return types.SimpleNamespace(classification=[types.SimpleNamespace(label=0, probability=1 - probability),
                                                 types.SimpleNamespace(label=label, probability=probability)])


def test_tracking_classes_take_the_most_probable_label_of_each_object():
    stamp = tracking_message(0.5, [])[1].header
    messages = [(0.0, types.SimpleNamespace(header=stamp, objects=[labelled(1), labelled(7), labelled(1, 0.3)]))]
    got = dm.tracking_classes(messages, 0.0, 1.0)
    assert got["n"] == 3
    assert got["fractions"] == {"CAR": pytest.approx(1 / 3, abs=1e-3), "PEDESTRIAN": pytest.approx(1 / 3, abs=1e-3),
                                "UNKNOWN": pytest.approx(1 / 3, abs=1e-3)}


def test_a_planning_factor_counts_once_per_episode_separated_by_a_gap():
    factors = [(t, "crosswalk", "STOP") for t in (10.0, 10.1, 10.2, 13.0, 13.1)] + [(20.0, "intersection", "STOP")]
    assert dm.factor_episodes(factors, 0.0, 30.0) == {"crosswalk:STOP": 2, "intersection:STOP": 1}


def test_a_pedestrian_crossing_start_records_the_ego_time_to_reach_the_crosswalk():
    ego = ego_rows(lambda t: 8.0 * t, lambda t: 8.0, 14.0)
    walker = {"Crosswalk": [{"X": 98.0, "Y": -6.0}, {"X": 102.0, "Y": -6.0}, {"X": 102.0, "Y": 6.0}, {"X": 98.0, "Y": 6.0}]}
    rows = [{"t_sim_s": "5.0", "event": "cross", "index": "0", "waited_s": "0.0", "blocker": ""},
            {"t_sim_s": "8.0", "event": "wait", "index": "0", "blocker": "ego", "blocker_eta_s": "2.30"},
            {"t_sim_s": "13.0", "event": "cross", "index": "0", "waited_s": "5.0", "blocker": "ego"}]
    got = dm.pedestrian_crossings(rows, truth_of(ego), dm.RouteFrame(ROUTE), [walker], 0.0, 14.0)
    assert [c["ego_eta_s"] for c in got["crossings"]] == [pytest.approx((98.0 - 40.0 - EGO_FRONT_M) / 8.0, abs=0.01),
                                                          None]
    assert got["n_crossings"] == 2 and got["n_waits"] == 1 and got["waits_for"] == {"ego": 1, "vehicle": 0}
    assert got["ego_eta_below_s"] == 0 and got["n_crossings_after_wait"] == 1


def test_a_pedestrian_stepping_out_in_front_of_the_near_ego_is_counted():
    ego = ego_rows(lambda t: 8.0 * t, lambda t: 8.0, 12.0)
    walker = {"Crosswalk": [{"X": 98.0, "Y": -6.0}, {"X": 102.0, "Y": -6.0}, {"X": 102.0, "Y": 6.0}, {"X": 98.0, "Y": 6.0}]}
    rows = [{"t_sim_s": "8.0", "event": "cross", "index": "0", "waited_s": "0.0", "blocker": ""}]
    got = dm.pedestrian_crossings(rows, truth_of(ego), dm.RouteFrame(ROUTE), [walker], 0.0, 12.0)
    assert got["ego_eta_below_s"] == 1 and got["min_ego_eta_at_crossing_s"] < 5.0


def test_one_tracked_object_matches_only_one_true_object():
    truths = [(0.0, 0.0, "vehicle"), (1.0, 0.0, "vehicle")]
    assert sorted(dm.match_count(truths, [(0.9, 0.0)])) == [False, True]
    assert dm.match_count([(0.0, 0.0, "pedestrian")], [(2.5, 0.0)]) == [False]



def test_the_window_ends_when_the_ego_stops_within_3_m_of_the_goal():
    profile = lambda t: 5.0 if t < 10.0 else 0.0
    truth = truth_of(ego_rows(integrate(profile, 15.0), profile, 15.0))
    window = dm.drive_window(truth, {"engaged_at_sim_s": 1.0}, (50.0, 0.0))
    assert window["arrived_t"] == pytest.approx(10.0, abs=0.02)
    assert window["travel_time_s"] == pytest.approx(9.0, abs=0.02)
    assert dm.drive_window(truth, {"engaged_at_sim_s": 1.0}, (90.0, 0.0))["arrived_t"] is None


def write_run(tmp_path, status="arrived"):
    run = tmp_path / "run"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"status": status, "engaged_at_sim_s": 1.0, "perception": "v2x",
                                                 "link_mode": "direct"}))
    scenario = {"name": "drive_test", "resolved": {
        "ego": {"path": ROUTE, "goal": {"x": 50.0, "y": 0.0}, "initial_s_m": 50.0, "route_length_m": 50.0},
        "intersections": [{"name": "I1", "zone": square_zone(30.0, 0.0, 10.0)}],
        "ldm_ranges": [{"CenterX": 30.0, "CenterY": 0.0, "RadiusM": 50.0}], "crosswalks": [], "crossings": []}}
    (run / "scenario.json").write_text(json.dumps(scenario))
    profile = lambda t: 5.0 if t < 10.0 else 0.0
    x_of = integrate(profile, 15.0)
    with (run / "awsim_ground_truth.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_sim_s", "stamp_sec", "stamp_nanosec", "t_wall_us", "entity", "id", "x", "y", "z", "yaw_deg",
                         "speed", "length", "width"])
        for k in range(1501):
            t = k * EGO_DT
            writer.writerow([f"{t:.3f}", 0, 0, 0, "ego", 0, f"{x_of(t):.4f}", "0", "0", "0", f"{profile(t):.4f}", "", ""])
            if k % 5 == 0:
                writer.writerow([f"{t:.3f}", 0, 0, 0, "vehicle", 7, "200.0", "40.0", "0", "0", "0", "4.64", "1.94"])
    with (run / "clock.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_wall_us", "sim_sec", "sim_nanosec"])
        for k in range(161):
            t = k * 0.1
            writer.writerow([int((1_792_600_000.0 + t) * 1e6), int(t), int(round((t - int(t)) * 1e9))])
    for name, header in (("aeb_diag.csv", ["t_wall_us", "stamp_sec", "stamp_nanosec", "level", "message"]),
                         ("mrm_state.csv", ["t_wall_us", "stamp_sec", "stamp_nanosec", "state", "behavior"]),
                         ("diag_warns.csv", ["t_wall_us", "stamp_sec", "stamp_nanosec", "name", "level", "message"])):
        with (run / name).open("w", newline="") as f:
            csv.writer(f).writerow(header)
    return run


def test_a_clean_run_without_a_bag_is_valid_and_acceptable(tmp_path):
    run = write_run(tmp_path)
    out = dm.assess_drive(run, {"status": "arrived"})
    assert out["invalid_reasons"] == []
    m = out["metrics"]
    assert m["arrived"] is True and m["travel_time_s"] == pytest.approx(9.0, abs=0.02)
    assert m["collision"] is False and m["min_pet_s"] is None and m["min_ttc_s"] is None
    assert out["verdict"]["unacceptable"] is False
    assert m["stops"] == [] and m["miss"] is None


def test_a_run_that_did_not_start_is_invalid_without_analysis(tmp_path):
    run = write_run(tmp_path, status="error: timed out after 300s waiting for localization initialized")
    out = dm.assess_drive(run, {"status": "error: timed out after 300s waiting for localization initialized"})
    assert out["invalid_reasons"] == ["localization"]
    assert out["metrics"] == {}



def clock_points(t_end, stalls=(), lag=None, step=0.1):
    points, wall, sim = [], 0.0, 0.0
    pending = sorted(stalls)
    while wall <= t_end:
        points.append((wall, sim))
        if pending and pending[0][0] <= wall:
            _, length = pending.pop(0)
            wall += step + length
            sim += step
            points.append((wall, sim))
            sim += length
        rate = lag[2] if lag and lag[0] <= wall < lag[1] else 1.0
        wall += step
        sim += step * rate
    return points


def write_clock(path, points):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_wall_us", "sim_sec", "sim_nanosec"])
        for wall, sim in points:
            writer.writerow([int(round((1_792_600_000.0 + wall) * 1e6)), int(sim), int(round((sim - int(sim)) * 1e9))])
    return dm.em.WallToSim(path)


def test_a_stall_length_is_the_wall_time_in_which_the_simulation_time_did_not_advance(tmp_path):
    clock = write_clock(tmp_path / "clock.csv", clock_points(100.0, stalls=[(40.0, 0.3)]))
    stalls = dm.clock_stalls(clock, 0.0, 100.0)
    assert [s["duration_s"] for s in stalls] == [pytest.approx(0.3, abs=0.002)]
    assert stalls[0]["t_sim"] == pytest.approx(40.1, abs=0.01)


def test_single_stalls_shorter_than_half_a_second_are_recorded_but_keep_the_run_valid(tmp_path):
    clock = write_clock(tmp_path / "clock.csv", clock_points(200.0, stalls=[(50.0, 0.45), (120.0, 0.2)]))
    check = dm.time_ratio_check(clock, 0.0, 200.0)
    assert check["time_ratio_reasons"] == []
    assert check["n_stalls"] == 2 and check["stall_max_s"] == pytest.approx(0.45, abs=0.002)
    assert check["sim_wall_ratio_min5s"] < 0.98 <= check["sim_wall_ratio_min30s"]


def test_a_stall_of_half_a_second_or_more_makes_the_run_invalid(tmp_path):
    clock = write_clock(tmp_path / "clock.csv", clock_points(200.0, stalls=[(50.0, 0.55)]))
    check = dm.time_ratio_check(clock, 0.0, 200.0)
    assert check["sim_wall_ratio_min30s"] >= 0.98
    assert check["time_ratio_reasons"] == ["stall"]


def test_a_lag_that_lasts_for_30_s_below_0_98_makes_the_run_invalid_without_stalls(tmp_path):
    clock = write_clock(tmp_path / "clock.csv", clock_points(200.0, lag=(60.0, 100.0, 0.95)))
    check = dm.time_ratio_check(clock, 0.0, 200.0)
    assert check["n_stalls"] == 0
    assert check["sim_wall_ratio_min30s"] == pytest.approx(0.95, abs=0.005)
    assert check["time_ratio_reasons"] == ["ratio30"]


def test_a_lag_shorter_than_the_30_s_window_does_not_make_the_run_invalid(tmp_path):
    clock = write_clock(tmp_path / "clock.csv", clock_points(200.0, lag=(60.0, 70.0, 0.95)))
    assert dm.time_ratio_check(clock, 0.0, 200.0)["time_ratio_reasons"] == []


def test_stalls_within_5_s_of_a_judged_event_are_marked():
    m = {"contacts": [], "pets": [{"ego_in": 80.0, "ego_out": 82.0, "other_in": 78.0, "other_out": 79.0}],
         "stops": [{"t_start": 50.0, "duration_s": 3.0}], "hard_decels": [], "t_min_ttc": None, "t_aeb_first": None}
    stalls = [{"t_sim": t, "duration_s": 0.2} for t in (46.0, 57.5, 66.0, 86.5)]
    marked = dm.mark_stalls(stalls, dm.judged_events(m))
    assert [s["near_events"] for s in marked] == [["stop"], ["stop"], [], ["pet"]]


def test_a_run_with_a_short_stall_stays_valid_and_marks_it_near_the_hard_braking(tmp_path):
    run = write_run(tmp_path)
    write_clock(run / "clock.csv", clock_points(16.0, stalls=[(2.0, 0.3), (6.0, 0.3)]))
    out = dm.assess_drive(run, {"status": "arrived"})
    assert out["invalid_reasons"] == []
    assert [s["near_events"] for s in out["metrics"]["stalls"]] == [[], ["hard_decel"]]
    assert out["metrics"]["n_stalls_near_events"] == 1


def test_a_run_with_a_long_stall_is_invalid_for_the_time_ratio(tmp_path):
    run = write_run(tmp_path)
    write_clock(run / "clock.csv", clock_points(16.0, stalls=[(5.0, 0.6)]))
    assert dm.assess_drive(run, {"status": "arrived"})["invalid_reasons"] == ["time_ratio"]

