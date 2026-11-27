import json
import math
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import lanelet_path

CROSSWALK = 593


@pytest.fixture(scope="module")
def lanelet_map():
    return lanelet_path.LaneletMap(lanelet_path.DEFAULT_MAP)


def test_reverse_walks_the_crosswalk_from_its_end_to_its_start(lanelet_map):
    line = lanelet_map.centerline(CROSSWALK)
    path = lanelet_path.pedestrian_path(lanelet_map, {"crosswalk": {"lanelet": CROSSWALK, "reverse": True}})
    assert math.dist(path[0][:2], line[-1][:2]) < 1e-6
    assert math.dist(path[-1][:2], line[0][:2]) < 1e-6


def test_approach_starts_its_length_away_and_heads_for_the_crosswalk(lanelet_map):
    line = lanelet_map.centerline(CROSSWALK)
    actor = {"crosswalk": {"lanelet": CROSSWALK, "reverse": True}, "approach": {"heading_deg": -95.6, "length_m": 15.4}}
    path = lanelet_path.pedestrian_path(lanelet_map, actor)
    assert math.dist(path[0][:2], line[-1][:2]) == pytest.approx(15.4, abs=1e-6)
    heading = math.degrees(math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0]))
    assert heading == pytest.approx(-95.6, abs=1e-6)


def test_exit_continues_in_the_direction_of_the_last_segment(lanelet_map):
    plain = lanelet_path.pedestrian_path(lanelet_map, {"crosswalk": {"lanelet": CROSSWALK}})
    extended = lanelet_path.pedestrian_path(lanelet_map, {"crosswalk": {"lanelet": CROSSWALK}, "exit_m": 4.0})
    assert lanelet_path.polyline_length(extended) == pytest.approx(lanelet_path.polyline_length(plain) + 4.0, abs=0.01)


def test_a_road_lanelet_is_not_accepted_as_a_crosswalk(lanelet_map):
    with pytest.raises(ValueError):
        lanelet_path.pedestrian_path(lanelet_map, {"crosswalk": {"lanelet": 255}})


def test_s3_pedestrian_waits_beyond_the_reach_autoware_assumes_for_a_standing_pedestrian(lanelet_map):
    scenario = json.loads((pathlib.Path(lanelet_path.WS_RAGE) / "experiments/configs/scenarios/S3.json").read_text())
    actor = scenario["resolved"]["actors"][0]
    start = actor["path"][0]
    ends = [lanelet_map.centerline(CROSSWALK)[0], lanelet_map.centerline(CROSSWALK)[-1]]
    assert min(math.dist(start[:2], e[:2]) for e in ends) > 1.39 * 10.0
    assert actor["kind"] == "pedestrian"
    assert 0.0 < actor["conflict"]["actor_s_m"] < actor["path_length_m"]
