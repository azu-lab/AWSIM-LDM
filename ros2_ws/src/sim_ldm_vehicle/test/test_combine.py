import pytest

from sim_ldm_vehicle.combine import RowCombiner

CATEGORIES = ("vehicle", "pedestrian")


def record(sec=40, nanosec=100_000_000, seq=7, objects=None):
    return {"SEQ": seq, "SIM_TIME": {"SEC": sec, "NANOSEC": nanosec}, "OBJECTS": objects or []}


def test_rows_of_all_categories_with_the_same_stamp_become_one_complete_unit():
    combiner = RowCombiner(CATEGORIES, timeout_us=50_000)
    assert combiner.add("vehicle", 1_000, record(objects=[{"ID": 1}]), 300) == []
    units = combiner.add("pedestrian", 1_800, record(objects=[{"ID": 3000000}]), 200)
    assert len(units) == 1
    unit = units[0]
    assert unit.complete
    assert unit.stamp == (40, 100_000_000)
    assert unit.t_ready_us == 1_800
    assert unit.row_bytes == 500
    assert unit.objects(CATEGORIES) == [{"ID": 1}, {"ID": 3000000}]


def test_objects_are_ordered_by_category_not_by_arrival():
    combiner = RowCombiner(CATEGORIES, timeout_us=50_000)
    combiner.add("pedestrian", 1_000, record(objects=[{"ID": "p"}]), 1)
    unit = combiner.add("vehicle", 1_100, record(objects=[{"ID": "v"}]), 1)[0]
    assert unit.objects(CATEGORIES) == [{"ID": "v"}, {"ID": "p"}]


def test_a_unit_missing_a_category_is_released_with_the_rows_it_has_after_the_timeout():
    combiner = RowCombiner(CATEGORIES, timeout_us=50_000)
    combiner.add("vehicle", 1_000, record(), 10)
    assert combiner.next_deadline_us() == 51_000
    assert combiner.expire(50_999) == []
    units = combiner.expire(51_000)
    assert len(units) == 1
    assert not units[0].complete
    assert list(units[0].rows) == ["vehicle"]
    assert units[0].t_ready_us == 51_000
    assert combiner.next_deadline_us() is None


def test_completing_a_newer_stamp_releases_older_incomplete_units_first():
    combiner = RowCombiner(CATEGORIES, timeout_us=50_000)
    combiner.add("vehicle", 1_000, record(nanosec=100_000_000), 10)
    combiner.add("vehicle", 2_000, record(nanosec=200_000_000), 10)
    units = combiner.add("pedestrian", 2_100, record(nanosec=200_000_000), 10)
    assert [(u.stamp[1], u.complete) for u in units] == [(100_000_000, False), (200_000_000, True)]
    assert units[0].t_ready_us == 2_100


def test_a_row_older_than_a_released_unit_is_dropped_and_counted():
    combiner = RowCombiner(CATEGORIES, timeout_us=50_000)
    combiner.add("vehicle", 1_000, record(nanosec=100_000_000), 10)
    combiner.expire(60_000)
    assert combiner.add("pedestrian", 70_000, record(nanosec=100_000_000), 10) == []
    assert combiner.late_rows == 1


def test_a_second_row_of_the_same_category_and_stamp_is_dropped_and_counted():
    combiner = RowCombiner(CATEGORIES, timeout_us=50_000)
    combiner.add("vehicle", 1_000, record(), 10)
    assert combiner.add("vehicle", 1_100, record(), 10) == []
    assert combiner.duplicate_rows == 1


def test_one_category_gives_each_row_its_own_unit_at_once():
    combiner = RowCombiner(("vehicle",), timeout_us=50_000)
    units = combiner.add("vehicle", 1_000, record(), 10)
    assert len(units) == 1 and units[0].complete and units[0].t_ready_us == 1_000


def test_flush_releases_all_pending_units_in_stamp_order():
    combiner = RowCombiner(CATEGORIES, timeout_us=50_000)
    combiner.add("vehicle", 1_000, record(nanosec=200_000_000), 10)
    combiner.add("pedestrian", 1_100, record(nanosec=100_000_000), 10)
    assert [u.stamp[1] for u in combiner.flush(2_000)] == [100_000_000, 200_000_000]


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError):
        RowCombiner(CATEGORIES, timeout_us=50_000).add("traffic_light", 1, record(), 1)
