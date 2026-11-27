import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import merger_metrics as mm

HEADER = ("t_wall_us,t_now_ns,event,internal_stamp_sec,internal_stamp_nanosec,n_internal,external_stamp_sec,"
          "external_stamp_nanosec,n_external,external_age_ms,n_appended,dropped_stale,proc_us")
MS = 1_000_000


def write(tmp_path, rows: list[str]) -> pathlib.Path:
    path = tmp_path / "merger.csv"
    path.write_text("\n".join([HEADER, *rows]) + "\n")
    return path


def fused(t_ms: int, n_appended: int, age_ms: int | str = 50, dropped: int = 0, proc_us: int = 40) -> str:
    return f"{1000 + t_ms * 1000},{t_ms * MS},fused,10,0,5,9,0,2,{age_ms},{n_appended},{dropped},{proc_us}"


def external(t_ms: int) -> str:
    return f"{1000 + t_ms * 1000},{t_ms * MS},external,,,,9,0,2,,,0,"


def test_cycles_with_and_without_v2x_objects_and_the_stale_drops_are_counted(tmp_path):
    path = write(tmp_path, [external(0), fused(50, 2, 50), fused(150, 2, 150), fused(560, 0, 560, dropped=1),
                            fused(660, 0, ""), external(700), fused(760, 2, 60)])
    stats = mm.merger_stats(path)
    assert (stats["cycles"], stats["cycles_with_v2x"], stats["cycles_without_v2x"]) == (5, 3, 2)
    assert (stats["stale_drops"], stats["external_messages"], stats["fallback_cycles"]) == (1, 2, 0)
    assert stats["appended_age_ms"]["max"] == 150.0


def test_the_longest_time_without_v2x_runs_from_the_first_cycle_without_them_to_the_next_one_with_them(tmp_path):
    path = write(tmp_path, [fused(0, 2), fused(100, 0), fused(200, 0), fused(300, 0), fused(400, 2), fused(500, 0)])
    assert mm.merger_stats(path)["longest_without_v2x_s"] == 0.3


def test_a_gap_lasting_to_the_end_of_the_record_counts_up_to_the_last_cycle(tmp_path):
    path = write(tmp_path, [fused(0, 2), fused(100, 0), fused(900, 0)])
    assert mm.merger_stats(path)["longest_without_v2x_s"] == 0.8


def test_the_wall_window_selects_the_cycles(tmp_path):
    path = write(tmp_path, [fused(0, 0), fused(100, 2), fused(200, 2), fused(300, 0)])
    stats = mm.merger_stats(path, wall_from_us=1000 + 100_000, wall_to_us=1000 + 200_000)
    assert (stats["cycles"], stats["cycles_without_v2x"]) == (2, 0)


def test_runs_without_a_merger_have_no_merger_stats(tmp_path):
    assert mm.merger_stats(tmp_path / "merger.csv") is None
