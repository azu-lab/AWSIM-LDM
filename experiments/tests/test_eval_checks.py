import csv
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import eval_checks

WALL0 = 1_792_600_000.0


def write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def clock_pairs(ratio_of, duration_s=60.0, step_s=0.1):
    pairs, sim = [], 0.0
    for i in range(int(duration_s / step_s) + 1):
        t = i * step_s
        pairs.append((WALL0 + t, sim))
        sim += ratio_of(t) * step_s
    return pairs


def lag_file(tmp_path, lags_ms, start=WALL0):
    rows = [(i * 1000, int((start + i * 0.001) * 1e6), int(lag * 1000)) for i, lag in enumerate(lags_ms)]
    return write_csv(tmp_path / "ns3_lag.csv", ["sim_us", "wall_us", "lag_us"], rows)


class TestTimeRatio:
    def test_a_steady_one_to_one_clock_has_ratio_one_and_no_onset(self):
        windows = eval_checks.ratio_windows(clock_pairs(lambda t: 1.0))
        assert min(r for _, r in windows) == pytest.approx(1.0)
        assert eval_checks.ratio_onset(windows) is None

    def test_a_short_dip_lowers_the_minimum_window_below_098(self):
        windows = eval_checks.ratio_windows(clock_pairs(lambda t: 0.9 if 20 <= t < 26 else 1.0))
        assert min(r for _, r in windows) < eval_checks.RATIO_MIN
        assert eval_checks.ratio_onset(windows) is None

    def test_onset_is_the_first_window_that_stays_below_for_30_s(self):
        windows = eval_checks.ratio_windows(clock_pairs(lambda t: 0.85 if t >= 15 else 1.0, duration_s=80))
        onset = eval_checks.ratio_onset(windows)
        assert onset - WALL0 == pytest.approx(10.67, abs=0.1)

    def test_sim_to_wall_inverts_the_clock(self):
        pairs = clock_pairs(lambda t: 1.0)
        assert eval_checks.sim_to_wall(pairs, 12.34) - WALL0 == pytest.approx(12.34, abs=1e-6)


class TestNs3Lag:
    def test_max_10_ms_and_one_percent_over_1_ms_are_still_valid(self, tmp_path):
        lags = [0.1] * 990 + [1.5] * 9 + [10.0]
        stats = eval_checks.lag_stats(lag_file(tmp_path, lags))
        assert stats["max_ms"] == 10.0 and stats["over_1ms_fraction"] == pytest.approx(0.01)
        assert eval_checks.lag_ok(stats)

    def test_a_lag_over_10_ms_is_invalid(self, tmp_path):
        assert eval_checks.lag_ok(eval_checks.lag_stats(lag_file(tmp_path, [0.1] * 999 + [10.5]))) is False

    def test_more_than_one_percent_over_1_ms_is_invalid(self, tmp_path):
        assert eval_checks.lag_ok(eval_checks.lag_stats(lag_file(tmp_path, [0.1] * 980 + [1.2] * 20))) is False

    def test_only_the_window_counts(self, tmp_path):
        path = lag_file(tmp_path, [50.0] * 100 + [0.1] * 900)
        assert eval_checks.lag_ok(eval_checks.lag_stats(path)) is False
        assert eval_checks.lag_ok(eval_checks.lag_stats(path, WALL0 + 0.2, WALL0 + 1.0))

    def test_no_samples_in_the_window_is_not_a_verdict(self, tmp_path):
        assert eval_checks.lag_ok(eval_checks.lag_stats(lag_file(tmp_path, [0.1] * 10), WALL0 + 5, WALL0 + 6)) is None


class TestMrmWindow:
    def test_the_window_closes_at_the_first_planning_reaction(self):
        run = {"first_reaction": (5.4, "intersection", "STOP", "", 8.2), "critical_end": 17.5, "collision": False}
        assert eval_checks.mrm_window_end(run, None) == (5.4, "reaction")

    def test_without_a_reaction_the_window_closes_at_aeb_or_collision(self):
        run = {"first_reaction": None, "critical_end": 11.0, "collision": True, "t_min_gap": 3.9}
        assert eval_checks.mrm_window_end(run, 3.1) == (3.1, "aeb")
        assert eval_checks.mrm_window_end(run, None) == (3.9, "collision")

    def test_without_any_event_the_window_is_the_critical_section(self):
        run = {"first_reaction": None, "critical_end": 11.0, "collision": False}
        assert eval_checks.mrm_window_end(run, None) == (11.0, "critical_end")


@pytest.mark.parametrize("status, reason", [
    ("arrived", None), ("stopped_inside", None), ("timeout", None), ("measured", None),
    ("error: autoware component died: x", "autoware_died"),
    ("error: timed out after 300s waiting for localization initialized", "localization"),
    ("error: change_to_autonomous failed: x", "engage"),
    ("error: ns-3 exited (1) before READY", "ns3_start"),
    ("push query did not start", "startup"), ("error: autoware did not finish loading", "startup"),
])
def test_status_reason(status, reason):
    assert eval_checks.status_reason(status) == reason


def test_provisional_judge_is_collision_or_aeb_and_ignores_pet():
    assert eval_checks.provisional_judge({"collision": True, "aeb_max_level": 0})["unacceptable"]
    assert eval_checks.provisional_judge({"collision": False, "aeb_max_level": 2})["unacceptable"]
    assert not eval_checks.provisional_judge({"collision": False, "aeb_max_level": 0, "pet": 0.2})["unacceptable"]


def test_first_aeb_error_uses_the_diagnostic_stamp_after_the_given_time(tmp_path):
    path = write_csv(tmp_path / "aeb_diag.csv", ["t_wall_us", "stamp_sec", "stamp_nanosec", "level", "message"],
                     [(1, 10, 0, 2, "old"), (2, 40, 0, 0, "ok"), (3, 41, 500_000_000, 2, "hit")])
    assert eval_checks.first_aeb_error(path, 30.0) == pytest.approx(41.5)


def test_relay_counts_loss_fraction_excludes_unresolved(tmp_path):
    path = write_csv(tmp_path / "relay.csv", ["seq", "status"],
                     [(0, "delivered"), (1, "delivered"), (2, "lost"), (3, "late"), (4, "unresolved")])
    counts = eval_checks.relay_counts(path)
    assert counts["loss_fraction"] == pytest.approx(0.5)


def test_gpu_summary_reads_nvidia_smi_csv_and_skips_the_header(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text("timestamp, utilization.gpu [%], utilization.encoder [%], memory.used [MiB]\n"
                    "2026/10/22 19:46:09.123, 40, 3, 5000\n2026/10/22 19:46:10.123, 60, 5, 5100\n")
    summary = eval_checks.gpu_summary(path)
    assert summary["gpu"] == {"mean": 50.0, "max": 60.0} and summary["encoder"]["max"] == 5.0


class TestNdtHiddenWarns:

    HEADER = ["t_wall_us", "stamp_sec", "stamp_nanosec", "name", "level", "message"]
    LIMIT = "The number of iterations has reached its upper limit. The number of iterations: 30, Limit: 30."
    OSC = "There is a possibility of oscillation in a local minimum"
    SCORE = "Score is below the threshold. Score: 2.1, Threshold: 2.3"

    def warns(self, tmp_path, rows):
        return write_csv(tmp_path / "diag_warns.csv", self.HEADER, rows)

    def test_iteration_limit_and_oscillation_alone_are_not_hidden_warns(self, tmp_path):
        path = self.warns(tmp_path, [(1, 30, 0, eval_checks.NDT_SCAN_STATUS, 1, self.LIMIT),
                                     (2, 31, 0, eval_checks.NDT_SCAN_STATUS, 1, f"{self.LIMIT}; {self.OSC}")])
        assert eval_checks.ndt_hidden_warns(path, 21.0, 60.0) == []

    def test_another_warn_joined_to_an_iteration_limit_is_found(self, tmp_path):
        path = self.warns(tmp_path, [(1, 30, 500_000_000, eval_checks.NDT_SCAN_STATUS, 1, f"{self.LIMIT}; {self.SCORE}")])
        assert eval_checks.ndt_hidden_warns(path, 21.0, 60.0) == [(30.5, self.SCORE)]

    def test_warns_outside_the_interval_and_of_other_diagnostics_are_ignored(self, tmp_path):
        path = self.warns(tmp_path, [(1, 5, 0, eval_checks.NDT_SCAN_STATUS, 1, "Node is not activated."),
                                     (2, 30, 0, "localization: ekf_localizer", 1, "[WARN]cov_ellipse is large"),
                                     (3, 70, 0, eval_checks.NDT_SCAN_STATUS, 1, self.SCORE)])
        assert eval_checks.ndt_hidden_warns(path, 21.0, 60.0) == []

    def test_a_missing_file_has_no_hidden_warns(self, tmp_path):
        assert eval_checks.ndt_hidden_warns(tmp_path / "diag_warns.csv", 21.0, 60.0) == []


def test_relay_counts_also_count_the_rows_sent_at_the_merge_deadline(tmp_path):
    path = tmp_path / "relay.csv"
    path.write_text("seq,status,by_deadline\n1,delivered,0\n2,delivered,1\n3,lost,\n4,unresolved,\n")
    counts = eval_checks.relay_counts(path)
    assert (counts["delivered"], counts["lost"], counts["by_deadline"]) == (2, 1, 1)
    assert counts["loss_fraction"] == pytest.approx(1 / 3)


def test_relay_part_counts_give_each_rsu_its_statuses_and_the_share_of_waited_parts_that_arrived(tmp_path):
    path = tmp_path / "relay_parts.csv"
    path.write_text("seq,sender,waited,status\n1,0,1,delivered\n1,1,0,lost\n2,0,1,lost\n2,1,1,excluded\n"
                    "3,0,1,delivered\n")
    parts = eval_checks.relay_part_counts(path)
    assert parts["0"] == {"delivered": 2, "lost": 1, "waited": 3, "waited_delivered": 2,
                          "waited_delivery_ratio": pytest.approx(2 / 3)}
    assert parts["1"]["excluded"] == 1 and parts["1"]["waited_delivery_ratio"] == 0.0
