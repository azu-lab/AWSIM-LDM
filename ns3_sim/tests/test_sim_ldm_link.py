import csv
import json
import math
import signal
import socket
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "ns-3/ns-3.48/build/scratch/sim-ldm-link/ns3.48-sim-ldm-link-optimized"
PORT = 50000
RECORDS = ["ns3_tx.csv", "ns3_rx.csv", "ns3_lag.csv", "ns3_config.json", "ns3_summary.json",
           "ns3_attributes.txt"]

pytestmark = pytest.mark.skipif(not BINARY.exists(), reason="sim-ldm-link is not built")
needs_free_machine = pytest.mark.skipif((ROOT / "experiments/LOCK").exists(),
                                        reason="experiments/LOCK is held by a measurement")


def wall_us():
    return time.time_ns() // 1000


class Bridge:

    def __init__(self, out_dir, *args):
        self.out = out_dir
        self.process = subprocess.Popen(
            [BINARY, "--mode=bridge", f"--outDir={out_dir}", "--maxDuration=30", *args],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.2)

    def send(self, line):
        self.sock.sendto(line.encode(), ("127.0.0.1", PORT))

    def expect(self, keyword, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                fields = self.sock.recv(1024).decode().split()
            except socket.timeout:
                continue
            if fields[0] == keyword:
                return fields
        return None

    def hello(self, run_id="pytest", version=2):
        for _ in range(25):
            self.send(f"HELLO {run_id} {version}")
            ready = self.expect("READY", timeout=0.2)
            if ready:
                return ready
        return None

    def stop(self):
        self.send("STOP")
        output, _ = self.process.communicate(timeout=10)
        self.sock.close()
        return output

    def summary(self):
        return json.loads((self.out / "ns3_summary.json").read_text())

    def kill(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


@pytest.fixture
def bridge(tmp_path):
    opened = []

    def start(*args):
        b = Bridge(tmp_path, *args)
        opened.append(b)
        return b

    yield start
    for b in opened:
        b.kill()


@needs_free_machine
def test_hello_is_answered_with_ready_and_the_technology(bridge):
    b = bridge()
    ready = b.hello()
    assert ready is not None
    assert ready[2] == "wifi"
    assert int(ready[1]) >= 0
    b.stop()
    assert b.summary()["run_id"] == "pytest"


@needs_free_machine
def test_hello_with_another_protocol_version_gets_no_ready(bridge):
    b = bridge()
    assert b.hello(version=1) is None
    output = b.stop()
    assert "protocol version 1" in output


@needs_free_machine
def test_ping_is_echoed_with_the_ns3_time(bridge):
    b = bridge()
    b.hello()
    sent = wall_us()
    b.send(f"PING {sent}")
    pong = b.expect("PONG")
    assert pong is not None and int(pong[1]) == sent and int(pong[2]) > 0
    b.stop()


@needs_free_machine
def test_a_message_near_the_rsu_arrives_whole_after_its_airtime(bridge):
    b = bridge("--rsuY=10")
    b.hello()
    b.send("POS ego 5.000 0.000 1.500 0.000 0.000")
    b.send("TX 42 0 2956 80")
    rx = b.expect("RX")
    b.stop()
    assert rx is not None
    msg_id, sender, air_us, n_seg = map(int, rx[1:])
    assert (msg_id, sender, n_seg) == (42, 0, math.ceil(2956 / 1400))
    assert 4400 < air_us < 5200


@needs_free_machine
def test_a_message_far_beyond_the_range_never_arrives(bridge):
    b = bridge("--rsuY=10")
    b.hello()
    b.send("POS ego 5000.000 0.000 1.500 0.000 0.000")
    b.send("TX 1 0 2956 80")
    assert b.expect("RX", timeout=1.0) is None
    b.stop()
    link = b.summary()["link"]
    assert (link["messages_sent"], link["messages_delivered"]) == (1, 0)


@needs_free_machine
def test_a_repeated_msg_id_is_sent_once(bridge):
    b = bridge("--rsuY=10")
    b.hello()
    b.send("POS ego 5.000 0.000 1.500 0.000 0.000")
    b.send("TX 7 0 506 10")
    b.send("TX 7 0 506 10")
    time.sleep(0.5)
    b.stop()
    link = b.summary()["link"]
    assert (link["messages_sent"], link["duplicate_tx"]) == (1, 1)


@needs_free_machine
def test_each_rsu_sends_its_own_message_under_the_same_msg_id(bridge):
    b = bridge("--rsuSites=0:10,300:10")
    b.hello()
    b.send("POS ego 300.000 0.000 1.500 0.000 0.000")
    b.send("TX 5 0 506 10")
    b.send("TX 5 1 156 0")
    rx = [b.expect("RX"), b.expect("RX", timeout=0.5)]
    b.stop()
    near = [r for r in rx if r is not None and r[2] == "1"]
    assert near and near[0][1] == "5"
    link = b.summary()["link"]
    assert (link["messages_sent"], link["duplicate_tx"]) == (2, 0)
    assert [s["messages_sent"] for s in link["senders"]] == [1, 1]
    with (b.out / "ns3_tx.csv").open() as f:
        rows = {r["sender"]: r for r in csv.DictReader(f)}
    assert float(rows["0"]["dist2d_m"]) == pytest.approx(math.hypot(300, 10), abs=0.01)
    assert float(rows["1"]["dist2d_m"]) == pytest.approx(10.0, abs=0.01)


@needs_free_machine
def test_malformed_lines_are_ignored(bridge):
    b = bridge("--rsuY=10")
    b.hello()
    for line in ["TX 1 0 2956", "TX 1 2956 80", "TX x 0 2956 80", "POS ego 1 2 3", "HELLO", "JUMP 1",
                 "TX 1 0 0 0", "TX 1 1 506 10"]:
        b.send(line)
    b.send("POS ego 5.000 0.000 1.500 0.000 0.000")
    b.send("TX 2 0 506 10")
    rx = b.expect("RX")
    b.stop()
    assert rx is not None and rx[1] == "2"
    assert b.summary()["link"]["messages_sent"] == 1


@needs_free_machine
def test_stat_reports_the_lag_once_a_second(bridge):
    b = bridge()
    b.hello()
    stat = b.expect("STAT", timeout=2.5)
    b.stop()
    assert stat is not None
    sim_us, lag_max_us, lag_p99_us, n_probe = map(int, stat[1:])
    assert sim_us % 1_000_000 == 0
    assert 900 <= n_probe <= 1000
    assert 0 <= lag_p99_us <= lag_max_us


@needs_free_machine
def test_pos_moves_the_ego_on_at_the_given_velocity(bridge):
    b = bridge("--rsuY=10")
    b.hello()
    b.send("POS ego 0.000 0.000 1.500 10.000 0.000")
    time.sleep(0.5)
    b.send("TX 1 0 506 10")
    time.sleep(0.3)
    b.stop()
    with (b.out / "ns3_tx.csv").open() as f:
        row = next(csv.DictReader(f))
    assert 4.0 < float(row["ego_x"]) < 6.0
    assert float(row["ego_z"]) == pytest.approx(1.5)


@needs_free_machine
def test_stop_writes_every_record(bridge):
    b = bridge()
    b.hello()
    b.stop()
    assert b.process.returncode == 0
    for name in RECORDS:
        assert (b.out / name).exists(), name
    summary = b.summary()
    assert summary["stop_reason"] == "STOP"
    assert summary["lag"]["n_probe"] >= 0
    config = json.loads((b.out / "ns3_config.json").read_text())
    assert config["protocol_version"] == 2
    assert config["ns3_version"] == "3.48"
    assert config["run_id"] == "pytest"
    assert config["wall_us_at_sim_zero"] > 0


@needs_free_machine
def test_sigterm_stops_the_run_and_still_writes_the_records(bridge):
    b = bridge()
    b.hello()
    b.process.send_signal(signal.SIGTERM)
    b.process.wait(timeout=5)
    assert b.summary()["stop_reason"] == "signal"


def run_standalone(out_dir, *args):
    subprocess.run([BINARY, "--mode=standalone", f"--outDir={out_dir}", *args],
                   check=True, capture_output=True)
    return json.loads((out_dir / "ns3_summary.json").read_text())


def test_standalone_sends_at_the_given_rate_in_virtual_time(tmp_path):
    summary = run_standalone(tmp_path, "--duration=12.5", "--txStart=2", "--msgRate=10",
                             "--rsuY=10", "--egoX=20", "--msgBytes=506")
    assert summary["realtime"] is False and summary["lag"] is None
    link = summary["link"]
    assert link["messages_sent"] == 100
    assert link["delivery_ratio"] > 0.9
    assert link["segments_sent"] == 100


def test_standalone_sends_from_every_rsu_and_counts_them_apart(tmp_path):
    summary = run_standalone(tmp_path, "--duration=5.5", "--txStart=2", "--msgRate=10",
                             "--rsuSites=0:10,600:10", "--egoX=20", "--msgBytes=506")
    senders = summary["link"]["senders"]
    assert [s["messages_sent"] for s in senders] == [30, 30]
    assert senders[0]["delivery_ratio"] > 0.9
    assert senders[1]["messages_delivered"] == 0
    with (tmp_path / "ns3_rx.csv").open() as f:
        assert {r["sender"] for r in csv.DictReader(f)} == {"0"}


def test_each_message_waits_a_uniform_jitter_that_counts_in_its_delay(tmp_path):
    summary = run_standalone(tmp_path, "--duration=6.5", "--txStart=1", "--msgRate=10",
                             "--rsuSites=0:10,600:10", "--egoX=20", "--msgBytes=506", "--rsuTxJitterMs=10")
    with (tmp_path / "ns3_tx.csv").open() as f:
        tx = list(csv.DictReader(f))
    jitter = [int(r["jitter_us"]) for r in tx]
    assert all(0 <= j <= 10_000 for j in jitter) and len(set(jitter)) > len(jitter) // 2
    with (tmp_path / "ns3_rx.csv").open() as f:
        rx = {r["msg_id"]: int(r["seg_delay_us"]) for r in csv.DictReader(f) if r["sender"] == "0"}
    sent = {r["msg_id"]: int(r["jitter_us"]) for r in tx if r["sender"] == "0"}
    assert all(0 < rx[m] - sent[m] < 2000 for m in rx)
    assert summary["link"]["senders"][0]["delivery_ratio"] > 0.9


def test_background_along_a_route_sits_in_equal_stretches_within_the_half_width(tmp_path):
    route = tmp_path / "route.csv"
    route.write_text("x,y\n1000,2000\n1400,2000\n1400,2200\n")
    run_standalone(tmp_path, "--duration=1", "--originX=1000", "--originY=2000", "--nBg=6",
                   "--bgLayout=route", f"--bgRouteFile={route}", "--bgRouteHalfWidth=5")
    background = json.loads((tmp_path / "ns3_config.json").read_text())["scenario"]["background"]
    assert len(background) == 6
    along_x = [p for p in background if p[0] < 395]
    along_y = [p for p in background if p[0] >= 395]
    assert sorted(int(p[0] // 100) for p in along_x) == [0, 1, 2, 3]
    assert all(abs(p[1]) <= 5 for p in along_x)
    assert sorted(int((p[1] - 1e-9) // 100) for p in along_y) == [0, 1]
    assert all(abs(p[0] - 400) <= 5 for p in along_y)


def test_background_disk_can_be_centred_on_the_base_station(tmp_path):
    run_standalone(tmp_path, "--tech=nr", "--duration=1", "--bsX=500", "--nBg=5",
                   "--bgAround=bs", "--bgRadius=300")
    background = json.loads((tmp_path / "ns3_config.json").read_text())["scenario"]["background"]
    assert len(background) == 5
    assert all(math.hypot(p[0] - 500, p[1]) <= 300 for p in background)


def run_replay(out_dir, lines, *args):
    replay = out_dir / "replay.txt"
    out_dir.mkdir(parents=True, exist_ok=True)
    replay.write_text("\n".join(lines) + "\n")
    subprocess.run([BINARY, "--mode=replay", f"--outDir={out_dir}", f"--replayFile={replay}", *args],
                   check=True, capture_output=True)
    return json.loads((out_dir / "ns3_summary.json").read_text())


def test_replay_plays_the_tx_and_pos_lines_at_their_times(tmp_path):
    summary = run_replay(tmp_path, [
        "# t TX/POS",
        "1.0 POS ego 0.000 0.000 1.500 10.000 0.000",
        "1.5 TX 1 0 506 10",
        "1.5 TX 1 1 156 0",
        "2.0 POS ego 100.000 0.000 1.500 0.000 0.000",
        "2.5 TX 2 1 506 10",
    ], "--rsuSites=0:10,100:10", "--duration=3")
    assert summary["link"]["messages_sent"] == 3
    with (tmp_path / "ns3_tx.csv").open() as f:
        tx = [(r["msg_id"], r["sender"], int(r["sim_us"]), float(r["ego_x"])) for r in csv.DictReader(f)]
    assert tx == [("1", "0", 1_500_000, pytest.approx(5.0)), ("1", "1", 1_500_000, pytest.approx(5.0)),
                  ("2", "1", 2_500_000, pytest.approx(100.0))]


def test_replay_refuses_a_tx_from_a_sender_that_does_not_exist(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        run_replay(tmp_path, ["1.0 TX 1 2 506 10"], "--rsuSites=0:10,100:10", "--duration=2")


def test_a_config_file_sets_options_and_the_command_line_wins(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"msgBytes": 2956, "msgRate": 5, "originX": 81000.5,
                                  "rsuX": 81010.5, "fading": False, "RngRun": 3}))
    run_standalone(tmp_path, f"--config={config}", "--duration=6.5", "--msgRate=10")
    written = json.loads((tmp_path / "ns3_config.json").read_text())
    assert written["options"]["msgBytes"] == 2956
    assert written["options"]["msgRate"] == 10
    assert written["rng"]["run"] == 3
    assert written["scenario"]["rsus"] == [[10.0, 0.0, 5.0]]
    assert "nakagami" not in written["radio"]


def test_nakagami_m_is_one_at_every_distance_unless_overridden(tmp_path):
    run_standalone(tmp_path / "default", "--duration=3")
    default = json.loads((tmp_path / "default/ns3_config.json").read_text())["radio"]["nakagami"]
    assert (default["m0"], default["m1"], default["m2"]) == (1.0, 1.0, 1.0)
    run_standalone(tmp_path / "ns3", "--duration=3",
                   "--ns3::NakagamiPropagationLossModel::m0=1.5",
                   "--ns3::NakagamiPropagationLossModel::m1=0.75")
    ns3 = json.loads((tmp_path / "ns3/ns3_config.json").read_text())["radio"]["nakagami"]
    assert (ns3["m0"], ns3["m1"], ns3["m2"]) == (1.5, 0.75, 1.0)


@needs_free_machine
@pytest.mark.parametrize("tech", ["nr", "lte"])
def test_a_cell_answers_ready_only_after_every_ue_has_attached(bridge, tech):
    b = bridge(f"--tech={tech}", "--bsY=150", "--nBg=2")
    ready = b.hello()
    b.send("POS ego 0.000 0.000 1.500 0.000 0.000")
    b.send("TX 3 0 2956 80")
    rx = b.expect("RX")
    b.stop()
    summary = b.summary()
    assert ready is not None and ready[2] == tech
    assert summary["ready_sim_us"] == summary["radio"]["attached_sim_us"] > 0
    assert int(ready[1]) >= summary["ready_sim_us"]
    assert rx is not None and (int(rx[1]), int(rx[2])) == (3, 0)
    assert 0 < int(rx[3]) < 20000


@pytest.mark.parametrize("tech", ["nr", "lte"])
def test_standalone_on_a_cell_starts_sending_once_the_ego_has_attached(tmp_path, tech):
    summary = run_standalone(tmp_path, f"--tech={tech}", "--duration=3", "--txStart=0",
                             "--egoX=100")
    with (tmp_path / "ns3_tx.csv").open() as f:
        first_tx_us = int(next(csv.DictReader(f))["sim_us"])
    assert first_tx_us == summary["ready_sim_us"] > 0
    assert summary["link"]["delivery_ratio"] == 1.0


@pytest.mark.parametrize("tech", ["nr", "lte"])
def test_background_ues_receive_the_downlink_load_they_are_given(tmp_path, tech):
    summary = run_standalone(tmp_path, f"--tech={tech}", "--duration=4", "--bsX=150",
                             "--nBg=2", "--bgBytes=1250", "--bgRate=100", "--bgJitterMs=2")
    radio = summary["radio"]
    assert radio["background_offered_mbps"] == pytest.approx(2.0)
    assert radio["background_carried_mbps"] == pytest.approx(2.0, rel=0.05)


def test_nr_records_the_rlc_configuration(tmp_path):
    run_standalone(tmp_path, "--tech=nr", "--duration=1", "--bsX=150")
    radio = json.loads((tmp_path / "ns3_config.json").read_text())["radio"]
    assert radio["pattern"] == "DL|DL|DL|S|UL|"
    assert radio["scheduler"] == "ns3::NrMacSchedulerTdmaRR"
    assert radio["rlc"]["mode"] == "UM"
    assert radio["rlc"]["reordering_timer"] == "+2e+07ns"
    assert (radio["numerology"], radio["bandwidth_hz"]) == (1, 20e6)
    assert (radio["gnb"]["tx_power_dbm"], radio["ue"]["tx_power_dbm"]) == (40.0, 23.0)
    assert radio["ue"]["rlf_detection"] is False


def test_lte_records_band_1_with_rlc_um_and_23_dbm_ues(tmp_path):
    run_standalone(tmp_path, "--tech=lte", "--duration=1", "--bsX=150")
    written = json.loads((tmp_path / "ns3_config.json").read_text())
    radio = written["radio"]
    assert (radio["dl_earfcn"], radio["ul_earfcn"], radio["resource_blocks"]) == (100, 18100, [100, 100])
    assert radio["rlc"]["mode"] == "UM"
    assert radio["ue_tx_power_dbm"] == "23"
    assert radio["enb_tx_power_dbm"] == 40.0
    assert written["scenario"]["bs"] == [150.0, 0.0, 25.0]
