#!/usr/bin/env python3

import argparse
import csv
import datetime
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time

import psutil

from run_fig56 import awsim_config

WS_RAGE = pathlib.Path(__file__).resolve().parents[2]
AWSIM_SH = WS_RAGE / "experiments/scripts/awsim.sh"
AUTOWARE_SH = WS_RAGE / "experiments/scripts/autoware.sh"
VENV_PYTHON = WS_RAGE / ".venv/bin/python"
VEHICLE_BIN = WS_RAGE / "ros2_ws/install/sim_ldm_vehicle/lib/sim_ldm_vehicle"

LEFTOVER_PATTERN = r"[A]WSIM.x86_64|[c]omponent_container|[l]dm_server.ingest|[r]os2 launch|sim_ldm_vehicle/[r]equest_unit"

CPU_GROUPS = {
    "tracker": "multi_object_tracker_node",
    "prediction": "map_based_prediction",
    "request_unit": "sim_ldm_vehicle/request_unit",
    "eval_recv": "sim_ldm_vehicle/eval_recv",
    "ingest": "ldm_server.ingest",
    "ksqldb": "KsqlServerMain",
    "kafka": "kafka.Kafka ",
    "ns3": "sim-ldm-link",
    "rosbag": "ros2 bag record",
}
SESSION_GROUPS = ["awsim", "autoware"]


def start(cmd: list[str], log: pathlib.Path, **kwargs) -> subprocess.Popen:
    return subprocess.Popen([str(c) for c in cmd], stdout=log.open("w"), stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True, **kwargs)


def stop(process: subprocess.Popen, sig: int = signal.SIGINT, timeout_s: float = 30.0) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        pass
    deadline = time.monotonic() + timeout_s
    while session_alive(process.pid) and time.monotonic() < deadline:
        time.sleep(0.5)
    if session_alive(process.pid):
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def session_alive(sid: int) -> bool:
    for p in psutil.process_iter(["pid"]):
        try:
            if os.getsid(p.pid) == sid and p.status() != psutil.STATUS_ZOMBIE:
                return True
        except (ProcessLookupError, psutil.Error):
            continue
    return False


def leftovers() -> str:
    result = subprocess.run(["pgrep", "-fa", LEFTOVER_PATTERN], capture_output=True, text=True)
    return result.stdout.strip()


def wait_for_line(log: pathlib.Path, pattern: str, timeout_s: float, process: subprocess.Popen) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        if log.exists() and re.search(pattern, log.read_text(errors="replace")):
            return True
        time.sleep(0.5)
    return False


def wait_autoware_loaded(log: pathlib.Path, process: subprocess.Popen, quiet_s: float, timeout_s: float) -> float | None:
    started = time.monotonic()
    count, last_change = 0, started
    while time.monotonic() - started < timeout_s:
        if process.poll() is not None:
            return None
        now_count = log.read_text(errors="replace").count("Loaded node") if log.exists() else 0
        if now_count != count:
            count, last_change = now_count, time.monotonic()
        elif count > 0 and time.monotonic() - last_change >= quiet_s:
            return round(last_change - started, 1)
        time.sleep(1.0)
    return None


LOCALIZATION_INITIALIZED = 3


def count_rows_at(path: pathlib.Path, n_vehicles: int, time_column: str = "", since_us: int = 0) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                count += int(row["n_objects"]) == n_vehicles and (not time_column or int(row[time_column]) >= since_us)
            except (TypeError, ValueError):
                continue
    return count


def localization_initialized_us(path: pathlib.Path) -> int | None:
    if not path.exists():
        return None
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                if int(row["localization_state"]) == LOCALIZATION_INITIALIZED:
                    return int(row["t_recv_us"])
            except (TypeError, ValueError):
                continue
    return None


class CpuSampler(threading.Thread):

    def __init__(self, path: pathlib.Path, sessions: dict):
        super().__init__(daemon=True)
        self._path = path
        self._sessions = sessions
        self._stopped = threading.Event()
        self._procs: dict[int, psutil.Process] = {}

    def run(self) -> None:
        columns = ["t_wall_us", "total", *SESSION_GROUPS, *CPU_GROUPS]
        with self._path.open("w", newline="", buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            psutil.cpu_percent()
            while not self._stopped.wait(1.0):
                usage = dict.fromkeys(columns[2:], 0.0)
                for p in psutil.process_iter(["pid", "cmdline"]):
                    proc = self._procs.setdefault(p.pid, p)
                    try:
                        percent = proc.cpu_percent()
                        cmdline = " ".join(p.info.get("cmdline") or [])
                        sid = os.getsid(p.pid)
                    except (ProcessLookupError, PermissionError, psutil.Error):
                        continue
                    for name, session in self._sessions.items():
                        if sid == session:
                            usage[name] += percent
                    for name, needle in CPU_GROUPS.items():
                        if needle in cmdline:
                            usage[name] += percent
                total = psutil.cpu_percent() * psutil.cpu_count()
                writer.writerow([time.time_ns() // 1000, round(total, 1), *(round(usage[c], 1) for c in columns[2:])])

    def stop(self) -> None:
        self._stopped.set()
        self.join(timeout=5.0)


def run_condition(run_dir: pathlib.Path, n_vehicles: int, args) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "awsim.json").write_text(json.dumps(awsim_config(n_vehicles, args.seed), indent=2))
    (run_dir / "ldm.json").write_text(json.dumps({
        "Host": "127.0.0.1", "Port": args.port, "Method": "category", "SendMode": "every_frame",
        "PeriodSec": 0.1, "DisableVSync": True, "LogDir": str(run_dir),
    }))
    result = {"vehicles": n_vehicles, "status": "ok"}
    timeline = {}
    t0 = time.monotonic()

    def mark(name: str) -> None:
        timeline[name] = round(time.monotonic() - t0, 1)

    sessions = {}
    sampler = CpuSampler(run_dir / "cpu.csv", sessions)
    sampler.start()
    gpu = start(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv", "-lms", "1000"],
                run_dir / "gpu.csv")
    ingest_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    processes = {}
    try:
        processes["ingest"] = start([VENV_PYTHON, "-m", "ldm_server.ingest", "--port", args.port, "--log-dir", run_dir],
                                    run_dir / "ingest.log", cwd=WS_RAGE / "ldm_server", env=ingest_env)
        ros_args = ["--ros-args", "-p", f"log_dir:={run_dir}"]
        processes["eval_recv"] = start([VEHICLE_BIN / "eval_recv", *ros_args], run_dir / "eval_recv.log")
        processes["autoware_monitor"] = start([VEHICLE_BIN / "autoware_monitor", *ros_args],
                                              run_dir / "autoware_monitor.log")
        processes["request_unit"] = start([VEHICLE_BIN / "request_unit", *ros_args], run_dir / "request_unit.log")
        if not wait_for_line(run_dir / "request_unit.log", "push query started", 30.0, processes["request_unit"]):
            result["status"] = "push query did not start"
            return result
        mark("push_query_started")

        processes["autoware"] = start([AUTOWARE_SH, "use_object_recognition_detection:=false"], run_dir / "autoware.log")
        sessions["autoware"] = processes["autoware"].pid
        loaded = wait_autoware_loaded(run_dir / "autoware.log", processes["autoware"], args.autoware_quiet,
                                      args.autoware_timeout)
        if loaded is None:
            result["status"] = "autoware did not finish loading"
            return result
        mark("autoware_loaded")

        processes["awsim"] = start([AWSIM_SH, "--json_path", run_dir / "awsim.json", "--ldm_config", run_dir / "ldm.json",
                                    "-logFile", run_dir / "awsim_player.log"], run_dir / "awsim_stdout.log")
        sessions["awsim"] = processes["awsim"].pid
        mark("awsim_started")
        needed = args.warmup + args.cycles
        result["status"] = "timeout"
        awsim_start = time.monotonic()
        while time.monotonic() - awsim_start < args.timeout:
            time.sleep(2.0)
            dead = [name for name, p in processes.items() if p.poll() is not None]
            if dead:
                result["status"] = f"exited: {','.join(dead)}"
                break
            initialized_us = localization_initialized_us(run_dir / "autoware_state.csv")
            if initialized_us is None:
                continue
            if "localization_initialized" not in timeline:
                mark("localization_initialized")
            if (count_rows_at(run_dir / "awsim_send.csv", n_vehicles, "t_extract_start_us", initialized_us)
                    >= needed + args.margin
                    and count_rows_at(run_dir / "eval_recv.csv", n_vehicles, "t_eval_recv_us", initialized_us) >= needed):
                result["status"] = "ok"
                break
        mark("done")
    finally:
        for name in ["awsim", "request_unit", "eval_recv", "autoware_monitor", "ingest"]:
            if name in processes:
                stop(processes[name], signal.SIGTERM if name == "awsim" else signal.SIGINT)
                if name == "awsim":
                    time.sleep(2.0)
        if "autoware" in processes:
            stop(processes["autoware"], signal.SIGINT, timeout_s=40.0)
        stop(gpu, signal.SIGTERM)
        sampler.stop()
        mark("stopped")
        result.update({
            "awsim_cycles_at_n": count_rows_at(run_dir / "awsim_send.csv", n_vehicles),
            "eval_rows_at_n": count_rows_at(run_dir / "eval_recv.csv", n_vehicles),
            "localization_initialized_us": localization_initialized_us(run_dir / "autoware_state.csv"),
            "timeline_s": timeline,
        })
        (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def git_head(path: pathlib.Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicles", type=int, nargs="+", default=[10, 20, 40, 60, 80, 100, 120, 140, 160])
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--cycles", type=int, default=1000)
    parser.add_argument("--margin", type=int, default=20, help="cycles added to the number of sent cycles to wait for cycles still in flight")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--timeout", type=float, default=300.0, help="time limit for each condition after starting AWSIM [s]")
    parser.add_argument("--autoware-quiet", type=float, default=10.0,
                        help="regard Autoware as started when no composable node has been loaded for this many seconds")
    parser.add_argument("--autoware-timeout", type=float, default=180.0)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if os.environ.get("ROS_DOMAIN_ID") != "117" or not VEHICLE_BIN.exists():
        print("source env.sh first (ROS_DOMAIN_ID=117) and build ros2_ws", file=sys.stderr)
        return 2
    found = leftovers()
    if found:
        print(f"other processes are running; stop them first:\n{found}", file=sys.stderr)
        return 2

    out = args.out or WS_RAGE / "experiments/raw" / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_fig89")
    out.mkdir(parents=True, exist_ok=True)
    (out / "conditions.json").write_text(json.dumps({
        "vehicles": args.vehicles, "warmup": args.warmup, "cycles": args.cycles, "seed": args.seed,
        "ws_rage": git_head(WS_RAGE), "awsim": git_head(WS_RAGE / "AWSIM_v2"),
        "autoware_args": ["use_object_recognition_detection:=false"],
        "manager": {"Method": "category", "SendMode": "every_frame", "DisableVSync": True},
    }, indent=2))
    failed = 0
    for n_vehicles in args.vehicles:
        result = run_condition(out / f"vehicles_{n_vehicles:03d}", n_vehicles, args)
        print(json.dumps(result), flush=True)
        failed += result["status"] != "ok"
        deadline = time.monotonic() + 60.0
        while leftovers() and time.monotonic() < deadline:
            time.sleep(2.0)
        if leftovers():
            print(f"processes left after vehicles={n_vehicles}; abort:\n{leftovers()}", file=sys.stderr)
            return 1
    print(f"output: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
