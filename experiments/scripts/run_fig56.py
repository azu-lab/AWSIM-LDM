#!/usr/bin/env python3

import argparse
import csv
import datetime
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

WS_RAGE = pathlib.Path(__file__).resolve().parents[2]
AWSIM_SH = WS_RAGE / "experiments/scripts/awsim.sh"
VENV_PYTHON = WS_RAGE / ".venv/bin/python"

EGO_POSE = {"Position": {"x": 81377.34, "y": 49916.89, "z": 41.23}, "EulerAngles": {"x": 0.0, "y": 0.0, "z": 33.76}}


def awsim_config(max_vehicles: int, seed: int) -> dict:
    return {
        "TimeScale": 1,
        "TimeSourceType": 0,
        "RandomTrafficSeed": seed,
        "MaxVehicleCount": max_vehicles,
        "LogitechG29Settings": {"_devicePath": "/dev/input/event3", "_selfAligningTorqueCoeff": 1.0},
        "EgoVehicleSettings": {"_maxSteerTireAngleInput": 35, "_maxAccelerationInput": 2, "_maxDecelerationInput": 2},
        "EgoPose": EGO_POSE,
    }


def count_cycles_at(send_csv: pathlib.Path, n_vehicles: int) -> int:
    if not send_csv.exists():
        return 0
    seqs = set()
    with send_csv.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                if int(row["cycle_size"]) * int(row["n_objects"]) == n_vehicles:
                    seqs.add(row["seq"])
            except (TypeError, ValueError):
                continue
    return len(seqs)


def stop(process: subprocess.Popen, timeout_s: float = 20.0) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_condition(run_dir: pathlib.Path, method: str, n_vehicles: int, args) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "awsim.json").write_text(json.dumps(awsim_config(n_vehicles, args.seed), indent=2))
    (run_dir / "ldm.json").write_text(json.dumps({
        "Host": "127.0.0.1", "Port": args.port, "Method": method, "SendMode": "every_frame",
        "PeriodSec": 0.1, "DisableVSync": True, "LogDir": str(run_dir),
    }))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    ingest = subprocess.Popen(
        [str(VENV_PYTHON), "-m", "ldm_server.ingest", "--port", str(args.port), "--log-dir", str(run_dir)],
        cwd=WS_RAGE / "ldm_server", env=env, stdout=(run_dir / "ingest.log").open("w"), stderr=subprocess.STDOUT)
    time.sleep(1.0)
    awsim = subprocess.Popen(
        [str(AWSIM_SH), "--json_path", str(run_dir / "awsim.json"), "--ldm_config", str(run_dir / "ldm.json"),
         "-logFile", str(run_dir / "awsim_player.log")],
        stdout=(run_dir / "awsim_stdout.log").open("w"), stderr=subprocess.STDOUT)
    needed = args.warmup + args.cycles
    start = time.monotonic()
    status = "timeout"
    try:
        while time.monotonic() - start < args.timeout:
            time.sleep(2.0)
            if awsim.poll() is not None:
                status = f"awsim exited ({awsim.returncode})"
                break
            if count_cycles_at(run_dir / "awsim_send.csv", n_vehicles) >= needed:
                status = "ok"
                break
    finally:
        stop(awsim)
        time.sleep(2.0)
        stop(ingest)
    result = {"method": method, "vehicles": n_vehicles, "status": status,
              "cycles_at_n": count_cycles_at(run_dir / "awsim_send.csv", n_vehicles),
              "elapsed_s": round(time.monotonic() - start, 1)}
    (run_dir / "result.json").write_text(json.dumps(result))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicles", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    parser.add_argument("--methods", nargs="+", choices=["category", "object"], default=["category", "object"])
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--cycles", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--timeout", type=float, default=300.0, help="time limit for each condition [s]")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    out = args.out or WS_RAGE / "experiments/raw" / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_fig56")
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for method in args.methods:
        for n_vehicles in args.vehicles:
            result = run_condition(out / f"{method}_{n_vehicles:03d}", method, n_vehicles, args)
            print(json.dumps(result), flush=True)
            failed += result["status"] != "ok"
    print(f"output: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
