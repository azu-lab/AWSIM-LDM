#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
import types

import drive_run
import eval_checks
import eval_table
from eval_table import Condition, Table

WS_RAGE = pathlib.Path(__file__).resolve().parents[2]
LOCK = WS_RAGE / "experiments/LOCK"
CONFLUENT_SH = WS_RAGE / "ldm_server/scripts/confluent.sh"
NS3_BIN = WS_RAGE / "ns-3/ns-3.48/build/scratch/sim-ldm-link/ns3.48-sim-ldm-link-optimized"
AWSIM_BUILD = WS_RAGE / "AWSIM_v2/Build/SimLdm/AWSIM.x86_64"
MERGER_BIN = WS_RAGE / "ros2_ws/install/sim_ldm_fusion/lib/sim_ldm_fusion/v2x_object_merger"
LEFTOVER_EXTRA = r"|[s]im-ldm-link|sim_ldm_vehicle/[e]val_recv|sim_ldm_vehicle/[a]utoware_monitor|sim_ldm_fusion/[v]2x_object_merger"
LOCALIZATION_INITIALIZED = 3

RUN_DEFAULTS = {
    "port": 5000, "trigger_time": None, "ldm_range": None, "localization_timeout": 300.0, "engage_attempts": 10,
    "drive_timeout": 240.0, "stationary_speed": 0.05, "stuck_inside_s": 30.0, "stuck_outside_s": 90.0,
    "autoware_quiet": 10.0, "autoware_timeout": 180.0, "ready_timeout_s": 60.0,
    "measure_cycles": 1200, "measure_margin": 20, "load_timeout": 420.0,
    "measure_wall_s": None, "ns3_cpus": None, "other_cpus": None, "bag_extra_regex": None, "pedestrians": True,
    "send_mode": "fixed_period",
}
AUTOWARE_CONFIGS = [
    WS_RAGE / "autoware/src/launcher/autoware_launch/autoware_launch/config/localization/ndt_scan_matcher/"
              "ndt_scan_matcher.param.yaml",
    WS_RAGE / "autoware/src/launcher/autoware_launch/autoware_launch/config/system/diagnostics/localization.yaml",
]


class LockLost(Exception):
    pass


class RunFailed(Exception):
    pass


def git_state(path: pathlib.Path) -> dict:
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True)
    return {"head": head.stdout.strip(), "dirty_files": len(dirty.stdout.splitlines())}


def file_state(path: pathlib.Path, digest: bool = True) -> dict:
    if not path.exists():
        return {"exists": False}
    state = {"mtime": datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
             "bytes": path.stat().st_size}
    if digest:
        state["sha256_12"] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return state


def versions() -> dict:
    return {
        "ws_rage": git_state(WS_RAGE), "awsim": git_state(WS_RAGE / "AWSIM_v2"),
        "awsim_build": file_state(AWSIM_BUILD, digest=False), "ns3_bin": file_state(NS3_BIN),
        "autoware_patches": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
                             for p in sorted((WS_RAGE / "patches").glob("*.patch"))},
        "autoware_configs": {p.name: file_state(p) for p in AUTOWARE_CONFIGS},
    }


def parse_cpus(spec: str) -> set[int]:
    cpus = set()
    for part in str(spec).split(","):
        first, _, last = part.strip().partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def apply_other_cpus(run_args: dict) -> None:
    spec = run_args.get("other_cpus")
    os.sched_setaffinity(0, parse_cpus(spec) if spec else set(range(os.cpu_count())))


def check_lock(request: str) -> None:
    if not LOCK.exists() or LOCK.read_text().splitlines()[:1] != [request]:
        raise LockLost(f"{LOCK} is missing or not ours (expected first line {request!r})")


def reset_ldm(log: pathlib.Path, env: dict) -> float:
    begin = time.monotonic()
    with log.open("w") as f:
        for cmd, cwd in ([[CONFLUENT_SH, "reset"], WS_RAGE], [[CONFLUENT_SH, "start"], WS_RAGE],
                         [[WS_RAGE / ".venv/bin/python", "-m", "ldm_server.ksql_setup"], WS_RAGE / "ldm_server"]):
            f.write(f"$ {' '.join(map(str, cmd))}\n")
            f.flush()
            step = time.monotonic()
            done = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                  timeout=600)
            f.write(f"# {time.monotonic() - step:.1f} s\n")
            if done.returncode != 0:
                raise RunFailed(f"ldm reset failed: {' '.join(map(str, cmd))} -> {done.returncode}")
    return round(time.monotonic() - begin, 1)


def rows_at(path: pathlib.Path, n: int) -> list[float]:
    times = []
    if not path.exists():
        return times
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                if int(row["n_objects"]) == n:
                    times.append(int(row["t_extract_start_us"]) * 1e-6)
            except (TypeError, ValueError):
                continue
    return times


NS3_BG_ROUTE = "ns3_bg_route.csv"


def drive_sites(scenario: dict) -> dict | None:
    sites = scenario.get("radio_sites")
    if not sites:
        return sites
    sites = dict(sites)
    ranges = {r["Name"]: r for r in scenario["resolved"]["ldm_ranges"]}
    if "rsus" in sites:
        sites["rsus"] = [{**rsu, "ldm_range": ranges[rsu["name"]]} for rsu in sites["rsus"]]
    ego = scenario["resolved"]["ego"]
    route, s = [], 0.0
    for i, point in enumerate(ego["path"]):
        s += math.dist(ego["path"][i - 1][:2], point[:2]) if i else 0.0
        if ego["initial_s_m"] - 1e-6 <= s <= ego["goal_s_m"] + 1e-6:
            route.append(point[:2])
    sites["route"] = route
    return sites


def site_of(ns3: dict, sites: dict) -> dict | list:
    return sites[ns3.get("site", "rsu" if ns3.get("tech", "wifi") == "wifi" else "bs_150")]


def ns3_command(run_dir: pathlib.Path, ns3: dict, sites: dict, origin: dict, rng_run: int) -> list[str]:
    ns3 = dict(ns3)
    site = site_of(ns3, sites)
    ns3.pop("site", None)
    tech = ns3.pop("tech", "wifi")
    prefix = "rsu" if tech == "wifi" else "bs"
    cmd = [NS3_BIN, "--mode=bridge", f"--tech={tech}", f"--outDir={run_dir}", f"--runId={run_dir.parent.name}_{run_dir.name}",
           f"--originX={origin['x']}", f"--originY={origin['y']}"]
    if isinstance(site, list):
        if tech != "wifi" or len({s["height_m"] for s in site}) != 1:
            raise ValueError("a list of sites needs tech wifi and one RSU height")
        cmd += ["--rsuSites=" + ",".join(f"{s['x']}:{s['y']}" for s in site), f"--rsuHeight={site[0]['height_m']}"]
    else:
        cmd += [f"--{prefix}X={site['x']}", f"--{prefix}Y={site['y']}", f"--{prefix}Height={site['height_m']}"]
    if ns3.get("bgLayout") == "route":
        cmd.append(f"--bgRouteFile={run_dir / NS3_BG_ROUTE}")
    ns3.setdefault("RngRun", rng_run)
    for key, value in ns3.items():
        cmd.append(f"--{key}={str(value).lower() if isinstance(value, bool) else value}")
    return [str(c) for c in cmd]


PERCEPTION_KINDS = ("drive", "scenario")


def perception_of(cond: Condition) -> str:
    return cond.params.get("perception", "v2x") if cond.kind in PERCEPTION_KINDS else "v2x"


def lidar_model_of(cond: Condition) -> str | None:
    return cond.params.get("lidar_model") if cond.kind in PERCEPTION_KINDS else None


def eval_recv_args(run_dir: pathlib.Path, cond: Condition) -> list[str]:
    args = ["--ros-args", "-p", f"log_dir:={run_dir}"]
    if cond.kind == "scenario" and perception_of(cond) != "v2x":
        perception = perception_of(cond)
        args += ["-p", f"topic:={drive_run.request_unit_topic(perception, '')}",
                 "-p", f"message_type:={drive_run.request_unit_output_type(perception)}"]
    return args


def merger_args(run_dir: pathlib.Path) -> list[str]:
    return [str(MERGER_BIN), "--ros-args", "-p", "use_sim_time:=true", "-p", f"log_dir:={run_dir}"]


def request_unit_args(run_dir: pathlib.Path, cond: Condition, origin: dict | None, detection_topic: str,
                      categories: str = "vehicle", sites: dict | None = None) -> list[str]:
    perception = perception_of(cond)
    params = {"log_dir": run_dir, "output_topic": drive_run.request_unit_topic(perception, detection_topic),
              "link_mode": cond.link_mode, "categories": categories}
    if drive_run.request_unit_output_type(perception) != "detected":
        params["output_type"] = drive_run.request_unit_output_type(perception)
    if cond.link_mode != "direct":
        params["delay_ms"] = cond.delay_ms
        params.update(cond.params.get("request_unit", {}))
    if cond.link_mode == "ns3":
        params.update({"origin_x": origin["x"], "origin_y": origin["y"],
                       "ready_timeout_s": cond.params.get("run", {}).get("ready_timeout_s",
                                                                          RUN_DEFAULTS["ready_timeout_s"])})
        site = site_of(cond.params["ns3"], sites) if sites else None
        if isinstance(site, list):
            params["rsu_ranges"] = ",".join(f"{s['ldm_range']['CenterX']}:{s['ldm_range']['CenterY']}:"
                                            f"{s['ldm_range']['RadiusM']}" for s in site)
    args = ["--ros-args"]
    for key, value in params.items():
        args += ["-p", f"{key}:={value}"]
    return args


class Runner:

    def __init__(self, table: Table, out: pathlib.Path, run_versions: dict):
        import rclpy

        import run_fig89
        import run_scenario
        from run_fig10 import BAG_TOPICS_REGEX, DETECTION_TOPIC, LEFTOVER_PATTERN_FIG10

        self.rclpy = rclpy
        self.fig89 = run_fig89
        self.scenario = run_scenario
        self.bag_regex = BAG_TOPICS_REGEX
        self.detection_topic = DETECTION_TOPIC
        self.leftover_pattern = LEFTOVER_PATTERN_FIG10 + LEFTOVER_EXTRA
        self.table = table
        self.out = out
        self.versions = run_versions
        self.env_no_pythonpath = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self.summaries: list[dict] = []
        self.sweep_records: dict = {}

    def leftovers(self) -> str:
        return subprocess.run(["pgrep", "-fa", self.leftover_pattern], capture_output=True, text=True).stdout.strip()

    def wait_no_leftovers(self, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while self.leftovers() and time.monotonic() < deadline:
            time.sleep(2.0)
        if self.leftovers():
            raise RuntimeError(f"processes left; abort:\n{self.leftovers()}")

    def __call__(self, cond: Condition, repeat: int, attempt: int) -> dict:
        run_dir = self.out / cond.run_name(repeat, attempt)
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            print(f"[resume] {cond.run_name(repeat, attempt)}: valid={summary['valid']}", flush=True)
            self.record(summary)
            return summary
        if run_dir.exists():
            run_dir.rename(run_dir.with_name(run_dir.name + "_interrupted_" + datetime.datetime.now().strftime("%H%M%S")))
        run_dir.mkdir(parents=True)
        rng_run = int(cond.params.get("ns3", {}).get("RngRun", repeat + 1))
        apply_other_cpus({**RUN_DEFAULTS, **cond.params.get("run", {})})
        check_lock(self.table.request)
        self.wait_no_leftovers()
        began = datetime.datetime.now()
        t0 = time.monotonic()
        run = {"scenario": self.run_scenario, "load": self.run_load, "drive": self.run_drive}[cond.kind]
        result = run(run_dir, cond, rng_run)
        run_s = round(time.monotonic() - t0, 1)
        (run_dir / "result.json").write_text(json.dumps(result, indent=2))
        assessed = assess(run_dir, cond.kind, result, self.table)
        verdict = assessed.get("verdict") or {}
        summary = {
            "table": self.table.name, "evaluation": self.table.evaluation, "kind": cond.kind,
            "group": cond.group, "condition": cond.id, "delay_ms": cond.delay_ms, "link_mode": cond.link_mode,
            "params": cond.params, "repeat": repeat, "attempt": attempt, "rng_run": rng_run,
            "valid": not assessed["invalid_reasons"], "invalid_reasons": assessed["invalid_reasons"],
            "unacceptable": verdict.get("unacceptable"), "verdict": verdict,
            "status": result.get("status"), "started": began.isoformat(timespec="seconds"),
            "durations_s": {"ldm_reset": result.get("ldm_reset_s"), "run_total": run_s},
            "timeline_s": result.get("timeline_s"), "metrics": assessed["metrics"],
            "analysis_error": assessed.get("analysis_error"), "versions": self.versions,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        check_lock(self.table.request)
        self.record(summary)
        print(f"{cond.run_name(repeat, attempt)}: status={summary['status']} valid={summary['valid']} "
              f"reasons={summary['invalid_reasons']} unacceptable={summary['unacceptable']} ({run_s} s)", flush=True)
        return summary

    def start_common(self, run_dir: pathlib.Path, cond: Condition, rng_run: int, processes: dict, result: dict,
                     mark, sites: dict | None, origin: dict | None, extra_nodes: list[str],
                     categories: str = "vehicle") -> None:
        start, wait_for_line = self.fig89.start, self.fig89.wait_for_line
        if cond.params.get("ldm_reset", True):
            result["ldm_reset_s"] = reset_ldm(run_dir / "ldm_reset.log", self.env_no_pythonpath)
            mark("ldm_reset")
        processes["ingest"] = start([self.fig89.VENV_PYTHON, "-m", "ldm_server.ingest", "--port",
                                     cond.params.get("run", {}).get("port", 5000), "--log-dir", run_dir],
                                    run_dir / "ingest.log", cwd=WS_RAGE / "ldm_server", env=self.env_no_pythonpath)
        for node in extra_nodes:
            args = eval_recv_args(run_dir, cond) if node == "eval_recv" else ["--ros-args", "-p", f"log_dir:={run_dir}"]
            processes[node] = start([self.fig89.VEHICLE_BIN / node, *args], run_dir / f"{node}.log")
        if perception_of(cond) == "fused":
            processes["merger"] = start(merger_args(run_dir), run_dir / "merger.log")
        processes["request_unit"] = start([self.fig89.VEHICLE_BIN / "request_unit",
                                           *request_unit_args(run_dir, cond, origin, self.detection_topic,
                                                              categories, sites)],
                                          run_dir / "request_unit.log")
        if cond.link_mode == "ns3":
            cmd = ns3_command(run_dir, cond.params["ns3"], sites, origin, rng_run)
            if cond.params["ns3"].get("bgLayout") == "route":
                with (run_dir / NS3_BG_ROUTE).open("w") as f:
                    f.write("x,y\n" + "".join(f"{x:.3f},{y:.3f}\n" for x, y in sites["route"]))
            ns3_cpus = cond.params.get("run", {}).get("ns3_cpus")
            if ns3_cpus:
                cmd = ["taskset", "-c", str(ns3_cpus), *cmd]
            (run_dir / "ns3_command.txt").write_text(" ".join(cmd) + "\n")
            processes["ns3"] = start(cmd, run_dir / "ns3.log")
        timeout = cond.params.get("run", {}).get("ready_timeout_s", RUN_DEFAULTS["ready_timeout_s"]) + 30.0
        if not wait_for_line(run_dir / "request_unit.log", "push query started", timeout, processes["request_unit"]):
            if "ns3" in processes and processes["ns3"].poll() is not None:
                raise RunFailed(f"error: ns-3 exited ({processes['ns3'].returncode}) before READY")
            raise RunFailed("push query did not start")
        mark("push_query_started")

    def stop_all(self, processes: dict, cond: Condition, order_before_ns3: list[str]) -> None:
        stop = self.fig89.stop
        if "bag" in processes:
            stop(processes["bag"], signal.SIGINT)
        if "awsim" in processes:
            stop(processes["awsim"], signal.SIGTERM)
            time.sleep(cond.delay_ms / 1000.0 + 1.0)
        for name in order_before_ns3:
            if name in processes:
                stop(processes[name], signal.SIGINT)
        if "ns3" in processes:
            try:
                processes["ns3"].wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                stop(processes["ns3"], signal.SIGINT)
        for name in ("eval_recv", "autoware_monitor", "merger", "ingest"):
            if name in processes:
                stop(processes[name], signal.SIGINT)
        if "autoware" in processes:
            stop(processes["autoware"], signal.SIGINT, timeout_s=40.0)

    def start_autoware_awsim(self, run_dir: pathlib.Path, cond: Condition, processes: dict, sessions: dict, mark,
                             awsim: dict, ldm: dict) -> None:
        start = self.fig89.start
        run_args = {**RUN_DEFAULTS, **cond.params.get("run", {})}
        if cond.params.get("rosbag", cond.kind == "scenario"):
            regex = self.bag_regex + (f"|{run_args['bag_extra_regex']}" if run_args["bag_extra_regex"] else "")
            processes["bag"] = start(["ros2", "bag", "record", "-s", "mcap", "-o", run_dir / "bag", "-e", regex],
                                     run_dir / "bag.log")
        processes["autoware"] = start([self.fig89.AUTOWARE_SH,
                                       *drive_run.autoware_args(perception_of(cond), lidar_model_of(cond)),
                                       "rviz:=false"], run_dir / "autoware.log")
        sessions["autoware"] = processes["autoware"].pid
        if self.fig89.wait_autoware_loaded(run_dir / "autoware.log", processes["autoware"], run_args["autoware_quiet"],
                                           run_args["autoware_timeout"]) is None:
            raise RunFailed("autoware did not finish loading")
        mark("autoware_loaded")
        (run_dir / "awsim.json").write_text(json.dumps(awsim, indent=2))
        (run_dir / "ldm.json").write_text(json.dumps(ldm, indent=2))
        processes["awsim"] = start([self.fig89.AWSIM_SH, "--json_path", run_dir / "awsim.json", "--ldm_config",
                                    run_dir / "ldm.json", "-logFile", run_dir / "awsim_player.log"],
                                   run_dir / "awsim_stdout.log")
        sessions["awsim"] = processes["awsim"].pid
        mark("awsim_started")

    def run_scenario(self, run_dir: pathlib.Path, cond: Condition, rng_run: int) -> dict:
        scenario_path = WS_RAGE / cond.params["scenario"]
        scenario = json.loads(scenario_path.read_text())
        run_args = types.SimpleNamespace(**{**RUN_DEFAULTS, **cond.params.get("run", {})})
        awsim, ldm, plan = self.scenario.scenario_settings(scenario, run_args)
        ldm["LogDir"] = str(run_dir)
        (run_dir / "scenario.json").write_text(json.dumps(scenario, indent=2, ensure_ascii=False))
        result = {"scenario": scenario["name"], "perception": perception_of(cond), "lidar_model": lidar_model_of(cond),
                  "link_mode": cond.link_mode, "delay_ms": cond.delay_ms,
                  "trigger_time_s": ldm["ScenarioActors"][0]["TriggerTimeSec"] if ldm["ScenarioActors"] else None,
                  "ldm_range_m": ldm["LdmRange"]["RadiusM"], "status": "error"}
        return self._run(run_dir, cond, rng_run, result, scenario.get("radio_sites"),
                         scenario["spec"]["intersection_center"], awsim, ldm,
                         lambda driver, mark: self.scenario.drive(driver, plan, run_args, mark, run_dir / "autoware.log"),
                         extra_nodes=["eval_recv"], plan=plan)

    def run_drive(self, run_dir: pathlib.Path, cond: Condition, rng_run: int) -> dict:
        scenario = json.loads((WS_RAGE / cond.params["scenario"]).read_text())
        n = int(cond.params["vehicles"])
        seeds = cond.params.get("awsim_seed", scenario["awsim"]["seed"])
        seed = seeds[rng_run - 1] if isinstance(seeds, list) else seeds
        run_args = types.SimpleNamespace(**{**RUN_DEFAULTS, **drive_run.DRIVE_RUN_DEFAULTS, **cond.params.get("run", {})})
        awsim, ldm, plan = drive_run.drive_settings(scenario, run_args, n, seed)
        ldm["LogDir"] = str(run_dir)
        (run_dir / "scenario.json").write_text(json.dumps(scenario, indent=2, ensure_ascii=False))
        result = {"scenario": scenario["name"], "perception": perception_of(cond), "lidar_model": lidar_model_of(cond),
                  "vehicles": n, "awsim_seed": seed, "link_mode": cond.link_mode, "delay_ms": cond.delay_ms,
                  "ldm_ranges": ldm["LdmRange"]["Circles"], "status": "error"}
        result = self._run(run_dir, cond, rng_run, result, drive_sites(scenario), scenario["resolved"]["origin"],
                           awsim, ldm,
                           lambda driver, mark: drive_run.drive(driver, plan, run_args, mark, run_dir / "autoware.log"),
                           extra_nodes=["eval_recv"], plan=plan)
        result["arrived_at_sim_s"] = plan.get("arrived_at_sim_s")
        return result

    def run_load(self, run_dir: pathlib.Path, cond: Condition, rng_run: int) -> dict:
        from run_fig56 import awsim_config

        sites_scenario = json.loads((WS_RAGE / cond.params["sites_from"]).read_text())
        n = int(cond.params["vehicles"])
        seeds = cond.params.get("awsim_seed", 33)
        seed = seeds[rng_run - 1] if isinstance(seeds, list) else seeds
        run_args = {**RUN_DEFAULTS, **cond.params.get("run", {})}
        awsim = awsim_config(n, seed)
        ldm = {"Host": "127.0.0.1", "Port": run_args["port"], "Method": "category", "SendMode": run_args["send_mode"],
               "PeriodSec": 0.1, "DisableVSync": True, "LogDir": str(run_dir)}
        result = {"vehicles": n, "awsim_seed": seed, "link_mode": cond.link_mode, "delay_ms": cond.delay_ms,
                  "status": "error"}
        return self._run(run_dir, cond, rng_run, result, sites_scenario.get("radio_sites"),
                         sites_scenario["spec"]["intersection_center"], awsim, ldm,
                         lambda driver, mark: self.measure_load(driver, run_dir, n, run_args, result, mark),
                         extra_nodes=["eval_recv", "autoware_monitor"])

    def measure_load(self, driver, run_dir: pathlib.Path, n: int, run_args: dict, result: dict, mark) -> str:
        needed = run_args["measure_cycles"] + run_args["measure_margin"]
        wall_cap = run_args.get("measure_wall_s")
        begin = time.monotonic()
        init_wall = None
        last_check = 0.0
        while time.monotonic() - begin < run_args["load_timeout"]:
            self.rclpy.spin_once(driver, timeout_sec=0.1)
            driver.log_ego()
            if init_wall is None and driver.localization_state is not None \
                    and driver.localization_state.state == LOCALIZATION_INITIALIZED:
                init_wall = time.time()
                mark("localization_initialized")
            if init_wall is None or time.monotonic() - last_check < 2.0:
                continue
            last_check = time.monotonic()
            times = rows_at(run_dir / "awsim_send.csv", n)
            if not times:
                continue
            start = max(init_wall, times[0])
            after = [t for t in times if t >= start]
            capped = wall_cap is not None and time.time() >= start + wall_cap + 2.0
            if len(after) >= needed or (capped and after):
                end = after[run_args["measure_cycles"] - 1] if len(after) >= needed else None
                if wall_cap is not None:
                    within = [t for t in after if t <= start + wall_cap]
                    if within and (end is None or within[-1] < end):
                        end = within[-1]
                result["measure_from_wall_s"] = start
                result["measure_to_wall_s"] = end
                result["measure_cycles_done"] = len([t for t in after if t <= end])
                result["n_reached_wall_s"] = times[0]
                result["localization_initialized_wall_s"] = init_wall
                mark("measured")
                return "measured"
        return "error: load timeout" if init_wall else "error: localization initialized timed out"

    def _run(self, run_dir, cond, rng_run, result, sites, origin, awsim, ldm, body, extra_nodes, plan=None) -> dict:
        timeline = {}
        t0 = time.monotonic()

        def mark(name: str) -> None:
            timeline[name] = round(time.monotonic() - t0, 1)

        if cond.link_mode == "ns3" and not sites:
            raise ValueError(f"{cond.id}: ns3 needs radio_sites in the scenario JSON")
        sessions = {}
        sampler = self.fig89.CpuSampler(run_dir / "cpu.csv", sessions)
        sampler.start()
        gpu = self.fig89.start(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.encoder,memory.used",
                                "--format=csv,nounits", "-lms", "1000"], run_dir / "gpu.csv")
        processes = {}
        driver = None
        try:
            self.start_common(run_dir, cond, rng_run, processes, result, mark, sites, origin, extra_nodes,
                              self.scenario.request_unit_categories(ldm))
            self.start_autoware_awsim(run_dir, cond, processes, sessions, mark, awsim, ldm)
            driver = self.scenario.ScenarioDriver(run_dir)
            result["status"] = body(driver, mark)
            died = self.scenario.died_components(run_dir / "autoware.log")
            if died:
                result["status"] = f"error: autoware component died: {' '.join(died)}"
            if plan is not None:
                result["engaged_at_sim_s"] = plan.get("engaged_at_sim_s")
            mark("drive_end")
            dead = [name for name, p in processes.items() if p.poll() is not None]
            if dead:
                result["exited_early"] = dead
                if "ns3" in dead or "awsim" in dead or "request_unit" in dead or "merger" in dead:
                    result["status"] = f"error: exited early: {','.join(dead)}"
        except self.scenario.AutowareDied as exc:
            result["status"] = f"error: autoware component died: {' '.join(exc.args[0])}"
        except RunFailed as exc:
            result["status"] = str(exc) if str(exc).startswith("error") else f"error: {exc}"
        except (TimeoutError, RuntimeError) as exc:
            result["status"] = f"error: {exc}"
        finally:
            self.stop_all(processes, cond, ["request_unit"])
            if driver is not None:
                driver.close()
                driver.destroy_node()
            sampler.stop()
            self.fig89.stop(gpu, signal.SIGTERM)
            mark("stopped")
            result["timeline_s"] = timeline
            result["ns3_returncode"] = processes["ns3"].returncode if "ns3" in processes else None
        return result

    def record(self, summary: dict) -> None:
        self.summaries = [s for s in self.summaries
                          if (s["condition"], s["repeat"], s["attempt"]) != (summary["condition"], summary["repeat"],
                                                                             summary["attempt"])]
        self.summaries.append(summary)
        write_tables(self.out, self.summaries, self.sweep_records)


RUN_COLUMNS = ["run", "group", "condition", "delay_ms", "link_mode", "repeat", "attempt", "rng_run", "status", "valid",
               "invalid_reasons", "unacceptable", "collision", "aeb_max_level", "pet", "first_reaction_s",
               "t_first_final", "aoi_median_ms", "ratio_min5s", "ns3_lag_max_ms", "ns3_lag_over_1ms", "loss_fraction",
               "ldm_reset_s", "run_total_s"]


def run_row(s: dict) -> list:
    m = s.get("metrics", {})
    lag = m.get("ns3_lag_critical") or m.get("ns3_lag_measure") or {}
    reaction = m.get("first_reaction")
    values = {
        "run": f"{s['condition']}/r{s['repeat'] + 1}_a{s['attempt']}", "group": s["group"], "condition": s["condition"],
        "delay_ms": s["delay_ms"], "link_mode": s["link_mode"], "repeat": s["repeat"] + 1, "attempt": s["attempt"],
        "rng_run": s["rng_run"], "status": s["status"], "valid": s["valid"], "invalid_reasons": ";".join(s["invalid_reasons"]),
        "unacceptable": s.get("unacceptable"), "collision": m.get("collision"), "aeb_max_level": m.get("aeb_max_level"),
        "pet": m.get("pet"), "first_reaction_s": reaction[0] if reaction else None, "t_first_final": m.get("t_first_final"),
        "aoi_median_ms": m.get("aoi_median_ms"),
        "ratio_min5s": m.get("sim_wall_ratio_critical_min5s", m.get("sim_wall_ratio_min5s")),
        "ns3_lag_max_ms": lag.get("max_ms"), "ns3_lag_over_1ms": lag.get("over_1ms_fraction"),
        "loss_fraction": (m.get("relay") or {}).get("loss_fraction"),
        "ldm_reset_s": s["durations_s"].get("ldm_reset"), "run_total_s": s["durations_s"].get("run_total"),
    }
    return [fmt(values[c]) for c in RUN_COLUMNS]


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def write_tables(out: pathlib.Path, summaries: list[dict], sweep_records: dict) -> None:
    ordered = sorted(summaries, key=lambda s: (s["started"], s["condition"]))
    with (out / "runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(RUN_COLUMNS)
        for s in ordered:
            writer.writerow(run_row(s))
    by_condition = {}
    for s in ordered:
        by_condition.setdefault(s["condition"], []).append(s)
    with (out / "conditions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "condition", "delay_ms", "link_mode", "n_runs", "n_repeats", "n_valid",
                         "n_unacceptable", "acceptable", "incomplete", "aoi_median_ms_of_valid"])
        for cond, items in by_condition.items():
            o = eval_table.outcome(items)
            aois = [s["metrics"].get("aoi_median_ms") for s in items if s["valid"] and s["metrics"].get("aoi_median_ms")]
            writer.writerow([items[0]["group"], cond, items[0]["delay_ms"], items[0]["link_mode"], o["n_runs"],
                             o["n_repeats"], o["n_valid"], o["n_unacceptable"], o["acceptable"], o["incomplete"],
                             fmt(sorted(aois)[len(aois) // 2] if aois else None)])
    (out / "sweeps.json").write_text(json.dumps(sweep_records, indent=2, default=str))


def execute(table: Table, runner, policy: str, max_retries: int) -> dict:
    sweeps = {}

    def run_condition(cond: Condition) -> list[dict]:
        return eval_table.run_condition(cond, runner, policy, max_retries, table.max_no_data_retries)

    for group in table.groups:
        if group.sweep:
            def test(delay: float, group=group) -> dict:
                return eval_table.outcome(run_condition(group.condition(delay)))

            sweeps[group.id] = eval_table.run_sweep(group, test)
            if hasattr(runner, "sweep_records"):
                runner.sweep_records[group.id] = sweeps[group.id]
                write_tables(runner.out, runner.summaries, runner.sweep_records)
            continue
        delays = group.delays_ms
        if group.limit_of:
            delays = eval_table.limit_delays(group.limit_of, sweeps[group.limit_of["id"]])
            print(f"{group.id}: delays from the limit of {group.limit_of['id']}: {delays}", flush=True)
        for delay in delays:
            run_condition(group.condition(delay))
    return sweeps


def assess(run_dir: pathlib.Path, kind: str, result: dict, table: Table) -> dict:
    if kind == "scenario":
        return eval_checks.assess_scenario(run_dir, result, table.judge, table.evaluation)
    if kind == "drive":
        import drive_metrics

        return drive_metrics.assess_drive(run_dir, result, table.judge)
    return eval_checks.assess_load(run_dir, result)


def reassess(out: pathlib.Path, table: Table) -> None:
    summaries = []
    for path in sorted(out.glob("*/r*_a*/summary.json")):
        summary = json.loads(path.read_text())
        result = json.loads((path.parent / "result.json").read_text())
        assessed = assess(path.parent, summary["kind"], result, table)
        verdict = assessed.get("verdict") or {}
        summary.update({"valid": not assessed["invalid_reasons"], "invalid_reasons": assessed["invalid_reasons"],
                        "unacceptable": verdict.get("unacceptable"), "verdict": verdict, "metrics": assessed["metrics"],
                        "analysis_error": assessed.get("analysis_error"),
                        "reassessed": datetime.datetime.now().isoformat(timespec="seconds")})
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        summaries.append(summary)
        print(f"{summary['condition']}/r{summary['repeat'] + 1}_a{summary['attempt']}: valid={summary['valid']} "
              f"reasons={summary['invalid_reasons']} unacceptable={summary['unacceptable']}")
    sweeps_path = out / "sweeps.json"
    write_tables(out, summaries, json.loads(sweeps_path.read_text()) if sweeps_path.exists() else {})


def dry_run(table: Table) -> None:
    print(f"table {table.name}: evaluation {table.evaluation}, policy {table.policy} (max_retries {table.max_retries}, "
          f"max_no_data_retries {table.max_no_data_retries}), "
          f"judge {table.judge}, request {table.request}")
    for group in table.groups:
        what = (f"sweep coarse {group.sweep['coarse_ms']} refine {group.sweep['refine_ms']}" if group.sweep else
                f"limit_of {group.limit_of}" if group.limit_of else f"delays {group.delays_ms}")
        print(f"- {group.id} ({group.kind}, repeats {group.repeats}): {what}")
        cond = group.condition(group.sweep["coarse_ms"][0] if group.sweep else (group.delays_ms or [0.0])[0])
        sites_source = cond.params.get("scenario") or cond.params.get("sites_from")
        scenario = json.loads((WS_RAGE / sites_source).read_text())
        run_dir = pathlib.Path("RUN") / cond.id / "r1_a0"
        origin = scenario["resolved"]["origin"] if group.kind == "drive" else scenario["spec"]["intersection_center"]
        pedestrians = group.kind in ("scenario", "drive") and \
            cond.params.get("run", {}).get("pedestrians", RUN_DEFAULTS["pedestrians"])
        if group.kind in PERCEPTION_KINDS:
            perception = perception_of(cond)
            what = f"vehicles {cond.params.get('vehicles')} awsim_seed {cond.params.get('awsim_seed')} " \
                if group.kind == "drive" else ""
            print(f"    {scenario['name']}: {what}perception {perception} autoware "
                  f"{' '.join(drive_run.autoware_args(perception, lidar_model_of(cond))) or '(onboard perception)'}")
            print(f"    request_unit -> {drive_run.request_unit_topic(perception, '<detection>')} "
                  f"({drive_run.request_unit_output_type(perception)}); eval_recv "
                  f"{' '.join(eval_recv_args(run_dir, cond)[1:])}")
            if perception == "fused":
                print(f"    merger {' '.join(merger_args(run_dir)[1:])}: /perception/object_recognition/objects + "
                      f"{drive_run.V2X_TOPIC} -> {drive_run.FUSED_TOPIC} (planning, control)")
        sites = drive_sites(scenario) if group.kind == "drive" else scenario.get("radio_sites")
        print("    request_unit " + " ".join(request_unit_args(run_dir, cond, origin, "<detection>",
                                                              "vehicle,pedestrian" if pedestrians else "vehicle",
                                                              sites)))
        cpus = {k: v for k, v in cond.params.get("run", {}).items() if k in ("ns3_cpus", "other_cpus")}
        if cpus:
            print(f"    cpus {cpus}")
        if cond.link_mode == "ns3":
            print("    " + " ".join(ns3_command(run_dir, cond.params["ns3"], sites, origin, 1)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=pathlib.Path, help="experiments/configs/eval*.yaml")
    parser.add_argument("--resume", type=pathlib.Path, default=None, help="resume in the output directory of a previous run")
    parser.add_argument("--dry-run", action="store_true", help="only expand the table and show the launch arguments")
    parser.add_argument("--max-retries", type=int, default=None, help="override policy.max_retries of the table")
    parser.add_argument("--reassess", type=pathlib.Path, default=None,
                        help="redo only the verdicts from the logs of a previous output (no measurement; sweep decisions are not redone)")
    args = parser.parse_args()

    table = eval_table.load_table(args.table)
    if args.dry_run:
        dry_run(table)
        return 0
    if args.reassess:
        reassess(args.reassess, table)
        return 0
    if not table.request:
        print("the table needs `request:` (the first line of experiments/LOCK)", file=sys.stderr)
        return 2
    if os.environ.get("ROS_DOMAIN_ID") != "117":
        print("source env.sh first (ROS_DOMAIN_ID=117)", file=sys.stderr)
        return 2
    if not NS3_BIN.exists() and any(g.params.get("link_mode") == "ns3" for g in table.groups):
        print(f"build ns-3 first: {NS3_BIN}", file=sys.stderr)
        return 2
    out = args.resume.resolve() if args.resume else WS_RAGE / "experiments/raw" / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{table.name}")
    out.mkdir(parents=True, exist_ok=True)
    try:
        with LOCK.open("x") as f:
            f.write(f"{table.request}\n{datetime.datetime.now().isoformat(timespec='seconds')}\n")
    except FileExistsError:
        print(f"{LOCK} exists; another measurement is running:\n{LOCK.read_text()}", file=sys.stderr)
        return 2
    try:
        shutil.copy(args.table, out / ("table_" + datetime.datetime.now().strftime("%H%M%S") + ".yaml"))
        run_versions = versions()
        (out / "versions.json").write_text(json.dumps(run_versions, indent=2))
        import rclpy

        rclpy.init()
        try:
            runner = Runner(table, out, run_versions)
            runner.wait_no_leftovers(timeout_s=0.0)
            sweeps = execute(table, runner, table.policy,
                             args.max_retries if args.max_retries is not None else table.max_retries)
        finally:
            rclpy.shutdown()
        print(json.dumps({"output": str(out), "sweeps": {k: v.get("limit_ms") for k, v in sweeps.items()}}))
        return 0
    except LockLost as exc:
        print(f"abort: {exc}", file=sys.stderr)
        return 1
    finally:
        if LOCK.exists() and LOCK.read_text().splitlines()[:1] == [table.request]:
            LOCK.unlink()


if __name__ == "__main__":
    sys.exit(main())
