#!/usr/bin/env python3

import argparse
import csv
import json
import math
import socket
import threading
import time
from pathlib import Path

PROTOCOL_VERSION = 2
LOSS_TIMEOUT_US = 500_000


def wall_us() -> int:
    return time.time_ns() // 1000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=int, default=50000)
    p.add_argument("--run-id", default="link_driver")
    p.add_argument("--duration", type=float, default=60.0, help="seconds of TX after READY")
    p.add_argument("--rate", type=float, default=10.0, help="TX and POS per second")
    p.add_argument("--bytes", type=int, default=2956, help="radio bytes of each message")
    p.add_argument("--objects", type=int, default=80)
    p.add_argument("--ego-start", type=float, nargs=2, default=(-250.0, 0.0), metavar=("X", "Y"))
    p.add_argument("--ego-velocity", type=float, nargs=2, default=(8.33, 0.0), metavar=("VX", "VY"))
    p.add_argument("--ego-z", type=float, default=1.5)
    p.add_argument("--ping-period", type=float, default=1.0)
    p.add_argument("--hello-timeout", type=float, default=10.0)
    return p.parse_args()


class Replies:

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.ready = threading.Event()
        self.ready_line = ""
        self.rx = {}
        self.stat = []
        self.pong = []
        self.unknown = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        self.sock.settimeout(0.1)
        while not self.stop.is_set():
            try:
                data, _ = self.sock.recvfrom(1024)
            except socket.timeout:
                continue
            t = wall_us()
            fields = data.decode().split()
            with self.lock:
                if fields[0] == "READY":
                    self.ready_line = data.decode()
                    self.ready.set()
                elif fields[0] == "RX":
                    self.rx.setdefault(int(fields[1]), (t, int(fields[3]), int(fields[4])))
                elif fields[0] == "STAT":
                    self.stat.append((t, *map(int, fields[1:5])))
                elif fields[0] == "PONG":
                    self.pong.append((int(fields[1]), t, int(fields[2])))
                else:
                    self.unknown.append(data.decode())

    def close(self):
        self.stop.set()
        self.thread.join()


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered), max(1, math.ceil(q * len(ordered)))) - 1]


def spread(values):
    return {"n": len(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95),
            "p99": percentile(values, 0.99), "max": percentile(values, 1.0)}


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ns3 = ("127.0.0.1", args.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    replies = Replies(sock)

    deadline = time.monotonic() + args.hello_timeout
    while not replies.ready.wait(0.2):
        if time.monotonic() > deadline:
            raise SystemExit("no READY from sim-ldm-link")
        sock.sendto(f"HELLO {args.run_id} {PROTOCOL_VERSION}".encode(), ns3)

    period = 1.0 / args.rate
    sent = []
    start = time.monotonic()
    next_ping = start
    msg_id = 0
    while (elapsed := msg_id * period) < args.duration:
        time.sleep(max(0.0, start + elapsed - time.monotonic()))
        x = args.ego_start[0] + args.ego_velocity[0] * elapsed
        y = args.ego_start[1] + args.ego_velocity[1] * elapsed
        sock.sendto(f"POS ego {x:.3f} {y:.3f} {args.ego_z:.3f} "
                    f"{args.ego_velocity[0]:.3f} {args.ego_velocity[1]:.3f}".encode(), ns3)
        t_tx = wall_us()
        sock.sendto(f"TX {msg_id} 0 {args.bytes} {args.objects}".encode(), ns3)
        sent.append((msg_id, t_tx, x, y))
        msg_id += 1
        if time.monotonic() >= next_ping:
            sock.sendto(f"PING {wall_us()}".encode(), ns3)
            next_ping += args.ping_period
    time.sleep(LOSS_TIMEOUT_US / 1e6 + 0.1)
    sock.sendto(b"STOP", ns3)
    time.sleep(0.2)
    replies.close()

    rows = []
    overhead, air = [], []
    for mid, t_tx, x, y in sent:
        t_rx, air_us, n_seg = replies.rx.get(mid, (None, None, None))
        status = "lost"
        if t_rx is not None:
            status = "delivered" if t_rx - t_tx <= LOSS_TIMEOUT_US else "late"
            overhead.append(t_rx - t_tx - air_us)
            air.append(air_us)
        rows.append({"msg_id": mid, "t_tx_us": t_tx, "t_rx_us": t_rx, "air_us": air_us,
                     "n_seg": n_seg, "overhead_us": None if t_rx is None else t_rx - t_tx - air_us,
                     "status": status, "ego_x": round(x, 3), "ego_y": round(y, 3)})
    with (args.out / "driver_tx.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (args.out / "driver_stat.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_recv_us", "sim_us", "lag_max_us", "lag_p99_us", "n_probe"])
        w.writerows(replies.stat)
    with (args.out / "driver_ping.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_send_us", "t_recv_us", "sim_us", "rtt_us"])
        w.writerows((s, r, sim, r - s) for s, r, sim in replies.pong)

    summary = {
        "ready": replies.ready_line,
        "sent": len(sent),
        "delivered": sum(r["status"] == "delivered" for r in rows),
        "late": sum(r["status"] == "late" for r in rows),
        "lost": sum(r["status"] == "lost" for r in rows),
        "air_us": spread(air),
        "overhead_us": spread(overhead),
        "ping_rtt_us": spread([r - s for s, r, _ in replies.pong]),
        "stat_lines": len(replies.stat),
        "unknown_lines": replies.unknown,
    }
    (args.out / "driver_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
