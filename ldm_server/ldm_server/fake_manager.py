import argparse
import csv
import json
import math
import pathlib
import socket
import threading
import time

from ldm_server.framing import encode_frame, now_us

SEND_LOG_COLUMNS = [
    "seq", "part_index", "cycle_size", "t_extract_start_us", "t_extract_end_us", "t_send_us",
    "sim_sec", "sim_nanosec", "n_objects", "bytes", "frame_time_ms",
]


def make_vehicle(vehicle_id: int, t: float) -> dict:
    angle = 0.1 * t + vehicle_id
    yaw = angle + math.pi / 2
    return {
        "id": vehicle_id,
        "label": "CAR",
        "position": {"x": 81655.73 + 50 * math.cos(angle), "y": 50137.43 + 50 * math.sin(angle), "z": 42.5},
        "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)},
        "speed": 5.0,
        "acceleration": 0.0,
        "dimensions": {"x": 4.5, "y": 1.9, "z": 1.6},
        "turn_signal": "OFF",
        "brake_light": False,
    }


def make_message(method: str, seq: int, cycle_size: int, part_index: int, t_extract_start_us: int,
                 t_extract_end_us: int, sim_time: float, objects: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "category": "vehicle",
        "method": method,
        "seq": seq,
        "cycle_size": cycle_size,
        "part_index": part_index,
        "t_extract_start_us": t_extract_start_us,
        "t_extract_end_us": t_extract_end_us,
        "sim_time": {"sec": int(sim_time), "nanosec": int((sim_time % 1) * 1e9)},
        "objects": objects,
    }


def connect(host: str, port: int) -> socket.socket:
    sock = socket.create_connection((host, port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def send_message(sock: socket.socket, message: dict) -> tuple[int, int]:
    payload = json.dumps(message, separators=(",", ":")).encode()
    t_send_us = now_us()
    sock.sendall(encode_frame(payload))
    return t_send_us, len(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--vehicles", type=int, default=10)
    parser.add_argument("--method", choices=["category", "object"], default="category")
    parser.add_argument("--rate", type=float, default=20.0, help="sends per second")
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--log-dir", type=pathlib.Path, default=None, help="directory for awsim_send.csv")
    args = parser.parse_args()

    log_file = None
    writer = None
    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = (args.log_dir / "awsim_send.csv").open("w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(SEND_LOG_COLUMNS)

    sockets = [connect(args.host, args.port) for _ in range(args.vehicles if args.method == "object" else 1)]
    period = 1.0 / args.rate
    start = time.monotonic()
    for seq in range(args.cycles):
        next_tick = start + seq * period
        time.sleep(max(0.0, next_tick - time.monotonic()))
        sim_time = seq * period
        t_extract_start_us = now_us()
        vehicles = [make_vehicle(i, sim_time) for i in range(args.vehicles)]
        t_extract_end_us = now_us()
        if args.method == "category":
            message = make_message("category", seq, 1, 0, t_extract_start_us, t_extract_end_us, sim_time, vehicles)
            rows = [(0, *send_message(sockets[0], message))]
        else:
            rows = [None] * args.vehicles

            def send_one(i: int) -> None:
                message = make_message("object", seq, args.vehicles, i, t_extract_start_us, t_extract_end_us, sim_time,
                                       [vehicles[i]])
                rows[i] = (i, *send_message(sockets[i], message))

            threads = [threading.Thread(target=send_one, args=(i,)) for i in range(args.vehicles)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        if writer:
            cycle_size = 1 if args.method == "category" else args.vehicles
            for part_index, t_send_us, size in rows:
                n_objects = args.vehicles if args.method == "category" else 1
                writer.writerow([seq, part_index, cycle_size, t_extract_start_us, t_extract_end_us, t_send_us,
                                 int(sim_time), int((sim_time % 1) * 1e9), n_objects, size, ""])
    for sock in sockets:
        sock.close()
    if log_file:
        log_file.close()


if __name__ == "__main__":
    main()
