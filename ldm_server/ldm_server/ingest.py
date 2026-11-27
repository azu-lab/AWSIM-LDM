import argparse
import csv
import json
import logging
import pathlib
import signal
import socket
import threading

from confluent_kafka import Producer

from ldm_server.framing import FrameError, now_us, read_frame

LOG = logging.getLogger("ldm_ingest")

KNOWN_CATEGORIES = {"vehicle", "pedestrian", "traffic_light"}

RECV_LOG_COLUMNS = ["seq", "part_index", "cycle_size", "t_ldm_recv_us", "t_kafka_ack_us", "bytes", "category"]


class RecvLog:
    def __init__(self, path: pathlib.Path | None):
        self._lock = threading.Lock()
        self._file = None
        self._writer = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("w", newline="", buffering=1)
            self._writer = csv.writer(self._file)
            self._writer.writerow(RECV_LOG_COLUMNS)

    def write(self, row: list) -> None:
        if self._writer is None:
            return
        with self._lock:
            self._writer.writerow(row)

    def close(self) -> None:
        if self._file is not None:
            with self._lock:
                self._file.close()


class Ingest:
    def __init__(self, producer: Producer, recv_log: RecvLog, topic_prefix: str):
        self._producer = producer
        self._recv_log = recv_log
        self._topic_prefix = topic_prefix
        self._stop = threading.Event()

    def topic_for(self, category: str) -> str:
        return f"{self._topic_prefix}.{category}"

    def handle_message(self, payload: bytes, t_recv_us: int) -> None:
        message = json.loads(payload)
        category = message.get("category")
        if category not in KNOWN_CATEGORIES:
            raise ValueError(f"unknown category: {category!r}")
        message["t_ldm_recv_us"] = t_recv_us
        value = json.dumps(message, separators=(",", ":")).encode()
        seq = message.get("seq")
        part_index = message.get("part_index", 0)
        cycle_size = message.get("cycle_size", 1)

        def on_delivery(err, _msg):
            if err is not None:
                LOG.error("kafka delivery failed seq=%s part=%s: %s", seq, part_index, err)
                return
            self._recv_log.write([seq, part_index, cycle_size, t_recv_us, now_us(), len(payload), category])

        self._producer.produce(self.topic_for(category), value=value, key=str(seq).encode(), on_delivery=on_delivery)

    def serve_connection(self, conn: socket.socket, addr) -> None:
        LOG.info("connected: %s", addr)
        with conn:
            while not self._stop.is_set():
                try:
                    payload = read_frame(conn)
                except (FrameError, OSError) as exc:
                    LOG.warning("connection %s dropped: %s", addr, exc)
                    return
                if payload is None:
                    LOG.info("disconnected: %s", addr)
                    return
                t_recv_us = now_us()
                try:
                    self.handle_message(payload, t_recv_us)
                except (ValueError, json.JSONDecodeError) as exc:
                    LOG.error("bad message from %s: %s", addr, exc)
                except BufferError:
                    self._producer.flush(1.0)
                    self.handle_message(payload, t_recv_us)

    def poll_deliveries(self) -> None:
        while not self._stop.is_set():
            self._producer.poll(0.01)
        self._producer.flush(5.0)

    def stop(self) -> None:
        self._stop.set()


def make_producer(bootstrap: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": bootstrap,
            "linger.ms": 0,
            "acks": 1,
            "enable.idempotence": False,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--bootstrap", default="127.0.0.1:9092")
    parser.add_argument("--topic-prefix", default="ldm")
    parser.add_argument("--log-dir", type=pathlib.Path, default=None, help="directory for ldm_recv.csv (no log if omitted)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    recv_log = RecvLog(args.log_dir / "ldm_recv.csv" if args.log_dir else None)
    ingest = Ingest(make_producer(args.bootstrap), recv_log, args.topic_prefix)
    poller = threading.Thread(target=ingest.poll_deliveries, name="kafka-poll", daemon=True)
    poller.start()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(256)
    LOG.info("listening on %s:%d", args.host, args.port)
    try:
        while True:
            conn, addr = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=ingest.serve_connection, args=(conn, addr), daemon=True).start()
    except KeyboardInterrupt:
        LOG.info("stopping")
    finally:
        server.close()
        ingest.stop()
        poller.join(timeout=10.0)
        recv_log.close()


if __name__ == "__main__":
    main()
