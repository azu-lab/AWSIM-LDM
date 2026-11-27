import argparse
import heapq
import math
import random
import signal
import socket
import sys
import threading
import time

from sim_ldm_vehicle import link_protocol as lp


def now_us() -> int:
    return time.time_ns() // 1000


class FakeNs3:
    def __init__(self, host: str = "127.0.0.1", port: int = lp.NS3_PORT, tech: str = "fake", air_us: int = 2000,
                 rate_mbps: float = 0.0, loss: float = 0.0, late: float = 0.0, late_us: int = 700_000,
                 ready_delay_s: float = 0.0, stat_period_s: float = 1.0, seed: int = 0,
                 drop_ids: set | None = None, late_ids: set | None = None, drop_senders: set[int] | None = None,
                 sender_extra_us: dict[int, int] | None = None):
        if not 0.0 <= loss + late <= 1.0:
            raise ValueError("loss + late must be in [0, 1]")
        self.tech = tech
        self.air_us = air_us
        self.rate_mbps = rate_mbps
        self.loss = loss
        self.late = late
        self.late_us = late_us
        self.ready_delay_s = ready_delay_s
        self.stat_period_s = stat_period_s
        self.drop_ids = drop_ids or set()
        self.late_ids = late_ids or set()
        self.drop_senders = drop_senders or set()
        self.sender_extra_us = sender_extra_us or {}
        self._rng = random.Random(seed)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._cv = threading.Condition()
        self._outbox: list[tuple[int, int, str, object]] = []
        self._order = 0
        self._peer = None
        self._ready_at_us: int | None = None
        self._lags_us: list[int] = []
        self._t_start_us = now_us()
        self.stopped = threading.Event()
        self.counts = {"hello": 0, "tx": 0, "rx": 0, "dropped": 0, "late": 0, "pos": 0, "ping": 0}
        self.tx_log: list[tuple[int, lp.Tx]] = []
        self.pos_log: list[tuple[int, lp.Pos]] = []
        self._threads = [threading.Thread(target=self._receive_loop, name="fake-ns3-recv", daemon=True),
                         threading.Thread(target=self._send_loop, name="fake-ns3-send", daemon=True)]

    def start(self) -> "FakeNs3":
        for thread in self._threads:
            thread.start()
        return self

    def close(self) -> None:
        self.stopped.set()
        with self._cv:
            self._cv.notify_all()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._sock.close()

    def sim_us(self) -> int:
        return now_us() - self._t_start_us

    def _receive_loop(self) -> None:
        while not self.stopped.is_set():
            try:
                datagram, address = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            t_recv_us = now_us()
            try:
                received = lp.decode(datagram)
            except lp.ProtocolError as exc:
                print(f"fake_ns3: {exc}", file=sys.stderr)
                continue
            self._handle(received, address, t_recv_us)

    def _handle(self, received, address, t_recv_us: int) -> None:
        if isinstance(received, lp.Hello):
            self.counts["hello"] += 1
            if received.version != lp.VERSION:
                print(f"fake_ns3: HELLO with version {received.version} ignored", file=sys.stderr)
                return
            self._peer = address
            with self._cv:
                if self._ready_at_us is None:
                    self._ready_at_us = t_recv_us + round(self.ready_delay_s * 1e6)
                    self._schedule_locked(self._ready_at_us, "ready", None)
                elif t_recv_us >= self._ready_at_us:
                    self._schedule_locked(t_recv_us, "ready", None)
        elif isinstance(received, lp.Tx):
            self.counts["tx"] += 1
            self.tx_log.append((t_recv_us, received))
            delay_us = self._decide_delay_us(received)
            if delay_us is not None:
                with self._cv:
                    self._schedule_locked(t_recv_us + delay_us, "rx", (received, delay_us))
        elif isinstance(received, lp.Pos):
            self.counts["pos"] += 1
            self.pos_log.append((t_recv_us, received))
        elif isinstance(received, lp.Ping):
            self.counts["ping"] += 1
            self._reply(lp.Pong(received.wall_us, self.sim_us()))
        elif isinstance(received, lp.Stop):
            self.stopped.set()
            with self._cv:
                self._cv.notify_all()
        else:
            print(f"fake_ns3: unexpected signal {received}", file=sys.stderr)

    def _decide_delay_us(self, tx: lp.Tx) -> int | None:
        if tx.msg_id in self.drop_ids or (tx.msg_id, tx.sender) in self.drop_ids or tx.sender in self.drop_senders:
            self.counts["dropped"] += 1
            return None
        if tx.msg_id in self.late_ids or (tx.msg_id, tx.sender) in self.late_ids:
            self.counts["late"] += 1
            return self.late_us
        draw = self._rng.random()
        if draw < self.loss:
            self.counts["dropped"] += 1
            return None
        if draw < self.loss + self.late:
            self.counts["late"] += 1
            return self.late_us
        transfer_us = tx.n_bytes * 8 / self.rate_mbps if self.rate_mbps > 0 else 0.0
        return self.air_us + round(transfer_us) + self.sender_extra_us.get(tx.sender, 0)

    def _schedule_locked(self, at_us: int, kind: str, content) -> None:
        heapq.heappush(self._outbox, (at_us, self._order, kind, content))
        self._order += 1
        self._cv.notify_all()

    def _send_loop(self) -> None:
        next_stat_us = now_us() + round(self.stat_period_s * 1e6)
        while not self.stopped.is_set():
            with self._cv:
                now = now_us()
                due = []
                while self._outbox and self._outbox[0][0] <= now:
                    due.append(heapq.heappop(self._outbox))
                if not due and now < next_stat_us:
                    deadline = min(next_stat_us, self._outbox[0][0]) if self._outbox else next_stat_us
                    self._cv.wait((deadline - now) / 1e6)
                    continue
            for at_us, _, kind, content in due:
                if kind == "ready":
                    self._reply(lp.Ready(self.sim_us(), self.tech))
                else:
                    tx, delay_us = content
                    self._lags_us.append(now_us() - at_us)
                    self._reply(lp.Rx(tx.msg_id, tx.sender, delay_us, lp.n_segments(tx.n_bytes)))
                    self.counts["rx"] += 1
            if now_us() >= next_stat_us:
                self._send_stat()
                next_stat_us += round(self.stat_period_s * 1e6)

    def _send_stat(self) -> None:
        lags, self._lags_us = sorted(self._lags_us), []
        if lags:
            p99 = lags[max(0, math.ceil(0.99 * len(lags)) - 1)]
            self._reply(lp.Stat(self.sim_us(), lags[-1], p99, len(lags)))
        else:
            self._reply(lp.Stat(self.sim_us(), 0, 0, 0))

    def _reply(self, reply) -> None:
        if self._peer is None:
            return
        try:
            self._sock.sendto(lp.encode(reply), self._peer)
        except OSError as exc:
            print(f"fake_ns3: send failed: {exc}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=lp.NS3_PORT)
    parser.add_argument("--tech", default="fake", help="technology name returned in READY")
    parser.add_argument("--air-ms", type=float, default=2.0, help="wireless latency independent of the message size [ms]")
    parser.add_argument("--rate-mbps", type=float, default=0.0, help="add the message size divided by this rate to the latency (0: none)")
    parser.add_argument("--loss", type=float, default=0.0, help="fraction of messages for which RX is not returned")
    parser.add_argument("--late", type=float, default=0.0, help="fraction of messages for which RX is returned after late-ms")
    parser.add_argument("--late-ms", type=float, default=700.0)
    parser.add_argument("--ready-delay-s", type=float, default=0.0, help="time from the first HELLO to READY [s]")
    parser.add_argument("--drop-senders", default="", help="comma-separated indices of senders that do not respond")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    drop_senders = {int(s) for s in args.drop_senders.split(",") if s}
    fake = FakeNs3(args.host, args.port, args.tech, round(args.air_ms * 1000), args.rate_mbps, args.loss, args.late,
                   round(args.late_ms * 1000), args.ready_delay_s, seed=args.seed, drop_senders=drop_senders).start()
    print(f"fake_ns3: listening on {args.host}:{fake.port}", flush=True)
    try:
        while not fake.stopped.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        fake.close()
        print(f"fake_ns3: stopped {fake.counts}", flush=True)


if __name__ == "__main__":
    main()
