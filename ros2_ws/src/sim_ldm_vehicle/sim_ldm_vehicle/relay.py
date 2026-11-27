import collections
import dataclasses
import heapq
import logging
import math
import random
import socket
import threading
import time
from collections.abc import Callable

from sim_ldm_vehicle import link_protocol as lp
from sim_ldm_vehicle.csv_log import CsvLog, log_path


def now_us() -> int:
    return time.time_ns() // 1000


LOG = logging.getLogger("sim_ldm_vehicle.relay")

LINK_MODES = ("passthrough", "ns3")
SIZE_MODELS = ("cpm", "json")

CPM_BASE_BYTES = 156
CPM_BYTES_PER_OBJECT = 35
JSON_BYTES_PER_OBJECT = 385

DELIVERED = "delivered"
LOST = "lost"
LATE = "late"
UNRESOLVED = "unresolved"
EXCLUDED = "excluded"

RELAY_COLUMNS = [
    "seq", "n_objects", "row_bytes", "radio_bytes", "n_seg", "d_add_us", "t_row_recv_us", "t_tx_us", "t_rx_us",
    "air_us", "status", "t_publish_us", "t_publish_return_us", "stamp_sec", "stamp_nanosec", "t_converted_us",
    "n_parts", "senders_waited", "senders_included", "by_deadline", "n_objects_included",
]
PART_COLUMNS = [
    "seq", "sender", "n_objects", "radio_bytes", "n_seg", "waited", "range_dist_m", "t_tx_us", "t_rx_us", "air_us",
    "status", "stamp_sec", "stamp_nanosec",
]
EGO_POS_COLUMNS = ["t_us", "x", "y", "z", "vx", "vy", "t_state_recv_us"]
NS3_STAT_COLUMNS = ["t_recv_us", "sim_us", "lag_max_us", "lag_p99_us", "n_probe"]
NS3_PING_COLUMNS = ["t_ping_us", "t_pong_recv_us", "sim_us"]

PONG_MISSING_PERIODS = 3


class RelayError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class RsuRange:

    x: float
    y: float
    radius_m: float


@dataclasses.dataclass(frozen=True)
class RelayConfig:
    mode: str
    delay_us: int = 0
    delay_jitter_ratio: float = 0.0
    delay_seed: int = 0
    size_model: str = "cpm"
    pad_objects: int = 0
    json_bytes_per_object: int = JSON_BYTES_PER_OBJECT
    loss_timeout_us: int = 500_000
    late_horizon_us: int = 5_000_000
    ns3_host: str = "127.0.0.1"
    ns3_port: int = lp.NS3_PORT
    run_id: str = "run"
    ready_timeout_s: float = 60.0
    hello_period_s: float = 0.5
    pos_period_us: int = 100_000
    ping_period_us: int = 1_000_000
    origin_x: float = 0.0
    origin_y: float = 0.0
    ego_height_m: float = 1.5
    rsu_ranges: tuple[RsuRange, ...] = ()
    merge_wait_m: float = 50.0
    merge_deadline_us: int = 20_000

    def __post_init__(self):
        if self.mode not in LINK_MODES:
            raise ValueError(f"mode must be one of {LINK_MODES}: {self.mode!r}")
        if self.size_model not in SIZE_MODELS:
            raise ValueError(f"size_model must be one of {SIZE_MODELS}: {self.size_model!r}")
        if not 0.0 <= self.delay_jitter_ratio <= 1.0:
            raise ValueError(f"delay_jitter_ratio must be in [0, 1]: {self.delay_jitter_ratio}")
        for name in ("delay_us", "pad_objects", "json_bytes_per_object", "merge_wait_m", "merge_deadline_us"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative: {getattr(self, name)}")
        if self.late_horizon_us < self.loss_timeout_us:
            raise ValueError("late_horizon_us must not be shorter than loss_timeout_us")
        if not self.run_id or any(c.isspace() for c in self.run_id):
            raise ValueError(f"run_id must be one word: {self.run_id!r}")
        if self.split:
            if self.merge_deadline_us > self.loss_timeout_us:
                raise ValueError("merge_deadline_us must not be longer than loss_timeout_us")
            if self.size_model != "cpm":
                raise ValueError("rsu_ranges needs size_model cpm")
            if any(r.radius_m <= 0 for r in self.rsu_ranges):
                raise ValueError("every RSU range needs a positive radius")

    @property
    def max_delay_us(self) -> int:
        return math.ceil(self.delay_us * (1.0 + self.delay_jitter_ratio))

    @property
    def split(self) -> bool:
        return len(self.rsu_ranges) > 1

    @property
    def n_senders(self) -> int:
        return len(self.rsu_ranges) if self.split else 1

    @property
    def group_deadline_us(self) -> int:
        return self.merge_deadline_us if self.split else self.loss_timeout_us


def radio_bytes(size_model: str, n_objects: int, row_bytes: int, pad_objects: int = 0,
                json_bytes_per_object: int = JSON_BYTES_PER_OBJECT) -> int:
    if size_model == "cpm":
        return CPM_BASE_BYTES + CPM_BYTES_PER_OBJECT * (n_objects + pad_objects)
    if size_model == "json":
        return row_bytes + json_bytes_per_object * pad_objects
    raise ValueError(f"unknown size_model: {size_model!r}")


def yaw_of_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclasses.dataclass(frozen=True)
class EgoState:

    x: float
    y: float
    vx: float
    vy: float
    t_recv_us: int


def ego_state(x: float, y: float, yaw: float, v_forward: float, v_left: float, origin_x: float, origin_y: float,
              t_recv_us: int) -> EgoState:
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    return EgoState(x - origin_x, y - origin_y, cos_yaw * v_forward - sin_yaw * v_left,
                    sin_yaw * v_forward + cos_yaw * v_left, t_recv_us)


def range_distances(ranges: tuple[RsuRange, ...], ego: EgoState, origin_x: float, origin_y: float) -> list[float]:
    return [math.hypot(ego.x - (r.x - origin_x), ego.y - (r.y - origin_y)) - r.radius_m for r in ranges]


def waited_senders(distances: list[float], wait_m: float) -> frozenset[int]:
    nearest = min(range(len(distances)), key=distances.__getitem__)
    return frozenset(i for i, d in enumerate(distances) if d <= wait_m) | {nearest}


class _State:
    WAITING_TX = "waiting_tx"
    IN_FLIGHT = "in_flight"
    ARRIVED = "arrived"
    OVERDUE = "overdue"
    PUBLISHING = "publishing"
    DONE = "done"


@dataclasses.dataclass(eq=False)
class Part:

    sender: int
    n_objects: int
    radio_bytes: int
    n_seg: int
    waited: bool = False
    range_dist_m: float | None = None
    t_rx_us: int | None = None
    air_us: int | None = None
    status: str | None = None

    @property
    def arrived(self) -> bool:
        return self.t_rx_us is not None


@dataclasses.dataclass(eq=False)
class Message:
    seq: int
    n_objects: int
    row_bytes: int
    d_add_us: int
    t_row_recv_us: int
    stamp_sec: int
    stamp_nanosec: int
    parts: list[Part]
    extra: dict = dataclasses.field(default_factory=dict)
    t_converted_us: int | None = None
    t_tx_us: int | None = None
    t_rx_us: int | None = None
    status: str | None = None
    t_publish_us: int | None = None
    t_publish_return_us: int | None = None
    included: tuple[int, ...] = ()
    by_deadline: bool | None = None
    payload: bytes | Callable[[tuple[int, ...]], bytes] | None = dataclasses.field(default=None, repr=False)
    _built: tuple[tuple[int, ...], bytes] | None = dataclasses.field(default=None, repr=False)
    state: str = _State.WAITING_TX

    @property
    def t_tx_due_us(self) -> int:
        return self.t_row_recv_us + self.d_add_us

    @property
    def radio_bytes(self) -> int:
        return sum(p.radio_bytes for p in self.parts)

    @property
    def n_seg(self) -> int:
        return sum(p.n_seg for p in self.parts)

    @property
    def air_us(self) -> int | None:
        airs = [p.air_us for p in self.parts if p.sender in self.included and p.air_us is not None]
        if airs:
            return max(airs)
        late = [p.air_us for p in self.parts if p.air_us is not None]
        return max(late) if late else None

    @property
    def n_objects_included(self) -> int:
        return sum(p.n_objects for p in self.parts if p.sender in self.included)

    @property
    def decided(self) -> bool:
        return self.state not in (_State.WAITING_TX, _State.IN_FLIGHT)

    def payload_key(self, senders) -> tuple[int, ...]:
        return tuple(sorted(p.sender for p in self.parts if p.sender in senders and p.n_objects > 0))

    def log_row(self) -> list:
        published = self.status == DELIVERED
        return [self.seq, self.n_objects, self.row_bytes, self.radio_bytes, self.n_seg, self.d_add_us,
                self.t_row_recv_us, _blank(self.t_tx_us), _blank(self.t_rx_us), _blank(self.air_us), self.status,
                _blank(self.t_publish_us), _blank(self.t_publish_return_us), self.stamp_sec, self.stamp_nanosec,
                _blank(self.t_converted_us), len(self.parts), _senders(p.sender for p in self.parts if p.waited),
                _senders(self.included) if published else "",
                (1 if self.by_deadline else 0) if published else "",
                self.n_objects_included if published else ""]

    def part_row(self, part: Part) -> list:
        return [self.seq, part.sender, part.n_objects, part.radio_bytes, part.n_seg, int(part.waited),
                "" if part.range_dist_m is None else f"{part.range_dist_m:.2f}", _blank(self.t_tx_us),
                _blank(part.t_rx_us), _blank(part.air_us), part.status, self.stamp_sec, self.stamp_nanosec]


def _blank(value):
    return "" if value is None else value


def _senders(senders) -> str:
    return "+".join(str(s) for s in sorted(senders))


class Relay:
    def __init__(self, config: RelayConfig, publish: Callable[[bytes], None], log_dir: str = "",
                 on_published: Callable[[Message], None] | None = None):
        self.config = config
        self._publish_fn = publish
        self._on_published = on_published
        self._rng = random.Random(config.delay_seed)
        self._cv = threading.Condition()
        self._publish_lock = threading.Lock()
        self._messages: dict[int, Message] = {}
        self._tx_heap: list[tuple[int, int, int]] = []
        self._tx_order = 0
        self._group_deadlines: collections.deque[tuple[int, int]] = collections.deque()
        self._late_deadlines: collections.deque[tuple[int, int]] = collections.deque()
        self._ego: EgoState | None = None
        self._next_pos_us = 0
        self._next_ping_us = 0
        self._last_pong_us = 0
        self._pong_missing_reported = False
        self._accepting = True
        self._closed = False
        self.counts = collections.Counter()
        self.part_counts = collections.Counter()
        self.ready: lp.Ready | None = None
        self.t_ready_us: int | None = None
        self._ready_event = threading.Event()
        self._sock: socket.socket | None = None
        self._ns3_address = (config.ns3_host, config.ns3_port)
        self._threads: list[threading.Thread] = []

        ns3 = config.mode == "ns3"
        self._relay_log = CsvLog(log_path(log_dir, "relay.csv"), RELAY_COLUMNS)
        self._part_log = CsvLog(log_path(log_dir, "relay_parts.csv") if ns3 else None, PART_COLUMNS)
        self._ego_log = CsvLog(log_path(log_dir, "ego_pos.csv") if ns3 else None, EGO_POS_COLUMNS)
        self._stat_log = CsvLog(log_path(log_dir, "ns3_stat.csv") if ns3 else None, NS3_STAT_COLUMNS)
        self._ping_log = CsvLog(log_path(log_dir, "ns3_ping.csv") if ns3 else None, NS3_PING_COLUMNS)

    def start(self) -> None:
        if self.config.mode == "ns3":
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.bind((self.config.ns3_host, 0))
            self._sock.settimeout(0.2)
            self._start_thread(self._receive_loop, "relay-recv")
            self._handshake()
            t = now_us()
            self._next_pos_us = t
            self._next_ping_us = t
            self._last_pong_us = t
        self._start_thread(self._schedule_loop, "relay-schedule")

    def submit(self, seq: int, n_objects: int, row_bytes: int, t_row_recv_us: int, stamp_sec: int,
               stamp_nanosec: int, extra: dict | None = None,
               objects_per_sender: list[int] | None = None) -> Message | None:
        config = self.config
        if config.split:
            if objects_per_sender is None or len(objects_per_sender) != config.n_senders:
                raise ValueError(f"seq={seq}: objects_per_sender needs {config.n_senders} counts")
            counts = list(objects_per_sender)
        else:
            counts = [n_objects]
        parts = []
        for sender, count in enumerate(counts):
            size = radio_bytes(config.size_model, count, row_bytes, config.pad_objects, config.json_bytes_per_object)
            parts.append(Part(sender, count, size, lp.n_segments(size)))
        message = Message(seq, n_objects, row_bytes, self._draw_delay_us(), t_row_recv_us, stamp_sec, stamp_nanosec,
                          parts, extra or {})
        with self._cv:
            if not self._accepting:
                return None
            if seq in self._messages:
                LOG.warning("seq=%d is already being relayed; duplicate row dropped", seq)
                self.counts["duplicate_row"] += 1
                return None
            self._messages[seq] = message
            heapq.heappush(self._tx_heap, (message.t_tx_due_us, self._tx_order, seq))
            self._tx_order += 1
            to_publish = self._advance_locked(now_us())
            self._cv.notify_all()
        self._publish_all(to_publish)
        return message

    def attach(self, message: Message, payload: bytes | Callable[[tuple[int, ...]], bytes],
               t_converted_us: int) -> None:
        with self._cv:
            message.t_converted_us = t_converted_us
            if message.state == _State.DONE or message.status is not None:
                return
            if callable(payload) and message.state != _State.ARRIVED:
                expected = message.payload_key(
                    {p.sender for p in message.parts if p.waited} if message.t_tx_us is not None
                    else {p.sender for p in message.parts})
            else:
                expected = None
        built = None if expected is None else (expected, payload(expected))
        with self._cv:
            if message.state == _State.DONE or message.status is not None:
                return
            message.payload = payload
            message._built = built
            publish_now = message.state == _State.ARRIVED
            if publish_now:
                message.state = _State.PUBLISHING
        if publish_now:
            self._publish(message)

    def update_ego(self, state: EgoState) -> None:
        with self._cv:
            self._ego = state

    def close(self) -> None:
        with self._cv:
            self._accepting = False
        try:
            self._drain()
        except KeyboardInterrupt:
            LOG.warning("drain interrupted; unfinished messages are recorded as %s", UNRESOLVED)
        finally:
            with self._cv:
                self._closed = True
                self._cv.notify_all()
            for thread in self._threads:
                thread.join(timeout=5.0)
            with self._cv:
                t = now_us()
                for message in list(self._messages.values()):
                    for part in message.parts:
                        if part.status is None:
                            overdue = message.t_tx_us is not None and t - message.t_tx_us > self.config.loss_timeout_us
                            self._finish_part_locked(message, part, LOST if overdue else UNRESOLVED)
                    if message.status is None:
                        self._finish_locked(message, LOST if message.state == _State.OVERDUE else UNRESOLVED)
                    self._messages.pop(message.seq, None)
            if self._sock is not None:
                self._send(lp.Stop())
                self._sock.close()
            for csv_log in (self._relay_log, self._part_log, self._ego_log, self._stat_log, self._ping_log):
                csv_log.close()
            LOG.info("relay closed: %s parts: %s", dict(self.counts), dict(self.part_counts))

    def _start_thread(self, target, name: str) -> None:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    def _draw_delay_us(self) -> int:
        ratio = self.config.delay_jitter_ratio
        if ratio == 0.0:
            return self.config.delay_us
        return round(self._rng.uniform(self.config.delay_us * (1.0 - ratio), self.config.delay_us * (1.0 + ratio)))

    def _handshake(self) -> None:
        deadline = time.monotonic() + self.config.ready_timeout_s
        hello = lp.Hello(self.config.run_id, lp.VERSION)
        while True:
            self._send(hello)
            if self._ready_event.wait(self.config.hello_period_s):
                LOG.info("ns-3 ready: %s", self.ready)
                return
            if time.monotonic() >= deadline:
                raise RelayError(f"ns-3 did not answer HELLO within {self.config.ready_timeout_s} s "
                                 f"at {self._ns3_address}")

    def _send(self, signal) -> bool:
        try:
            self._sock.sendto(lp.encode(signal), self._ns3_address)
            return True
        except OSError as exc:
            LOG.warning("send %s failed: %s", type(signal).__name__, exc)
            self.counts["send_error"] += 1
            return False

    def _schedule_loop(self) -> None:
        while True:
            with self._cv:
                if self._closed:
                    return
                now = now_us()
                to_publish = self._advance_locked(now)
                if not to_publish:
                    self._cv.wait(self._wait_timeout_locked(now))
                    continue
            self._publish_all(to_publish)

    def _advance_locked(self, now: int) -> list[Message]:
        to_publish = []
        while self._tx_heap and self._tx_heap[0][0] <= now:
            _, _, seq = heapq.heappop(self._tx_heap)
            message = self._messages.get(seq)
            if message is not None and message.state == _State.WAITING_TX and self._transmit_locked(message):
                to_publish.append(message)
        while self._group_deadlines and self._group_deadlines[0][0] <= now:
            _, seq = self._group_deadlines.popleft()
            message = self._messages.get(seq)
            if message is not None and message.state == _State.IN_FLIGHT and self._decide_locked(message, now, True):
                to_publish.append(message)
        while self._late_deadlines and self._late_deadlines[0][0] <= now:
            _, seq = self._late_deadlines.popleft()
            message = self._messages.get(seq)
            if message is not None:
                for part in message.parts:
                    if part.status is None and not part.arrived:
                        self._finish_part_locked(message, part, LOST)
                self._close_if_resolved_locked(message)
        if self.config.mode == "ns3":
            self._send_periodic_locked(now)
        return to_publish

    def _transmit_locked(self, message: Message) -> bool:
        config = self.config
        message.t_tx_us = now_us()
        self._mark_waited_locked(message)
        if config.mode == "passthrough":
            for part in message.parts:
                part.t_rx_us = message.t_tx_us
                part.air_us = 0
            return self._decide_locked(message, message.t_tx_us, False)
        for part in message.parts:
            self._send(lp.Tx(message.seq, part.sender, part.radio_bytes, part.n_objects + config.pad_objects))
        message.state = _State.IN_FLIGHT
        self._group_deadlines.append((message.t_tx_us + config.group_deadline_us, message.seq))
        self._late_deadlines.append((message.t_tx_us + config.late_horizon_us, message.seq))
        return False

    def _mark_waited_locked(self, message: Message) -> None:
        config = self.config
        if not config.split:
            message.parts[0].waited = True
            return
        if self._ego is None:
            for part in message.parts:
                part.waited = True
            return
        distances = range_distances(config.rsu_ranges, self._ego, config.origin_x, config.origin_y)
        waited = waited_senders(distances, config.merge_wait_m)
        for part, distance in zip(message.parts, distances):
            part.waited = part.sender in waited
            part.range_dist_m = distance

    def _decide_locked(self, message: Message, now: int, at_deadline: bool) -> bool:
        arrived = tuple(p.sender for p in message.parts if p.arrived)
        if not arrived:
            message.state = _State.OVERDUE
            message.t_rx_us = None
            return False
        message.included = arrived
        message.by_deadline = at_deadline
        message.t_rx_us = now if at_deadline else max(p.t_rx_us for p in message.parts if p.arrived)
        if message.payload is None:
            message.state = _State.ARRIVED
            return False
        message.state = _State.PUBLISHING
        return True

    def _send_periodic_locked(self, now: int) -> None:
        config = self.config
        if now >= self._next_pos_us:
            if self._ego is not None:
                ego = self._ego
                pos = lp.Pos(lp.EGO_NODE, ego.x, ego.y, config.ego_height_m, ego.vx, ego.vy)
                datagram = lp.encode(pos)
                t_us = now_us()
                if self._send(pos):
                    self._ego_log.write([t_us, *datagram.decode().split()[2:], ego.t_recv_us])
            self._next_pos_us = _next_tick(self._next_pos_us, config.pos_period_us, now)
        if now >= self._next_ping_us:
            self._send(lp.Ping(now_us()))
            self._next_ping_us = _next_tick(self._next_ping_us, config.ping_period_us, now)
            silent_us = now - self._last_pong_us
            if silent_us > PONG_MISSING_PERIODS * config.ping_period_us and not self._pong_missing_reported:
                LOG.warning("no PONG from ns-3 for %.1f s", silent_us / 1e6)
                self._pong_missing_reported = True

    def _wait_timeout_locked(self, now: int) -> float | None:
        deadlines = []
        for queue in (self._group_deadlines, self._late_deadlines):
            if queue:
                deadlines.append(queue[0][0])
        if self._tx_heap:
            deadlines.append(self._tx_heap[0][0])
        if self.config.mode == "ns3":
            deadlines += [self._next_pos_us, self._next_ping_us]
        if not deadlines:
            return None
        return max(0.0, (min(deadlines) - now) / 1e6)

    def _receive_loop(self) -> None:
        while True:
            try:
                datagram, address = self._sock.recvfrom(4096)
            except socket.timeout:
                if self._closed:
                    return
                continue
            except OSError as exc:
                if self._closed:
                    return
                LOG.warning("receive failed: %s", exc)
                continue
            t_recv_us = now_us()
            if address != self._ns3_address:
                LOG.warning("datagram from unexpected address %s ignored", address)
                continue
            try:
                signal = lp.decode(datagram)
            except lp.ProtocolError as exc:
                LOG.warning("%s", exc)
                self.counts["protocol_error"] += 1
                continue
            self._dispatch(signal, t_recv_us)

    def _dispatch(self, signal, t_recv_us: int) -> None:
        if isinstance(signal, lp.Rx):
            self._on_rx(signal, t_recv_us)
        elif isinstance(signal, lp.Stat):
            self._stat_log.write([t_recv_us, *signal])
        elif isinstance(signal, lp.Pong):
            self._ping_log.write([signal.wall_us, t_recv_us, signal.sim_us])
            with self._cv:
                self._last_pong_us = t_recv_us
                self._pong_missing_reported = False
        elif isinstance(signal, lp.Ready):
            if self.ready is None:
                self.ready = signal
                self.t_ready_us = t_recv_us
            self._ready_event.set()
        else:
            LOG.warning("unexpected signal from ns-3: %s", signal)
            self.counts["protocol_error"] += 1

    def _on_rx(self, rx: lp.Rx, t_recv_us: int) -> None:
        with self._cv:
            message = self._messages.get(rx.msg_id)
            part = message.parts[rx.sender] if message is not None and rx.sender < len(message.parts) else None
            if part is None or message.t_tx_us is None or part.arrived or part.status is not None:
                LOG.warning("RX for msg_id=%d sender=%d that is not waiting for one", rx.msg_id, rx.sender)
                self.counts["unmatched_rx"] += 1
                return
            if rx.n_seg != part.n_seg:
                LOG.warning("msg_id=%d sender=%d: ns-3 used %d segments, relay expected %d", rx.msg_id, rx.sender,
                            rx.n_seg, part.n_seg)
            part.t_rx_us = t_recv_us
            part.air_us = rx.air_us
            elapsed_us = t_recv_us - message.t_tx_us
            if message.state == _State.IN_FLIGHT and elapsed_us > self.config.group_deadline_us:
                part.t_rx_us = None
                publish_now = self._decide_locked(message, message.t_tx_us + self.config.group_deadline_us, True)
                part.t_rx_us = t_recv_us
            elif message.state == _State.IN_FLIGHT:
                waited = {p.sender for p in message.parts if p.waited}
                done = all(p.arrived for p in message.parts if p.sender in waited)
                publish_now = self._decide_locked(message, t_recv_us, False) if done else False
                if publish_now or message.decided:
                    self._close_if_resolved_locked(message)
            else:
                publish_now = False
            if message.decided and part.sender not in message.included:
                self._finish_part_locked(message, part,
                                         EXCLUDED if elapsed_us <= self.config.loss_timeout_us else LATE)
                self._close_if_resolved_locked(message)
        if publish_now:
            self._publish(message)

    def _publish_all(self, messages: list[Message]) -> None:
        for message in messages:
            self._publish(message)

    def _publish(self, message: Message) -> None:
        with self._publish_lock:
            payload = message.payload
            if callable(payload):
                key = message.payload_key(message.included)
                payload = message._built[1] if message._built and message._built[0] == key else payload(key)
            message.t_publish_us = now_us()
            self._publish_fn(payload)
            message.t_publish_return_us = now_us()
            with self._cv:
                for part in message.parts:
                    if part.sender in message.included:
                        self._finish_part_locked(message, part, DELIVERED)
                self._finish_locked(message, DELIVERED)
                self._close_if_resolved_locked(message)
                self._cv.notify_all()
            if self._on_published is not None:
                self._on_published(message)

    def _finish_part_locked(self, message: Message, part: Part, status: str) -> None:
        part.status = status
        self.part_counts[status] += 1
        self._part_log.write(message.part_row(part))

    def _finish_locked(self, message: Message, status: str) -> None:
        message.status = status
        message.state = _State.DONE
        message.payload = None
        message._built = None
        self.counts[status] += 1
        self._relay_log.write(message.log_row())

    def _close_if_resolved_locked(self, message: Message) -> None:
        if any(p.status is None for p in message.parts):
            return
        if message.status is None and message.state == _State.OVERDUE:
            late = [p for p in message.parts if p.arrived]
            if late:
                message.t_rx_us = min(p.t_rx_us for p in late)
            self._finish_locked(message, LATE if late else LOST)
        if message.status is not None:
            self._messages.pop(message.seq, None)

    def _drain(self) -> None:
        deadline = now_us() + self.config.max_delay_us + self.config.loss_timeout_us + 200_000
        unfinished = (_State.WAITING_TX, _State.IN_FLIGHT, _State.ARRIVED, _State.PUBLISHING)
        with self._cv:
            while any(m.state in unfinished for m in self._messages.values()):
                remaining_us = deadline - now_us()
                if remaining_us <= 0:
                    return
                self._cv.wait(min(0.05, remaining_us / 1e6))


def _next_tick(previous_us: int, period_us: int, now: int) -> int:
    following = previous_us + period_us
    return following if following > now else now + period_us
