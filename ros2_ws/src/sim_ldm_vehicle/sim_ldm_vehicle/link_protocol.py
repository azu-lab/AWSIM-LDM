from typing import NamedTuple

VERSION = 2
NS3_PORT = 50000
SEGMENT_BYTES = 1400
EGO_NODE = "ego"


class ProtocolError(ValueError):
    pass


class Hello(NamedTuple):
    run_id: str
    version: int


class Ready(NamedTuple):
    sim_us: int
    tech: str


class Tx(NamedTuple):
    msg_id: int
    sender: int
    n_bytes: int
    n_objects: int


class Rx(NamedTuple):
    msg_id: int
    sender: int
    air_us: int
    n_seg: int


class Pos(NamedTuple):
    node: str
    x: float
    y: float
    z: float
    vx: float
    vy: float


class Stat(NamedTuple):
    sim_us: int
    lag_max_us: int
    lag_p99_us: int
    n_probe: int


class Ping(NamedTuple):
    wall_us: int


class Pong(NamedTuple):
    wall_us: int
    sim_us: int


class Stop(NamedTuple):
    pass


SIGNALS = {
    "HELLO": (Hello, (str, int)),
    "READY": (Ready, (int, str)),
    "TX": (Tx, (int, int, int, int)),
    "RX": (Rx, (int, int, int, int)),
    "POS": (Pos, (str, float, float, float, float, float)),
    "STAT": (Stat, (int, int, int, int)),
    "PING": (Ping, (int,)),
    "PONG": (Pong, (int, int)),
    "STOP": (Stop, ()),
}
NAME_OF = {signal_type: name for name, (signal_type, _) in SIGNALS.items()}


def n_segments(n_bytes: int) -> int:
    return max(1, -(-n_bytes // SEGMENT_BYTES))


def encode(signal: NamedTuple) -> bytes:
    fields = [_format_field(value) for value in signal]
    for value in fields:
        if not value or any(c.isspace() for c in value):
            raise ProtocolError(f"field must be a non-empty word: {value!r}")
    return " ".join([NAME_OF[type(signal)], *fields]).encode("ascii")


def decode(datagram: bytes) -> NamedTuple:
    try:
        words = datagram.decode("ascii").split()
    except UnicodeDecodeError as exc:
        raise ProtocolError(f"not ASCII: {datagram[:80]!r}") from exc
    if not words or words[0] not in SIGNALS:
        raise ProtocolError(f"unknown signal: {datagram[:80]!r}")
    signal_type, field_types = SIGNALS[words[0]]
    if len(words) - 1 != len(field_types):
        raise ProtocolError(f"{words[0]} needs {len(field_types)} fields: {datagram[:80]!r}")
    try:
        return signal_type(*(convert(word) for convert, word in zip(field_types, words[1:])))
    except ValueError as exc:
        raise ProtocolError(f"bad field in {datagram[:80]!r}: {exc}") from exc


def _format_field(value) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)
