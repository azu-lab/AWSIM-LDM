import socket
import struct
import time

LENGTH_HEADER = struct.Struct(">I")
MAX_FRAME_BYTES = 16 * 1024 * 1024


class FrameError(Exception):
    pass


def now_us() -> int:
    return time.time_ns() // 1000


def encode_frame(payload: bytes) -> bytes:
    return LENGTH_HEADER.pack(len(payload)) + payload


def _read_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise FrameError(f"connection closed with {remaining} of {size} bytes unread")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(sock: socket.socket) -> bytes | None:
    first = sock.recv(LENGTH_HEADER.size)
    if not first:
        return None
    header = first if len(first) == LENGTH_HEADER.size else first + _read_exact(sock, LENGTH_HEADER.size - len(first))
    (length,) = LENGTH_HEADER.unpack(header)
    if length > MAX_FRAME_BYTES:
        raise FrameError(f"frame length {length} exceeds {MAX_FRAME_BYTES}")
    return _read_exact(sock, length)
