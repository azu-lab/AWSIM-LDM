import socket
import struct

import pytest

from ldm_server.framing import MAX_FRAME_BYTES, FrameError, encode_frame, read_frame


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    a.close()
    b.close()


def test_frame_round_trips_payload(pair):
    sender, receiver = pair
    sender.sendall(encode_frame(b'{"seq":1}'))
    assert read_frame(receiver) == b'{"seq":1}'


def test_consecutive_frames_are_read_separately(pair):
    sender, receiver = pair
    sender.sendall(encode_frame(b"first") + encode_frame(b"second"))
    assert read_frame(receiver) == b"first"
    assert read_frame(receiver) == b"second"


def test_frame_split_across_writes_is_reassembled(pair):
    sender, receiver = pair
    data = encode_frame(b"x" * 10_000)
    sender.sendall(data[:2])
    sender.sendall(data[2:5000])
    sender.sendall(data[5000:])
    assert read_frame(receiver) == b"x" * 10_000


def test_close_between_frames_returns_none(pair):
    sender, receiver = pair
    sender.close()
    assert read_frame(receiver) is None


def test_close_inside_frame_is_an_error(pair):
    sender, receiver = pair
    sender.sendall(encode_frame(b"truncated")[:-3])
    sender.close()
    with pytest.raises(FrameError):
        read_frame(receiver)


def test_oversized_length_is_rejected_without_reading_body(pair):
    sender, receiver = pair
    sender.sendall(struct.pack(">I", MAX_FRAME_BYTES + 1))
    with pytest.raises(FrameError):
        read_frame(receiver)
