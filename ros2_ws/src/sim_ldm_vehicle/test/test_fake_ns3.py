import socket

import pytest

from sim_ldm_vehicle import link_protocol as lp
from sim_ldm_vehicle.fake_ns3 import FakeNs3


@pytest.fixture
def peer():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(1.0)
    yield sock
    sock.close()


@pytest.fixture
def fakes():
    started = []
    yield started
    for fake in started:
        fake.close()


def connect(peer, fakes, **kwargs) -> tuple:
    fake = FakeNs3(port=0, **kwargs).start()
    fakes.append(fake)
    address = ("127.0.0.1", fake.port)
    peer.sendto(lp.encode(lp.Hello("test", lp.VERSION)), address)
    assert isinstance(receive(peer), lp.Ready)
    return fake, address


def receive(peer):
    datagram, _ = peer.recvfrom(4096)
    return lp.decode(datagram)


def receive_rx(peer, timeout_s: float = 1.0) -> list[lp.Rx]:
    peer.settimeout(timeout_s)
    received = []
    try:
        while True:
            signal = receive(peer)
            if isinstance(signal, lp.Rx):
                received.append(signal)
    except socket.timeout:
        return received


def test_ready_answers_hello_with_the_tech_name(peer, fakes):
    fake = FakeNs3(port=0, tech="nr").start()
    fakes.append(fake)
    peer.sendto(lp.encode(lp.Hello("test", lp.VERSION)), ("127.0.0.1", fake.port))
    assert receive(peer).tech == "nr"


def test_hello_with_another_protocol_version_is_not_answered(peer, fakes):
    fake = FakeNs3(port=0).start()
    fakes.append(fake)
    peer.sendto(lp.encode(lp.Hello("test", lp.VERSION + 1)), ("127.0.0.1", fake.port))
    peer.settimeout(0.3)
    with pytest.raises(socket.timeout):
        receive(peer)


def test_rx_delay_is_the_fixed_air_time_plus_the_size_over_the_rate(peer, fakes):
    _, address = connect(peer, fakes, air_us=1000, rate_mbps=6.0)
    peer.sendto(lp.encode(lp.Tx(7, 0, 2956, 80)), address)
    assert receive_rx(peer, 0.3) == [lp.Rx(7, 0, 1000 + round(2956 * 8 / 6.0), 3)]


def test_loss_ratio_drops_about_that_share_of_messages(peer, fakes):
    fake, address = connect(peer, fakes, air_us=0, loss=0.3, seed=1)
    received = []
    for first in range(0, 500, 50):
        for msg_id in range(first, first + 50):
            peer.sendto(lp.encode(lp.Tx(msg_id, 0, 506, 10)), address)
        received += receive_rx(peer, 0.05)
    assert 0.25 <= 1 - len(received) / 500 <= 0.35
    assert fake.counts["dropped"] == 500 - len(received)


def test_late_messages_are_answered_after_the_late_time(peer, fakes):
    fake, address = connect(peer, fakes, air_us=0, late=1.0, late_us=200_000)
    peer.sendto(lp.encode(lp.Tx(1, 0, 506, 10)), address)
    assert receive_rx(peer, 0.1) == []
    assert receive_rx(peer, 0.3) == [lp.Rx(1, 0, 200_000, 1)]


def test_each_sender_is_answered_under_its_own_number_and_dropped_senders_never(peer, fakes):
    fake, address = connect(peer, fakes, air_us=1000, drop_senders={2}, sender_extra_us={1: 4000})
    for sender in range(3):
        peer.sendto(lp.encode(lp.Tx(9, sender, 156, 0)), address)
    assert sorted(receive_rx(peer, 0.3)) == [lp.Rx(9, 0, 1000, 1), lp.Rx(9, 1, 5000, 1)]
    assert fake.counts["dropped"] == 1


def test_a_single_part_of_a_row_can_be_dropped_by_its_msg_id_and_sender(peer, fakes):
    _, address = connect(peer, fakes, air_us=0, drop_ids={(4, 1)})
    for sender in range(2):
        peer.sendto(lp.encode(lp.Tx(4, sender, 156, 0)), address)
    assert receive_rx(peer, 0.2) == [lp.Rx(4, 0, 0, 1)]


def test_ping_is_answered_with_the_same_wall_time(peer, fakes):
    _, address = connect(peer, fakes)
    peer.sendto(lp.encode(lp.Ping(1792412345678901)), address)
    pong = receive(peer)
    assert isinstance(pong, lp.Pong) and pong.wall_us == 1792412345678901


def test_stop_ends_the_stand_in(peer, fakes):
    fake, address = connect(peer, fakes)
    peer.sendto(lp.encode(lp.Stop()), address)
    assert fake.stopped.wait(1.0)
