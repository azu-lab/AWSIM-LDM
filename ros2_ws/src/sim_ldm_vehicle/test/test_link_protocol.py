import pytest

from sim_ldm_vehicle import link_protocol as lp


@pytest.mark.parametrize("signal, datagram", [
    (lp.Hello("20261022_eval2_S1", 2), b"HELLO 20261022_eval2_S1 2"),
    (lp.Ready(1200345, "wifi"), b"READY 1200345 wifi"),
    (lp.Tx(1234, 0, 2956, 80), b"TX 1234 0 2956 80"),
    (lp.Tx(1234, 3, 156, 0), b"TX 1234 3 156 0"),
    (lp.Rx(1234, 3, 4712, 3), b"RX 1234 3 4712 3"),
    (lp.Pos("ego", 12.3456, -7.0, 1.5, 8.33, -0.004), b"POS ego 12.346 -7.000 1.500 8.330 -0.004"),
    (lp.Stat(5000000, 1400, 480, 1000), b"STAT 5000000 1400 480 1000"),
    (lp.Ping(1792412345678901), b"PING 1792412345678901"),
    (lp.Pong(1792412345678901, 5000123), b"PONG 1792412345678901 5000123"),
    (lp.Stop(), b"STOP"),
])
def test_each_signal_is_one_ascii_line_of_space_separated_fields_as_in_section_4_3(signal, datagram):
    assert lp.encode(signal) == datagram


@pytest.mark.parametrize("signal", [
    lp.Hello("run", 2), lp.Ready(0, "nr"), lp.Tx(0, 4, 156, 0), lp.Rx(7, 4, 0, 1), lp.Stat(1, 2, 3, 4), lp.Ping(5),
    lp.Pong(5, 6), lp.Stop(),
])
def test_decoding_an_encoded_signal_gives_it_back(signal):
    assert lp.decode(lp.encode(signal)) == signal


def test_position_and_velocity_are_sent_in_millimetres():
    pos = lp.decode(lp.encode(lp.Pos("ego", 1.23449, 2.0, 1.5, -3.21051, 0.0)))
    assert (pos.x, pos.vx) == (1.234, -3.211)


def test_protocol_version_is_2_which_names_the_sender_in_tx_and_rx():
    assert lp.VERSION == 2
    assert lp.Tx._fields == ("msg_id", "sender", "n_bytes", "n_objects")
    assert lp.Rx._fields == ("msg_id", "sender", "air_us", "n_seg")


@pytest.mark.parametrize("datagram", [
    b"", b"HELLO", b"BYE 1", b"TX 1 2 3", b"TX 1 2 3 4 5", b"RX one 0 2 3", b"RX 1 2 3", b"POS ego 1 2 3 4",
    b"READY 12.5 wifi", "TX 1 0 2 é".encode("utf-8"),
])
def test_malformed_datagram_is_rejected(datagram):
    with pytest.raises(lp.ProtocolError):
        lp.decode(datagram)


@pytest.mark.parametrize("run_id", ["two words", "", "tab\there"])
def test_field_with_whitespace_cannot_be_encoded(run_id):
    with pytest.raises(lp.ProtocolError):
        lp.encode(lp.Hello(run_id, 1))


@pytest.mark.parametrize("n_bytes, n_seg", [(1, 1), (156, 1), (1400, 1), (1401, 2), (2956, 3), (5756, 5),
                                             (61200, 44)])
def test_message_is_split_into_1400_byte_segments(n_bytes, n_seg):
    assert lp.n_segments(n_bytes) == n_seg
