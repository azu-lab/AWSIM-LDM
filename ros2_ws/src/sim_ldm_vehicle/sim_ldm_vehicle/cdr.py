import struct

ENCAPSULATION_BYTES = 4
CDR_LE = 0x01


def stamp_and_count(serialized: bytes) -> tuple[int, int, int]:
    order = "<" if serialized[1] == CDR_LE else ">"
    sec, nanosec, frame_id_bytes = struct.unpack_from(order + "iII", serialized, ENCAPSULATION_BYTES)
    body_offset = 12 + frame_id_bytes
    body_offset += -body_offset % 4
    (count,) = struct.unpack_from(order + "I", serialized, ENCAPSULATION_BYTES + body_offset)
    return sec, nanosec, count
