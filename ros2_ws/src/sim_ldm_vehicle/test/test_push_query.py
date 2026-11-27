import http.server
import json
import threading

import pytest

from sim_ldm_vehicle.push_query import PushQuery, PushQueryError, parse_header, parse_row

HEADER = {"queryId": "transient_VEHICLES_1", "columnNames": ["SEQ", "OBJECTS"], "columnTypes": ["BIGINT", "ARRAY"]}


def test_header_line_gives_the_column_names():
    assert parse_header(json.dumps(HEADER).encode() + b"\n") == ["SEQ", "OBJECTS"]


def test_header_without_column_names_means_the_query_was_rejected():
    with pytest.raises(PushQueryError):
        parse_header(b'{"@type":"statement_error","message":"VEHICLES does not exist"}\n')


def test_row_line_gives_the_values_in_column_order():
    assert parse_row(b'[3,[{"ID":1}]]\n') == [3, [{"ID": 1}]]


def test_row_that_is_not_an_array_is_an_error_from_ksqldb():
    with pytest.raises(PushQueryError):
        parse_row(b'{"@type":"generic_error","message":"boom"}\n')


class StreamingServer:

    def __init__(self, rows: list[bytes]):
        self.first_row_received = threading.Event()
        self.rest_sent = threading.Event()
        self.request_body = None
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def send_chunk(self, data: bytes) -> None:
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()

            def do_POST(self):
                owner.request_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.send_chunk(json.dumps(HEADER).encode() + b"\n")
                self.send_chunk(rows[0])
                owner.first_row_received.wait(timeout=5.0)
                owner.rest_sent.set()
                for data in rows[1:]:
                    self.send_chunk(data)
                self.wfile.write(b"0\r\n\r\n")

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.handle_request, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.first_row_received.set()
        self.thread.join(timeout=5.0)
        self.server.server_close()


def test_push_query_sends_the_sql_and_properties_to_query_stream():
    with StreamingServer([b"[1,[]]\n"]) as server:
        query = PushQuery("127.0.0.1", server.port, "SELECT * FROM VEHICLES EMIT CHANGES;", {"auto.offset.reset": "latest"})
        query.open()
        server.first_row_received.set()
        list(query.rows())
        query.close()
    assert server.request_body == {"sql": "SELECT * FROM VEHICLES EMIT CHANGES;",
                                   "properties": {"auto.offset.reset": "latest"}}


def test_each_row_is_returned_as_soon_as_its_line_arrives_even_if_large():
    large_row = json.dumps([1, [{"ID": i, "LABEL": "CAR"} for i in range(3000)]]).encode() + b"\n"
    with StreamingServer([large_row, b"[2,[]]\n"]) as server:
        query = PushQuery("127.0.0.1", server.port, "SELECT 1;", timeout_s=2.0)
        query.open()
        assert query.column_names == ["SEQ", "OBJECTS"]
        rows = query.rows()
        _, first = next(rows)
        assert not server.rest_sent.is_set()
        server.first_row_received.set()
        _, second = next(rows)
        assert [first[0], second[0]] == [1, 2]
        assert list(rows) == []
        query.close()
