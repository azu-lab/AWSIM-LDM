import http.client
import json
import time
from collections.abc import Iterator

DELIMITED = "application/vnd.ksqlapi.delimited.v1"


class PushQueryError(RuntimeError):
    pass


def now_us() -> int:
    return time.time_ns() // 1000


def parse_header(line: bytes) -> list[str]:
    header = json.loads(line)
    if "columnNames" not in header:
        raise PushQueryError(f"push query was not accepted: {header}")
    return header["columnNames"]


def parse_row(line: bytes) -> list:
    values = json.loads(line)
    if not isinstance(values, list):
        raise PushQueryError(f"push query failed: {values}")
    return values


class PushQuery:
    def __init__(self, host: str, port: int, sql: str, properties: dict | None = None, timeout_s: float = 10.0):
        self._host = host
        self._port = port
        self._body = json.dumps({"sql": sql, "properties": properties or {}}).encode()
        self._timeout_s = timeout_s
        self._connection = None
        self._response = None
        self.column_names: list[str] = []

    def open(self) -> None:
        self._connection = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout_s)
        self._connection.request("POST", "/query-stream", body=self._body,
                                 headers={"Content-Type": "application/vnd.ksql.v1+json", "Accept": DELIMITED})
        self._response = self._connection.getresponse()
        if self._response.status != 200:
            raise PushQueryError(f"HTTP {self._response.status}: {self._response.read()[:2000]!r}")
        self.column_names = parse_header(self._response.readline())
        self._connection.sock.settimeout(None)

    def lines(self) -> Iterator[tuple[int, bytes]]:
        while True:
            line = self._response.readline()
            t_recv_us = now_us()
            if not line:
                return
            line = line.rstrip(b"\r\n")
            if line.strip():
                yield t_recv_us, line

    def rows(self) -> Iterator[tuple[int, list]]:
        for t_recv_us, line in self.lines():
            yield t_recv_us, parse_row(line)

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
