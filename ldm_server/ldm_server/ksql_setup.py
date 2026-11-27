import argparse
import json
import pathlib
import re
import time
import urllib.error
import urllib.request

from confluent_kafka.admin import AdminClient, NewTopic

SQL_DIR = pathlib.Path(__file__).resolve().parent.parent / "sql"

RETENTION_MS = 10_000
TOPICS = ["ldm.vehicle", "ldm.vehicle.processed", "ldm.pedestrian", "ldm.pedestrian.processed"]
SQL_FILES = [SQL_DIR / "vehicles.sql", SQL_DIR / "pedestrians.sql"]


def create_topics(bootstrap: str) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=10).topics)
    new = [
        NewTopic(name, num_partitions=1, replication_factor=1, config={"retention.ms": str(RETENTION_MS)})
        for name in TOPICS
        if name not in existing
    ]
    if not new:
        return
    for name, future in admin.create_topics(new).items():
        future.result()
        print(f"created topic {name}")


def split_statements(sql: str) -> list[str]:
    without_comments = re.sub(r"--[^\n]*", "", sql)
    return [stmt.strip() + ";" for stmt in without_comments.split(";") if stmt.strip()]


def wait_until_healthy(ksql_url: str, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{ksql_url}/healthcheck", timeout=5) as response:
                if json.loads(response.read()).get("isHealthy"):
                    return
        except (urllib.error.URLError, ConnectionError):
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"ksqlDB at {ksql_url} not healthy within {timeout_s}s")
        time.sleep(1.0)


def run_statement(ksql_url: str, statement: str) -> None:
    body = json.dumps({"ksql": statement, "streamsProperties": {"ksql.streams.auto.offset.reset": "latest"}}).encode()
    request = urllib.request.Request(
        f"{ksql_url}/ksql", data=body, headers={"Content-Type": "application/vnd.ksql.v1+json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read())
    status = result[0].get("commandStatus", {}).get("status", result[0].get("@type"))
    print(f"{status}: {statement.splitlines()[0]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", default="127.0.0.1:9092")
    parser.add_argument("--ksql-url", default="http://127.0.0.1:8088")
    parser.add_argument("--sql", type=pathlib.Path, nargs="+", default=SQL_FILES)
    args = parser.parse_args()

    create_topics(args.bootstrap)
    wait_until_healthy(args.ksql_url)
    for sql in args.sql:
        for statement in split_statements(sql.read_text()):
            run_statement(args.ksql_url, statement)


if __name__ == "__main__":
    main()
