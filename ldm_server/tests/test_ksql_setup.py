import re

from ldm_server.ksql_setup import SQL_FILES, TOPICS, split_statements


def test_every_stream_reads_or_writes_a_created_topic():
    topics = set()
    for sql in SQL_FILES:
        for statement in split_statements(sql.read_text()):
            topics.update(re.findall(r"KAFKA_TOPIC\s*=\s*'([^']+)'", statement))
    assert topics == set(TOPICS)


def test_pedestrian_streams_have_the_same_columns_as_vehicle_streams():
    def columns(name):
        text = next(sql.read_text() for sql in SQL_FILES if name in sql.name)
        raw, processed = split_statements(text)
        return re.sub(r"VEHICLES|PEDESTRIANS|vehicle|pedestrian", "X", raw), \
            re.sub(r"VEHICLES|PEDESTRIANS|vehicle|pedestrian", "X", processed)

    assert columns("pedestrians") == columns("vehicles")
