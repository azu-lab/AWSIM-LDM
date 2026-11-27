CREATE STREAM IF NOT EXISTS VEHICLES_RAW (
  schema_version INT,
  category STRING,
  method STRING,
  seq BIGINT,
  cycle_size INT,
  part_index INT,
  t_extract_start_us BIGINT,
  t_extract_end_us BIGINT,
  t_ldm_recv_us BIGINT,
  sim_time STRUCT<sec INT, nanosec BIGINT>,
  objects ARRAY<STRUCT<
    id BIGINT,
    label STRING,
    position STRUCT<x DOUBLE, y DOUBLE, z DOUBLE>,
    orientation STRUCT<x DOUBLE, y DOUBLE, z DOUBLE, w DOUBLE>,
    speed DOUBLE,
    acceleration DOUBLE,
    dimensions STRUCT<x DOUBLE, y DOUBLE, z DOUBLE>,
    turn_signal STRING,
    brake_light BOOLEAN
  >>
) WITH (KAFKA_TOPIC = 'ldm.vehicle', VALUE_FORMAT = 'JSON');

CREATE STREAM IF NOT EXISTS VEHICLES
  WITH (KAFKA_TOPIC = 'ldm.vehicle.processed', VALUE_FORMAT = 'JSON', PARTITIONS = 1)
  AS SELECT
    seq,
    sim_time,
    t_extract_start_us,
    t_extract_end_us,
    t_ldm_recv_us,
    UNIX_TIMESTAMP() AS t_ksql_ms,
    objects
  FROM VEHICLES_RAW
  WHERE method = 'category'
  EMIT CHANGES;
