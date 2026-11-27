#!/usr/bin/env bash
set -euo pipefail

WS_RAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFLUENT_HOME="${CONFLUENT_HOME:-${WS_RAGE}/confluent/confluent-7.9.10}"
TEMPLATE_DIR="${WS_RAGE}/ldm_server/config"
DATA_DIR="${WS_RAGE}/confluent/data"
RUN_DIR="${WS_RAGE}/confluent/run"

SERVICES=(zookeeper kafka ksqldb kafka-rest)

declare -A START_CMD=(
  [zookeeper]="zookeeper-server-start"
  [kafka]="kafka-server-start"
  [ksqldb]="ksql-server-start"
  [kafka-rest]="kafka-rest-start"
)
declare -A CONFIG=(
  [zookeeper]="zookeeper.properties"
  [kafka]="server.properties"
  [ksqldb]="ksql-server.properties"
  [kafka-rest]="kafka-rest.properties"
)
declare -A PORT=(
  [zookeeper]=2181
  [kafka]=9092
  [ksqldb]=8088
  [kafka-rest]=8082
)

render_configs() {
  mkdir -p "${RUN_DIR}" "${DATA_DIR}"
  local name
  for name in "${SERVICES[@]}"; do
    sed "s|@DATA_DIR@|${DATA_DIR}|g" "${TEMPLATE_DIR}/${CONFIG[$name]}" > "${RUN_DIR}/${CONFIG[$name]}"
  done
}

is_port_open() {
  (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

wait_port() {
  local name="$1" timeout_s=120 waited=0
  until is_port_open "${PORT[$name]}"; do
    if (( waited >= timeout_s )); then
      echo "${name}: port ${PORT[$name]} did not open within ${timeout_s}s (log: ${DATA_DIR}/logs/${name})" >&2
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
  done
}

start_service() {
  local name="$1" pid_file="${RUN_DIR}/${1}.pid"
  if [[ -f "${pid_file}" ]] && kill -0 "$(cat "${pid_file}")" 2>/dev/null; then
    echo "${name}: already running (pid $(cat "${pid_file}"))"
    return 0
  fi
  if is_port_open "${PORT[$name]}"; then
    echo "${name}: port ${PORT[$name]} is used by another process" >&2
    return 1
  fi
  mkdir -p "${DATA_DIR}/logs/${name}"
  LOG_DIR="${DATA_DIR}/logs/${name}" nohup "${CONFLUENT_HOME}/bin/${START_CMD[$name]}" \
    "${RUN_DIR}/${CONFIG[$name]}" >> "${DATA_DIR}/logs/${name}/stdout.log" 2>&1 &
  echo $! > "${pid_file}"
  wait_port "${name}"
  echo "${name}: started (pid $(cat "${pid_file}"), port ${PORT[$name]})"
}

stop_service() {
  local name="$1" pid_file="${RUN_DIR}/${1}.pid" grace_s="${2:-60}"
  if [[ ! -f "${pid_file}" ]]; then
    echo "${name}: not running"
    return 0
  fi
  local pid waited=0
  pid="$(cat "${pid_file}")"
  if kill -0 "${pid}" 2>/dev/null; then
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill -TERM "${pid}" 2>/dev/null || true
    while kill -0 "${pid}" 2>/dev/null && (( waited < grace_s )); do
      sleep 1
      waited=$((waited + 1))
    done
    if kill -0 "${pid}" 2>/dev/null; then
      pkill -KILL -P "${pid}" 2>/dev/null || true
      kill -KILL "${pid}" 2>/dev/null || true
      while kill -0 "${pid}" 2>/dev/null; do sleep 0.2; done
      rm -f "${pid_file}"
      echo "${name}: killed after ${waited} s"
      return 0
    fi
  fi
  rm -f "${pid_file}"
  echo "${name}: stopped (${waited} s)"
}

case "${1:-}" in
  start)
    render_configs
    for name in "${SERVICES[@]}"; do start_service "${name}"; done
    ;;
  stop)
    for (( i=${#SERVICES[@]}-1; i>=0; i-- )); do stop_service "${SERVICES[$i]}"; done
    ;;
  status)
    for name in "${SERVICES[@]}"; do
      if is_port_open "${PORT[$name]}"; then echo "${name}: up (port ${PORT[$name]})"; else echo "${name}: down"; fi
    done
    ;;
  reset)
    for (( i=${#SERVICES[@]}-1; i>=0; i-- )); do stop_service "${SERVICES[$i]}" 5; done
    rm -rf "${DATA_DIR}/zookeeper" "${DATA_DIR}/kafka-logs" "${DATA_DIR}/ksql-streams"
    echo "data cleared: ${DATA_DIR}"
    ;;
  *)
    echo "usage: $0 start|stop|status|reset" >&2
    exit 2
    ;;
esac
