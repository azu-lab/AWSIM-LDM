#!/usr/bin/env bash
set -euo pipefail
WS_RAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set +u
source "${WS_RAGE}/env.sh" > /dev/null
set -u

exec ros2 launch autoware_launch e2e_simulator.launch.xml \
  vehicle_model:=sample_vehicle \
  sensor_model:=awsim_sensor_kit \
  map_path:="${AUTOWARE_MAP_PATH}/map" \
  data_path:="${AUTOWARE_DATA_PATH}" \
  rviz:=false \
  "$@"
