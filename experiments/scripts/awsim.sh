#!/usr/bin/env bash
set -euo pipefail
WS_RAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=117
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://${WS_RAGE}/config/cyclonedds.xml"

exec "${SIM_LDM_AWSIM_BIN:-${WS_RAGE}/AWSIM_v2/Build/SimLdm/AWSIM.x86_64}" "$@"
