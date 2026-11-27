WS_RAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WS_RAGE

export ROS_DOMAIN_ID=117
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://${WS_RAGE}/config/cyclonedds.xml"

source /opt/ros/humble/setup.bash
if [ -f "${WS_RAGE}/autoware/install/setup.bash" ]; then
  source "${WS_RAGE}/autoware/install/setup.bash"
fi
if [ -f "${WS_RAGE}/ros2_ws/install/setup.bash" ]; then
  source "${WS_RAGE}/ros2_ws/install/setup.bash"
fi

export AUTOWARE_DATA_PATH="${WS_RAGE}/autoware_data"
export AUTOWARE_MAP_PATH="${WS_RAGE}/map/Shinjuku-Map"
export CONFLUENT_HOME="${WS_RAGE}/confluent/confluent-7.9.10"
export NS3_HOME="${WS_RAGE}/ns-3/ns-3.48"
