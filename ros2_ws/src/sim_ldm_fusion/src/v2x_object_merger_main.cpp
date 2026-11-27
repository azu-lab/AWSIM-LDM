#include "sim_ldm_fusion/v2x_object_merger.hpp"

#include <rclcpp/rclcpp.hpp>

#include <memory>

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<sim_ldm_fusion::V2xObjectMerger>());
  rclcpp::shutdown();
  return 0;
}
