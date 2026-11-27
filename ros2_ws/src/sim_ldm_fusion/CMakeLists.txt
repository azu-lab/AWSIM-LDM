cmake_minimum_required(VERSION 3.14)
project(sim_ldm_fusion)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(autoware_perception_msgs REQUIRED)

add_library(v2x_object_merger_lib src/v2x_object_merger.cpp)
target_include_directories(v2x_object_merger_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
ament_target_dependencies(v2x_object_merger_lib rclcpp autoware_perception_msgs)

add_executable(v2x_object_merger src/v2x_object_merger_main.cpp)
target_link_libraries(v2x_object_merger v2x_object_merger_lib)

install(TARGETS v2x_object_merger DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(rosgraph_msgs REQUIRED)
  ament_add_gtest(test_v2x_object_merger test/test_v2x_object_merger.cpp TIMEOUT 120)
  target_link_libraries(test_v2x_object_merger v2x_object_merger_lib)
  ament_target_dependencies(test_v2x_object_merger rosgraph_msgs)
endif()

ament_package()
