cmake_minimum_required(VERSION 3.8)
project(factrio_navigation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(factrio_interfaces REQUIRED)
# nav_trace_node is a PC-side tool; the robot (no Nav2 installed) builds only the base nodes.
find_package(nav2_msgs QUIET)

add_executable(approach_controller_node src/approach_controller_node.cpp)
target_link_libraries(approach_controller_node
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${factrio_interfaces_TARGETS})

add_executable(motor_accel_tuner_node src/motor_accel_tuner_node.cpp)
target_link_libraries(motor_accel_tuner_node
  rclcpp::rclcpp
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS})

# Subscribe-only heading check: encoder vs IMU vs LiDAR scan alignment during in-place turns
add_executable(odom_imu_compare_node src/odom_imu_compare_node.cpp)
target_link_libraries(odom_imu_compare_node
  rclcpp::rclcpp
  ${nav_msgs_TARGETS}
  ${sensor_msgs_TARGETS})

install(TARGETS approach_controller_node motor_accel_tuner_node odom_imu_compare_node DESTINATION lib/${PROJECT_NAME})

if(nav2_msgs_FOUND)
  find_package(rcl_interfaces REQUIRED)
  find_package(action_msgs REQUIRED)
  find_package(tf2_ros REQUIRED)
  # Subscribe-only Nav2 run trace (goal / cmd_vel stages / collision monitor / Nav2 logs / pose)
  add_executable(nav_trace_node src/nav_trace_node.cpp)
  target_link_libraries(nav_trace_node
    rclcpp::rclcpp
    tf2_ros::tf2_ros
    ${geometry_msgs_TARGETS}
    ${rcl_interfaces_TARGETS}
    ${action_msgs_TARGETS}
    ${nav2_msgs_TARGETS})
  install(TARGETS nav_trace_node DESTINATION lib/${PROJECT_NAME})
endif()

install(PROGRAMS scripts/save_map.sh DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config maps launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
