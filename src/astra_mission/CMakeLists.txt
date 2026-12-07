cmake_minimum_required(VERSION 3.20)
project(astra_mission)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
set(deps rclcpp rclcpp_action ament_index_cpp astra_interfaces geometry_msgs nav_msgs nav2_msgs sensor_msgs
  std_msgs tf2 tf2_ros tf2_geometry_msgs)
foreach(dep ${deps})
  find_package(${dep} REQUIRED)
endforeach()
find_package(nlohmann_json REQUIRED)

add_executable(sort_mission src/mission.cpp)
add_executable(visual_step src/visual_step.cpp)
foreach(target sort_mission visual_step)
  target_link_libraries(${target} PRIVATE
    ament_index_cpp::ament_index_cpp
    nlohmann_json::nlohmann_json
    rclcpp::rclcpp
    rclcpp_action::rclcpp_action
    tf2::tf2
    tf2_ros::tf2_ros
    tf2_geometry_msgs::tf2_geometry_msgs
    ${astra_interfaces_TARGETS}
    ${geometry_msgs_TARGETS}
    ${nav_msgs_TARGETS}
    ${nav2_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
    ${std_msgs_TARGETS})
endforeach()

install(TARGETS sort_mission visual_step DESTINATION lib/${PROJECT_NAME})
ament_package()
