cmake_minimum_required(VERSION 3.8)
project(factrio_mission)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(control_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc aruco)
find_package(factrio_interfaces REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(std_srvs REQUIRED)
find_package(nlohmann_json REQUIRED)

add_executable(mission_node src/mission_node.cpp)
target_include_directories(mission_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(mission_node
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  tf2_ros::tf2_ros
  ${std_msgs_TARGETS}
  ${control_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${trajectory_msgs_TARGETS}
  ${nav2_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${factrio_interfaces_TARGETS}
  ${OpenCV_LIBS}
  nlohmann_json::nlohmann_json)
install(TARGETS mission_node DESTINATION lib/${PROJECT_NAME})

# Next search viewpoint over unseen floor (ROS-free planner + service node)
find_package(ament_index_cpp REQUIRED)
add_library(viewpoint_planner STATIC src/viewpoint_planner.cpp)
set_target_properties(viewpoint_planner PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(viewpoint_planner PRIVATE -O2)  # candidate x frame x LoS loop; colcon default is -O0
target_include_directories(viewpoint_planner PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(viewpoint_planner PUBLIC nlohmann_json::nlohmann_json opencv_core opencv_imgproc)
add_executable(viewpoint_planner_node src/viewpoint_planner_node.cpp)
target_link_libraries(viewpoint_planner_node
  viewpoint_planner
  rclcpp::rclcpp
  tf2_ros::tf2_ros
  ament_index_cpp::ament_index_cpp
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${factrio_interfaces_TARGETS})
install(TARGETS viewpoint_planner_node DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  enable_testing()
  add_executable(test_recovery_geometry test/test_recovery_geometry.cpp)
  target_include_directories(test_recovery_geometry PRIVATE include)
  # Assertions must stay active in Release builds too.
  target_compile_options(test_recovery_geometry PRIVATE -UNDEBUG)
  add_test(NAME recovery_geometry COMMAND test_recovery_geometry)
endif()

ament_package()
