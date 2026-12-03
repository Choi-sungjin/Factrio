cmake_minimum_required(VERSION 3.8)
project(factrio_manipulation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(factrio_interfaces REQUIRED)

add_library(arm_ik src/arm_ik.cpp)
target_include_directories(arm_ik PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_executable(pick_node src/pick_node.cpp)
target_link_libraries(pick_node
  arm_ik
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  moveit_ros_planning_interface::moveit_move_group_interface
  moveit_ros_planning_interface::moveit_planning_scene_interface
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${shape_msgs_TARGETS}
  ${trajectory_msgs_TARGETS}
  ${moveit_msgs_TARGETS}
  ${factrio_interfaces_TARGETS})

add_executable(arm_ik_check src/arm_ik_check.cpp)
target_link_libraries(arm_ik_check arm_ik)

add_executable(arm_jog_node src/arm_jog_node.cpp)
target_include_directories(arm_jog_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(arm_jog_node
  rclcpp::rclcpp
  ${builtin_interfaces_TARGETS}
  ${sensor_msgs_TARGETS}
  ${trajectory_msgs_TARGETS})

add_executable(arm_speed_tuner_node src/arm_speed_tuner_node.cpp)
target_include_directories(arm_speed_tuner_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(arm_speed_tuner_node
  rclcpp::rclcpp
  ${builtin_interfaces_TARGETS}
  ${sensor_msgs_TARGETS}
  ${trajectory_msgs_TARGETS})

add_executable(arm_limit_tuner_node src/arm_limit_tuner_node.cpp)
target_include_directories(arm_limit_tuner_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(arm_limit_tuner_node
  rclcpp::rclcpp
  ${builtin_interfaces_TARGETS}
  ${sensor_msgs_TARGETS}
  ${trajectory_msgs_TARGETS})

add_executable(wrist_cam_hud_node src/wrist_cam_hud_node.cpp)
target_include_directories(wrist_cam_hud_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS})
target_link_libraries(wrist_cam_hud_node
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${OpenCV_LIBS})

install(TARGETS
  arm_ik
  pick_node
  arm_ik_check
  arm_jog_node
  arm_speed_tuner_node
  arm_limit_tuner_node
  wrist_cam_hud_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
