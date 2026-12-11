cmake_minimum_required(VERSION 3.8)
project(factrio_navigation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
# 컴파일하는 기계 기준(HOST): pa18에서 직접 빌드할 때만 GCC 메모리 절약(PC 크로스 빌드에는 안 붙는다)
if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "aarch64|arm" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_compile_options(--param=ggc-min-expand=10 --param=ggc-min-heapsize=65536)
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

  # Re-seeds AMCL's start pose with spread and runs nomotion updates while standing (navigation.launch.xml)
  find_package(std_srvs REQUIRED)
  add_executable(amcl_settle_node src/amcl_settle_node.cpp)
  target_link_libraries(amcl_settle_node
    rclcpp::rclcpp
    ${geometry_msgs_TARGETS}
    ${nav_msgs_TARGETS}
    ${std_srvs_TARGETS})
  install(TARGETS amcl_settle_node DESTINATION lib/${PROJECT_NAME})

  # /mission/hold gate between collision_monitor and /cmd_vel (navigation.launch.xml)
  find_package(std_msgs REQUIRED)
  add_executable(cmd_vel_hold_node src/cmd_vel_hold_node.cpp)
  target_link_libraries(cmd_vel_hold_node
    rclcpp::rclcpp
    ${geometry_msgs_TARGETS}
    ${std_msgs_TARGETS})
  install(TARGETS cmd_vel_hold_node DESTINATION lib/${PROJECT_NAME})

  # /scan minus own-body returns (< 0.12 m) for collision_monitor (navigation.launch.xml)
  add_executable(scan_range_filter_node src/scan_range_filter_node.cpp)
  target_link_libraries(scan_range_filter_node
    rclcpp::rclcpp
    ${sensor_msgs_TARGETS})
  install(TARGETS scan_range_filter_node DESTINATION lib/${PROJECT_NAME})

  # RESET + STARTUP of a Nav2 lifecycle manager whose bringup aborted (navigation.launch.xml)
  add_executable(nav_startup_watchdog_node src/nav_startup_watchdog_node.cpp)
  target_link_libraries(nav_startup_watchdog_node
    rclcpp::rclcpp
    ${nav2_msgs_TARGETS}
    ${std_srvs_TARGETS})
  install(TARGETS nav_startup_watchdog_node DESTINATION lib/${PROJECT_NAME})
endif()

# Costmap layer for camera-marked floor trash (below the LiDAR plane). PC only, like Nav2 itself.
find_package(nav2_costmap_2d QUIET)
if(nav2_costmap_2d_FOUND)
  find_package(pluginlib REQUIRED)
  find_package(nav2_ros_common REQUIRED)
  find_package(tf2_geometry_msgs REQUIRED)
  add_library(trash_mark_layer SHARED src/trash_mark_layer.cpp)
  target_link_libraries(trash_mark_layer
    nav2_costmap_2d::nav2_costmap_2d_core
    nav2_ros_common::nav2_ros_common
    pluginlib::pluginlib
    tf2_geometry_msgs::tf2_geometry_msgs
    ${geometry_msgs_TARGETS}
    ${factrio_interfaces_TARGETS})
  install(TARGETS trash_mark_layer
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
  pluginlib_export_plugin_description_file(nav2_costmap_2d trash_mark_layer_plugin.xml)
endif()

install(PROGRAMS scripts/save_map.sh DESTINATION lib/${PROJECT_NAME})

# 주행 스택(자기 몸 필터 → slam_toolbox → explore_lite → Nav2 → twist_mux → collision_monitor, launch/bringup.launch.py)
# 노드·검사는 Nav2·slam_toolbox·explore_lite_msgs가 있을 때만 빌드한다(없으면 위 기본 노드만)
find_package(slam_toolbox QUIET)
find_package(explore_lite_msgs QUIET)
if(nav2_msgs_FOUND AND slam_toolbox_FOUND AND explore_lite_msgs_FOUND)
  find_package(std_msgs REQUIRED)
  find_package(trajectory_msgs REQUIRED)
  find_package(rcl_interfaces REQUIRED)
  find_package(action_msgs REQUIRED)
  find_package(tf2 REQUIRED)
  find_package(tf2_ros REQUIRED)
  # 주행 스택 검사 공통 라이브러리(footprint·스캔·코스트맵·Nav2 목표·결과 기록)
  add_library(factrio_nav_check SHARED src/nav_check.cpp)
  target_include_directories(factrio_nav_check PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
  target_link_libraries(factrio_nav_check PUBLIC
    rclcpp::rclcpp rclcpp_action::rclcpp_action tf2::tf2 tf2_ros::tf2_ros
    ${geometry_msgs_TARGETS} ${nav_msgs_TARGETS} ${sensor_msgs_TARGETS} ${std_msgs_TARGETS}
    ${trajectory_msgs_TARGETS} ${nav2_msgs_TARGETS})

  add_executable(explore_supervisor_node src/explore_supervisor_node.cpp)
  target_link_libraries(explore_supervisor_node factrio_nav_check
    tf2::tf2 tf2_ros::tf2_ros ${rcl_interfaces_TARGETS} ${action_msgs_TARGETS} ${slam_toolbox_TARGETS} ${explore_lite_msgs_TARGETS})

  set(CHECKS check_self_filter check_goals check_obstacle check_mux check_edge check_pick)
  foreach(c ${CHECKS})
    add_executable(${c} src/checks/${c}.cpp)
    target_link_libraries(${c} factrio_nav_check)
  endforeach()

  install(TARGETS factrio_nav_check EXPORT export_${PROJECT_NAME}
    ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
  install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
  install(TARGETS explore_supervisor_node ${CHECKS} DESTINATION lib/${PROJECT_NAME})
  install(PROGRAMS scripts/explore_then_localize.sh scripts/nav_auto.sh DESTINATION lib/${PROJECT_NAME})
  ament_export_include_directories(include/${PROJECT_NAME})
  ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
  ament_export_dependencies(rclcpp rclcpp_action tf2 tf2_ros geometry_msgs nav_msgs sensor_msgs std_msgs trajectory_msgs nav2_msgs)

  if(BUILD_TESTING)
    find_package(ament_cmake_cpplint REQUIRED)
    set(_cpplint_filters "-legal/copyright,-build/include_order,-whitespace/braces")
    string(APPEND _cpplint_filters ",-readability/braces,-whitespace/newline,-build/c++17")
    ament_cpplint(TESTNAME cpplint_nav
      src/nav_check.cpp src/explore_supervisor_node.cpp include/factrio_navigation/nav_check.hpp src/checks/
      MAX_LINE_LENGTH 130 FILTERS "${_cpplint_filters}")
  endif()
else()
  message(STATUS "factrio_navigation: Nav2·slam_toolbox·explore_lite_msgs가 없어 주행 스택 노드·검사는 빼고 빌드")
endif()

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # 기존 노드(approach_controller·motor_accel_tuner·진단 노드)는 이번 작업 범위가 아니라 cpplint·uncrustify에서 뺀다
  set(AMENT_LINT_AUTO_EXCLUDE ament_cmake_cpplint ament_cmake_uncrustify ament_cmake_copyright)
  ament_lint_auto_find_test_dependencies()
endif()

install(DIRECTORY config maps launch behavior_trees
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
