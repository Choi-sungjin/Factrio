cmake_minimum_required(VERSION 3.20)
project(astra_manipulation)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
set(deps rclcpp rclcpp_action ament_index_cpp astra_interfaces control_msgs geometry_msgs moveit_core moveit_msgs
  nav_msgs sensor_msgs shape_msgs std_msgs trajectory_msgs tf2 tf2_ros tf2_geometry_msgs)
foreach(dep ${deps})
  find_package(${dep} REQUIRED)
endforeach()
find_package(OpenCV REQUIRED COMPONENTS core imgproc OPTIONAL_COMPONENTS calib3d calib aruco objdetect)
if(OpenCV_VERSION VERSION_LESS 5.0.0)
  if(NOT OpenCV_calib3d_FOUND)
    message(FATAL_ERROR "OpenCV calib3d component not found")
  endif()
  if(OpenCV_VERSION VERSION_LESS 4.7.0 AND NOT OpenCV_aruco_FOUND)
    message(FATAL_ERROR "OpenCV aruco component not found")
  elseif(NOT OpenCV_aruco_FOUND AND NOT OpenCV_objdetect_FOUND)
    message(FATAL_ERROR "OpenCV aruco or objdetect component not found")
  endif()
else()
  if(NOT OpenCV_calib_FOUND OR NOT OpenCV_objdetect_FOUND)
    message(FATAL_ERROR "OpenCV calib and objdetect components not found")
  endif()
endif()

add_executable(grasp_server src/grasp_server.cpp src/arm.cpp)
target_link_libraries(grasp_server PRIVATE ament_index_cpp::ament_index_cpp moveit_core::moveit_planning_scene
  rclcpp::rclcpp rclcpp_action::rclcpp_action tf2::tf2 tf2_ros::tf2_ros tf2_geometry_msgs::tf2_geometry_msgs
  ${astra_interfaces_TARGETS} ${control_msgs_TARGETS} ${geometry_msgs_TARGETS} ${moveit_msgs_TARGETS}
  ${nav_msgs_TARGETS} ${sensor_msgs_TARGETS} ${shape_msgs_TARGETS} ${std_msgs_TARGETS} ${trajectory_msgs_TARGETS})

add_executable(grasp_vision src/grasp_vision.cpp)
target_link_libraries(grasp_vision PRIVATE rclcpp::rclcpp tf2::tf2 tf2_ros::tf2_ros tf2_geometry_msgs::tf2_geometry_msgs
  ${astra_interfaces_TARGETS} ${geometry_msgs_TARGETS} ${sensor_msgs_TARGETS} ${std_msgs_TARGETS})

add_executable(sort_vision src/sort_vision.cpp)
target_include_directories(sort_vision PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sort_vision PRIVATE rclcpp::rclcpp tf2::tf2 tf2_ros::tf2_ros tf2_geometry_msgs::tf2_geometry_msgs
  ${astra_interfaces_TARGETS} ${geometry_msgs_TARGETS} ${sensor_msgs_TARGETS} ${std_msgs_TARGETS} ${OpenCV_LIBS})

add_executable(sync_motion src/sync_motion.cpp src/arm.cpp)
target_link_libraries(sync_motion PRIVATE rclcpp::rclcpp rclcpp_action::rclcpp_action
  ${control_msgs_TARGETS} ${geometry_msgs_TARGETS} ${nav_msgs_TARGETS} ${sensor_msgs_TARGETS}
  ${trajectory_msgs_TARGETS})

install(TARGETS grasp_server grasp_vision sort_vision sync_motion DESTINATION lib/${PROJECT_NAME})
ament_package()
