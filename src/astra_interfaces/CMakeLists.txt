cmake_minimum_required(VERSION 3.20)
project(astra_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/Grasp.action"
  "action/SortMission.action"
  "srv/Inspect.srv"
  "srv/Observe.srv"
  "srv/Reach.srv"
  "srv/SortArm.srv"
  "srv/VisualStep.srv"
  DEPENDENCIES geometry_msgs)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
