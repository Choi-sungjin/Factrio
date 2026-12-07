cmake_minimum_required(VERSION 3.8)
project(factrio_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RunEvent.msg"
  "msg/VlmDecision.msg"
  "msg/ObjectPose.msg"
  "msg/ActionCandidate.msg"
  "msg/RgbdFrame.msg"
  "msg/TrashTarget.msg"
  "msg/TrashTargets.msg"
  "srv/SearchCapture.srv"
  "srv/MarkTarget.srv"
  "srv/NextViewpoint.srv"
  "action/ApproachPoint.action"
  "action/PickObject.action"
  DEPENDENCIES builtin_interfaces std_msgs geometry_msgs sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
