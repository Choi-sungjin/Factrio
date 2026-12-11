cmake_minimum_required(VERSION 3.8)
project(factrio_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch scripts
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/write_fastdds_peers.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME write_fastdds_peers
)
install(PROGRAMS scripts/pi_arm_park.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME pi_arm_park
)
install(PROGRAMS scripts/pi_arm_unpark.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME pi_arm_unpark
)

ament_package()
