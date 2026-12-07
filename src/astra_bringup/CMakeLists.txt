cmake_minimum_required(VERSION 3.20)
project(astra_bringup)

find_package(ament_cmake REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(SIM_CONFIG ${CMAKE_CURRENT_SOURCE_DIR}/../../sim/config)
set(LAYOUT ${SIM_CONFIG}/project3_arena_quad_layout.json)
set(PROPS ${SIM_CONFIG}/mission_props.json)
set(GEN ${CMAKE_CURRENT_BINARY_DIR}/generated)

add_custom_command(
  OUTPUT ${GEN}/maps/arena.pgm ${GEN}/maps/arena.yaml ${GEN}/maps/items.pgm ${GEN}/maps/items.yaml ${GEN}/world.yaml
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/make_world.py
    --layout ${LAYOUT} --props ${PROPS} --map-dir ${GEN}/maps --world ${GEN}/world.yaml
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/make_world.py ${LAYOUT} ${PROPS})
add_custom_target(world ALL DEPENDS ${GEN}/maps/arena.pgm ${GEN}/maps/arena.yaml ${GEN}/maps/items.pgm
  ${GEN}/maps/items.yaml ${GEN}/world.yaml)

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(DIRECTORY ${GEN}/maps DESTINATION share/${PROJECT_NAME})
install(FILES ${GEN}/world.yaml ${PROPS} ${LAYOUT} DESTINATION share/${PROJECT_NAME}/config)
install(PROGRAMS tools/item_map.py DESTINATION lib/${PROJECT_NAME})
install(FILES tools/make_world.py DESTINATION lib/${PROJECT_NAME})
ament_package()
