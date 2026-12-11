cmake_minimum_required(VERSION 3.8)
project(factrio_policy)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc dnn)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(factrio_interfaces REQUIRED)
find_package(CURL REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Boost REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(SQLite3 REQUIRED)

# Optional ONNX Runtime C++ SDK (falls back to OpenCV cv::dnn if not installed yet)
set(ORT_SEARCH_PATHS
  "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/onnxruntime"
  "/opt/onnxruntime"
  "/usr/local"
  "/usr")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS ${ORT_SEARCH_PATHS}
  PATH_SUFFIXES include include/onnxruntime/core/session)
find_library(ONNXRUNTIME_LIB onnxruntime
  PATHS ${ORT_SEARCH_PATHS}
  PATH_SUFFIXES lib lib/x86_64-linux-gnu)

add_library(action_adapter src/action_adapter.cpp)
target_include_directories(action_adapter PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_library(curobo_rag_db src/curobo_rag_db.cpp)
target_include_directories(curobo_rag_db PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(curobo_rag_db PUBLIC
  action_adapter
  nlohmann_json::nlohmann_json
  SQLite::SQLite3)

add_library(openai_client src/openai_client.cpp src/openai_ws.cpp)
target_include_directories(openai_client PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(openai_client PUBLIC CURL::libcurl nlohmann_json::nlohmann_json
  Boost::headers OpenSSL::SSL OpenSSL::Crypto)

add_library(gemini_client src/gemini_client.cpp)
target_include_directories(gemini_client PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(gemini_client PUBLIC openai_client CURL::libcurl nlohmann_json::nlohmann_json)

add_executable(gpt_action_node src/gpt_action_node.cpp)
target_link_libraries(gpt_action_node
  openai_client
  curobo_rag_db
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  ${std_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${trajectory_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${nav2_msgs_TARGETS}
  ${factrio_interfaces_TARGETS}
  ${OpenCV_LIBS})

add_executable(gemini_action_node src/gemini_action_node.cpp)
target_link_libraries(gemini_action_node
  gemini_client
  curobo_rag_db
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  ${std_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${trajectory_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${nav2_msgs_TARGETS}
  ${factrio_interfaces_TARGETS}
  ${OpenCV_LIBS})

# Dev/test tools: built only when their sources are present (not needed to run gpt_action_node)
set(POLICY_TOOLS "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/curobo_rag_test.cpp")
  add_executable(curobo_rag_test src/curobo_rag_test.cpp)
  target_link_libraries(curobo_rag_test
    openai_client
    curobo_rag_db
    rclcpp::rclcpp
    ${sensor_msgs_TARGETS}
    ${trajectory_msgs_TARGETS}
    ${factrio_interfaces_TARGETS}
    ${OpenCV_LIBS})
  list(APPEND POLICY_TOOLS curobo_rag_test)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vla_policy_node.cpp")
  add_executable(vla_policy_node src/vla_policy_node.cpp)
  target_link_libraries(vla_policy_node
    action_adapter
    rclcpp::rclcpp
    ${std_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
    ${geometry_msgs_TARGETS}
    ${nav_msgs_TARGETS}
    ${trajectory_msgs_TARGETS}
    ${factrio_interfaces_TARGETS}
    ${OpenCV_LIBS})
  if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
    message(STATUS "factrio_policy: Using ONNX Runtime (${ONNXRUNTIME_LIB})")
    target_compile_definitions(vla_policy_node PRIVATE FACTRIO_HAVE_ONNXRUNTIME=1)
    target_include_directories(vla_policy_node PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(vla_policy_node ${ONNXRUNTIME_LIB})
  else()
    message(STATUS "factrio_policy: ONNX Runtime not found, using OpenCV cv::dnn fallback")
  endif()
  list(APPEND POLICY_TOOLS vla_policy_node)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/adapter_check.cpp")
  add_executable(adapter_check src/adapter_check.cpp)
  target_link_libraries(adapter_check action_adapter)
  list(APPEND POLICY_TOOLS adapter_check)
endif()

install(TARGETS
  action_adapter
  curobo_rag_db
  openai_client
  gemini_client
  gpt_action_node
  gemini_action_node
  ${POLICY_TOOLS}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_grasp_orientation.cpp")
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_grasp_orientation test/test_grasp_orientation.cpp)
  target_include_directories(test_grasp_orientation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_rear_depth_guard.cpp")
    ament_add_gtest(test_rear_depth_guard test/test_rear_depth_guard.cpp)
    target_include_directories(test_rear_depth_guard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_rear_depth_guard ${sensor_msgs_TARGETS} ${OpenCV_LIBS})
  endif()
endif()

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

set(RAG_SQLITE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../learning/rag_db/store/curobo_smooth_arc_rag.sqlite")
if(EXISTS "${RAG_SQLITE_SRC}")
  install(FILES "${RAG_SQLITE_SRC}" DESTINATION share/${PROJECT_NAME}/rag_db)
endif()

ament_package()
