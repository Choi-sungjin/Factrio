# PC(x86_64) → pa18(aarch64) 크로스 컴파일 툴체인. /sysroot = pa18 루트 파일 시스템 사본.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_SYSROOT /sysroot)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc-15)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++-15)
set(CMAKE_FIND_ROOT_PATH /sysroot)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)   # python3 등 빌드 도구는 PC 것
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)    # /opt/ros, /home/pa18은 같은 경로로 연결돼 있다
# 간접 의존 공유 라이브러리(DT_NEEDED)를 링크 때 찾는 곳
set(_rl "-Wl,-rpath-link,/sysroot/opt/ros/lyrical/lib -Wl,-rpath-link,/sysroot/usr/lib/aarch64-linux-gnu")
string(APPEND _rl " -Wl,-rpath-link,/home/pa18/Factrio/ros2_ws/install/factrio_interfaces/lib")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${_rl}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_rl}")
