# PA18 실물 팔 ROS 작업공간

`br`이 사용하는 ROS 2 Lyrical 드라이버, 관절 범위, 그리퍼 보정값과 로봇 모델을 준비한다. 이미 PA18에서 이 구성으로 `br`이 작동한다면 [팔 명령 설치](../../../README.md)로 넘어간다.

| 파일 | 역할 |
|---|---|
| `pa18.patch` | OpenCR 하드웨어 플러그인, 팔·그리퍼 위치 변환, 그리퍼 전류 피드백, 정상 종료 시 팔 접기, MoveIt 접은 자세, 모델 및 ros2_control 설정 |
| `turtlebot3_manipulation_description/urdf/joint_limits.xacro` | PA18 실물·모의 제어의 관절별 범위와 접은 자세, Isaac용 범위 |
| `turtlebot3_manipulation_description/meshes/` | RM-X52 팔·그리퍼의 시각·충돌 형상과 LDS-03 형상 |

## 1. 설치할 장치에서 소스 준비

Git과 Bash가 있는 **PA18 Pi**에서 실행한다. PC에서 모의 제어를 검사할 때도 같은 절차를 쓸 수 있다. Factrio 저장소 루트에서 시작한다.

```bash
export WAFFLE_MPX_WS="$HOME/waffle_mpx"
bash scripts/prepare-pa18-hardware.sh "$WAFFLE_MPX_WS"
```

기존 작업공간이 있다면 첫 줄에서 `"$HOME/waffle_mpx_pa18"`처럼 새 경로를 고른다. 설치기는 비어 있거나 새로 만들 디렉터리만 받는다. 지정한 커밋에 패치와 모델 파일을 모두 적용한 뒤 `$WAFFLE_MPX_WS/src`에 소스를 놓는다. 기준 소스는 [SpartaPA/waffle-mpx-lyrical의 고정 버전](https://github.com/SpartaPA/waffle-mpx-lyrical/tree/9fbf0c14e443698347ad79e99c6ed57147b557de)이다.

## 2. 의존성 설치와 빌드

아래 의존성 설치 명령은 ROS 2 Lyrical 패키지 저장소를 등록한 Ubuntu 26.04 기준이다. 아래 명령은 팔 제어, 센서 기동, MoveIt 구성에 필요한 워크스페이스 패키지 7개를 선택한다.

```bash
sudo apt install ros-dev-tools ros-lyrical-rmw-cyclonedds-cpp
source /opt/ros/lyrical/setup.bash
cd "$WAFFLE_MPX_WS"
if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then sudo rosdep init; fi
rosdep update
packages=(turtlebot3_manipulation_bringup turtlebot3_manipulation_moveit_config)
mapfile -t paths < <(colcon list --base-paths src --packages-up-to "${packages[@]}" --paths-only)
rosdep install --from-paths "${paths[@]}" --ignore-src --rosdistro lyrical -y
CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --symlink-install --base-paths src \
  --packages-up-to "${packages[@]}" --parallel-workers 2 --cmake-args -DBUILD_TESTING=OFF
source install/local_setup.bash
```

## 3. 팔을 움직이지 않고 설치 확인

위 셸에서 설치된 모델을 XML로 펼쳐 보고 실제 컨트롤러 기동에 필요한 패키지 위치를 확인한다.

```bash
description=$(ros2 pkg prefix --share turtlebot3_manipulation_description)
xacro "$description/urdf/turtlebot3_manipulation.urdf.xacro" -o /tmp/pa18-hardware.urdf
grep -F 'gripper_feedback' /tmp/pa18-hardware.urdf
ros2 pkg prefix turtlebot3_manipulation_hardware
ros2 pkg prefix realsense2_camera
ros2 launch turtlebot3_manipulation_bringup robot.launch.py --show-args
```

`gripper_feedback`이 나오고 하드웨어 패키지 경로가 선택한 작업공간의 `install` 아래를 가리켜야 한다. 새 경로로 설치했다면 `br`을 실행할 셸에서도 `export WAFFLE_MPX_WS="$HOME/waffle_mpx_pa18"`처럼 같은 값을 설정한다.

## 4. 실물 Pi의 시리얼 권한

`br`은 Pi에서 OpenCR과 LDS를 각각 `/dev/ttyACM0`, `/dev/ttyUSB0`로 연다. OpenCR에는 ROS 2용 `turtlebot3_manipulation.opencr` 펌웨어가 필요하고, D435는 USB 3 포트에 연결한다. 포트와 권한은 **실제 장치가 연결된 Pi의 로그인 계정**으로 확인한다.

```bash
ls -l /dev/ttyACM0 /dev/ttyUSB0 /dev/serial/by-path/
id -nG
```

PA18의 두 포트는 `dialout` 그룹에 읽기·쓰기 권한이 있다. 그룹 목록에 `dialout`이 빠져 있으면 Pi에서 아래 명령을 실행한 뒤 **로그아웃하고 다시 로그인**한다. SSH라면 세션을 닫고 새로 접속한다.

```bash
sudo usermod -aG dialout "$USER"
```

다시 접속해 두 포트에 접근되는지 확인한다. 아래 검사는 장치를 움직이지 않는다.

```bash
for port in /dev/ttyACM0 /dev/ttyUSB0; do
  if [[ -r $port && -w $port ]]; then echo "$port OK"; else echo "$port 권한 또는 연결 확인"; fi
done
```

실물에서 정상 종료하면 드라이버가 팔을 접고 손목을 지지 위치로 내리는 동작을 수행할 수 있다.
