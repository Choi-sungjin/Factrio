# pa18 크로스 빌드 (PC → 라즈베리 파이)

pa18에서 `factrio_brain_mission`을 직접 빌드하면 14분쯤 걸리고, 큰 번역 단위 하나에서 컴파일러가 1.5 GB까지 먹는다.
RAM 3.7 GB에 스왑이 없어서 브링업과 같이 돌리면 응답이 끊길 위험이 있다.
그래서 PC(x86_64)에서 aarch64용으로 크로스 빌드하고, 결과물(`install/<패키지>`)만 pa18로 복사한다.

런치 파일만 보내는 방식으로는 안 된다. 노드는 CPU에 맞게 컴파일된 실행 파일이라 PC용(x86_64)은 pa18에서 돌지 않는다.

## 구성

| 파일 | 하는 일 |
|---|---|
| `Dockerfile.sysroot` | arm64 Ubuntu 26.04 + ROS lyrical 의존 패키지 + `factrio_interfaces` (QEMU로 만든다) |
| `Dockerfile.cross` | x86 Ubuntu 26.04 + `aarch64-linux-gnu-g++-15` + colcon. sysroot를 pa18과 같은 절대 경로로 보이게 링크 |
| `toolchain-aarch64.cmake` | CMake 크로스 설정(sysroot, 컴파일러, 링크 경로) |
| `build_sysroot.sh` | sysroot 이미지를 만들고 `~/.cache/factrio/pa18_sysroot`로 푼다(처음 한 번) |
| `sync_from_pa18.sh` | pa18과 버전·메시지 정의 비교, pa18의 `factrio_interfaces` install로 교체. `--full`이면 ROS·라이브러리 통째로 |
| `match_ros_to_pa18.sh` | sysroot의 ROS 패키지 중 pa18과 상위 버전이 다른 것만 pa18 파일로 바꿔 끼운다(`--apply`). QEMU 이미지도 갱신 |
| `cross_build.sh` | 크로스 빌드. 결과는 `~/.cache/factrio/pa18_brain_ws/install` |
| `qemu_check.sh` | 결과물을 arm64 컨테이너에서 띄워 본다(네트워크 없음, `ROS_DOMAIN_ID=77`, `dry_run:=true`) |
| `deploy.sh` | pa18 `~/factrio_brain_ws/install`·`src`에 rsync, `--restart dry|real`이면 노드 다시 켜기 |

경로는 `env.sh`에서 환경 변수로 바꿀 수 있다(`PA18_SYSROOT`, `PA18_CROSS_WS`, `PA18_HOST`, `PA18_PKGS`).

## 처음 한 번 (PC만 있으면 된다)

```bash
cd ~/factory/Factrio-nav
docker build -f tools/pa18_cross/Dockerfile.cross -t factrio/pa18-cross:26.04 tools/pa18_cross
tools/pa18_cross/build_sysroot.sh
```

## pa18을 처음 다시 연결했을 때 한 번

```bash
tools/pa18_cross/sync_from_pa18.sh          # 버전 비교 + factrio_interfaces 교체
tools/pa18_cross/sync_from_pa18.sh --full   # 버전이 다르다고 나오면
tools/pa18_cross/match_ros_to_pa18.sh --apply   # ROS 패키지 버전만 다르면(이쪽이 빠르다)
```

2026-12-07에 겪은 일: sysroot를 apt로 새로 받아서 ros2_control 6.14·realtime_tools 5.6이 들어갔는데, pa18은 6.10.1·5.4.0이었다.
6.14 헤더로 빌드한 `GyroDiffDriveController`가 pa18에서 첫 update 때 `bad_function_call`로 꺼졌다.
`sync_from_pa18.sh`의 핵심 패키지 비교는 "모두 같음"이었다. 그래서 지금은 `ros-lyrical-*` 전체를 비교한다.
pa18 쪽을 올리지 않은 이유는 pa18에서 직접 빌드한 `turtlebot3_manipulation_hardware`가 같은 이유로 깨지기 때문이다.

PC에서 만든 sysroot는 "pa18이 Ubuntu 26.04 arm64 + apt로 깐 ROS lyrical"이라는 가정으로 만들었다.
근거는 pa18 컴파일러 경로(`/usr/libexec/gcc/aarch64-linux-gnu/15`)와 ROS 파이썬 경로(`/opt/ros/lyrical/lib/python3.14`)다.
이 스크립트가 그 가정을 실물과 맞춰 본다.

## 매번

```bash
tools/pa18_cross/cross_build.sh
tools/pa18_cross/qemu_check.sh              # 선택
tools/pa18_cross/deploy.sh --restart dry    # 또는 real, 복사만 하려면 인자 없이
```

## 실측 (2026-12-05, PC i7 24스레드)

| 항목 | 시간·크기 |
|---|---|
| sysroot 이미지 만들기(QEMU, 패키지 689개 + factrio_interfaces) | 37분, 처음 한 번 |
| sysroot 풀기 | 2.2 GB, 절대 링크 189개 → 상대 링크 |
| 크로스 빌드(미션 + 브리지 노드) | 85~86초 (pa18 직접 빌드는 미션 노드 하나에 14분 13초) |
| QEMU 확인 | 두 실행 파일 라이브러리 누락 없음, `brain_mission_node ready` |

빌드 중 `parameter passing for argument of type 'std::pair<double, double>' ... changed in GCC 10.1` 메모가 나오는데 aarch64 GCC의 ABI 안내라 무시해도 된다.

## 월요일 순서 (pa18 다시 연결)

```bash
cd ~/factory/Factrio-nav
tools/pa18_cross/sync_from_pa18.sh          # 1. OS·패키지 버전·메시지 정의 비교, factrio_interfaces 교체
tools/pa18_cross/cross_build.sh             # 2. 바뀐 sysroot로 다시 빌드
tools/pa18_cross/qemu_check.sh              # 3. 라이브러리·기동 확인
sim/pa18_twin/twin.sh up ... && sim/pa18_twin/twin.sh mission arm64   # 4. (선택) 트윈에서 같은 실행 파일 시험
tools/pa18_cross/deploy.sh --restart dry    # 5. pa18에 복사, 시험 모드로 켜기
```

그다음 pa18에서 `pick_test_drive.py`(이제 패키지에 설치됨)로 `stop_after: plan` → 전체 순서로 실물 시험한다.

## 대상 패키지 (2026-12-05 주행 스택 추가)

기본 `PA18_PKGS`: `factrio_brain_mission factrio_brain_bridge explore_lite_msgs explore_lite factrio_navigation`.
패키지 경로는 package.xml의 `<name>`으로 찾는다(explore는 `ros2_ws/src/third_party_m_explore` 아래).

- 메시지 패키지(`explore_lite_msgs`)는 rosidl 파이썬 생성기가 대상 NumPy 헤더를 요구해 순수 크로스 빌드가 안 된다.
  그래서 arm64 sysroot 컨테이너(QEMU)에서 같은 작업 공간·같은 설치 경로로 먼저 빌드한다(약 5분, 처음 한 번).
- ament·Nav2 CMake 설정에 `/usr/include/<x>` 절대 경로가 박혀 있어서(opencv4, nlohmann, uuid ...),
  크로스 컨테이너를 root로 띄워 sysroot `/usr/include` 아래 폴더를 모두 링크한 뒤 빌드하고, 결과물 소유자를 되돌린다.
- sysroot에는 `nav2-msgs`·`nav2-costmap-2d`·`slam-toolbox`·`map-msgs`·`visualization-msgs` 개발 파일을 더했다(3.9 GB).
- 실측: 다섯 패키지 127 s(메시지 패키지 제외), QEMU 확인에서 실행 파일 전부 라이브러리 누락 없음.

pa18에서 실행하려면 바이너리로 `ros-lyrical-navigation2 ros-lyrical-nav2-bringup ros-lyrical-slam-toolbox ros-lyrical-laser-filters ros-lyrical-twist-mux`를 깔아야 한다.

## 주의

- 크로스 빌드는 컨테이너 안에서 pa18과 같은 `/home/pa18/factrio_brain_ws`에서 한다. ament `local_setup`에 설치 경로가 절대 경로로 들어가기 때문이다. 그래서 `install/<패키지>`를 그대로 덮어써도 맞다.
- 메시지 구조가 pa18과 다르면 실행 중에 깨진다. `sync_from_pa18.sh`가 메시지 정의를 비교하고, pa18에 설치된 `factrio_interfaces`로 바꿔 끼운다.
- CMakeLists의 GCC 메모리 절약 옵션(ggc)은 빌드하는 기계가 aarch64일 때만 붙는다(`CMAKE_HOST_SYSTEM_PROCESSOR`). pa18에서 직접 빌드하는 예비 경로는 예전처럼 쓸 수 있다.
- 크로스 빌드는 `Release`(-O3)다. pa18 직접 빌드는 빌드 종류를 정하지 않아 최적화 없이 컴파일됐다.
