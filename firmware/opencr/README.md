# OpenCR 펌웨어 (pa18, TurtleBot3 Waffle Pi + OpenMANIPULATOR-X)

ROBOTIS `turtlebot3_ros2` OpenCR 펌웨어(보드 패키지 OpenCR 1.5.3)를 바탕으로 pa18에 맞게 고친 것.

## 빌드된 펌웨어 다운로드

[opencr_update.tar.bz2](./opencr_update.tar.bz2)에 pa18용 펌웨어 바이너리, 빌드 소스, Linux aarch64·x86_64용 `opencr_ld`가 들어 있다. 압축을 풀고 파일을 확인한다.

```bash
tar -xjf opencr_update.tar.bz2
cd opencr_update
sha256sum -c SHA256SUMS
```

설치할 때는 아래 ‘굽기’ 절처럼 브링업을 종료한 뒤, OpenCR가 연결된 호스트에서 `./update.sh /dev/ttyACM0`을 실행한다.

## 바꾼 점

| 항목 | 내용 |
|---|---|
| 베이스 흔들림 | joint1(XM430)에 Position D Gain 100을 켤 때마다 씀(주소 80, RAM, 기본 0). P·I는 그대로. `JOINT1_POSITION_D_GAIN`으로 바꿀 수 있음 |
| RC-100 수신 | Serial2(UART1)와 Serial4(UART2)를 직접 읽음. 패킷 규칙은 순정과 같음(FF 55 lo ~lo hi ~hi) |
| 수신 진단 | 제어 테이블 112 Serial2 바이트 수, 114 Serial4 바이트 수, 116 정상 패킷 수, 118 마지막 버튼 값(모두 uint16) |
| 끊김 정지 | 리모컨 패킷이 300 ms 안 오면 리모컨 속도를 0으로 |
| 6번 버튼 | 순정 "0.2 m/s 등속 전진"을 뺌(6번은 ROS 쪽에서 그리퍼 열기로 씀). 5번은 바퀴 정지 그대로 |

## 빌드

```bash
cd firmware/opencr
arduino-cli compile --fqbn OpenCR:OpenCR:OpenCR --libraries ./libraries \
  --output-dir ./out turtlebot3_manipulation_dgain
```

## 굽기 (pa18)

브링업을 먼저 끈다(`bd`: 팔을 접고 토크를 푼다).

```bash
~/opencr_ld_official/opencr_ld/opencr_ld /dev/ttyACM0 115200 turtlebot3_manipulation_dgain.ino.bin 1
```

`CRC OK`, `[OK] Download`가 나오면 끝. 그다음 `br -d`로 브링업을 다시 띄운다.
