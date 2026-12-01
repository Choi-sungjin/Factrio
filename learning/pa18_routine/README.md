# PA18 팔 복귀·전진 루틴 학습

PC에서 `st → dr → st → fr → st` 네 구간을 순서대로 재생하며 시간을 줄이는 경로를 찾는다. 대기자세는 `st`, PA18에서 기록한 관절 자세는 `dr`, 저장한 전진 경로의 끝은 `fr`다. 바퀴와 그리퍼는 고정한다. 이 프로그램은 CPU에서만 실행하며 ROS나 로봇 연결을 사용하지 않는다.

## 실행

Ubuntu 24.04, Python 3.12 기준이다. 아래 명령을 저장소 루트에서 실행한다.

```bash
sudo apt-get install -y g++ libfcl-dev libeigen3-dev libssl-dev python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install -r learning/pa18_routine/requirements.txt
.venv/bin/python learning/pa18_routine/train.py --quick --workers 3
```

`--quick`은 기본 후보, 기존 전체 탐색에서 선택된 후보, 중간 정지 포함 후보를 한 번씩 검사한다. 전체 학습은 아래처럼 실행한다. 세대마다 12개씩 총 36개 후보를 평가하며 다음 세대의 분포는 상위 네 후보로 갱신한다.

```bash
.venv/bin/python learning/pa18_routine/train.py --workers 6 --out learning/pa18_routine/run/full
```

## 평가 기준과 결과

- Ruckig(러킥)으로 구간의 진행 속도를 정하고 속도·가속도·저크, 팔꿈치 경로, 전진 속도 배율, 첫 구간 중간 정지 여부를 탐색한다. 보상은 `100 − 소요 시간(초) − 4 × 중간 정지 횟수 − 2 × 중간 정지 시간(초)`이다. 출발 허용 범위를 벗어난 뒤 목표 범위 밖에서 모든 관절의 속도가 0.03 rad/s 미만인 상태가 0.15초 이상 지속되면 중간 정지로 센다.
- 저장된 장면의 카메라·튜브·라이다·차체 여유, 관절 범위와 바닥 여유를 검사한다. 손목·그리퍼와 베이스 쪽 두 링크의 간격은 실기 PA18의 충돌 메시로 계산한다. 그리퍼 메시에는 양쪽 손가락의 이동 범위도 포함되어 있다. 구간 도착 허용오차는 관절별 5°이며 전진 끝에서는 공구 끝 위치 오차 8 mm도 적용한다.
- 후보 탐색은 50 ms 간격으로 검사한다. 상위 후보는 기본 관절 지연과 두 가지 지연 변형에서 10 ms 간격으로 다시 검사하며 세 경우를 모두 통과해야 선택한다. 결과는 저장된 장면에서 계산한 값이다. 접촉력과 모터 진동은 평가 범위에서 제외한다.
- 기본 출력 위치는 이 디렉터리의 `run/`이다. `results.json`에는 기본 경로, 후보 점수, 검증 결과 및 선택 여부가 들어 있다. 통과한 후보가 있으면 `routine.npz`에도 구간별 J1~J4 명령(`*_command`)과 지연 모델의 응답(`*_measured`)을 라디안 단위로 쓴다. `dt`는 샘플 간격(초)이다. 통과한 후보가 없으면 `selected`는 `null`이며 종료 코드는 1이다.

학습기는 같은 저장소의 [전진 장면과 기하 코드](../../robot/pa18/native_fr/) 및 [자체 충돌 검사 메시](../../robot/pa18/st_return/meshes.npz)를 읽는다.
