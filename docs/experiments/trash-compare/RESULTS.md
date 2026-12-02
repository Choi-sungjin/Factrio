# 쓰레기 분리수거 비교 실험 결과 (Isaac Sim)

- 같은 배치 9개(시드 5000, 방 3개 × 3회차, 회차마다 캔·페트병·종이팩 3개)를 모든 조건이 똑같이 수행.
- 주행·AprilTag로 수거함 찾기·처리 순서는 공통. 비교 대상은 "pick up the X" / "put the X in the bin" 팔 동작.
- 시간: 시뮬 = 물리 시간(동작), 응답 대기 = 정책 호출 벽시계 시간(시뮬은 멈춤), 실물 환산 = 둘의 합(로봇이 서서 답을 기다린다고 볼 때).
- 비용은 API 응답 usage × 공식 단가(2026-11-30 확인) 추정치.

## 조건별 요약 (회차 평균)

| 조건 | 쓰레기 성공 | 회차 전부 성공 | 캔 | 페트병 | 종이팩 | 시뮬 s | 응답 대기 s | 실물 환산 s | 집기 s | 놓기 s | API 호출 | API 비용 | 성공 1개당 | 평균 응답 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 교사 (정답 좌표 IK, 고정 궤적 기준) | 17/27 (63%) | 2/9 | 2/9 | 8/9 | 7/9 | 211.2 | 0.0 | 211.2 | 10.0 | 5.7 | - | - | - | - |
| GPT-6.2 Astra (추론 low) | 19/27 (70%) | 4/9 | 7/9 | 8/9 | 4/9 | 189.5 | 283.1 | 472.6 | 7.1 | 2.8 | 534 | $6.50 | $0.34 | 4.7 |
| GPT-6.2 Sol ultrafast (추론 low) | 17/27 (63%) | 2/9 | 4/9 | 8/9 | 5/9 | 193.6 | 179.8 | 373.4 | 7.8 | 2.6 | 563 | $5.32 | $0.31 | 2.8 |
| SmolVLA (시연 240개로 미세조정, 4스텝마다 추론) | 3/27 (11%) | 0/9 | 1/9 | 1/9 | 1/9 | 225.8 | 12.8 | 238.6 | 11.5 | 9.0 | - | - | - | - |
| SmolVLA (같은 모델, 매 스텝 재추론) | 4/27 (15%) | 0/9 | 2/9 | 2/9 | 0/9 | 225.4 | 27.7 | 253.2 | 11.5 | 9.0 | - | - | - | - |

## 실패 단계

| 조건 | 성공 | 운반 중 떨어뜨림 | 집기 실패 | 놓기 실패 | 주행·태그 |
|---|---|---|---|---|---|
| 교사 (정답 좌표 IK, 고정 궤적 기준) | 17 | 7 | 0 | 3 | 0 |
| GPT-6.2 Astra (추론 low) | 19 | 6 | 1 | 1 | 0 |
| GPT-6.2 Sol ultrafast (추론 low) | 17 | 3 | 5 | 2 | 0 |
| SmolVLA (시연 240개로 미세조정, 4스텝마다 추론) | 3 | 3 | 21 | 0 | 0 |
| SmolVLA (같은 모델, 매 스텝 재추론) | 4 | 6 | 17 | 0 | 0 |

## 같은 배치끼리 비교 (회차별 성공 수 / 3)

| 배치 (방, 회차) | 처리 순서 | teacher | astra-low | sol-ultrafast | smolvla | smolvla-n1 |
|---|---|---|---|---|---|---|
| 방 0, 회차 1 | 페트병→종이팩→캔 | 2 (○ ○ ×) | 3 (○ ○ ○) | 1 (○ × ×) | 0 (× × ×) | 0 (× × ×) |
| 방 0, 회차 2 | 페트병→캔→종이팩 | 2 (○ × ○) | 2 (○ ○ ×) | 2 (○ ○ ×) | 0 (× × ×) | 1 (○ × ×) |
| 방 0, 회차 3 | 캔→페트병→종이팩 | 2 (× ○ ○) | 3 (○ ○ ○) | 0 (× × ×) | 0 (× × ×) | 1 (○ × ×) |
| 방 1, 회차 1 | 페트병→종이팩→캔 | 2 (○ ○ ×) | 3 (○ ○ ○) | 2 (○ ○ ×) | 0 (× × ×) | 0 (× × ×) |
| 방 1, 회차 2 | 종이팩→캔→페트병 | 0 (× × ×) | 0 (× × ×) | 2 (○ × ○) | 2 (○ ○ ×) | 0 (× × ×) |
| 방 1, 회차 3 | 캔→종이팩→페트병 | 1 (× × ○) | 2 (○ × ○) | 3 (○ ○ ○) | 0 (× × ×) | 0 (× × ×) |
| 방 2, 회차 1 | 페트병→종이팩→캔 | 2 (○ ○ ×) | 1 (○ × ×) | 2 (○ ○ ×) | 1 (○ × ×) | 1 (○ × ×) |
| 방 2, 회차 2 | 캔→페트병→종이팩 | 3 (○ ○ ○) | 2 (○ ○ ×) | 2 (○ ○ ×) | 0 (× × ×) | 0 (× × ×) |
| 방 2, 회차 3 | 캔→페트병→종이팩 | 3 (○ ○ ○) | 3 (○ ○ ○) | 3 (○ ○ ○) | 0 (× × ×) | 1 (○ × ×) |

## 영상·판단 기록

영상(회차별 `video_2x.mp4`, 2배속)·bag·데이터셋·체크포인트는 용량 때문에 저장소에 넣지 않았다. 실험한 PC의 `~/factory/trash_compare/videos/`와 `~/waffle_mpx/learning_runs/trash-compare/eval-*/`에 있다.

- **교사 (정답 좌표 IK, 고정 궤적 기준)**: `teacher_room0_ep1_2of3.mp4`, `teacher_room0_ep2_2of3.mp4`, `teacher_room0_ep3_2of3.mp4`, `teacher_room1_ep1_2of3.mp4`, `teacher_room1_ep2_0of3.mp4`, `teacher_room1_ep3_1of3.mp4`, `teacher_room2_ep1_2of3.mp4`, `teacher_room2_ep2_3of3.mp4`, `teacher_room2_ep3_3of3.mp4`  · bag `/home/pa12/waffle_mpx/learning_runs/trash-compare/eval-teacher/bag`
- **GPT-6.2 Astra (추론 low)**: `astra-low_room0_ep1_3of3.mp4`, `astra-low_room0_ep2_2of3.mp4`, `astra-low_room0_ep3_3of3.mp4`, `astra-low_room1_ep1_3of3.mp4`, `astra-low_room1_ep2_0of3.mp4`, `astra-low_room1_ep3_2of3.mp4`, `astra-low_room2_ep1_1of3.mp4`, `astra-low_room2_ep2_2of3.mp4`, `astra-low_room2_ep3_3of3.mp4`  · bag `/home/pa12/waffle_mpx/learning_runs/trash-compare/eval-gpt-astra-low/bag`
- **GPT-6.2 Sol ultrafast (추론 low)**: `sol-ultrafast_room0_ep1_1of3.mp4`, `sol-ultrafast_room0_ep2_2of3.mp4`, `sol-ultrafast_room0_ep3_0of3.mp4`, `sol-ultrafast_room1_ep1_2of3.mp4`, `sol-ultrafast_room1_ep2_2of3.mp4`, `sol-ultrafast_room1_ep3_3of3.mp4`, `sol-ultrafast_room2_ep1_2of3.mp4`, `sol-ultrafast_room2_ep2_2of3.mp4`, `sol-ultrafast_room2_ep3_3of3.mp4`  · bag `/home/pa12/waffle_mpx/learning_runs/trash-compare/eval-gpt-sol-ultrafast/bag`
- **SmolVLA (시연 240개로 미세조정, 4스텝마다 추론)**: `smolvla_room0_ep1_0of3.mp4`, `smolvla_room0_ep2_0of3.mp4`, `smolvla_room0_ep3_0of3.mp4`, `smolvla_room1_ep1_0of3.mp4`, `smolvla_room1_ep2_2of3.mp4`, `smolvla_room1_ep3_0of3.mp4`, `smolvla_room2_ep1_1of3.mp4`, `smolvla_room2_ep2_0of3.mp4`, `smolvla_room2_ep3_0of3.mp4`  · bag `/home/pa12/waffle_mpx/learning_runs/trash-compare/eval-smolvla/bag`
- **SmolVLA (같은 모델, 매 스텝 재추론)**: `smolvla-n1_room0_ep1_0of3.mp4`, `smolvla-n1_room0_ep2_1of3.mp4`, `smolvla-n1_room0_ep3_1of3.mp4`, `smolvla-n1_room1_ep1_0of3.mp4`, `smolvla-n1_room1_ep2_0of3.mp4`, `smolvla-n1_room1_ep3_0of3.mp4`, `smolvla-n1_room2_ep1_1of3.mp4`, `smolvla-n1_room2_ep2_0of3.mp4`, `smolvla-n1_room2_ep3_1of3.mp4`  · bag `/home/pa12/waffle_mpx/learning_runs/trash-compare/eval-smolvla-n1/bag`

## 같은 배치 비교 영상

- `compare_room2_ep3_2x2.mp4`: 방 2·회차 3(캔→페트병→종이팩)을 네 조건이 수행. 왼쪽 위 교사(3/3), 오른쪽 위 GPT Astra(3/3), 왼쪽 아래 GPT Sol ultrafast(3/3), 오른쪽 아래 SmolVLA 매 스텝 재추론(1/3). 2배속.
- 영상은 시뮬 시간 기준이라 GPT 응답을 기다린 시간은 멈춤으로 나오지 않는다. 각 영상 아래 자막의 "응답 대기 누적"과 "실물 환산" 숫자로 비교한다.

## 해석

1. **성공률**: GPT Astra 70%가 가장 높고, GPT Sol ultrafast와 교사(정답 좌표 고정 궤적)가 63%로 같다. SmolVLA는 11~15%다.
   쓰레기 27개 기준 95% 신뢰구간이 대략 ±18%p라서, Astra·Sol·교사 사이 차이는 이 표본으로 가리기 어렵다. GPT 두 조건과 SmolVLA의 차이는 분명하다.
2. **시간(실물 환산)**: 교사 211 s < SmolVLA 239~253 s < Sol 373 s < Astra 473 s.
   주행이 회차마다 약 146 s로 모든 조건에 공통이다. 차이는 응답 대기에서 난다: Astra 회차당 283 s(호출당 평균 4.7 s), Sol ultrafast 180 s(2.8 s), SmolVLA 13~28 s(묶음 추론 0.1 s).
   팔 동작 자체(시뮬)는 GPT가 더 짧다: 집기 7.1~7.8 s(교사 10.0 s), 놓기 2.6~2.8 s(교사 5.7 s). GPT는 큰 걸음(최대 30 mm)으로 바로 움직이고 일찍 done을 낸다.
3. **비용**: Astra 9회차 $6.50(회차당 $0.72, 성공 1개당 $0.34), Sol ultrafast $5.32(회차당 $0.59, 성공 1개당 $0.31). Sol ultrafast는 단가가 3배여도 출력이 짧아 Astra보다 싸고 1.7배 빠르다.
4. **실패 모양**: 교사·GPT는 주로 운반 중 떨어뜨림(시뮬 그리퍼 물리, 특히 캔·종이팩). SmolVLA는 집기 실패가 대부분이다 — 물체 위로 가지 않고 곧장 낮게 내려와 팔로 물체를 치거나 빈 곳에서 닫는다.
   학습 시연을 그대로 넣으면 교사 행동과 0.005~0.046 rad 안으로 같게 예측하므로 학습 버그는 아니다. 실제 실행에서 오차가 쌓여 학습 분포 밖으로 벗어나는 문제이고, 시연이 작업당 약 40개뿐인 것이 크다. 매 스텝 재추론은 11% → 15%로 조금 나아졌다.

## 한계

- 시뮬레이션(Isaac Sim 6.1, 옛 OMX 모델), 축소한 단순 형상의 쓰레기(지름 30 mm 안팎, 40 g). 실물 결과를 보장하지 않는다.
- 주행은 시뮬 정답 위치를 쓰는 공통 제어기, 수거함 위치는 AprilTag 검출(오차 평균 2 cm)로 정했다.
- GPT에는 장면 사실(받침 높이, 물체 크기, 카메라 내부·외부 파라미터, 권장 집기 방법)을 지시문으로 주었다. SmolVLA는 같은 내용을 교사 시연(성공 240개)으로 배웠다. 둘 다 전방 카메라 1대만 본다.
- GPT 응답 시간은 이 PC의 네트워크·당시 서버 상태 기준이다. 비용은 usage × 공식 단가 추정치이고, 장부 누적에는 시범·중단 실행분(Astra $2.63)이 포함된다(Astra $9.13, Sol $5.33).
- 표본이 작다(배치 9개, 쓰레기 27개).

## 파일

- 코드: `sim/trash_compare/`(실행기·GPT 제어기·SmolVLA 추론), `learning/smolvla/`(데이터셋·학습), `tools/trash_compare/`(bag 변환·비교·보고서). 실행 방법은 [sim/trash_compare/README.md](../../../sim/trash_compare/README.md).
- 정리 보고서(HTML): [report.html](report.html). 영상 링크는 실험한 PC의 로컬 경로다.
- 조건별 수치 원본: [results.json](results.json).
