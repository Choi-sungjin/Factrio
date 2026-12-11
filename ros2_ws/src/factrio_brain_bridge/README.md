# factrio_brain_bridge

PC의 로컬 두뇌 서버(Qwen2.5-1.5B 두뇌 v5, `learning/brain/brain_server.py`)와 분리수거 미션 노드(`recycling_mission_node`)를 잇는 다리 노드입니다. 미션 노드 코드는 고치지 않고 토픽만 씁니다. 클라우드 API는 쓰지 않습니다.

| 토픽 | 방향 | 내용 |
|---|---|---|
| `/brain/instruction` (`std_msgs/String`) | 받음 | 사용자 한국어 명령 |
| `/recycling_mission/instruction` (`std_msgs/String`) | 보냄 | 두뇌가 분리수거로 판단하면 미션 노드가 알아듣는 명령(`캔만 분리수거해줘`, 전부면 `자율주행 분리수거해줘`). 종류가 둘이면 하나씩 차례로 |
| `/recycling_mission/cancel` (`std_msgs/Empty`) | 보냄 | 멈춤 말(멈춰·정지·그만) |
| `/mission/events` (`factrio_interfaces/RunEvent`) | 받음 | 미션 사건. 끝(`MISSION_DONE` 등)이 오면 두뇌에 결과 보고를 묻는다 |
| `/brain/reply` (`std_msgs/String`) | 보냄 | 두뇌의 답·되묻기·결과 보고 |
| `/brain/decision` (`std_msgs/String`) | 보냄 | 두뇌 판단 JSON(기록용) |

파라미터: `brain_url`(없으면 `FACTRIO_BRAIN_URL`, 기본 `http://localhost:47620`), `timeout_s`(40), `mission_timeout_s`(1800), `all_instruction`(`자율주행 분리수거해줘`).

```bash
python3 learning/brain/brain_server.py --port 47620                     # PC
FACTRIO_BRAIN_URL=http://<PC 주소>:47620 scripts/brain_bridge.sh          # 로봇
scripts/brain_say.sh "페트병이랑 종이팩 치워줘"
ros2 topic echo /brain/reply
```

움직임은 미션 노드의 `dry_run` 설정을 따릅니다. 다리 노드만 띄워서는 로봇이 움직이지 않습니다.
