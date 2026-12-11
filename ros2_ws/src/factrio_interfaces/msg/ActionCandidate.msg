std_msgs/Header header
string run_id
string env                 # "real" | "sim" | "offline"
string input_source        # "live_model" | "recorded_raw" | "test_input"
string instruction
float64[] raw_output       # 모델 원출력 (이 값만으로 어댑터 통과/거부 재계산 가능)
float64[] command          # 어댑터 변환 후 로봇 명령 [j1, j2, j3, j4, gripper] 등
string unit                # 예: "rad,rad,rad,rad,m"
bool accepted              # 범위·관절한계·작업공간 검사 통과 여부
string reject_reason       # 거부 사유 (통과 시 "")
bool command_sent          # 실물 제어기로 실제 전송 여부 (dry_run·거부 시 false)
