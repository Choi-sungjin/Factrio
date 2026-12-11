std_msgs/Header header
string run_id
string run_mode            # "practice" | "unit_eval" | "full_eval"
string mission_version     # 예: "v1.0"
string state               # "START" | "VLM" | "LOC3D" | "NAV" | "VLA_ACT" | "PICK" | "VERIFY" | "HOLD_STOP" | "SUCCESS" | "FAIL" | "UNVERIFIED"
string detail              # 중단/보류 사유 또는 상태 설명
float64 error_mm           # 배치/위치 오차 측정값 (해당 없으면 -1.0)
