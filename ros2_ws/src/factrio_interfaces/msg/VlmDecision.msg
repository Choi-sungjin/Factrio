std_msgs/Header header
string run_id
string image_source        # "live" | "recorded"
string expected_type       # 단위시험용 사전 지정: "normal" | "ambiguous" | "absent" | ""
string instruction
string raw_output          # 모델 최초 원출력 JSON 문자열 (bag 재계산 기준)
bool hold                  # true면 후속 동작 차단
string hold_reason         # "ambiguous" | "absent" | "geom_mismatch" | ""
string target_class
int32 target_u_px          # 선택된 픽셀 좌표 (-1이면 미선택)
int32 target_v_px
