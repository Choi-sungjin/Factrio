std_msgs/Header header
string run_id
string class_name
string unit                        # "m" 고정 명시 (로그 출력 시 mm 병기 가능)
geometry_msgs/PointStamped camera_point   # 카메라 광학축 기준 3D 좌표
geometry_msgs/PoseStamped pose            # 로봇 기준(base_link 또는 map) 변환 좌표
float64 measured_height_m          # 깊이 기반 실측 높이 (기하 교차검증용)
