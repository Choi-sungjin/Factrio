# 이 사본에 넣은 수정

robo-friends/m-explore-ros2 `main`(326cf8a)에서 가져왔다.

- `explore/src/explore.cpp`: 블랙리스트에 넣는 세 곳의 로그를 DEBUG → WARN으로 올리고 프런티어 좌표를 붙였다.
  `factrio_navigation`의 `explore_supervisor_node`가 `/rosout`에서 이 줄을 모아 "Nav2가 실패해 다시 시도하지 않는 프런티어" 목록을 남긴다.
- `map_merge/COLCON_IGNORE`: 여러 로봇 지도 합치기는 쓰지 않는다.
- `explore/src/explore.cpp`, `explore/include/explore/explore.h`: Nav2에 보내는 목표만 프런티어 중심에서 가장 가까운
  "빈 칸 + 점유 칸과 `goal_clearance`(기본 0.25 m) 넘게 떨어진 칸"으로 옮긴다(`clearGoal`, 찾는 반경 `goal_search` 0.8 m).
  프런티어 중심은 벽 옆 치명 칸이기 쉬워 Nav2 1.5 Smac이 "Goal was in lethal cost"로 거절했다(트윈에서 확인).
  포기 목록 비교는 원래 중심점으로 그대로 한다.
