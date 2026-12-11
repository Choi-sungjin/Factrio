"""feat/sim-arena-map의 run_isaac_arena.py 사본에 분리수거 미션(arena_mission.py)을 붙인다. 브랜치 파일은 건드리지 않는다.
사용: python3 make_mission.py <원본 run_isaac_arena.py> <출력 _mission_episode.py>
"""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
s = src.read_text()
MISSION_DIR = Path(__file__).resolve().parent


def sub(old, new):
    global s
    assert s.count(old) == 1, (old[:60], s.count(old))
    s = s.replace(old, new)


sub("    return p.parse_args()\n",
    "    p.add_argument('--mission-out', type=Path, default=None, help='분리수거 한 회차를 돌려 기록·영상 프레임 저장')\n"
    "    p.add_argument('--mission-planner', choices=['qwen', 'rule'], default='qwen')\n"
    "    p.add_argument('--planner-ckpt', type=Path, default=None, help='Qwen 계획기 어댑터 폴더')\n"
    "    p.add_argument('--mission-test', choices=['can', 'bottle', 'carton'], default=None, help='계획기 없이 그 물체 하나만 집어 넣기')\n"
    "    p.add_argument('--mission-max-s', type=float, default=600.)\n"
    "    p.add_argument('--mission-every', type=int, default=4)\n"
    "    p.add_argument('--wheel-damping', type=float, default=2.0)\n"
    "    p.add_argument('--random-layout', action='store_true', help='캔·페트병·종이팩과 상자 2개를 벽 비용 기준으로 무작위 배치')\n"
    "    p.add_argument('--command', default='분리수거를 해줘', help='미션 명령(영상·기록에 표시)')\n"
    "    p.add_argument('--chat', action='store_true', help='대화형: 메시지를 받아 해석기(VLM)가 정한 기술을 수행')\n"
    "    p.add_argument('--static-boxes', type=int, default=0, help='무작위 고정 종이 상자 개수(예전 2)')\n"
    "    p.add_argument('--dyn-p', type=float, default=.5, help='동적 상자: 없을 때 dyn-every초마다 나타날 확률')\n"
    "    p.add_argument('--dyn-every', type=float, default=8.)\n"
    "    p.add_argument('--dyn-life', type=float, nargs=2, default=[20., 60.], help='나타난 뒤 사라질 때까지 초(최소 최대)')\n"
    "    p.add_argument('--dyn-seed', type=int, default=None)\n"
    "    p.add_argument('--dyn-first', type=float, default=3., help='첫 등장 기회(시뮬 초)')\n"
    "    p.add_argument('--dyn-on-path', type=float, default=.6, help='등장할 때 로봇이 가려는 경로 1~2 m 앞에 세울 확률')\n"
    "    p.add_argument('--bin-random', action=argparse.BooleanOptionalAction, default=False, help='수거함 좌우 위치·간격 무작위(기본 끔: 도면 자리 고정)')\n"
    "    p.add_argument('--spots', action=argparse.BooleanOptionalAction, default=True, help='쓰레기를 도면의 수거 1·2·3 근처(±15 cm)에 무작위 배정')\n"
    "    p.add_argument('--pick-drop-p', type=float, default=0., help='집을 때마다 놓쳐 튕겨 나갈 확률(시험 조건, 예 0.5)')\n"
    "    p.add_argument('--dyn-mode', choices=['mission', 'random', 'none'], default='mission', help='동적 상자: mission=미션마다 한 번 경로 전방, on/off 반복')\n"
    "    p.add_argument('--dyn-on-s', type=float, default=20.)\n"
    "    p.add_argument('--dyn-off-s', type=float, default=60.)\n"
    "    p.add_argument('--cost-order', action=argparse.BooleanOptionalAction, default=True, help='분리수거 순서: 로봇→쓰레기→수거함 경로 비용이 낮은 것부터')\n"
    "    p.add_argument('--bin-shuffle', action=argparse.BooleanOptionalAction, default=True, help='수거함 순서(어느 태그가 어디)도 무작위 → AprilTag로 읽음')\n"
    "    p.add_argument('--pick-fail-test', type=int, default=0, help='시험용: 물체마다 처음 N번 집기를 일부러 놓치고 물체를 0.3~0.5 m 튕겨 냄')\n"
    "    p.add_argument('--dyn-test', action='store_true', help='동적 상자 충돌·우회 시험만 하고 끝')\n"
    "    p.add_argument('--size-var', type=float, default=1., help='쓰레기 크기·형상 변화 세기(0 = 원래 크기)')\n"
    "    p.add_argument('--real-sizes', action='store_true', help='계획기 인식 입력에 실제(변화된) 크기를 넣음(새 계획기용)')\n"
    "    p.add_argument('--size-fixed', choices=['min', 'max'], default=None, help='시험용: 모든 쓰레기를 범위 끝 크기로')\n"
    "    p.add_argument('--lying-p', type=float, default=.5, help='쓰레기가 누워 있을 확률')\n"
    "    p.add_argument('--lying-fixed', default=None, help='시험용: all 또는 can,carton처럼 누울 종류 지정')\n"
    "    p.add_argument('--chat-port', type=int, default=47615)\n"
    "    p.add_argument('--brain', choices=['qwen', 'gpt', 'rule'], default='gpt', help='명령 해석기(생각하는 두뇌)')\n"
    "    p.add_argument('--brain-ckpt', type=Path, default=None, help='Qwen 두뇌 어댑터 폴더')\n"
    "    p.add_argument('--brain-fast', action='store_true', help='Qwen 두뇌 빠른 모드(생각 없이 행동만)')\n"
    "    p.add_argument('--brain-model', default='gpt-6.2-sol')\n"
    "    p.add_argument('--brain-effort', default='low')\n"
    "    p.add_argument('--brain-budget', type=float, default=3.0, help='해석기 API 세션 예산(USD), 넘으면 규칙 해석기')\n"
    "    p.add_argument('--arm-policy', choices=['scripted', 'vla'], default='scripted', help='집기·넣기 팔 동작: scripted=IK 교사, vla=로컬 VLA 작업 프로세스')\n"
    "    p.add_argument('--vla-cmd', default=None, help='VLA 작업 프로세스 명령(한 줄 JSON 규약, arm_policy.py 참고)')\n"
    "    p.add_argument('--vla-ckpt', type=Path, default=None, help='--vla-cmd 대신: SmolVLA 체크포인트(smolvla_worker.py로 실행)')\n"
    "    p.add_argument('--vla-python', type=Path, default=None, help='--vla-ckpt 작업 프로세스용 파이썬(기본 LEROBOT_PY)')\n"
    "    p.add_argument('--vla-pick-steps', type=int, default=46, help='VLA 집기 결정 횟수(한 번에 0.05 s 유지)')\n"
    "    p.add_argument('--vla-place-steps', type=int, default=36, help='VLA 넣기 결정 횟수')\n"
    "    p.add_argument('--record-demos', action='store_true', help='스크립트 팔 동작을 VLA 학습용 시연으로 저장(<out>/demos)')\n"
    "    return p.parse_args()\n")
sub("    timeline = omni.timeline.get_timeline_interface()\n    timeline.play()\n",
    "    if args.mission_out is not None and primary_root_path is not None:\n"
    f"        import sys as _sys; _sys.path.insert(0, {str(MISSION_DIR)!r})\n"
    "        import arena_mission as AM\n"
    "        try:\n"
    "            AM.prepare(stage, layout_data, set_key, base_path, urdf_path, args.props_config, look_at_matrix, fixed_transform, args, item_world_matrix)\n"
    "        except Exception:\n"
    "            import traceback; traceback.print_exc(); _sys.stdout.flush(); _sys.stderr.flush(); raise\n"
    "    timeline = omni.timeline.get_timeline_interface()\n    timeline.play()\n")
sub("    bridge = None\n",
    "    if args.mission_out is not None and primary_root_path is not None:\n"
    "        try:\n"
    "            AM.run(app, timeline, primary_root_path, args, Articulation, RigidPrim)\n"
    "        except Exception:\n"
    "            import traceback, sys as _s2; traceback.print_exc(); _s2.stdout.flush(); _s2.stderr.flush(); raise\n"
    "        timeline.stop()\n"
    "        return\n\n"
    "    bridge = None\n")
dst.write_text(s)
print('작성', dst)
