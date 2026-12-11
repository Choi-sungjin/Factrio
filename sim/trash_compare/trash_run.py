"""쓰레기 분리수거 비교 실행기 (Isaac Sim 6.1, 방 N개 병렬).

방마다: 쓰레기 받침(캔·페트병·종이팩 3개, 무작위 순서·위치) + 분류 장소(수거함 3개, 뒤판 AprilTag 36h11 ID 1~3, 순서 무작위).
처리 순서·주행·AprilTag로 수거함 찾기는 모든 제어기가 같다. 비교 대상은 하위 지시의 팔 동작뿐:
  집기  "pick up the can"            (받침 앞에 선 로봇)
  놓기  "put the can in the bin"     (해당 수거함 앞에 선 로봇)
제어기: teacher(정답 좌표를 아는 IK 교사, 참고 상한·시연 생성) | smolvla | gpt

정책 호출·촬영은 물리를 멈춘 채 한다 → 시뮬 시간(동작)과 추론 대기(벽시계)를 따로 잰다.
실물 환산 시간 = 시뮬 시간 + 추론 대기 (로봇이 멈춰서 답을 기다린다고 볼 때).

사용 예:
  python trash_run.py ~/waffle_mpx/simulation/scene.usda OUT --controller teacher --envs 6 --episodes 1
  python trash_run.py ... --controller teacher --record            # 시연 저장(OUT/demos)
  python trash_run.py ... --controller smolvla --smolvla-ckpt DIR
  python trash_run.py ... --controller gpt --gpt-model gpt-6.2-astra --gpt-effort low
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('scene', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--controller', choices=['teacher', 'expert', 'smolvla', 'gpt'], required=True)
parser.add_argument('--horizon-pick', type=int, default=46, help='SmolVLA 집기 결정 수(모든 SmolVLA 조건에 같게)')
parser.add_argument('--horizon-place', type=int, default=36, help='SmolVLA 놓기 결정 수')
parser.add_argument('--expert-max', type=int, default=80, help='전문가 기술 하나의 최대 결정 수(재시도 포함)')
parser.add_argument('--planner', choices=['none', 'rule', 'gpt', 'qwen'], default='none',
                    help='상위 판단(처리 순서·다시 보기·재시도)을 계획기에 맡긴다. none이면 정해진 순서')
parser.add_argument('--planner-model', default='gpt-6.2-astra')
parser.add_argument('--planner-effort', default='high')
parser.add_argument('--planner-budget', type=float, default=50.)
parser.add_argument('--planner-ledger', type=Path, default=Path.home() / 'waffle_mpx/learning_runs/trash-compare/distill/api_ledger.json')
parser.add_argument('--planner-ckpt', type=Path, default=None, help='qwen 계획기 어댑터(학습 결과) 폴더')
parser.add_argument('--can-grasp-pitch', type=float, default=None, help='전문가 캔 잡는 기울기(기본 교사 .6)')
parser.add_argument('--can-carry-pitch', type=float, default=None, help='전문가 캔 운반 기울기 선호값(없으면 잡는 기울기에서 닿는 값)')
parser.add_argument('--hold-frames', type=int, default=7, help='전문가가 끝난 뒤 제자리 유지 프레임 수(시연에 포함)')
parser.add_argument('--envs', type=int, default=6)
parser.add_argument('--episodes', type=int, default=1, help='방 하나가 연속으로 하는 회차 수(건너뛴 회차 포함)')
parser.add_argument('--skip-episodes', type=int, default=0, help='앞 회차의 배치를 뽑기만 하고 건너뛴다(같은 시드로 이어 돌리기)')
parser.add_argument('--seed', type=int, default=1000)
parser.add_argument('--record', action='store_true', help='팔 동작 시연 저장 (OUT/demos)')
parser.add_argument('--smolvla-ckpt', type=Path)
parser.add_argument('--smolvla-python', type=Path, default=Path.home() / 'waffle_mpx/.venv-lerobot/bin/python')
parser.add_argument('--gpt-model', default='gpt-6.2-astra')
parser.add_argument('--gpt-effort', default='low')
parser.add_argument('--gpt-tier', default=None, help='service_tier (예: ultrafast). 비우면 Standard')
parser.add_argument('--gpt-budget', type=float, default=10.0, help='조건별 API 추정 비용 상한(USD, 여러 실행 누적, 장부 파일)')
parser.add_argument('--llm', action='append', default=None, metavar='제공자:모델[@등급]/추론',
                    help='여러 번 주면 방을 똑같이 나눠 모델마다 맡긴다(방 i와 방 i+N/k는 같은 배치). '
                         '예: --llm openai:gpt-6.2-sol@ultrafast/low --llm gemini:gemini-4-neon/low')
parser.add_argument('--ledger', type=Path, default=Path.home() / 'waffle_mpx/learning_runs/trash-compare/api_ledger.json')
parser.add_argument('--prices', type=Path, default=HERE / 'api_prices.yaml')
parser.add_argument('--show', action='store_true')
parser.add_argument('--room-pitch', type=float, default=4.2)
parser.add_argument('--warm-frames', type=int, default=3, help='카메라를 바꾼 뒤 버리는 렌더 프레임 수')
parser.add_argument('--items', default='can,bottle,carton', help='이 회차에서 처리할 쓰레기(디버그용)')
parser.add_argument('--debug', action='store_true', help='주행 위치 출력, 위에서 본 사진 저장(방 0)')
parser.add_argument('--video', action='store_true', help='회차마다 영상(전체 화면 + 로봇 카메라 + 자막) 저장')
parser.add_argument('--video-every', type=int, default=5, help='영상 프레임 간격(TICK 단위, 5 = 시뮬 0.25 s)')
parser.add_argument('--label', default=None, help='영상 자막에 쓸 조건 이름')
parser.add_argument('--arm-stiffness', type=float, default=25.)
parser.add_argument('--arm-damping', type=float, default=1.5)
args = parser.parse_args()
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=False)

from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({'headless': not args.show, 'width': 1280, 'height': 720})
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdRender, UsdShade, Vt  # noqa: E402

sys.path.insert(0, str(HERE))
_PLANNER_DIR = HERE.parents[1] / 'learning' / 'planner'   # Factrio 저장소 배치(sim/trash_compare 옆 learning/planner)
if (_PLANNER_DIR / 'planner_layer.py').exists() and not (HERE / 'planner_layer.py').exists():
    sys.path.insert(1, str(_PLANNER_DIR))
import ik as K  # noqa: E402
import planner_layer as PL  # noqa: E402
import tags as T  # noqa: E402

# ---------------------------------------------------------------- 상수 (m, rad, s)
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
TICK = .05                 # 주행 제어·판정 주기
DT = .25                   # 팔 결정 주기 (기존 평가기와 같음)
SUB = round(DT / TICK)
STEP_LIMIT = np.array([.35] * 4 + [.012])   # 결정 한 번(0.25 s)에 움직일 수 있는 최대량
WHEEL_R, WHEEL_SEP = .033, .287
TABLE_H = .040
TABLE_XY, TABLE_SIZE = (.255, 0.), (.100, .220)
SLOTS_Y = (-.035, .025, .085)     # 카메라(차체 y +0.0325)가 셋 다 보도록 왼쪽으로 치우침
BIN_STAND_H, BIN_IN, BIN_WALL, BIN_WALL_H, BIN_FLOOR = .040, .082, .004, .030, .004
BIN_XS, BIN_Y = (-.35, 0., .35), -1.20     # 방 기준 수거함 중심
TAG_BACK, TAG_Z, TAG_QUAD = .085, .16, .10  # 수거함 중심에서 뒤판까지, 태그 중심 높이, 판 크기
PARK_D = .250                               # 수거함 중심이 로봇 기준 (0.25, 0)에 오도록 선다 (팔 도달 한계 약 0.25 m)
HOME = (0., 0., 0.)
SORT_VIEW = (0., -.40, -math.pi / 2)
OPEN, CLOSED = .019, -.0095
PICK_OPEN = .012                  # 집을 때는 46 mm만 벌려 옆 물체를 피한다
PITCH = .80                       # 색상 교사와 같은 기울기로 위에서 수직으로 내려온다
TEACHER_PITCH = {'can': .60}      # 캔은 0.8로 잡으면 들다가 자주 빠졌다(5/18). GPT가 0.6으로 잡아 2/2 성공한 것을 따름
NAMES = {'can': 'can', 'bottle': 'plastic bottle', 'carton': 'paper carton'}
TAG_OF = {'can': 1, 'bottle': 2, 'carton': 3}
# 크기: 그리퍼 최대 간격 60 mm에 맞춘 축소 쓰레기. grasp = 바닥에서 집는 높이(무게중심 높이: 위를 잡으면 진자처럼 돌아 빠진다)
ITEM = {
    'can': dict(kind='cyl', r=.016, h=.050, grasp=.025, color=(.78, .78, .80), band=(.80, .08, .08)),
    'bottle': dict(kind='cyl', r=.015, h=.068, grasp=.034, color=(.55, .80, .97), cap=(.95, .95, .95)),
    'carton': dict(kind='box', w=.030, h=.060, grasp=.030, color=(.93, .93, .90), band=(.15, .55, .20)),
}
MASS = .040                       # 10 g는 쥘 때 접촉이 불안정해 미끄러졌다

N = args.envs


def parse_llm(spec):
    """'제공자:모델[@등급]/추론' → dict"""
    prov, rest = spec.split(':', 1)
    model, effort = rest.rsplit('/', 1)
    model, tier = (model.split('@', 1) + [None])[:2]
    if prov not in ('openai', 'gemini', 'mock'):
        raise SystemExit(f'--llm 제공자는 openai, gemini, mock(시험용, 추론 자리에 지연 초): {spec}')
    return dict(provider=prov, model=model, tier=tier, effort=effort)


if args.controller == 'gpt' and args.llm:
    ARMS = [parse_llm(s) for s in args.llm]
elif args.controller == 'gpt':
    ARMS = [dict(provider='gemini' if args.gpt_model.startswith('gemini') else 'openai',
                 model=args.gpt_model, tier=args.gpt_tier, effort=args.gpt_effort)]
else:
    ARMS = [dict(provider=None, model=None, tier=None, effort=None)]
EVAL_RNG_SEEDS = {5000, 12919, 20838}      # 평가 배치(시드 5000, 방 0~2)의 실제 난수 시드
if args.record and any(args.seed + 7919 * k in EVAL_RNG_SEEDS for k in range(N)):
    raise SystemExit(f'--seed {args.seed}: 평가 배치와 같은 난수 시드가 생깁니다. 학습용 기록에는 다른 시드를 쓰세요(예: 7000 이상).')
if N % len(ARMS):
    raise SystemExit(f'방 수 {N}을 모델 수 {len(ARMS)}로 나눌 수 없습니다')
PER = N // len(ARMS)                 # 모델 하나가 맡는 방 수. 방 i의 배치 = 방 (i % PER)의 배치
ARM_OF = [i // PER for i in range(N)]
for k, A in enumerate(ARMS):
    A['rooms'] = list(range(k * PER, (k + 1) * PER))
    A['cond'] = f"{A['model']}@{A['tier'] or 'standard'}/{A['effort']}"
    A['key'] = f"{A['model']}{'@' + A['tier'] if A['tier'] else ''}/{A['effort']}" if A['model'] else args.controller
    A['label'] = (f"{'Gemini' if A['provider'] == 'gemini' else 'GPT'} {A['model']}{' ' + A['tier'] if A['tier'] else ''} "
                  f"(추론 {A['effort']})") if A['model'] else None
COLS = math.ceil(math.sqrt(N))
ROWS = math.ceil(N / COLS)
OFFS = [np.array([(i // COLS - (ROWS - 1) / 2) * args.room_pitch, (i % COLS - (COLS - 1) / 2) * args.room_pitch, 0.])
        for i in range(N)]


# ---------------------------------------------------------------- 장면 만들기
def xform(stage, path, xyz):
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    return x


def cube(stage, path, xyz, size, color, collide=True):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.)
    c.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def cylinder(stage, path, xyz, r, h, color, collide=True):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(r)
    c.CreateHeightAttr(h)
    c.CreateAxisAttr('Z')
    c.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def make_item(stage, path, kind):
    """원점 = 물체 바닥 중심. 강체 Xform 아래 충돌 모양들."""
    s = ITEM[kind]
    root = xform(stage, path, (0, 0, -1.))
    if s['kind'] == 'cyl':
        cylinder(stage, path + '/body', (0, 0, s['h'] / 2), s['r'], s['h'], s['color'])
        if 'band' in s:
            cylinder(stage, path + '/band', (0, 0, s['h'] * .55), s['r'] + .0006, s['h'] * .35, s['band'], collide=False)
        if 'cap' in s:
            cylinder(stage, path + '/cap', (0, 0, s['h'] + .006), .008, .012, s['cap'])
    else:
        cube(stage, path + '/body', (0, 0, s['h'] / 2), (s['w'], s['w'], s['h']), s['color'])
        cube(stage, path + '/band', (0, 0, s['h'] - .008), (s['w'] + .0012, s['w'] + .0012, .016), s['band'], collide=False)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(MASS)
    mat = UsdShade.Material.Define(stage, '/World/ItemSurface')
    if not mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        m = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        m.CreateStaticFrictionAttr(1.2)          # 기본 0.5면 원통(캔)이 평평한 패드 사이에서 미끄러졌다
        m.CreateDynamicFrictionAttr(1.0)
    for child in root.GetPrim().GetChildren():
        if child.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(child).Bind(mat, materialPurpose='physics')
    px = PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
    px.CreateSolverPositionIterationCountAttr(32)
    px.CreateSolverVelocityIterationCountAttr(8)
    px.CreateMaxDepenetrationVelocityAttr(.3)
    return path


def tag_quad(stage, path, center, normal_yaw, tag_id):
    """수직 정사각형 판(앞면에 AprilTag 텍스처). normal_yaw = 판이 바라보는 방향."""
    png = T.make_tag_png(tag_id, HERE / f'assets/tag36h11_{tag_id}.png')
    h = TAG_QUAD / 2
    # 판의 로컬: 앞면 법선 +X, 가로 +Y, 세로 +Z → 바라보는 쪽에서 볼 때 이미지가 바로 보이게 UV 지정
    pts = [(0, -h, -h), (0, h, -h), (0, h, h), (0, -h, h)]   # 앞(+X)에서 볼 때 반시계, u=0이 왼쪽
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    xf = UsdGeom.Xformable(mesh)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddRotateZOp().Set(math.degrees(normal_yaw))
    mat = UsdShade.Material.Define(stage, path + '_mat')
    sh = UsdShade.Shader.Define(stage, path + '_mat/surf')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
    sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    tex = UsdShade.Shader.Define(stage, path + '_mat/tex')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(png))
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    rd = UsdShade.Shader.Define(stage, path + '_mat/st')
    rd.CreateIdAttr('UsdPrimvarReader_float2')
    rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def look_cam(stage, path, eye, target, focal=16.):
    """eye에서 target을 보는 카메라(USD 카메라는 -Z가 앞, +Y가 위)."""
    e, t = np.asarray(eye, float), np.asarray(target, float)
    f = (t - e) / np.linalg.norm(t - e)
    r = np.cross(f, [0., 0., 1.])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    cam = UsdGeom.Camera.Define(stage, path)
    cam.AddTransformOp().Set(Gf.Matrix4d((*r, 0), (*u, 0), (*(-f), 0), (*e, 1)))
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(20.)
    cam.CreateVerticalApertureAttr(15.)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    return cam


def make_bin(stage, path, xy):
    x, y = xy
    cube(stage, path + '/stand', (x, y, BIN_STAND_H / 2), (.12, .12, BIN_STAND_H), (.30, .30, .32))
    z0 = BIN_STAND_H
    outer = BIN_IN + 2 * BIN_WALL
    cube(stage, path + '/floor', (x, y, z0 + BIN_FLOOR / 2), (outer, outer, BIN_FLOOR), (.45, .45, .47))
    zc = z0 + BIN_FLOOR + BIN_WALL_H / 2
    d = BIN_IN / 2 + BIN_WALL / 2
    for k, (dx, dy, sx, sy) in enumerate([(d, 0, BIN_WALL, outer), (-d, 0, BIN_WALL, outer),
                                          (0, d, outer, BIN_WALL), (0, -d, outer, BIN_WALL)]):
        cube(stage, f'{path}/wall{k}', (x + dx, y + dy, zc), (sx, sy, BIN_WALL_H), (.45, .45, .47))
    # 뒤판(태그 받침)
    cube(stage, path + '/plate', (x, y - TAG_BACK - .006, TAG_Z), (.13, .01, .20), (.85, .85, .85))


def build(stage):
    layer = stage.GetRootLayer()
    copied = ['Robot', 'Block', 'Floor', 'Back', 'Front', 'Left', 'Right']
    UsdGeom.Xformable(stage.GetPrimAtPath('/World/Floor')).GetOrderedXformOps()[1].Set(
        Gf.Vec3f(args.room_pitch, args.room_pitch, .1))
    envs = []
    for i, off in enumerate(OFFS):
        env = f'/World/Env{i:02d}'
        xform(stage, env, off)
        for name in copied:
            if not Sdf.CopySpec(layer, f'/World/{name}', layer, f'{env}/{name}'):
                raise RuntimeError(f'Could not copy {name}')
        envs.append(env)
    for name in copied:
        stage.GetPrimAtPath(f'/World/{name}').SetActive(False)
    for env in envs:
        cube(stage, f'{env}/TrashTable', (*TABLE_XY, TABLE_H / 2), (TABLE_SIZE[0], TABLE_SIZE[1], TABLE_H), (.38, .38, .38))
        for k in ITEM:
            make_item(stage, f'{env}/Item_{k}', k)
        for j, bx in enumerate(BIN_XS):
            make_bin(stage, f'{env}/Bin{j}', (bx, BIN_Y))
            # 태그는 회차마다 바뀌므로 세 ID를 모두 만들어 두고 보이는 것만 켠다
            for tid in (1, 2, 3):
                tag_quad(stage, f'{env}/Bin{j}/Tag{tid}', (bx, BIN_Y - TAG_BACK, TAG_Z), math.pi / 2, tid)
    if args.debug:
        cam = UsdGeom.Camera.Define(stage, f'{envs[0]}/TopCam')
        cam.AddTranslateOp().Set(Gf.Vec3d(0., -.55, 2.4))
        cam.CreateFocalLengthAttr(14.)
        cam.CreateHorizontalApertureAttr(20.)
        cam.CreateVerticalApertureAttr(15.)
        side = UsdGeom.Camera.Define(stage, f'{envs[0]}/SideCam')
        c, sn = math.cos(math.radians(30)), math.sin(math.radians(30))
        side.AddTransformOp().Set(Gf.Matrix4d((1, 0, 0, 0), (0, sn, c, 0), (0, -c, sn, 0), (.30, -.42, .30, 1)))
        side.CreateFocalLengthAttr(18.)
        side.CreateHorizontalApertureAttr(20.)
        side.CreateVerticalApertureAttr(15.)
        side.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    if args.video:
        for env in envs:
            look_cam(stage, f'{env}/VideoCam', eye=(1.15, -.15, 1.05), target=(.02, -.55, .05))
    # 앞 받침: 시뮬 차체가 팔 무게로 앞으로 8도 넘게 기울어서 마찰 0 구를 단다(보이지 않음)
    skid = UsdShade.Material.Define(stage, '/World/SkidMaterial')
    sm = UsdPhysics.MaterialAPI.Apply(skid.GetPrim())
    sm.CreateStaticFrictionAttr(0.)
    sm.CreateDynamicFrictionAttr(0.)
    for env in envs:
        base = next(p for p in stage.Traverse() if str(p.GetPath()).startswith(env + '/Robot')
                    and p.HasAPI(UsdPhysics.ArticulationRootAPI))           # base_footprint (base_link가 합쳐짐)
        sph = UsdGeom.Sphere.Define(stage, str(base.GetPath()) + '/FrontSkid')
        sph.CreateRadiusAttr(.010)
        sph.AddTranslateOp().Set(Gf.Vec3d(.07, 0., .0115))                  # 바닥에서 1.5 mm 뜸(수평일 때)
        UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(sph.GetPrim()).Bind(skid, materialPurpose='physics')
        UsdGeom.Imageable(sph).MakeInvisible()
    # 손끝 고무·관절 게인 (기존 평가기와 같음)
    material = UsdShade.Material.Define(stage, '/World/FingerRubber')
    fr = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    fr.CreateStaticFrictionAttr(1.5)
    fr.CreateDynamicFrictionAttr(1.3)
    for p in list(stage.Traverse()):
        for side, sign in [('left', 1), ('right', -1)]:
            if p.GetName() == f'gripper_{side}_link' and p.HasAPI(UsdPhysics.RigidBodyAPI):
                pad = UsdGeom.Cube.Define(stage, str(p.GetPath()) + '/FingerPad')
                pad.CreateSizeAttr(1.)
                pad.AddTranslateOp().Set(Gf.Vec3d(.055, -sign * .002, 0))
                pad.AddScaleOp().Set(Gf.Vec3f(.021, .016, .024))      # 높이 24 mm (16 mm는 물체가 돌아 빠졌다)
                pad.CreateDisplayColorAttr([Gf.Vec3f(.12)])
                UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
                UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(material, materialPurpose='physics')
        if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in JOINTS[:4]:
            d = UsdPhysics.DriveAPI.Apply(p, 'angular')
            d.CreateStiffnessAttr(args.arm_stiffness)
            d.CreateDampingAttr(args.arm_damping)
            d.CreateMaxForceAttr().Set(3.)          # USD 기본 1 Nm (실물 XM430 정지 토크 약 4 Nm)
        if p.GetName() in ('gripper_left_joint', 'gripper_right_joint') and p.IsA(UsdPhysics.PrismaticJoint):
            d = UsdPhysics.DriveAPI.Apply(p, 'linear')
            d.CreateStiffnessAttr(1200.)
            d.CreateDampingAttr(12.)
            d.CreateMaxForceAttr().Set(3.)          # USD 기본 1 N
        if p.GetName() in ('wheel_left_joint', 'wheel_right_joint') and p.IsA(UsdPhysics.RevoluteJoint):
            d = UsdPhysics.DriveAPI.Apply(p, 'angular')
            d.CreateStiffnessAttr(0.)
            d.CreateDampingAttr(2.)                 # USD 기본 0.0175: 느린 속도 명령에서 토크가 0.01 Nm라 차체가 못 움직였다
            d.CreateMaxForceAttr().Set(5.)
    return envs


# ---------------------------------------------------------------- 배치(시드 고정)
def layout(rng):
    kinds = list(ITEM)
    slot_kind = list(rng.permutation(kinds))
    items = {k: np.array([rng.uniform(.240, .255), SLOTS_Y[s] + rng.uniform(-.004, .004)]) for s, k in enumerate(slot_kind)}
    bin_kind = list(rng.permutation(kinds))          # 수거함 j에 들어갈 재질
    order = [k for k in rng.permutation(kinds) if k in args.items.split(',')]
    return dict(items=items, bin_kind=bin_kind, order=order, slot_kind=slot_kind)


def quat_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rot_from_quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wrap(a):
    return math.remainder(a, 2 * math.pi)


# ---------------------------------------------------------------- 정책 연결
class Prices:
    def __init__(self, path, model, tier=None):
        model = f'{model}@{tier}' if tier else model
        self.ok = False
        self.source = self.checked = ''
        if path.exists():
            import yaml
            data = yaml.safe_load(path.read_text()) or {}
            m = (data.get('models') or {}).get(model) or {}
            try:
                self.inp, self.cached, self.out = (float(m['input']), float(m.get('cached_input', m['input'])), float(m['output']))
                self.ok = True
            except (KeyError, TypeError, ValueError):
                pass
            self.source, self.checked = str(m.get('source', '')), str(m.get('checked_on', ''))

    @classmethod
    def free(cls):
        p = cls.__new__(cls)
        p.ok, p.inp, p.cached, p.out, p.source, p.checked = True, 0., 0., 0., '', 'mock'
        return p

    def cost(self, u):
        if not self.ok or not u:
            return None
        cached = u.get('cached_input_tokens') or 0
        fresh = (u.get('input_tokens') or 0) - cached
        return (fresh * self.inp + cached * self.cached + (u.get('output_tokens') or 0) * self.out) / 1e6


class MockClient:
    """돈 안 드는 시험용 정책: 정해진 시간만큼 기다렸다가 제자리 유지, 두 번째 호출에서 done."""

    def __init__(self, delay):
        self.delay = delay

    def __call__(self, obs):
        time.sleep(self.delay)
        return dict(status='ok', latency=self.delay, reasoning_summary='mock',
                    usage=dict(input_tokens=1000, cached_input_tokens=0, output_tokens=50, reasoning_tokens=0),
                    action=dict(target_mm=obs['pad_mm'], pitch_rad=obs['pitch_rad'], gripper='keep',
                                done=obs['step'] >= 1, note='mock'))


class SmolVLA:
    """별도 가상환경의 작업 프로세스. 한 줄 JSON 요청 → 한 줄 JSON 응답."""

    def __init__(self):
        env = os.environ.copy()
        for k in ('PYTHONPATH', 'PYTHONHOME', 'LD_LIBRARY_PATH'):
            env.pop(k, None)
        env['HF_HUB_OFFLINE'] = '1'
        self.p = subprocess.Popen([str(args.smolvla_python), str(HERE / 'smolvla_worker.py'), str(args.smolvla_ckpt)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        line = self._read()
        if not line.get('ready'):
            raise RuntimeError(f'SmolVLA worker failed: {line}')
        self.info = line

    def _read(self):
        while True:                          # JSON이 아닌 줄(라이브러리 안내)은 건너뛴다
            raw = self.p.stdout.readline()
            if not raw:
                raise RuntimeError('SmolVLA worker exited')
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                print('WORKER', raw.rstrip()[:200], flush=True)

    def __call__(self, req):
        self.p.stdin.write(json.dumps(req) + '\n')
        self.p.stdin.flush()
        return self._read()

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(10)
        except Exception:
            self.p.kill()


# ---------------------------------------------------------------- 실행
def run():
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(args.scene.resolve())):
        raise RuntimeError('Could not open scene')
    stage = ctx.get_stage()
    envs = build(stage)
    prims = list(stage.Traverse())

    def under(env, pred):
        return next(p for p in prims if str(p.GetPath()).startswith(env + '/') and pred(p))

    roots = [under(e, lambda p: p.HasAPI(UsdPhysics.ArticulationRootAPI)) for e in envs]
    cams = [under(e, lambda p: p.GetName() == 'sensor_color') for e in envs]
    for c in cams:
        UsdGeom.Camera(c).CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    # 카메라의 차체(관절 루트) 기준 고정 변환
    cache = UsdGeom.XformCache()
    m = np.array(cache.GetLocalToWorldTransform(cams[0]) * cache.GetLocalToWorldTransform(roots[0]).GetInverse())
    cam_R, cam_t = m[:3, :3].T, m[3, :3]
    tag_imgs = [{(j, tid): UsdGeom.Imageable(stage.GetPrimAtPath(f'{e}/Bin{j}/Tag{tid}')) for j in range(3) for tid in (1, 2, 3)}
                for e in envs]

    anns = []
    for c in cams:
        prod = rep.create.render_product(str(c.GetPath()), (640, 480))
        a = rep.AnnotatorRegistry.get_annotator('rgb')
        a.attach(prod)
        anns.append(a)
    vanns = []
    if args.video:
        for e in envs:
            prod = rep.create.render_product(f'{e}/VideoCam', (640, 480))
            a = rep.AnnotatorRegistry.get_annotator('rgb')
            a.attach(prod)
            vanns.append(a)
    dbg_ann = None
    if args.debug:
        shot = rep.create.render_product(f'{envs[0]}/TopCam', (640, 480))
        dbg_ann = rep.AnnotatorRegistry.get_annotator('rgb')
        dbg_ann.attach(shot)
    clock = omni.timeline.get_timeline_interface()
    clock.set_target_framerate(60)
    clock.play()

    def advance(seconds, sample=None):
        end = clock.get_current_time() + seconds
        for _ in range(math.ceil(seconds * 240) + 120):
            app.update()
            if sample:
                sample()
            if clock.get_current_time() >= end - 1e-6:
                return
        raise RuntimeError('Physics clock did not advance')

    advance(.5)
    bodies = [Articulation(str(r.GetPath())) for r in roots]
    fingers = [[RigidPrim(str(under(e, lambda p, s=s: p.GetName() == f'gripper_{s}_link'
                                     and p.HasAPI(UsdPhysics.RigidBodyAPI)).GetPath())) for s in ('left', 'right')]
               for e in envs]
    items = [{k: RigidPrim(f'{e}/Item_{k}') for k in ITEM} for e in envs]
    ctrl = bodies[0].get_dof_indices(JOINTS)
    wheels = bodies[0].get_dof_indices(['wheel_left_joint', 'wheel_right_joint'])
    right = bodies[0].get_dof_indices('gripper_right_joint') if 'gripper_right_joint' in bodies[0].dof_names else None
    homes = [[v.numpy().copy() for v in b.get_world_poses()] for b in bodies]
    zero = np.zeros_like(bodies[0].get_dof_positions().numpy())

    def base_pose(i):
        p, q = bodies[i].get_world_poses()
        p, q = p.numpy()[0], q.numpy()[0]
        return p - OFFS[i], quat_yaw(q), q

    def joints(i):
        return bodies[i].get_dof_positions(dof_indices=ctrl).numpy()[0].astype(float)

    def pad_world(i):
        out = []
        for f, sign in zip(fingers[i], (1, -1)):
            p, q = f.get_world_poses()
            out.append(p.numpy()[0] + rot_from_quat(q.numpy()[0]) @ np.array([.055, -sign * .002, 0.]))
        return np.mean(out, axis=0) - OFFS[i]

    def to_base(i, p_room):
        """방 좌표 → 차체(base_footprint) 좌표. 기울기까지 반영."""
        bp, _, q = base_pose(i)
        return rot_from_quat(q).T @ (np.asarray(p_room, float) - bp)

    # 어깨 위치(차체 기준): 시작 자세의 패드 중심과 관절로 한 번 구한다
    shoulder = K.SHOULDER.copy()   # URDF 값, 차체 기준 (시작 직후 측정은 관절값이 갱신 전이라 틀렸다)
    print('SHOULDER', np.round(shoulder, 4).tolist(), flush=True)
    CARRY_P, CARRY_PITCH = np.array([.19, 0., .21]), PITCH   # 운반 중 기울기를 바꾸면 물체가 돌아 빠졌다
    READY = K.ik(CARRY_P, CARRY_PITCH, shoulder)
    CARRY = READY
    assert READY is not None

    def item_pose(i, k):
        p, q = items[i][k].get_world_poses()
        return p.numpy()[0] - OFFS[i], q.numpy()[0]

    fresh = [False]

    def capture(i, cam_path=None, warm=None):
        """물리를 멈춘 채 i번 로봇 카메라(또는 디버그 cam_path)를 찍는다. 방마다 렌더 제품이 따로 있다."""
        if cam_path:
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                UsdRender.Product(stage.GetPrimAtPath(shot.path)).GetCameraRel().SetTargets([Sdf.Path(cam_path)])
            for _ in range(warm or 10):
                app.update()
            ann = dbg_ann
        else:
            if not fresh[0]:          # 물리가 진행된 뒤 첫 촬영에서만 렌더를 새로 돌린다
                for _ in range(args.warm_frames):
                    app.update()
                fresh[0] = True
            ann = anns[i]
        px = np.asarray(ann.get_data())
        if px.ndim != 3 or px.shape[:2] != (480, 640) or px[:, :, :3].max() == 0:
            raise RuntimeError(f'camera {i} empty')
        return px[:, :, :3].copy()

    def cam_pose(i):
        bp, yaw, q = base_pose(i)
        R = rot_from_quat(q)
        return bp + R @ cam_t, R @ cam_R

    # 정책. LLM 제어기는 '팔(arm)' 단위: 모델 하나 = 방 묶음 하나 = 예산 장부 항목 하나
    policy = None
    ledger = json.loads(args.ledger.read_text()) if args.ledger.exists() else {}
    for A in ARMS:
        A['prices'] = Prices(args.prices, A['model'], A['tier']) if A['provider'] != 'mock' else Prices.free()
        A['spent_before'] = float(ledger.get(A['cond'], {}).get('spent_usd', 0.)) if args.controller == 'gpt' else 0.
        A['spent'] = A['spent_before']            # 이 조건의 누적 추정 비용 (이전 실행 포함)
        A['ep_costs'] = []                        # 끝난 회차의 비용(다음 회차 예상치)
        if args.controller != 'gpt':
            continue
        if not A['prices'].ok:
            raise SystemExit(f"가격표에 {A['model']} 단가가 없습니다: {args.prices} (예산 검사를 할 수 없어 실행하지 않음)")
        if A['provider'] == 'mock':
            A['policy'] = MockClient(float(A['effort']))
        else:
            if A['provider'] == 'gemini':
                import gemini_policy as mod
            else:
                import gpt_policy as mod
            A['policy'] = mod.Client(A['model'], A['effort'], args.output / 'api_usage.jsonl', service_tier=A['tier'])
        print(f"BUDGET {A['cond']}: 이전 누적 ${A['spent_before']:.3f} / 상한 ${args.gpt_budget:.2f} · 방 {A['rooms']}", flush=True)
        if A['spent_before'] >= args.gpt_budget:
            raise SystemExit(f"{A['cond']} 예산 소진 (${A['spent_before']:.2f})")
    if args.controller == 'smolvla':
        if not args.smolvla_ckpt:
            raise SystemExit('--smolvla-ckpt 필요')
        policy = SmolVLA()
    prices = ARMS[0]['prices']

    def save_ledger():
        if args.controller != 'gpt':
            return
        led = json.loads(args.ledger.read_text()) if args.ledger.exists() else {}
        for A in ARMS:
            e = led.setdefault(A['cond'], dict(spent_usd=0., budget_usd=args.gpt_budget, runs={}))
            e['spent_usd'] = round(A['spent'], 6)
            e['budget_usd'] = args.gpt_budget
            e['runs'][str(args.output)] = round(A['spent'] - A['spent_before'], 6)
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        args.ledger.write_text(json.dumps(led, indent=2))

    pool = cf.ThreadPoolExecutor(max_workers=N)

    # 계획기(상위 판단)
    planner_client, PLAN = None, dict(spent=0., spent_before=0., cond=None, prices=None)
    if args.planner == 'gpt':
        PLAN['prices'] = Prices(args.prices, args.planner_model, None)
        if not PLAN['prices'].ok:
            raise SystemExit(f'가격표에 {args.planner_model} 단가가 없습니다')
        PLAN['cond'] = f'planner:{args.planner_model}@standard/{args.planner_effort}'
        led0 = json.loads(args.planner_ledger.read_text()) if args.planner_ledger.exists() else {}
        PLAN['spent'] = PLAN['spent_before'] = float(led0.get(PLAN['cond'], {}).get('spent_usd', 0.))
        print(f"PLANNER_BUDGET {PLAN['cond']}: 이전 누적 ${PLAN['spent_before']:.3f} / 상한 ${args.planner_budget:.2f}", flush=True)
        if PLAN['spent'] >= args.planner_budget:
            raise SystemExit('계획기 예산 소진')
        planner_client = PL.GptPlanner(args.planner_model, args.planner_effort, args.output / 'planner_usage.jsonl')
    elif args.planner == 'qwen':
        import qwen_planner
        planner_client = qwen_planner.Client(args.planner_ckpt)

    def plan_call(inp):
        if args.planner == 'gpt' and PLAN['spent'] >= args.planner_budget:
            return dict(status='budget', action=dict(action='finish', item_id=0, material='none', bin_tag=0,
                                                     sub_instruction='', rationale='budget'), latency=0.)
        out = planner_client(inp)
        if args.planner == 'gpt':
            out['cost'] = PLAN['prices'].cost(out.get('usage'))
            PLAN['spent'] += out['cost'] or 0.
        return out

    def save_planner_ledger():
        if args.planner != 'gpt':
            return
        led = json.loads(args.planner_ledger.read_text()) if args.planner_ledger.exists() else {}
        e = led.setdefault(PLAN['cond'], dict(spent_usd=0., budget_usd=args.planner_budget, runs={}))
        e['runs'][str(args.output)] = round(PLAN['spent'] - PLAN['spent_before'], 6)
        e['spent_usd'] = round(sum(e['runs'].values()), 6)
        e['budget_usd'] = args.planner_budget
        args.planner_ledger.parent.mkdir(parents=True, exist_ok=True)
        args.planner_ledger.write_text(json.dumps(led, indent=2))

    rngs = [np.random.default_rng(args.seed + 7919 * (i % PER)) for i in range(N)]   # 모델끼리 같은 배치
    trials = []

    # ---------------- 방 하나의 회차 (생성기). yield 종류:
    #   ('tick', wheels(2) 또는 None, arm(5) 또는 None)  → 명령 적용 후 TICK 진행
    #   ('image',)                                      → 촬영(물리 멈춤), RGB 반환
    #   ('policy', 요청)                                 → 정책 호출(물리 멈춤), 응답 반환
    def drive(i, v, w):
        return ((v - w * WHEEL_SEP / 2) / WHEEL_R, (v + w * WHEEL_SEP / 2) / WHEEL_R)

    def nav_rotate(i, yaw_goal, rec, tol=.03, limit=30.):
        t0 = clock.get_current_time()
        still = 0
        while True:
            _, yaw, _ = base_pose(i)
            err = wrap(yaw_goal - yaw)
            if abs(err) < tol:
                still += 1
                if still >= 4:
                    break
            else:
                still = 0
            w = float(np.clip(2.2 * err, -.8, .8))
            if args.debug and i == 0 and round(clock.get_current_time() / TICK) % 20 == 0:
                print(f'NAVROT t={clock.get_current_time():.2f} yaw={yaw:.3f} goal={yaw_goal:.3f} err={err:.3f}', flush=True)
            if abs(w) < .15 and abs(err) >= tol:      # 너무 느리면 보조 바퀴 마찰에 걸려 멈춘다
                w = math.copysign(.15, err)
            yield ('tick', drive(i, 0., w if abs(err) >= tol else 0.), None)
            if clock.get_current_time() - t0 > limit:
                rec['nav_fail'] = 'rotate timeout'
                return False
        return True

    def nav_line(i, goal_xy, heading, rec, reverse=False, tol=.006, limit=60.):
        """heading 방향으로 곧게 goal까지(뒤로 가기 가능). 옆 오차는 방향으로 보정."""
        t0 = clock.get_current_time()
        goal_xy = np.asarray(goal_xy, float)
        u = np.array([math.cos(heading), math.sin(heading)])
        while True:
            bp, yaw, _ = base_pose(i)
            d = goal_xy - bp[:2]
            along = float(d @ u)
            if along * (-1 if reverse else 1) < tol:
                break
            lateral = float(u[0] * d[1] - u[1] * d[0])
            v = float(np.clip(.9 * abs(along), .03, .20)) * (-1 if reverse else 1)
            target_yaw = heading + (0 if reverse else np.clip(2.5 * lateral, -.35, .35))
            w = float(np.clip(2.5 * wrap(target_yaw - yaw), -.5, .5))
            if args.debug and i == 0 and round(clock.get_current_time() / TICK) % 20 == 0:
                print(f'NAVLINE t={clock.get_current_time():.2f} pos={np.round(bp[:2], 3).tolist()} yaw={yaw:.3f} '
                      f'goal={np.round(goal_xy, 3).tolist()} along={along:.3f} lat={lateral:.3f} v={v:.3f} w={w:.3f}', flush=True)
            yield ('tick', drive(i, v, w), None)
            if clock.get_current_time() - t0 > limit:
                rec['nav_fail'] = 'line timeout'
                return False
        for _ in range(6):
            yield ('tick', (0., 0.), None)
        return True

    def nav_to(i, pose, rec, pre=.30):
        """pose(x, y, yaw) 앞 pre m 지점까지 간 뒤 방향을 맞추고 곧게 들어간다."""
        t0 = clock.get_current_time()
        x, y, yaw = pose
        prep = np.array([x - pre * math.cos(yaw), y - pre * math.sin(yaw)])
        bp, yw0, _ = base_pose(i)
        if np.hypot(bp[0] - x, bp[1] - y) < .02 and abs(wrap(yw0 - yaw)) < .03:
            return True
        ok = True
        if np.linalg.norm(prep - bp[:2]) > .03:
            h = math.atan2(prep[1] - bp[1], prep[0] - bp[0])
            ok = ok and (yield from nav_rotate(i, h, rec))
            ok = ok and (yield from nav_line(i, prep, h, rec))
        ok = ok and (yield from nav_rotate(i, yaw, rec))
        ok = ok and (yield from nav_line(i, (x, y), yaw, rec))
        ok = ok and (yield from nav_rotate(i, yaw, rec, tol=.02))
        rec['nav_s'] = rec.get('nav_s', 0.) + clock.get_current_time() - t0
        bp, yw, _ = base_pose(i)
        rec.setdefault('park_err', []).append([round(float(bp[0] - x), 4), round(float(bp[1] - y), 4), round(wrap(yw - yaw), 4)])
        dlog(i, 'nav', goal=[round(x, 4), round(y, 4), round(yaw, 4)], ok=bool(ok), sim_s=round(clock.get_current_time() - t0, 2),
             park_err=rec['park_err'][-1])
        return ok

    def nav_back(i, dist, rec):
        t0 = clock.get_current_time()
        bp, yaw, _ = base_pose(i)
        goal = bp[:2] - dist * np.array([math.cos(yaw), math.sin(yaw)])
        ok = yield from nav_line(i, goal, yaw, rec, reverse=True)
        rec['nav_s'] = rec.get('nav_s', 0.) + clock.get_current_time() - t0
        return ok

    def arm_step(i, target):
        """목표 5축을 결정 한 번 제한량 안에서 적용할 값으로."""
        q = joints(i)
        t = np.clip(np.asarray(target, float), K.LOW, K.HIGH)
        return q + np.clip(t - q, -STEP_LIMIT, STEP_LIMIT)

    def arm_move(i, target, decisions):
        for _ in range(decisions):
            a = arm_step(i, target)
            for _ in range(SUB):
                yield ('tick', (0., 0.), a)

    def state5(i):
        return joints(i).tolist()

    # ---- 교사(정답 좌표 사용)
    def teacher_plan(i, skill, kind):
        """결정 단위 절대 목표 목록. 정답 물체 좌표·수거함 위치(차체 기준)로 만든다."""
        s = ITEM[kind]
        acts = []
        goals = teacher_goals[i] = []

        last = [None]

        def solve(p, pitch):
            for pp in (pitch, pitch - .15, pitch - .3, pitch + .15, pitch - .45):   # 관절 한계면 기울기를 바꿔 다시 푼다
                q = K.ik(p, pp, shoulder)
                if q is not None:
                    return q, pp
            raise RuntimeError(f'IK unreachable {np.round(p, 3)}')

        def go(p, pitch, grip, n):
            """이전 목표에서 p까지 n번에 나눠 곧게 움직인다(목표를 한 번에 주면 관절 속도 한계로 확 움직여 물체가 빠졌다)."""
            p = np.asarray(p, float)
            if last[0] is None:
                start, sp = to_base(i, pad_world(i)), float(K.fk(joints(i)[:4], shoulder)[1])
            else:
                start, sp = last[0]
            for k in range(1, n + 1):
                f = k / n
                tgt, tp = start + f * (p - start), sp + f * (pitch - sp)
                q, pp = solve(tgt, tp)
                acts.append(np.r_[q, grip])
                goals.append((tgt, pp))
            last[0] = (p, pitch)

        PT = TEACHER_PITCH.get(kind, PITCH)       # 운반까지 같은 기울기 유지(바꾸면 물체가 돌아 빠졌다)
        if skill == 'pick':
            ip, _ = item_pose(i, kind)
            pb = to_base(i, ip)
            gz = pb[2] + s['grasp']
            xy = pb[:2]
            go((*xy, gz + .06), PT, PICK_OPEN, 8)    # 물체 바로 위 (수평으로 밀고 들어가면 손가락이 물체를 밀었다)
            go((*xy, gz + .02), PT, PICK_OPEN, 3)
            go((*xy, gz), PT, PICK_OPEN, 4)          # 수직으로 내려와 양옆을 감싼다
            go((*xy, gz), PT, CLOSED, 5)
            go((*xy, gz + .10), PT, CLOSED, 8)       # 옆 물체(페트병 120 mm)보다 높이 곧게 든다
            mid = (np.asarray(xy) + CARRY_P[:2]) / 2
            go((*mid, CARRY_P[2]), PT, CLOSED, 5)
            go(CARRY_P, PT, CLOSED, 5)
            go(CARRY_P, PT, CLOSED, 2)
        else:
            j = cur[i]['bin_kind'].index(place_target[i] or kind)    # 계획기가 고른 수거함(기본은 정답)
            bx, by = to_base(i, (BIN_XS[j], BIN_Y, 0.))[:2]
            bz = BIN_STAND_H + BIN_FLOOR + BIN_WALL_H + .015 + s['grasp']
            go(((bx + CARRY_P[0]) / 2, by / 2, bz + .05), PT, CLOSED, 4)
            go((bx, by, bz + .03), PT, CLOSED, 5)
            go((bx, by, bz), PT, CLOSED, 3)
            go((bx, by, bz), PT, OPEN, 4)
            go((bx - .02, by, bz + .06), PT, OPEN, 3)
            go(CARRY_P, PT, .012, 4)
        return acts

    def plan_goals(i, skill_name, kind):
        """teacher_plan과 같은 순서의 (패드 목표, 기울기). 마지막 몸쪽 자세는 None."""
        return teacher_goals[i]

    teacher_goals = [None] * N
    place_target = [None] * N     # 계획기가 고른 수거함의 재질(None이면 물체의 실제 재질)

    # ---- 닫힌 고리 전문가: 지금 상태(측정 패드·그리퍼 간격·정답 물체 위치)에서 다음 목표를 정하는 규칙.
    #      같은 규칙을 가상 상태로 굴려 청크 라벨(SmolVLA 학습 목표)도 만든다. teacher_plan(열린 고리)은 그대로 둔다.
    E_SPEED = dict(approach=.013, descend=.013, fine=.005, lift_slow=.005, lift=.0125, carry=.018)
    GRIP_W = {'can': .032, 'bottle': .030, 'carton': .030}      # 쥐었을 때 손가락 간격(물체 폭)
    EXPERT_PITCH = dict(TEACHER_PITCH)                          # 잡는 기울기(기본 교사와 같음: 캔 .6, 나머지 .8)
    if args.can_grasp_pitch is not None:
        EXPERT_PITCH['can'] = args.can_grasp_pitch
    CARRY_PREF = {'can': args.can_carry_pitch} if args.can_carry_pitch is not None else {}
    CHUNK = 16

    def gap_of(q4):
        return .022 + 2 * q4

    def expert_ctx(i, skill_name, kind):
        """기술 시작 때 한 번: 목표 좌표(정답 위치)와 경로 전체에서 IK가 닿는 하나의 기울기."""
        s = ITEM[kind]
        ctx = dict(skill=skill_name, kind=kind, w=GRIP_W[kind])
        if skill_name == 'pick':
            g0 = to_base(i, grasp_point(i, kind))
            ctx['g0'] = g0
            way = [g0 + [0, 0, .06], g0, g0 + [0, 0, .10], CARRY_P]
            base_pitch = EXPERT_PITCH.get(kind, PITCH)
        else:
            j = cur[i]['bin_kind'].index(place_target[i] or kind)      # 계획기가 고른 수거함(기본은 정답)
            bc = to_base(i, (BIN_XS[j], BIN_Y, 0.))
            bz = BIN_STAND_H + BIN_FLOOR + BIN_WALL_H + .015 + s['grasp']
            ctx['bc'], ctx['bz'] = bc[:2], bz
            way = [np.r_[bc[:2], bz + .03], np.r_[bc[:2], bz], np.r_[bc[0] - .02, bc[1], bz + .06], CARRY_P]
            base_pitch = float(K.fk(joints(i)[:4], shoulder)[1])       # 들고 온 기울기 유지(돌리면 빠진다)
        def reach(ws, p0):
            for pp in (p0, p0 - .15, p0 + .15, p0 - .3, p0 - .45):
                if all(K.ik(np.asarray(w_, float), pp, shoulder) is not None for w_ in ws):
                    return pp
            return None
        if skill_name == 'pick':
            gpch = reach(way[:2], base_pitch)                      # 잡는 기울기: 재질별 기본값 우선(교사와 같게)
            ctx['grasp_pitch'] = gpch if gpch is not None else base_pitch
            cpch = reach(way[2:], CARRY_PREF.get(kind, ctx['grasp_pitch']))   # 들기 끝·운반 자세가 닿는 기울기(쥔 뒤 천천히 바꿈)
            ctx['carry_pitch'] = cpch if cpch is not None else ctx['grasp_pitch']
        else:
            ppch = reach(way[:2], base_pitch)
            ctx['grasp_pitch'] = ctx['carry_pitch'] = ppch if ppch is not None else base_pitch
        ctx['pitch'] = ctx['grasp_pitch']
        ctx['pitch_warn'] = (skill_name == 'pick' and gpch is None)
        return ctx

    E_TOL = .004          # 위치 허용 오차(관절 처짐으로 남는 2~4 mm 정상 오차를 넘는 값)
    E_CLOSED_GAP = .008   # 이보다 좁으면 다 닫힌 것(패드가 두꺼워 물체를 쥐어도 간격 공식 값은 약 4 mm)
    E_DWELL = 4           # 다 닫힌 뒤 들기 전에 기다리는 결정 수(교사는 5결정 기다렸다)

    def expert_core(v, ctx):
        """v = dict(pad, q4, gp, between). 반환 (목표 패드, 그리퍼 명령, 단계, 끝남).
        목표는 모두 절대 경유점(측정값 + Δ로 주면 처짐이 쌓여 밀린다)."""
        pad, gap, w = np.asarray(v['pad'], float), gap_of(v['q4']), ctx['w']

        def toward(p, sp):
            p = np.asarray(p, float)
            d = p - pad
            n = np.linalg.norm(d)
            return p if n <= sp else pad + d * sp / n

        if ctx['skill'] == 'pick':
            g0, gp = ctx['g0'], np.asarray(v['gp'], float)
            lift_z = g0[2] + .10
            if gap <= w + .004:                              # 닫혔거나 닫는 중
                if not v['between']:                         # 손가락 사이에 대상이 없다 → 열고 위로
                    return toward((*pad[:2], g0[2] + .04), E_SPEED['descend']), PICK_OPEN, 'reopen', False
                if pad[2] < g0[2] + .015 and (gap > E_CLOSED_GAP or v.get('dwell', 0) < E_DWELL):
                    return np.r_[gp[:2], max(g0[2], pad[2] - .002)], CLOSED, 'close', False   # 다 닫고 몇 결정 더 기다려 쥠을 굳힌다
                if pad[2] < lift_z - .010:                   # 곧게 든다(교사와 같은 12.5 mm/결정). xy는 닫은 순간 위치
                    return toward((*ctx.get('grip_xy', gp[:2]), lift_z), E_SPEED['lift']), CLOSED, 'lift', False
                done = np.linalg.norm(pad - CARRY_P) < .006
                return toward(CARRY_P, E_SPEED['carry']), CLOSED, 'hold' if done else 'carry', done
            d = np.linalg.norm(gp[:2] - pad[:2])
            above = gp[2] + .06                              # 물체 위 60 mm에서 xy를 맞추고 수직으로 내린다
            if pad[2] < above - .005:                        # 내려가는 중
                if d >= .008:                                # 어긋났다(밀렸거나 처짐) → 다시 위로
                    return toward((*pad[:2], above), E_SPEED['descend']), PICK_OPEN, 'rise', False   # 옆으로 가지 않고 곧게 위로
                if abs(pad[2] - gp[2]) < E_TOL and d < E_TOL:
                    return gp, CLOSED, 'close', False
                if d < E_TOL and pad[2] < gp[2] + .012 and v.get('stall', 0) >= 2:   # 더 못 내려감(손끝이 바닥에 닿음) → 그 자리에서 닫기
                    return np.r_[gp[:2], pad[2]], CLOSED, 'close', False
                sp = E_SPEED['fine'] if pad[2] < gp[2] + .022 else E_SPEED['descend']
                return toward(gp, sp), PICK_OPEN, 'descend', False
            if d < E_TOL:
                return toward(gp, E_SPEED['descend']), PICK_OPEN, 'descend', False
            return toward((*gp[:2], above), E_SPEED['approach']), PICK_OPEN, 'approach', False
        bc, bz = ctx['bc'], ctx['bz']
        if v['between'] and gap <= w + .004:                 # 들고 있다
            if np.linalg.norm(pad[:2] - bc) > E_TOL:
                return toward((*bc, bz + .03), E_SPEED['carry']), CLOSED, 'to_bin', False
            if pad[2] > bz + E_TOL:
                return toward((*bc, bz), E_SPEED['fine']), CLOSED, 'lower', False
            return np.r_[bc, bz], OPEN, 'release', False
        if pad[2] < bz + .055 and np.linalg.norm(pad[:2] - bc) < .03:
            return toward((bc[0] - .02, bc[1], bz + .06), E_SPEED['approach']), OPEN, 'retreat', False
        done = np.linalg.norm(pad - CARRY_P) < .006
        return toward(CARRY_P, E_SPEED['carry']), .012, 'hold' if done else 'home', done

    def expert_label(i, ctx):
        """지금 상태의 전문가 행동 + 가상으로 굴린 청크(16×5) + 단계·라벨 가능 여부."""
        kind = ctx['kind']
        q = joints(i)
        pad = to_base(i, pad_world(i))
        off = pad - K.fk(q[:4], shoulder)[0]                  # 측정 패드와 FK 차이(처짐 보정)
        p_item, q_item = item_pose(i, kind)
        tilt = math.degrees(math.acos(np.clip(rot_from_quat(q_item)[2, 2], -1, 1)))
        gp = to_base(i, grasp_point(i, kind))
        between = np.linalg.norm(gp - pad) < .012 if ctx['skill'] == 'pick' else bool(held_now(i, kind))
        out = dict(phase=None, labelable=True, done=False, gap=gap_of(q[4]), tilt=tilt,
                   pad_mm=(pad * 1000).round(1).tolist(), item_mm=(gp * 1000).round(1).tolist())
        if not between and (tilt > 25 or p_item[2] < TABLE_H - .01) and ctx['skill'] == 'pick':
            out.update(labelable=False, why='item fallen')
            return out
        if ctx['skill'] == 'pick':                           # 하강 정체 기억: 물체 근처에서 1 mm도 못 내려간 결정 수
            lz = ctx.get('last_z')
            ctx['stall'] = ctx.get('stall', 0) + 1 if (lz is not None and pad[2] > lz - .001 and pad[2] < gp[2] + .015
                                                         and gap_of(q[4]) > ctx['w'] + .004) else 0
            ctx['last_z'] = pad[2]
        if ctx['skill'] == 'pick' and gap_of(q[4]) < E_CLOSED_GAP and between and pad[2] < ctx['g0'][2] + .015:
            ctx['dwell'] = ctx.get('dwell', 0) + 1           # 다 닫힌 채 기다린 결정 수(기억)
        elif gap_of(q[4]) > ctx['w'] + .004:
            ctx['dwell'] = 0
        pitch_now = float(K.fk(q[:4], shoulder)[1])
        v = dict(pad=pad, q4=float(q[4]), gp=gp, between=between, dwell=ctx.get('dwell', 0), pitch=pitch_now, stall=ctx.get('stall', 0))
        chunk = []
        for k in range(CHUNK):
            tgt, grip, phase, done = expert_core(v, ctx)
            held_phase = phase in ('lift', 'carry', 'to_bin', 'lower', 'release') or (phase == 'hold' and ctx['skill'] == 'pick')
            if phase == 'lift' and k == 0:                    # 쥔 무게로 어깨가 처져 −x로 밀린다 → xy 오차만큼 더 앞을 명령(비례 보정)
                err_xy = np.asarray(tgt[:2]) - v['pad'][:2]
                tgt = np.r_[np.asarray(tgt[:2]) + .8 * np.clip(err_xy, -.01, .01), tgt[2]]
            if held_phase:                                    # 쥔 동안: 운반 기울기로 결정당 0.03 rad 이내로만 바꾼다
                pc = v['pitch'] + float(np.clip(ctx['carry_pitch'] - v['pitch'], -.03, .03))
            else:
                pc = ctx['grasp_pitch']
            qq = K.ik(np.asarray(tgt) - off, pc, shoulder)
            if qq is None:                                    # 대체 기울기(쥐지 않은 단계는 넓게, 쥔 단계는 좁게)
                for dp in ((.15, -.15, -.3, .3, -.45) if not held_phase else (.02, -.02, .04, -.04)):
                    qq = K.ik(np.asarray(tgt) - off, pc + dp, shoulder)
                    if qq is not None:
                        pc += dp
                        break
            if qq is None:
                if k == 0:
                    out.update(labelable=False, why='IK')
                    return out
                chunk.append(chunk[-1])
                continue
            chunk.append(np.r_[qq, grip].tolist())
            if k == 0:
                out.update(phase=phase, done=done, pitch_cmd=round(pc, 3))
                if phase == 'close' and 'grip_xy' not in ctx:
                    ctx['grip_xy'] = np.asarray(gp[:2], float)      # 닫기 시작한 순간의 물체 xy(들 때 기준)
                elif phase == 'reopen':
                    ctx.pop('grip_xy', None)
            # 가상 상태 갱신: 패드는 명령 위치로, 그리퍼는 결정당 .012씩(쥔 물체 폭에서 멈춤), 쥔 물체는 패드와 같이 움직임
            moved = np.asarray(tgt) - v['pad']
            q4n = v['q4'] + float(np.clip(grip - v['q4'], -STEP_LIMIT[4], STEP_LIMIT[4]))
            held_v = v['between'] and gap_of(q4n) < ctx['w'] + .004
            if ctx['skill'] == 'place' and grip >= OPEN - 1e-6 and gap_of(q4n) > ctx['w'] + .004:
                held_v, v['between'] = False, False
            gp_n = v['gp'] + (moved if held_v else 0)
            btw = v['between'] if ctx['skill'] == 'place' else bool(np.linalg.norm(gp_n - np.asarray(tgt)) < .012)
            dw = v['dwell'] + 1 if (phase == 'close' and gap_of(q4n) < E_CLOSED_GAP) else (0 if grip > 0 else v['dwell'])
            v = dict(pad=np.asarray(tgt, float), q4=q4n, gp=gp_n, between=btw, dwell=dw, pitch=pc, stall=0)
        out['action'], out['chunk'] = chunk[0], chunk
        return out

    def skill(i, skill_name, kind, rec, ep_dir, text=None):
        """하위 지시 하나의 팔 동작. 제어기만 다르다. text: 계획기가 준 하위 지시(없으면 기본 문장)"""
        text = text or (f'pick up the {NAMES[kind]}' if skill_name == 'pick' else f'put the {NAMES[kind]} in the bin')
        t0 = clock.get_current_time()
        r = dict(skill=skill_name, kind=kind, instruction=text, decisions=0, calls=0, infer_wall_s=0., api=[])
        vs[i].update(phase=('집기' if skill_name == 'pick' else '놓기') + f' — "{text}"', note='')
        demo = None
        if args.record:
            demo = ep_dir / f'{len(rec["skills"]):02d}-{skill_name}-{kind}'
            (demo / 'frames').mkdir(parents=True)
            steps = (demo / 'steps.jsonl').open('w')
        if args.controller == 'teacher':
            try:
                plan = teacher_plan(i, skill_name, kind)
            except RuntimeError as e:
                r['error'] = str(e)
                plan = []
            goals = plan_goals(i, skill_name, kind) if plan else []
            for n, a in enumerate(plan):
                if n < len(goals) and goals[n] is not None:     # 측정 패드와 FK 차이만큼 목표를 옮겨 다시 푼다
                    gp, gpitch = goals[n]
                    off = to_base(i, pad_world(i)) - K.fk(joints(i)[:4], shoulder)[0]
                    qq = K.ik(np.asarray(gp) - off, gpitch, shoulder)
                    if qq is not None:
                        a = np.r_[qq, a[4]]
                if args.debug and i == 0 and n % 3 == 0:
                    Image.fromarray((yield ('sideimage',))).save(ep_dir / f'side-{skill_name}-{kind}-{n:02d}.jpg', quality=88)
                if demo is not None:
                    img = yield ('image',)
                    Image.fromarray(img).save(demo / 'frames' / f'{n:03d}.jpg', quality=92)
                    steps.write(json.dumps(dict(t=n, state=state5(i), action=np.asarray(a).tolist())) + '\n')
                cmd = arm_step(i, a)
                dlog(i, 'teacher_step', instruction=text, step=n, state=state5(i), action=np.asarray(a).round(5).tolist(),
                     goal_mm=(np.asarray(goals[n][0]) * 1000).round(1).tolist() if n < len(goals) and goals[n] is not None else None)
                for _ in range(SUB):
                    yield ('tick', (0., 0.), cmd)
                if args.debug and i == 0:
                    pad_meas = to_base(i, pad_world(i))
                    pad_cmd, _ = K.fk(cmd[:4], shoulder)
                    w_, x_, y_, z_ = base_pose(i)[2]
                    roll = math.degrees(math.atan2(2 * (w_ * x_ + y_ * z_), 1 - 2 * (x_ * x_ + y_ * y_)))
                    pitch = math.degrees(math.asin(max(-1, min(1, 2 * (w_ * y_ - z_ * x_)))))
                    pad_fk_meas, _ = K.fk(joints(i)[:4], shoulder)
                    ip, iq = item_pose(i, kind)
                    gpt_ = ip + rot_from_quat(iq) @ [0, 0, ITEM[kind]['grasp']]
                    tilt = math.degrees(math.acos(np.clip(rot_from_quat(iq)[2, 2], -1, 1)))
                    print(f'ITEM {skill_name} n={n} grasp_vs_pad_mm={np.round((to_base(i, gpt_) - pad_meas) * 1000, 1).tolist()} '
                          f'tilt={tilt:.1f} item_z={ip[2]*1000:.1f}mm grip_q={joints(i)[4]:.4f}', flush=True)
                    print(f'TRACK {skill_name} n={n} q_err={np.round(joints(i) - cmd, 3).tolist()} '
                          f'pad_err_mm={np.round((pad_meas - pad_cmd) * 1000, 1).tolist()} '
                          f'meas_vs_fkmeas_mm={np.round((pad_meas - pad_fk_meas) * 1000, 1).tolist()} '
                          f'base_roll={roll:.2f} pitch={pitch:.2f} z={base_pose(i)[0][2]*1000:.1f}mm', flush=True)
                r['decisions'] += 1
        elif args.controller == 'expert':
            ctx = expert_ctx(i, skill_name, kind)
            r['pitch'] = dict(grasp=round(ctx['grasp_pitch'], 3), carry=round(ctx['carry_pitch'], 3))
            held_frames = 0
            for n in range(args.expert_max):
                lab = expert_label(i, ctx)
                if not lab['labelable']:
                    r['error'] = f"unlabelable: {lab.get('why')}"
                    dlog(i, 'expert_step', instruction=text, step=n, labelable=False, why=lab.get('why'),
                         tilt=round(lab['tilt'], 1), pad_mm=lab['pad_mm'], item_mm=lab['item_mm'])
                    break
                a = np.asarray(lab['action'])
                if demo is not None:
                    img = yield ('image',)
                    Image.fromarray(img).save(demo / 'frames' / f'{n:03d}.jpg', quality=92)
                    steps.write(json.dumps(dict(t=n, state=state5(i), action=a.tolist(), label=a.tolist(), chunk=lab['chunk'],
                                                phase=lab['phase'], actor='expert', labelable=True, gap=round(lab['gap'], 5),
                                                pad_mm=lab['pad_mm'], item_mm=lab['item_mm'], tilt=round(lab['tilt'], 1))) + '\n')
                cmd = arm_step(i, a)
                dlog(i, 'expert_step', instruction=text, step=n, step_phase=lab['phase'], state=state5(i), action=a.round(5).tolist(),
                     gap_mm=round(lab['gap'] * 1000, 1), pitch_cmd=lab.get('pitch_cmd'), pad_mm=lab['pad_mm'], item_mm=lab['item_mm'], tilt=round(lab['tilt'], 1))
                for _ in range(SUB):
                    yield ('tick', (0., 0.), cmd)
                r['decisions'] += 1
                r.setdefault('phases', {})
                r['phases'][lab['phase']] = r['phases'].get(lab['phase'], 0) + 1
                if lab['done']:
                    held_frames += 1
                    if held_frames >= args.hold_frames:
                        r['done_by_expert'] = True
                        break
        elif args.controller == 'smolvla':
            horizon = args.horizon_pick if skill_name == 'pick' else args.horizon_place
            reset = True
            for n in range(horizon):
                img = yield ('image',)
                path = args.output / 'frames_tmp' / f'{i}.png'
                path.parent.mkdir(exist_ok=True)
                Image.fromarray(img).save(path)
                w0 = time.monotonic()
                out = yield ('policy', dict(rgb=str(path), state=state5(i), task=text, reset=reset))
                r['infer_wall_s'] += time.monotonic() - w0
                vs[i]['infer'] += time.monotonic() - w0
                r['calls'] += 1 if out.get('inferred') else 0
                reset = False
                a = np.asarray(out['action'], float)
                dlog(i, 'smolvla_step', instruction=text, step=n, state=state5(i), action=a.round(5).tolist(),
                     inferred=out.get('inferred'), infer_ms=out.get('ms'),
                     image=dimage(i, img, (384, 288)) if out.get('inferred') else None)
                if a.shape != (5,) or not np.isfinite(a).all():
                    r['error'] = 'bad action'
                    break
                cmd = arm_step(i, a)
                for _ in range(SUB):
                    yield ('tick', (0., 0.), cmd)
                r['decisions'] += 1
        else:  # gpt
            history = []
            max_calls = 20 if skill_name == 'pick' else 15
            target = joints(i)
            A = ARMS[ARM_OF[i]]
            r['sync_wall_s'] = 0.
            for n in range(max_calls):
                if A['spent'] >= args.gpt_budget:
                    r['error'] = 'budget'
                    break
                img = yield ('image',)
                q = joints(i)
                pad, pitch = K.fk(q[:4], shoulder)
                obs = dict(image=img, instruction=text, skill=skill_name, kind=kind,
                           pad_mm=(np.asarray(pad) * 1000).round(1).tolist(), pitch_rad=round(float(pitch), 3),
                           gripper_gap_mm=round((.022 + 2 * q[4]) * 1000, 1), joints=np.round(q, 4).tolist(),
                           history=history[-6:], step=n, max_steps=max_calls, env=i, episode=vs[i]['ep'])
                if dlogs[i] is not None:
                    obs['save_image'] = str(dlogs[i].parent / f'decision_images/{dcount[i]:05d}.jpg')
                    img_rel = f'decision_images/{dcount[i]:05d}.jpg'
                    dcount[i] += 1
                w0 = time.monotonic()
                out = yield ('policy', obs)
                # 응답 대기 = 이 방 자기 호출의 지연(클라이언트가 요청~응답으로 잰 값).
                # 다른 방(다른 모델)의 응답을 함께 기다린 동기화 시간은 sync_wall_s로 따로 둔다.
                own = out.get('latency')
                own = (time.monotonic() - w0) if own is None else own
                r['infer_wall_s'] += own
                r['sync_wall_s'] += max(0., time.monotonic() - w0 - own)
                vs[i]['infer'] += own
                if args.video:
                    vwait(i, own, A['label'])
                vs[i]['note'] = ((out.get('action') or {}).get('note') or out.get('status') or '')
                r['calls'] += 1
                usage = out.get('usage')
                c = A['prices'].cost(usage)
                if c is not None:
                    A['spent'] += c
                r['api'].append(dict(usage=usage, cost=c, latency=out.get('latency'), status=out.get('status')))
                act = out.get('action') or {}
                if out.get('status') != 'ok':
                    history.append(dict(step=n, error=out.get('status')))
                    dlog(i, 'gpt_call', instruction=text, step=n, status=out.get('status'), error=out.get('error'),
                         provider=A['provider'], model=A['model'], tier=A['tier'], effort=A['effort'],
                         latency_s=out.get('latency'), usage=usage, cost_usd=c, image=obs.get('save_image') and img_rel)
                    continue
                tgt = np.asarray(act.get('target_mm', np.asarray(pad) * 1000), float) / 1000
                move = tgt - np.asarray(pad)
                norm = np.linalg.norm(move)
                if norm > .03:
                    move *= .03 / norm                       # 한 번에 최대 30 mm
                new_pitch = float(np.clip(act.get('pitch_rad', pitch), .3, 1.2))
                grip = {'open': PICK_OPEN, 'close': CLOSED}.get(act.get('gripper'), q[4])
                goal = np.asarray(pad) + move
                qq = K.ik(goal, new_pitch, shoulder)
                note = 'ok'
                if qq is None:
                    note = 'unreachable, not moved'
                    qq = q[:4]
                target = np.r_[qq, grip]
                for _ in range(2):
                    cmd = arm_step(i, target)
                    for _ in range(SUB):
                        yield ('tick', (0., 0.), cmd)
                    r['decisions'] += 1
                p2, _ = K.fk(joints(i)[:4], shoulder)
                dlog(i, 'gpt_call', instruction=text, step=n, status='ok', provider=A['provider'], model=A['model'],
                     tier=A['tier'], effort=A['effort'], image=obs.get('save_image') and img_rel,
                     input=dict(pad_mm=obs['pad_mm'], pitch_rad=obs['pitch_rad'], gripper_gap_mm=obs['gripper_gap_mm'],
                                joints=obs['joints'], history_len=len(obs['history'])),
                     output=act, reasoning_summary=out.get('reasoning_summary', ''),
                     executed=dict(goal_mm=(goal * 1000).round(1).tolist(), clipped=bool(norm > .03), ik=note,
                                   pitch=round(new_pitch, 3), gripper_cmd=float(grip), pad_after_mm=(np.asarray(p2) * 1000).round(1).tolist()),
                     latency_s=out.get('latency'), usage=usage, cost_usd=c)
                history.append(dict(step=n + 1, target_mm=(tgt * 1000).round(1).tolist(), pitch=round(new_pitch, 3),
                                    gripper=act.get('gripper'), result=note, note=act.get('note', '')[:80],
                                    pad_mm_after=(np.asarray(p2) * 1000).round(1).tolist()))
                if act.get('done'):
                    r['done_by_model'] = True
                    break
        r['sim_s'] = clock.get_current_time() - t0
        # 공통 마무리(판정·시연에 넣지 않음): 주행 전에 팔을 몸 쪽으로. 그리퍼는 그대로
        start = to_base(i, pad_world(i))
        sp = float(K.fk(joints(i)[:4], shoulder)[1])
        grip_now = joints(i)[4]
        for k in range(1, 9):
            f = k / 8
            q = K.ik(start + f * (CARRY_P - start), sp, shoulder)   # 기울기는 그대로(돌리면 물체가 빠진다)
            cmd = arm_step(i, np.r_[q if q is not None else CARRY, grip_now])
            for _ in range(SUB):
                yield ('tick', (0., 0.), cmd)
        if demo is not None:
            steps.close()
            (demo / 'meta.json').write_text(json.dumps(dict(task=text, skill=skill_name, kind=kind, env=i, fps=1 / DT)))
            r['demo'] = str(demo)
        rec['skills'].append(r)
        return r

    def find_bin(i, kind, rec, tid=None):
        """분류 장소를 보고 AprilTag로 kind 수거함(또는 tid 태그 수거함)의 중심(방 기준)을 구한다."""
        img = yield ('image',)
        found = T.detect(img, T.marker_size(TAG_QUAD))
        Image.fromarray(img).save(rec['dir'] / f'sort-view-{kind}.jpg', quality=90)
        cp, cR = cam_pose(i)
        rec.setdefault('tags_seen', []).append(sorted(found))
        tid = tid or TAG_OF[kind]
        if tid not in found:
            Image.fromarray(img).save(rec['dir'] / f'tag-miss-{kind}.png')
            dlog(i, 'tag_detect', target_kind=kind, target_id=tid, seen_ids=sorted(found), found=False)
            return None
        p_cv, R_cv, _ = found[tid]
        center = T.to_world(p_cv, cp, cR)              # cam_pose가 이미 방 좌표(OFFS 뺌)
        dlog(i, 'tag_detect', target_kind=kind, target_id=tid, seen_ids=sorted(found),
             tag_cam_m=np.round(p_cv, 4).tolist(), tag_room_m=np.round(center, 4).tolist(), image=dimage(i, img, (384, 288)))
        n_cv = R_cv @ np.array([0., 0., 1.])
        if n_cv @ (-np.asarray(p_cv)) < 0:
            n_cv = -n_cv                                   # 카메라 쪽을 향하게
        normal = cR @ (T.USD_FROM_CV @ n_cv)
        n = normal[:2] / (np.linalg.norm(normal[:2]) + 1e-9)
        bin_c = center[:2] + TAG_BACK * n
        return bin_c, math.atan2(-n[1], -n[0])

    def place_items(i, lay):
        b = bodies[i]
        b.set_world_poses(*homes[i])
        b.set_velocities([0.] * 3, [0.] * 3)
        z = zero.copy()
        b.set_dof_positions(z)
        b.set_dof_velocities(z)
        b.set_dof_positions(np.r_[READY, .012].tolist(), dof_indices=ctrl)
        b.set_dof_position_targets(np.r_[READY, .012].tolist(), dof_indices=ctrl)
        if right is not None:
            b.set_dof_positions([.012], dof_indices=right)
        b.set_dof_velocity_targets([0., 0.], dof_indices=wheels)
        for k, xy in lay['items'].items():
            items[i][k].set_world_poses((np.r_[xy, TABLE_H + .0015] + OFFS[i]).tolist(), [1., 0., 0., 0.])
            items[i][k].set_velocities([0.] * 3, [0.] * 3)
        for j, kind in enumerate(lay['bin_kind']):
            for tid in (1, 2, 3):
                (tag_imgs[i][(j, tid)].MakeVisible if tid == TAG_OF[kind] else tag_imgs[i][(j, tid)].MakeInvisible)()

    monitors = [dict() for _ in range(N)]
    cur = [None] * N
    running = [None] * N         # 진행 중인 회차 기록(예산 예약 계산용)

    def can_start(i):
        """남은 예산이 이 회차 + 같은 모델의 다른 방에서 진행 중인 회차의 남은 몫(예상)보다 많아야 시작한다."""
        if args.controller != 'gpt':
            return True
        A = ARMS[ARM_OF[i]]
        left = args.gpt_budget - A['spent']
        if not A['ep_costs']:
            return left > 0
        est = float(np.mean(A['ep_costs'])) * 1.1
        need = est + sum(est * (1 - len(running[j]['results']) / max(1, len(running[j]['order'])))
                         for j in A['rooms'] if j != i and running[j] is not None)
        if left < need:
            print(f"BUDGET_STOP env{i:02d} {A['cond']}: 남은 ${left:.2f} < 필요 예상 ${need:.2f} → 이 방은 다음 회차를 시작하지 않음",
                  flush=True)
            return False
        return True
    KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
    LABELS = [args.label or {'teacher': '교사(정답 좌표 IK)', 'expert': '전문가(닫힌 고리, 정답 좌표)', 'smolvla': 'SmolVLA(미세조정)', 'gpt': ARMS[ARM_OF[i]]['label']}[args.controller]
              for i in range(N)]
    vs = [dict(phase='준비', note='', infer=0., ep=0, marks='', dir=None, n=0, t0=0., holds=[]) for _ in range(N)]
    dlogs = [None] * N           # 회차별 판단 기록(decisions.jsonl): 모델 입력·출력·실행 결과·판정 사건
    dcount = [0] * N

    def dlog(i, kind, **kw):
        if dlogs[i] is None:
            return
        rec_ = dict(t_sim=round(clock.get_current_time(), 3), t_wall=round(time.time(), 3), env=i, episode=vs[i]['ep'],
                    phase=vs[i]['phase'], kind=kind, **kw)
        with dlogs[i].open('a') as f:
            f.write(json.dumps(rec_, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')

    def dimage(i, img, size=None):
        """판단에 쓴 이미지를 회차 폴더에 저장하고 상대 경로를 돌려준다."""
        if dlogs[i] is None:
            return None
        rel = f'decision_images/{dcount[i]:05d}.jpg'
        path = dlogs[i].parent / rel
        path.parent.mkdir(exist_ok=True)
        im = Image.fromarray(img)
        if size:
            im = im.resize(size, Image.BILINEAR)
        im.save(path, quality=85)
        dcount[i] += 1
        return rel
    encoders = []
    fdir = '/usr/share/fonts/truetype/nanum/'
    try:
        F_BIG, F_SMALL = ImageFont.truetype(fdir + 'NanumSquareB.ttf', 20), ImageFont.truetype(fdir + 'NanumSquareR.ttf', 17)
    except OSError:
        F_BIG = F_SMALL = ImageFont.load_default()

    def vframe(i):
        st = vs[i]
        if st['dir'] is None:
            return
        ov, rb = np.asarray(vanns[i].get_data()), np.asarray(anns[i].get_data())
        if ov.ndim != 3 or rb.ndim != 3 or ov.shape[:2] != (480, 640) or rb.shape[:2] != (480, 640):
            return
        canvas = Image.new('RGB', (1280, 576), (20, 20, 22))
        canvas.paste(Image.fromarray(ov[:, :, :3]), (0, 0))
        canvas.paste(Image.fromarray(rb[:, :, :3]), (640, 0))
        dr = ImageDraw.Draw(canvas)
        for x, t in ((0, '전체 장면'), (640, '로봇 전방 카메라 (정책 입력)')):
            dr.rectangle((x, 0, x + 10 + 9 * len(t) * 2, 26), fill=(0, 0, 0))
            dr.text((x + 6, 4), t, font=F_SMALL, fill=(255, 255, 255))
        sim_t = clock.get_current_time() - st['t0']
        dr.text((12, 486), f"{LABELS[i]} · 방 {i} · 회차 {st['ep'] + 1} · {st['phase']}", font=F_BIG, fill=(255, 220, 120))
        dr.text((12, 516), f"시뮬 {sim_t:5.1f} s · 응답 대기 누적 {st['infer']:5.1f} s · 실물 환산 {sim_t + st['infer']:5.1f} s"
                           f"    {st['marks']}", font=F_SMALL, fill=(230, 230, 230))
        if st['note']:
            dr.text((12, 544), f"모델 메모: {st['note'][:110]}", font=F_SMALL, fill=(150, 200, 255))
        st['dir'].mkdir(parents=True, exist_ok=True)
        canvas.save(st['dir'] / f"{st['n']:05d}.jpg", quality=85)
        st['n'] += 1

    def vwait(i, sec, who):
        """실물 환산 영상용: 응답을 기다린 만큼 마지막 화면을 멈춰 보여 줄 프레임(띠 표시)을 만든다."""
        st = vs[i]
        if st['dir'] is None:
            return
        if st['n'] == 0:          # 회차 첫 집기는 주행 없이 바로 시작해 아직 프레임이 없다 → 지금 화면을 한 장 찍는다
            vframe(i)
            if st['n'] == 0:
                return
        k = st['n'] - 1
        im = Image.open(st['dir'] / f'{k:05d}.jpg').convert('RGB')
        dr = ImageDraw.Draw(im)
        dr.rectangle((640, 392, 1280, 472), fill=(140, 24, 24))
        dr.text((654, 400), f'응답 기다리는 중  {sec:.1f} s', font=F_BIG, fill=(255, 255, 255))
        dr.text((654, 432), f'{who} · 기다리는 동안 로봇은 멈춰 있음', font=F_SMALL, fill=(255, 225, 225))
        name = f'h{k:05d}_{len(st["holds"]):04d}.jpg'
        im.save(st['dir'] / name, quality=85)
        st['holds'].append((k, name, sec))

    def vencode(i):
        st = vs[i]
        if st['dir'] is None or st['n'] == 0:
            return
        out = st['dir'].parent / 'video_2x.mp4'              # 시뮬 시간(대기 없음), 2배속
        cmd = (f'ffmpeg -loglevel error -y -framerate {8} -i "{st["dir"]}/%05d.jpg" '
               f'-c:v libx264 -pix_fmt yuv420p -crf 23 "{out}"')
        if st['holds']:                                      # 실물 환산(응답 대기만큼 화면 멈춤), 2배속
            by = {}
            for k, name, sec in st['holds']:
                by.setdefault(k, []).append((name, sec))
            lines = []
            for k in range(st['n']):
                lines += [f"file '{k:05d}.jpg'", 'duration 0.125']
                for name, sec in by.get(k, []):
                    lines += [f"file '{name}'", f'duration {max(.125, sec / 2):.3f}']
            lines.append(f"file '{st['n'] - 1:05d}.jpg'")
            (st['dir'] / 'realtime.txt').write_text('\n'.join(lines) + '\n')
            rt = st['dir'].parent / 'video_realtime_2x.mp4'
            cmd += (f' && ffmpeg -loglevel error -y -f concat -safe 0 -i "{st["dir"]}/realtime.txt" -fps_mode cfr -r 8 '
                    f'-c:v libx264 -pix_fmt yuv420p -crf 23 "{rt}"')
        encoders.append(subprocess.Popen(['bash', '-c', cmd + f' && rm -r "{st["dir"]}"']))
        st['dir'] = None

    def do_item(i, kind, rec, d, lay, mon, tag=None, texts=(None, None), stop_if_not_picked=False):
        """쓰레기 하나: 받침 앞 → 집기 → 분류 장소 → 태그로 수거함 찾기 → 놓기 → 판정.
        tag: 계획기가 고른 수거함 태그(없으면 실제 재질의 태그). 판정은 항상 실제 재질 기준."""
        tag = tag or TAG_OF[kind]
        tag_kind = {v: k for k, v in TAG_OF.items()}[tag]
        place_target[i] = tag_kind
        res = dict(kind=kind, bin_tag=tag)
        t_item = clock.get_current_time()
        mon['kind'] = kind
        vs[i].update(phase=f'주행: 쓰레기 받침으로 ({KO[kind]} 차례)', note='')
        ok = yield from nav_to(i, HOME, rec)
        r = yield from skill(i, 'pick', kind, rec, d, text=texts[0])
        res['pick'] = dict(sim_s=r['sim_s'], infer_wall_s=r['infer_wall_s'], calls=r['calls'])
        res['picked'] = bool(held_now(i, kind)) if stop_if_not_picked else mon['held'][kind]
        res['wrong_pick'] = [k for k in ITEM if k != kind and mon['held'][k] and k not in rec.get('done_kinds', [])]
        yield from top(i, d, f'{kind}-picked')
        if stop_if_not_picked and not res['picked']:
            res.update(success=False, pick_failed=True, item_sim_s=clock.get_current_time() - t_item)
            dlog(i, 'item_attempt', item=kind, picked=False)
            mon['kind'] = None
            return res
        vs[i].update(phase='주행: 분류 장소로', note='')
        yield from nav_back(i, .12, rec)
        ok = ok and (yield from nav_to(i, SORT_VIEW, rec))
        vs[i]['phase'] = f'AprilTag로 태그 {tag} 수거함 찾기'
        yield from top(i, d, f'{kind}-sortview')
        target = (yield from find_bin(i, kind, rec, tid=tag)) if ok else None
        if target is None:
            res['error'] = 'bin not found' if ok else rec.get('nav_fail', 'nav')
        else:
            (bx, by), yaw = target
            park = (bx - PARK_D * math.cos(yaw), by - PARK_D * math.sin(yaw), yaw)
            j = lay['bin_kind'].index(tag_kind)
            res['bin_est_err_m'] = round(float(np.hypot(bx - BIN_XS[j], by - BIN_Y)), 4)
            res['held_before_place'] = bool(held_now(i, kind))
            vs[i]['phase'] = f'주행: 태그 {tag} 수거함 앞으로 (태그 추정 오차 {res["bin_est_err_m"] * 100:.1f} cm)'
            ok = yield from nav_to(i, park, rec)
            monitors[i].setdefault('released', set()).add(kind)   # 놓기 단계부터는 손에서 떨어지는 게 정상
            r = yield from skill(i, 'place', kind, rec, d, text=texts[1])
            res['place'] = dict(sim_s=r['sim_s'], infer_wall_s=r['infer_wall_s'], calls=r['calls'])
            yield from top(i, d, f'{kind}-placed')
            vs[i].update(phase='뒤로 빠짐', note='')
            yield from nav_back(i, .15, rec)
        # 판정: 물체가 어느 수거함 안에 안착했나(실제 재질 기준)
        for _ in range(10):
            yield ('tick', (0., 0.), None)
        res['final_bin'] = bin_of(i, kind, lay)
        res['success'] = res['final_bin'] == kind and mon['settled'][kind] >= .5
        res['t_held'] = mon['t_held'].get(kind)
        res['t_drop'] = mon.get('t_drop', {}).get(kind)
        res['t_settled'] = mon['t_settled'].get(kind)
        res['item_sim_s'] = clock.get_current_time() - t_item
        rec['results'].append(res)
        dlog(i, 'item_result', item=res['kind'], **{k: v for k, v in res.items() if k not in ('pick', 'place', 'kind')})
        vs[i]['marks'] += f"{KO[kind]} {'성공' if res['success'] else '실패'}   "
        rec.setdefault('done_kinds', []).append(kind)
        mon['kind'] = None
        place_target[i] = None
        return res

    def plan_loop(i, e, rec, d, lay, mon):
        """계획기 순환: 결정 지점마다 인식 결과 글 → 계획기 → 실행(집어 넣기 / 다시 보기 / 재시도 / 건너뛰기 / 끝)."""
        prng = np.random.default_rng(args.seed * 1000 + 7919 * (i % PER) + e)     # 인식 잡음(같은 배치 = 같은 잡음)
        xy = {k: (to_base(i, item_pose(i, k)[0])[:2] * 1000) for k in ITEM}
        percep = PL.Perception(xy, prng)
        remaining, close_ids, history, tries = set(percep.items), set(), [], {}
        rec['planner'] = dict(kind=args.planner, calls=0, look_again=0, retries=0, skips=0, invalid=0, wait_s=0.)
        for n_dec in range(16):
            if not remaining:
                break
            inp = PL.planner_input('Sort the three kinds of trash', percep.scene(remaining, close_ids), history)
            vs[i].update(phase='계획기 판단 중', note='')
            out = yield ('plan', inp)
            rec['planner']['calls'] += 1
            rec['planner']['wait_s'] += out.get('latency') or 0.
            vs[i]['infer'] += out.get('latency') or 0.
            if args.video and out.get('latency'):
                vwait(i, out['latency'], f'계획기 {args.planner}')
            dec = out.get('action') or {}
            dlog(i, 'plan_call', planner=args.planner, step=n_dec, input=inp, decision=dec, status=out.get('status'),
                 error=out.get('error'), rationale=dec.get('rationale'), reasoning_summary=out.get('reasoning_summary', ''),
                 latency_s=out.get('latency'), usage=out.get('usage'), cost_usd=out.get('cost'),
                 truth={str(n): it['kind'] for n, it in percep.items.items()})
            act, n = dec.get('action'), dec.get('item_id')
            vs[i]['note'] = (dec.get('rationale') or '')[:110]
            if act == 'finish':
                break
            if n not in remaining or act not in ('pick_place', 'look_again', 'retry', 'skip'):
                rec['planner']['invalid'] += 1
                history.append(dict(event='invalid_decision', detail=f'{act} {n}'))
                continue
            if act == 'look_again':
                rec['planner']['look_again'] += 1
                vs[i]['phase'] = f'물체 {n} 가까이 다시 보기'
                for _ in range(int(15. / TICK)):                    # 다시 보기에 드는 시간(대역, mission_sim과 같게)
                    yield ('tick', (0., 0.), None)
                close_ids.add(n)
                history.append(dict(event='looked_again', item_id=n))
                continue
            if act == 'skip':
                rec['planner']['skips'] += 1
                remaining.discard(n)
                history.append(dict(event='skipped', item_id=n))
                continue
            kind = percep.items[n]['kind']
            mat = dec.get('material') if dec.get('material') in ITEM else kind
            tag = dec.get('bin_tag') if dec.get('bin_tag') in (1, 2, 3) else TAG_OF[mat]
            if act == 'retry':
                rec['planner']['retries'] += 1
            tries[n] = tries.get(n, 0) + 1
            slot = PL.slot_word(xy[kind][1])
            texts = (dec.get('sub_instruction') or PL.sub_instruction(mat, slot), PL.sub_instruction(mat, slot, 'place'))
            res = yield from do_item(i, kind, rec, d, lay, mon, tag=tag, texts=texts, stop_if_not_picked=True)
            if res.get('pick_failed'):
                history.append(dict(event='pick_failed', item_id=n, tries=tries[n]))
                yield from arm_move(i, np.r_[READY, .012], 6)
                if tries[n] >= 3:                                   # 같은 물체 3번 실패면 그만
                    remaining.discard(n)
                continue
            remaining.discard(n)
            history.append(dict(event='placed', item_id=n, bin_tag=tag, dropped_before_bin=not res.get('held_before_place', True)))
        # 끝까지 넣지 못한 물체(포기·재시도 초과·판단 안 함)도 실패로 기록해야 성공률이 맞다
        done_kinds = {r_['kind'] for r_ in rec['results']}
        for n_, it in percep.items.items():
            if it['kind'] not in done_kinds:
                why = 'skipped' if any(h.get('event') == 'skipped' and h.get('item_id') == n_ for h in history) else (
                    'pick_failed' if tries.get(n_, 0) else 'not_attempted')
                res_ = dict(kind=it['kind'], success=False, abandoned=why, tries=tries.get(n_, 0))
                rec['results'].append(res_)
                dlog(i, 'item_result', item=it['kind'], success=False, abandoned=why, tries=tries.get(n_, 0))

    def episode(i, e):
        lay = cur[i] = layout(rngs[i])
        d = args.output / f'env{i:02d}-ep{e:02d}'
        d.mkdir()
        rec = dict(env=i, episode=e, dir=d, arm=ARMS[ARM_OF[i]]['key'], layout_room=i % PER,
                   order=lay['order'], slot_kind=lay['slot_kind'], bin_kind=lay['bin_kind'],
                   items_xy={k: np.round(v, 4).tolist() for k, v in lay['items'].items()}, skills=[], results=[])
        running[i] = rec
        place_items(i, lay)
        for _ in range(10):
            yield ('tick', (0., 0.), np.r_[READY, .012])
        Image.fromarray((yield ('image',))).save(d / 'start.jpg', quality=90)
        yield from top(i, d, 'start')
        vs[i]['ep'] = e
        dlogs[i], dcount[i] = d / 'decisions.jsonl', 0
        dlog(i, 'episode_start', controller=args.controller, label=LABELS[i], arm=ARMS[ARM_OF[i]]['key'],
             layout_room=i % PER, layout=dict(
            items_xy={k: np.round(v, 4).tolist() for k, v in lay['items'].items()}, bin_kind=lay['bin_kind'], order=lay['order']))
        if args.video:
            vs[i].update(phase='준비', note='', infer=0., ep=e, marks='', dir=d / 'video', n=0, t0=clock.get_current_time(), holds=[])
        mon = monitors[i] = dict(kind=None, held={k: False for k in ITEM}, lift={k: 0. for k in ITEM},
                                 z0={k: TABLE_H for k in ITEM}, settled={k: 0. for k in ITEM}, t_held={}, t_settled={})
        t_start = clock.get_current_time()
        if args.planner == 'none':
            for kind in lay['order']:
                yield from do_item(i, kind, rec, d, lay, mon)
        else:
            yield from plan_loop(i, e, rec, d, lay, mon)
        rec['sim_s'] = clock.get_current_time() - t_start
        rec['infer_wall_s'] = sum(s['infer_wall_s'] for s in rec['skills'])
        rec['plan_wait_s'] = rec.get('planner', {}).get('wait_s', 0.)
        rec['real_equiv_s'] = rec['sim_s'] + rec['infer_wall_s'] + rec['plan_wait_s']   # 계획기 응답 대기도 로봇이 멈춰 기다림
        rec['successes'] = sum(r['success'] for r in rec['results'])
        rec['all_success'] = rec['successes'] == len(rec['results'])
        rec['sync_wall_s'] = sum(s.get('sync_wall_s', 0.) for s in rec['skills'])
        rec['budget_cut'] = any(s.get('error') == 'budget' for s in rec['skills'])
        rec['api_calls'] = sum(s['calls'] for s in rec['skills']) if args.controller == 'gpt' else 0
        costs = [a['cost'] for s in rec['skills'] for a in s['api'] if a['cost'] is not None]
        rec['api_cost_usd'] = sum(costs) if args.controller == 'gpt' else 0.
        ARMS[ARM_OF[i]]['ep_costs'].append(rec['api_cost_usd'])
        running[i] = None
        out = {k: v for k, v in rec.items() if k != 'dir'}
        (d / 'result.json').write_text(json.dumps(out, indent=2, default=float))
        if args.video:
            vs[i]['phase'] = f"회차 끝: {rec['successes']}/{len(rec['results'])} 성공"
            vframe(i)
            vencode(i)
        trials.append(out)
        print(f'EPISODE env{i:02d} ep{e} success {rec["successes"]}/{len(rec["results"])} sim {rec["sim_s"]:.1f}s '
              f'infer {rec["infer_wall_s"]:.1f}s', flush=True)

    def top(i, d, name):
        if args.debug and i == 0:
            img = yield ('topimage',)
            Image.fromarray(img).save(d / f'top-{name}.jpg', quality=90)
        return
        yield

    def grasp_point(i, k):
        p, q = item_pose(i, k)
        return p + rot_from_quat(q) @ np.array([0., 0., ITEM[k]['grasp']])

    def held_now(i, kind):
        p, _ = item_pose(i, kind)
        return np.linalg.norm(grasp_point(i, kind) - pad_world(i)) < .04 and p[2] > TABLE_H + .02

    def bin_of(i, kind, lay):
        p, _ = item_pose(i, kind)
        for j, bk in enumerate(lay['bin_kind']):
            if (abs(p[0] - BIN_XS[j]) <= BIN_IN / 2 and abs(p[1] - BIN_Y) <= BIN_IN / 2
                    and BIN_STAND_H <= p[2] <= BIN_STAND_H + BIN_FLOOR + BIN_WALL_H):
                return bk
        return None

    def monitor():
        now = clock.get_current_time()
        for i in range(N):
            mon = monitors[i]
            if not mon or mon.get('kind') is None:
                continue
            pad = pad_world(i)
            for k in ITEM:
                p, _ = item_pose(i, k)
                if p[2] - mon['z0'][k] >= .025 and np.linalg.norm(grasp_point(i, k) - pad) <= .04:
                    if not mon['held'][k]:
                        mon['t_held'][k] = now
                        dlog(i, 'judge_held', item=k, item_z_m=round(float(p[2]), 4))
                    mon['held'][k] = True
            k = mon['kind']
            p, _ = item_pose(i, k)
            if mon['held'][k] and k not in mon.setdefault('t_drop', {}) and k not in mon.get('released', set()):
                if np.linalg.norm(grasp_point(i, k) - pad) > .06:
                    mon['t_drop'][k] = now
                    dlog(i, 'judge_drop', item=k, item_m=np.round(p, 4).tolist())
            lin, ang = items[i][k].get_velocities()
            inside = False
            for j in range(3):
                if abs(p[0] - BIN_XS[j]) <= BIN_IN / 2 and abs(p[1] - BIN_Y) <= BIN_IN / 2 and p[2] < BIN_STAND_H + .03:
                    inside = True
            rest = (inside and np.linalg.norm(lin.numpy()[0]) < .012 and np.linalg.norm(ang.numpy()[0]) < .2
                    and np.linalg.norm(grasp_point(i, k) - pad) > .035)
            if rest and mon['settled'][k] == 0.:
                mon['t_settled'][k] = now
                dlog(i, 'judge_in_bin', item=k, item_m=np.round(p, 4).tolist())
            mon['settled'][k] = mon['settled'][k] + TICK if rest else 0.

    # ---- 주 루프
    gens = []
    for i in range(N):
        def chain(i=i):
            for e in range(args.episodes):
                if e < args.skip_episodes:
                    layout(rngs[i])          # 같은 난수 순서를 유지하려고 뽑기만 한다
                    continue
                if not can_start(i):
                    return
                yield from episode(i, e)
        gens.append(chain())
    pending = [None] * N        # 생성기에 보낼 값
    alive = [True] * N
    cmds = [None] * N
    waiting = set()
    ntick = [0]
    t_wall = time.monotonic()
    last_print = 0.
    paused = False   # 반복을 넘어 유지: 계획기·API 답을 기다리느라 멈춘 뒤 `continue`로 넘어가도 다음 반복에서 다시 재생해야 한다
    while any(alive):
        jobs = {}
        for i in range(N):
            if not alive[i] or cmds[i] is not None or i in waiting:
                continue
            while True:
                try:
                    req = gens[i].send(pending[i])
                except StopIteration:
                    alive[i] = False
                    break
                pending[i] = None
                if req[0] == 'tick':
                    cmds[i] = req
                    break
                if not paused:
                    clock.pause()
                    paused = True
                if req[0] == 'image':
                    pending[i] = capture(i)
                    continue
                if req[0] in ('topimage', 'sideimage'):
                    pending[i] = capture(i, f'{envs[0]}/' + ('TopCam' if req[0] == 'topimage' else 'SideCam'), warm=10)
                    continue
                if req[0] == 'plan':
                    if args.planner == 'rule':
                        t0p = time.monotonic()
                        pending[i] = dict(status='ok', action=PL.rule_planner(req[1]), latency=time.monotonic() - t0p)
                        continue
                    jobs[i] = pool.submit(plan_call, req[1])
                    waiting.add(i)
                    break
                if req[0] == 'policy':
                    if args.controller == 'gpt':
                        jobs[i] = pool.submit(ARMS[ARM_OF[i]]['policy'], req[1])
                        waiting.add(i)
                        break
                    pending[i] = policy(req[1])
                    continue
        if jobs:
            for i, fut in jobs.items():      # 여러 방의 API 호출을 동시에 기다린다(물리 멈춤)
                pending[i] = fut.result()
                waiting.discard(i)
            continue
        if round(clock.get_current_time() / TICK) % 40 == 0:
            save_ledger()
            save_planner_ledger()
        if paused or not clock.is_playing():   # 멈췄으면 항상 다시 재생(멈춤은 다음 갱신에야 반영돼 is_playing()이 아직 True일 수 있다:
            clock.play()                         # 즉시 답하는 규칙 계획기, 화면 캡처 없이 답을 기다린 Qwen·GPT 계획기에서 발생)
            paused = False
        if not any(alive):
            break
        for i, c in enumerate(cmds):
            if c is None:
                continue
            _, wh, arm = c
            if wh is not None:
                bodies[i].set_dof_velocity_targets(list(wh), dof_indices=wheels)
            if arm is not None:
                a = np.asarray(arm, float)
                bodies[i].set_dof_position_targets(a.tolist(), dof_indices=ctrl)
                if right is not None:
                    bodies[i].set_dof_position_targets([a[-1]], dof_indices=right)
        cmds = [None] * N
        advance(TICK, monitor)
        fresh[0] = False
        ntick[0] += 1
        if args.video and ntick[0] % args.video_every == 0:
            for i in range(N):
                if alive[i]:
                    vframe(i)
        if time.monotonic() - last_print > 30:
            last_print = time.monotonic()
            print(f'SIM {clock.get_current_time():.1f}s wall {time.monotonic() - t_wall:.0f}s alive {sum(alive)} spent '
                  + ' '.join(f"{A['key']} ${A['spent']:.3f}" for A in ARMS if args.controller == 'gpt'), flush=True)
    if clock.is_playing() is False:
        clock.play()

    for enc in encoders:
        enc.wait()
    # ---- 요약 (모델(팔)별 + 단일 모델이면 예전 형식 그대로 최상위에)
    def summ(A, tr):
        its = [r for t in tr for r in t['results']]
        ok_ = sum(r['success'] for r in its)
        cost = A['spent'] - A['spent_before'] if args.controller == 'gpt' else 0.
        s_ = dict(arm=A['key'], label=A['label'], rooms=A['rooms'],
                  gpt_model=A['model'], gpt_tier=A['tier'], gpt_effort=A['effort'], provider=A['provider'],
                  episodes=len(tr), episode_all_success=sum(t['all_success'] for t in tr),
                  budget_cut_episodes=sum(bool(t.get('budget_cut')) for t in tr),
                  items=len(its), item_success=ok_, item_success_rate=ok_ / max(1, len(its)),
                  picked=sum(bool(r.get('picked')) for r in its),
                  mean_episode_sim_s=float(np.mean([t['sim_s'] for t in tr])) if tr else None,
                  mean_episode_infer_wall_s=float(np.mean([t['infer_wall_s'] for t in tr])) if tr else None,
                  mean_episode_real_equiv_s=float(np.mean([t['real_equiv_s'] for t in tr])) if tr else None,
                  mean_episode_sync_wall_s=float(np.mean([t.get('sync_wall_s', 0.) for t in tr])) if tr else None,
                  api_cost_usd=cost, api_calls=sum(t['api_calls'] for t in tr),
                  price_checked_on=A['prices'].checked if args.controller == 'gpt' else None,
                  api_cost_this_run_usd=cost, api_cost_condition_total_usd=A['spent'])
        if args.controller == 'gpt':
            s_['api_cost_per_item_success_usd'] = cost / ok_ if ok_ else None
        return s_

    per_arm = [summ(A, [t for t in trials if t['arm'] == A['key']]) for A in ARMS]
    summary = dict(controller=args.controller, envs=N, episodes_per_env=args.episodes, seed=args.seed,
                   smolvla_ckpt=str(args.smolvla_ckpt) if args.smolvla_ckpt else None,
                   wall_s=time.monotonic() - t_wall)
    if len(ARMS) == 1:
        summary.update({k: v for k, v in per_arm[0].items() if k not in ('arm', 'label', 'rooms', 'provider')})
    else:
        summary['arms'] = per_arm
    save_ledger()
    save_planner_ledger()
    if args.planner != 'none':
        P_ = [t.get('planner', {}) for t in trials]
        summary['planner'] = dict(kind=args.planner, model=args.planner_model if args.planner == 'gpt' else str(args.planner_ckpt),
                                  effort=args.planner_effort if args.planner == 'gpt' else None,
                                  calls=sum(x.get('calls', 0) for x in P_), look_again=sum(x.get('look_again', 0) for x in P_),
                                  retries=sum(x.get('retries', 0) for x in P_), invalid=sum(x.get('invalid', 0) for x in P_),
                                  wait_s=sum(x.get('wait_s', 0.) for x in P_),
                                  cost_usd=PLAN['spent'] - PLAN['spent_before'] if args.planner == 'gpt' else 0.)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, default=float) + '\n')
    for A, s_ in zip(ARMS, per_arm):
        if not s_['episodes']:
            print(f"RESULT {A['key']}: 끝난 회차 없음", flush=True)
            continue
        line = (f"RESULT {A['key'] if args.controller == 'gpt' else args.controller}: 쓰레기 {s_['item_success']}/{s_['items']} 성공, "
                f"회차 전체성공 {s_['episode_all_success']}/{s_['episodes']}, "
                f"회차 평균 시뮬 {s_['mean_episode_sim_s']:.1f}s + 추론 대기 {s_['mean_episode_infer_wall_s']:.1f}s "
                f"= 실물 환산 {s_['mean_episode_real_equiv_s']:.1f}s")
        if args.controller == 'gpt':
            per = s_['api_cost_per_item_success_usd']
            line += (f", API ${s_['api_cost_usd']:.2f}" + (f' · 성공 1개당 ${per:.2f}' if per else ' · 성공 없음')
                     + f" (추정, 가격표 {s_['price_checked_on']}) · 조건 누적 ${A['spent']:.2f}/${args.gpt_budget:.0f}")
        print(line, flush=True)
    if policy is not None and hasattr(policy, 'close'):
        policy.close()


try:
    run()
except BaseException:
    import traceback
    traceback.print_exc()
    app.close(exit_code=1)
    raise
else:
    app.close()
