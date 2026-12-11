#!/usr/bin/env python3
"""Build the Factrio Isaac Sim robot asset (sim/robot/factrio.usda + payloads/) from the factrio_description xacro.

  python3 sim/robot/tools/build_factrio.py [--description DIR] [--urdf EXPANDED.urdf] [--ascii]

Python 3.8+ with the `xacro` module (`pip install xacro`; no ROS, USD or Isaac install is needed). If `pxr` happens to
be importable (e.g. Isaac Sim's python) payloads/geometries.usd is re-saved as binary crate unless --ascii.

Authority: <description>/urdf/turtlebot3_manipulation.urdf.xacro, expanded here with xacro and use_sim:=true (default
project3 cameras / arm limits). The xacros are copied to a temporary directory where only `$(find
factrio_description)` is replaced by that directory, so ROS is not needed. --urdf builds from an already expanded
URDF instead (package://factrio_description/ URIs resolve to --description). Meshes are read at build time from the
local original STL/OBJ files and written into payloads/geometries.usd; the built asset has no parent, absolute or
network asset paths and needs no file outside sim/robot at runtime.

Layout (reference architecture: waffle-rmx52/sim/waffle):
  factrio.usda                  entry: base + variantSet Physics (none / physics / physx, default physx)
  payloads/base.usda            link hierarchy (one Xform per URDF link, frames included), visuals, collision shapes
  payloads/materials.usda       looks (URDF material colours, OBJ .mtl colours)
  payloads/robot.usda           Isaac robot schema (links, joints)
  payloads/sensors.usda         cameras under their URDF optical frames (D435 colour + depth, Pi Camera V2),
                                LDS-03 RTX lidar under base_scan, IMU under imu_link (waffle-rmx52 sensor prims)
  payloads/geometries.usd       mesh data
  payloads/Physics/physics.usda engine-neutral: rigid bodies, URDF masses/inertias, joints, limits, drives, materials
  payloads/Physics/physx.usda   physics.usda + PhysX-only: articulation, joint velocity/armature, gripper mimic
"""
import argparse
import math
import re
import shutil
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path

ROBOT_DIR = Path(__file__).resolve().parent.parent  # sim/robot
ROOT = 'factrio'
DEG = math.pi / 180.0  # USD angular drive gains are per degree

# Drives (URDF has no gains; values from waffle-rmx52/sim/build_robot.py, same XM430-W350 arm servos).
# Arm: position mode, servo P 800 -> 18.9 Nm/rad, damping 1.04 Nm.s/rad, reflected rotor inertia 0.0055 kg.m^2.
ARM_STIFFNESS, ARM_DAMPING, ARM_ARMATURE = 18.9, 1.04, 0.0055
# Gripper rack 0.015 m/rad: the arm's gains through r^2 (damping /10 keeps the ~70 mm/s no-load closing speed).
GRIPPER_STIFFNESS = ARM_STIFFNESS / 0.015 ** 2
GRIPPER_DAMPING = ARM_DAMPING / 0.015 ** 2 / 10
# Wheels (XL430-W250 per URDF: 1.5 Nm, 24.5 rad/s): velocity drive whose damping is the motor line effort/velocity.
WHEEL_DAMPING = 1.5 / 24.5
DRIVES = {  # joint name pattern -> (kind, stiffness SI, damping SI); maxForce = URDF effort, target 0
    r'wheel_(left|right)_joint': ('velocity', 0.0, WHEEL_DAMPING),
    r'joint[1-4]': ('position', ARM_STIFFNESS, ARM_DAMPING),
    r'gripper_left_joint': ('position', GRIPPER_STIFFNESS, GRIPPER_DAMPING),
}
ARMATURE = {r'joint[1-4]': ARM_ARMATURE}
ARTICULATION_POSITION_ITERATIONS = 16
# Collision approximation for URDF mesh collisions (dynamic bodies need convex shapes); default convexHull.
MESH_APPROXIMATION = {'project3_wrist': 'convexDecomposition'}
# Body pairs whose convex hulls touch at the zero pose without being joined by a joint (PhysX already filters
# parent/child pairs): filtered so self-collision stays on for everything else.
FILTERED_PAIRS = {
    'base_link': ['link2'],
    'base_scan': ['link1', 'link2'],
    'wrist_bracket': ['link4', 'gripper_left_link', 'gripper_right_link'],
    'camera_link': ['link4', 'link5', 'gripper_left_link', 'gripper_right_link'],
}
# Physics materials (estimates as in waffle-rmx52: tyre grip, low-drag ball casters, grippy finger pads):
# name -> (static, dynamic, PhysX combine mode, links whose collisions bind it)
PHYSICS_MATERIALS = {
    'wheel_rubber': (0.9, 0.8, 'max', ['wheel_left_link', 'wheel_right_link']),
    'caster_ball': (0.1, 0.08, 'min', ['caster_back_left_link', 'caster_back_right_link']),
    'gripper_pad': (1.0, 0.9, 'max', ['gripper_left_link', 'gripper_right_link']),
}
# Cameras, one prim per URDF optical frame (ROS optical: +Z forward, +Y down). Nominal pinhole, principal point at
# the image centre, square pixels. D435 colour fx: a real D435 colour stream at 640x480 (waffle-rmx52 measure,
# 2026-11-29, mean of fx/fy); D435 depth fx: IR imager at 640x480; Pi Camera V2 (IMX219, 3.04 mm lens, 1.12 um
# pixels, full 3280 px width binned to 640).
CAMERAS = OrderedDict([
    ('camera_color_optical_frame', dict(prim='d435_color', size=(640, 480), fx=606.1, clip=(0.01, 100.0),
                                        topics=['/camera/color/image_raw'], encodings=['rgb8'])),
    ('camera_depth_optical_frame', dict(prim='d435_depth', size=(640, 480), fx=385.0, clip=(0.105, 10.0),
                                        topics=['/camera/depth/image_rect_raw'], encodings=['16UC1'])),
    ('pi_camera_optical_frame', dict(prim='pi_camera', size=(640, 480), fx=3.04 / 0.00112 * 640 / 3280,
                                     clip=(0.01, 100.0), topics=['/pi_camera/image_raw'], encodings=['rgb8'])),
])
# Lidar and IMU: the same prims and values as waffle-rmx52/sim/build_robot.py (same TurtleBot3 LDS-03 and OpenCR
# ICM-20648), embedded here. LDS-03: 360 deg, 10 Hz, 4 kHz (0.9 deg, 400 points), range 0.10-12 m, 3 mm accuracy.
LIDAR_PRIM, LIDAR_FRAME = 'lidar', 'base_scan'
LIDAR_APIS = ['OmniSensorGenericLidarCoreAPI', 'OmniSensorGenericLidarCoreEmitterStateAPI:s001']
LIDAR = [  # (usda type, attribute, value)
    ('bool', 'omni:sensor:Core:accumulateOutputs', '1'), ('float', 'omni:sensor:Core:azimuthErrorStd', '0'),
    ('float[]', 'omni:sensor:Core:emitterState:s001:azimuthDeg', '[0]'),
    ('uint[]', 'omni:sensor:Core:emitterState:s001:channelId', '[1]'),
    ('float[]', 'omni:sensor:Core:emitterState:s001:elevationDeg', '[0]'),
    ('uint[]', 'omni:sensor:Core:emitterState:s001:fireTimeNs', '[0]'),
    ('float', 'omni:sensor:Core:farRangeM', '12'), ('uint', 'omni:sensor:Core:maxReturns', '1'),
    ('float', 'omni:sensor:Core:nearRangeM', '0.1'), ('uint', 'omni:sensor:Core:numberOfChannels', '1'),
    ('uint', 'omni:sensor:Core:numberOfEmitters', '1'), ('uint', 'omni:sensor:Core:patternFiringRateHz', '4000'),
    ('float', 'omni:sensor:Core:rangeAccuracyM', '0.003'), ('uint', 'omni:sensor:Core:rangeCount', '1'),
    ('float[]', 'omni:sensor:Core:rangesMaxM', '[12]'), ('float[]', 'omni:sensor:Core:rangesMinM', '[0.1]'),
    ('uint', 'omni:sensor:Core:scanRateBaseHz', '10'), ('token', 'omni:sensor:Core:scanType', '"ROTARY"'),
    ('float', 'omni:sensor:tickRate', '10'), ('custom string[]', 'ros:topics', '["/scan"]'),
]
# ICM-20648 as the OpenCR firmware sets it (gyro DLPF 51 Hz, accel 50 Hz): white noise = noise density x sqrt(bw);
# gyro bias = +-5 dps initial tolerance as 3 sigma; accelerometer bias 2.5 mg left after the firmware offset correction.
IMU_PRIM, IMU_FRAME = 'imu', 'imu_link'
IMU = [('custom float', 'noise:accel_bias_g', 0.0025), ('custom float', 'noise:accel_std_g', 230e-6 * 50 ** 0.5),
       ('custom float', 'noise:gyro_bias_dps', 5.0 / 3), ('custom float', 'noise:gyro_std_dps', 0.015 * 51 ** 0.5)]
CAMERA_APERTURE = 20.955  # mm; focal length follows from fx
CREASE_DEG = 30.0  # mesh normals: faces meeting at more than this keep a hard edge
NOTICES = {'meshes/open_manipulator_x/LICENSE': 'ROBOTIS-Apache-2.0.txt',
           'meshes/mount/RealSense-LICENSE': 'RealSense-Apache-2.0.txt'}


# ---------------------------------------------------------------- math (quaternions as (w, x, y, z))
def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qrot(q, v):
    return qmul(qmul(q, (0.0,) + tuple(v)), qconj(q))[1:]


def qaxis(axis, angle):
    s = math.sin(angle / 2)
    return (math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s)


def rpy_quat(r, p, y):  # URDF: R = Rz(y) Ry(p) Rx(r)
    return qmul(qmul(qaxis((0, 0, 1), y), qaxis((0, 1, 0), p)), qaxis((1, 0, 0), r))


def qmat(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def matq(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    n = math.sqrt(sum(c * c for c in q))
    return tuple((c if q[0] >= 0 else -c) / n for c in q)


IDENT = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))


def compose(a, b):  # pose = (translation, quaternion); a then b (b expressed in a)
    return (tuple(x + y for x, y in zip(a[0], qrot(a[1], b[0]))), qmul(a[1], b[1]))


def inverse(a):
    qi = qconj(a[1])
    return (tuple(-c for c in qrot(qi, a[0])), qi)


def eig_sym3(a):
    """Jacobi eigen-decomposition of a symmetric 3x3: (eigenvalues, matrix whose columns are eigenvectors)."""
    a = [list(r) for r in a]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(100):
        p, q = max(((0, 1), (0, 2), (1, 2)), key=lambda ij: abs(a[ij[0]][ij[1]]))
        if abs(a[p][q]) <= 1e-16 * (abs(a[p][p]) + abs(a[q][q])) or a[p][q] == 0.0:
            break
        theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
        t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1))
        c = 1 / math.sqrt(t * t + 1)
        s = t * c
        for k in range(3):
            akp, akq = a[k][p], a[k][q]
            a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
        for k in range(3):
            apk, aqk = a[p][k], a[q][k]
            a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
        for k in range(3):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    det = (v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0])
           + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]))
    if det < 0:
        for k in range(3):
            v[k][2] = -v[k][2]
    return [a[i][i] for i in range(3)], v


# ---------------------------------------------------------------- USDA text helpers
def f(x):
    s = '%.9g' % x
    return '0' if s in ('-0', '0') else s


def vec(v):
    return '(' + ', '.join(f(x) for x in v) + ')'


def ident(name):
    s = re.sub(r'[^A-Za-z0-9_]', '_', name)
    return s if re.match(r'[A-Za-z_]', s) else '_' + s


def xform_ops(pose, scale=None):
    out = [f'double3 xformOp:translate = {vec(pose[0])}', f'quatd xformOp:orient = {vec(pose[1])}']
    order = ['"xformOp:translate"', '"xformOp:orient"']
    if scale is not None:
        out.append(f'double3 xformOp:scale = {vec(scale)}')
        order.append('"xformOp:scale"')
    out.append(f'uniform token[] xformOpOrder = [{", ".join(order)}]')
    return out


class Prim:
    """Minimal prim spec tree for writing .usda text."""

    def __init__(self, name, spec='over', type_name='', meta=None):
        self.name, self.spec, self.type = name, spec, type_name
        self.meta, self.apis, self.attrs, self.children = list(meta or []), [], [], OrderedDict()

    def child(self, name, spec='over', type_name='', meta=None):
        c = self.children.get(name)
        if c is None:
            c = self.children[name] = Prim(name, spec, type_name, meta)
        elif spec == 'def':
            c.spec, c.type = 'def', type_name or c.type
            c.meta += list(meta or [])
        return c

    def at(self, path):
        p = self
        for n in [n for n in path.split('/') if n]:
            p = p.child(n)
        return p

    def api(self, *names):
        self.apis += [n for n in names if n not in self.apis]
        return self

    def write(self, out, ind=0):
        pad = '    ' * ind
        meta = list(self.meta)
        if self.apis:
            meta.insert(0, 'prepend apiSchemas = [' + ', '.join(f'"{a}"' for a in self.apis) + ']')
        head = f'{pad}{self.spec}{" " + self.type if self.type else ""} "{self.name}"'
        if meta:
            head += ' (\n' + ''.join(f'{pad}    {m}\n' for m in meta) + f'{pad})'
        out += [head, pad + '{']
        for a in self.attrs:
            out += [pad + '    ' + line for line in a.split('\n')]
        for i, c in enumerate(self.children.values()):
            if self.attrs or i:
                out.append('')
            c.write(out, ind + 1)
        out.append(pad + '}')


def write_layer(path, doc, prims, sublayers=(), default=ROOT):
    lines = ['#usda 1.0', '(']
    if default:
        lines.append(f'    defaultPrim = "{default}"')
    lines.append(f'    doc = """{doc}"""')
    lines += ['    kilogramsPerUnit = 1', '    metersPerUnit = 1']
    if sublayers:
        lines.append('    subLayers = [\n' + ',\n'.join(f'        @{s}@' for s in sublayers) + '\n    ]')
    lines += ['    upAxis = "Z"', ')', '']
    for p in prims:
        p.write(lines)
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines))


# ---------------------------------------------------------------- URDF
XACRO = 'turtlebot3_manipulation.urdf.xacro'


def expand_xacro(desc, mappings=None):
    """URDF text of <desc>/urdf/XACRO expanded by the xacro module with use_sim:=true, without ROS: the xacros are
    copied to a temporary package directory and only `$(find factrio_description)` is pointed at it."""
    import xacro
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'urdf').mkdir()
        for src in (Path(desc) / 'urdf').glob('*.xacro'):
            (Path(tmp) / 'urdf' / src.name).write_text(
                src.read_text().replace('$(find factrio_description)', tmp))
        doc = xacro.process_file(str(Path(tmp) / 'urdf' / XACRO), mappings=dict({'use_sim': 'true'}, **(mappings or {})))
        return doc.toxml()


def floats(s, n=3, default=0.0):
    return tuple(float(x) for x in s.split()) if s else (default,) * n


def parse_origin(el):
    o = el.find('origin') if el is not None else None
    if o is None:
        return IDENT
    return floats(o.get('xyz')), rpy_quat(*floats(o.get('rpy')))


def parse_geometry(g):
    e = list(g)[0]
    if e.tag == 'mesh':
        return ('mesh', e.get('filename'), floats(e.get('scale'), default=1.0))
    if e.tag == 'box':
        return ('box', floats(e.get('size')))
    if e.tag == 'cylinder':
        return ('cylinder', float(e.get('radius')), float(e.get('length')))
    if e.tag == 'sphere':
        return ('sphere', float(e.get('radius')))
    raise ValueError(f'unsupported geometry {e.tag}')


def parse_urdf(src):
    """src: a URDF file path, or URDF XML text (starts with '<')."""
    robot = ET.fromstring(src) if isinstance(src, str) and src.lstrip().startswith('<') else ET.parse(src).getroot()
    colors = {}
    for m in robot.findall('material'):
        c = m.find('color')
        if c is not None:
            colors.setdefault(m.get('name'), floats(c.get('rgba'), 4))
    links = OrderedDict()
    for l in robot.findall('link'):
        visuals, collisions, inertial = [], [], None
        for v in l.findall('visual'):
            mat, rgba = None, None
            m = v.find('material')
            if m is not None:
                mat = m.get('name')
                if m.find('color') is not None:
                    rgba = floats(m.find('color').get('rgba'), 4)
                    colors.setdefault(mat, rgba)
            visuals.append((parse_origin(v), parse_geometry(v.find('geometry')), mat, rgba))
        for c in l.findall('collision'):
            collisions.append((parse_origin(c), parse_geometry(c.find('geometry'))))
        i = l.find('inertial')
        if i is not None:
            it = i.find('inertia')
            k = {a: float(it.get(a, 0)) for a in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')}
            inertial = (parse_origin(i), float(i.find('mass').get('value')),
                        [[k['ixx'], k['ixy'], k['ixz']], [k['ixy'], k['iyy'], k['iyz']], [k['ixz'], k['iyz'], k['izz']]])
        links[l.get('name')] = dict(visuals=visuals, collisions=collisions, inertial=inertial)
    joints = []
    for j in robot.findall('joint'):
        lim, dyn, mim, ax = j.find('limit'), j.find('dynamics'), j.find('mimic'), j.find('axis')
        joints.append(dict(
            name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'),
            child=j.find('child').get('link'), origin=parse_origin(j),
            axis=floats(ax.get('xyz')) if ax is not None else (1.0, 0.0, 0.0),
            limit={k: float(v) for k, v in lim.attrib.items()} if lim is not None else {},
            damping=float(dyn.get('damping', 0)) if dyn is not None else 0.0,
            mimic=(mim.get('joint'), float(mim.get('multiplier', 1)), float(mim.get('offset', 0)))
            if mim is not None else None))
    return colors, links, joints


# ---------------------------------------------------------------- meshes
def load_stl(path):
    data = path.read_bytes()
    if len(data) >= 84 and len(data) == 84 + 50 * struct.unpack_from('<I', data, 80)[0]:
        return [(t[3:6], t[6:9], t[9:12]) for t in struct.iter_unpack('<12fH', data[84:])]
    pts = [tuple(float(x) for x in m.group(1).decode().split())
           for m in re.finditer(rb'vertex\s+(\S+\s+\S+\s+\S+)', data)]
    return [tuple(pts[i:i + 3]) for i in range(0, len(pts) - 2, 3)]


def load_obj(path):
    """Triangles and per-triangle material name of an OBJ, plus {material: rgba} from its .mtl."""
    verts, tris, groups, mat, mtllib = [], [], [], 'default', None
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == 'v':
            verts.append(tuple(float(x) for x in p[1:4]))
        elif p[0] == 'f':
            idx = [int(c.split('/')[0]) for c in p[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):  # fan
                tris.append((verts[idx[0]], verts[idx[k]], verts[idx[k + 1]]))
                groups.append(mat)
        elif p[0] == 'usemtl':
            mat = p[1]
        elif p[0] == 'mtllib':
            mtllib = path.parent / ' '.join(p[1:])
    colors, cur = {}, None
    if mtllib is not None and mtllib.exists():
        for line in mtllib.read_text().splitlines():
            p = line.split()
            if p and p[0] == 'newmtl':
                cur = p[1]
                colors[cur] = [0.8, 0.8, 0.8, 1.0]
            elif p and cur and p[0] == 'Kd':
                colors[cur][:3] = [float(x) for x in p[1:4]]
            elif p and cur and p[0] == 'd':
                colors[cur][3] = float(p[1])
    return tris, groups, colors


def weld(tris, groups):
    """Shared vertices with smooth normals inside CREASE_DEG; hard edges keep split vertices."""
    cos_c = math.cos(CREASE_DEG * DEG)
    where, pts, nref, nsum, idx, faces = {}, [], [], [], [], []
    for t, (a, b, c) in enumerate(tris):
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-12:
            continue  # degenerate
        fn = (nx / ln, ny / ln, nz / ln)
        for pnt in (a, b, c):
            key = (round(pnt[0] * 1e4), round(pnt[1] * 1e4), round(pnt[2] * 1e4))
            vid = None
            for cand in where.get(key, ()):
                r = nref[cand]
                if r[0] * fn[0] + r[1] * fn[1] + r[2] * fn[2] >= cos_c:
                    vid = cand
                    break
            if vid is None:
                vid = len(pts)
                pts.append(pnt)
                nref.append(fn)
                nsum.append([0.0, 0.0, 0.0])
                where.setdefault(key, []).append(vid)
            s = nsum[vid]
            s[0] += nx
            s[1] += ny
            s[2] += nz
            idx.append(vid)
        faces.append(groups[t] if groups else None)
    normals = []
    for s, r in zip(nsum, nref):
        ln = math.sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2])
        normals.append((s[0] / ln, s[1] / ln, s[2] / ln) if ln > 0 else r)
    return pts, normals, idx, faces


def mesh_text(name, pts, normals, idx, faces):
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    n = len(idx) // 3
    out = [f'    def Mesh "{name}"', '    {',
           f'        uniform bool doubleSided = 1',
           f'        float3[] extent = [{vec(lo)}, {vec(hi)}]',
           '        int[] faceVertexCounts = [' + ', '.join(['3'] * n) + ']',
           '        int[] faceVertexIndices = [' + ', '.join(map(str, idx)) + ']',
           '        normal3f[] normals = [' + ', '.join('(%.4g, %.4g, %.4g)' % v for v in normals) + '] (',
           '            interpolation = "vertex"', '        )',
           '        point3f[] points = [' + ', '.join('(%.6g, %.6g, %.6g)' % p for p in pts) + ']',
           '        uniform token subdivisionScheme = "none"']
    subsets = OrderedDict()
    for i, g in enumerate(faces):
        if g is not None:
            subsets.setdefault(g, []).append(i)
    if subsets:
        out.append('        uniform token subsetFamily:materialBind:familyType = "nonOverlapping"')
        for g, ids in subsets.items():
            out += ['', f'        def GeomSubset "{ident(g)}"', '        {',
                    '            uniform token elementType = "face"',
                    '            uniform token familyName = "materialBind"',
                    '            int[] indices = [' + ', '.join(map(str, ids)) + ']', '        }']
    out.append('    }')
    return '\n'.join(out), list(subsets)


# ---------------------------------------------------------------- build
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--description', type=Path, default=ROBOT_DIR.parent.parent / 'factrio_description',
                    help='factrio_description package (meshes, licenses); read at build time only')
    ap.add_argument('--urdf', type=Path, help=f'already expanded URDF (default: xacro <description>/urdf/{XACRO} '
                    'use_sim:=true)')
    ap.add_argument('--out', type=Path, default=ROBOT_DIR, help='asset directory (default: sim/robot)')
    ap.add_argument('--ascii', action='store_true', help='keep payloads/geometries.usd as text even if pxr exists')
    args = ap.parse_args()
    desc, out = args.description.resolve(), args.out.resolve()
    pay = out / 'payloads'
    colors, links, joints = parse_urdf(args.urdf if args.urdf else expand_xacro(desc))
    rel_base = args.urdf.resolve().parent if args.urdf else desc / 'urdf'

    def resolve(uri):
        if uri.startswith('package://'):
            pkg, rel = uri[len('package://'):].split('/', 1)
            return desc / rel  # only factrio_description is referenced
        if uri.startswith('file://'):
            return Path(uri[len('file://'):])
        return (rel_base / uri).resolve()

    # ---- tree: one prim per URDF link; bodies = links with mass. A massless root (base_footprint) is re-hung
    # under its single body child so it moves with the robot (the asset origin stays at base_footprint).
    is_body = {n: bool(l['inertial'] and l['inertial'][1] > 0) for n, l in links.items()}
    kids = OrderedDict((n, []) for n in links)
    parent_joint = {}
    for j in joints:
        kids[j['parent']].append(j)
        parent_joint[j['child']] = j
    roots = [n for n in links if n not in parent_joint]
    assert len(roots) == 1, roots
    root = roots[0]
    reroot = None
    if not is_body[root]:
        assert len(kids[root]) == 1 and is_body[kids[root][0]['child']], 'massless root needs one body child'
        reroot = kids[root][0]
    top = reroot['child'] if reroot else root

    paths, body_of, pose_in_body = {}, {}, {}
    geo = Prim(ROOT, 'def', 'Xform', ['assetInfo = {\n        string name = "factrio"\n    }', 'kind = "component"'])
    geo.child('Geometry', 'def', 'Scope')
    meshes = OrderedDict()  # mesh name -> (file, kind)
    looks = OrderedDict()   # look name -> rgba
    obj_subsets = {}

    def mesh_name(uri):
        p = resolve(uri)
        name = ident(p.stem)
        if name in meshes and meshes[name] != p:
            raise ValueError(f'two meshes named {name}')
        meshes[name] = p
        return name

    def add_shape(prim, base, pose, geom, visual, look=None):
        names = prim.children
        name, k = base, 1
        while name in names:
            name, k = f'{base}_{k}', k + 1
        kind = geom[0]
        if kind == 'mesh':
            mname = mesh_name(geom[1])
            c = prim.child(name, 'def', 'Mesh', [f'prepend references = @./geometries.usd@</Meshes/{mname}>'])
            c.attrs += xform_ops(pose, geom[2])
        elif kind == 'box':
            c = prim.child(name, 'def', 'Cube')
            c.attrs += ['double size = 1', 'float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]']
            c.attrs += xform_ops(pose, geom[1])
        elif kind == 'cylinder':
            r, h = geom[1], geom[2]
            c = prim.child(name, 'def', 'Cylinder')
            c.attrs += ['uniform token axis = "Z"', f'double height = {f(h)}', f'double radius = {f(r)}',
                        f'float3[] extent = [{vec((-r, -r, -h / 2))}, {vec((r, r, h / 2))}]']
            c.attrs += xform_ops(pose)
        else:
            r = geom[1]
            c = prim.child(name, 'def', 'Sphere')
            c.attrs += [f'double radius = {f(r)}', f'float3[] extent = [{vec((-r,) * 3)}, {vec((r,) * 3)}]']
            c.attrs += xform_ops(pose)
        if not visual:
            c.attrs.insert(0, 'uniform token purpose = "guide"')
        elif look:
            c.api('MaterialBindingAPI')
            c.attrs.append(f'rel material:binding = </{ROOT}/Looks/{look}>')
        elif kind == 'mesh':
            obj_subsets[c] = mname  # per-subset bindings from the OBJ .mtl, filled in after mesh conversion
        return name

    def emit(link, prim, body, pose):
        paths[link] = prim
        body_of[link] = link if is_body[link] else body
        pose_in_body[link] = IDENT if is_body[link] else pose
        l = links[link]
        for k, (o, g, mat, rgba) in enumerate(l['visuals']):
            look = None
            if g[0] != 'mesh' or not g[1].lower().endswith('.obj'):
                look = ident(mat) if mat else 'default'
                looks.setdefault(look, rgba or colors.get(mat) or (0.8, 0.8, 0.8, 1.0))
            add_shape(prim, 'visual_' + (ident(Path(g[1]).stem) if g[0] == 'mesh' else g[0]), o, g, True, look)
        l['collision_names'] = [
            add_shape(prim, 'collision_' + (ident(Path(g[1]).stem) if g[0] == 'mesh' else g[0]), o, g, False)
            for o, g in l['collisions']]
        if link == top and reroot:
            c = prim.child(root, 'def', 'Xform')
            c.attrs += xform_ops(inverse(reroot['origin']))
            emit_frame_only(root, c, top, inverse(reroot['origin']))
        for j in kids[link]:
            c = prim.child(j['child'], 'def', 'Xform')
            c.attrs += xform_ops(j['origin'])
            emit(j['child'], c, body_of[link], compose(pose_in_body[link], j['origin']))

    def emit_frame_only(link, prim, body, pose):
        paths[link], body_of[link], pose_in_body[link] = prim, body, pose

    top_prim = geo.children['Geometry'].child(top, 'def', 'Xform')
    top_prim.attrs += xform_ops(reroot['origin'] if reroot else IDENT)
    emit(top, top_prim, top, IDENT)

    def path_of(link):
        names, p = [], paths[link]
        # rebuild path by searching the tree (prims do not store parents)
        def find(node, trail):
            if node is p:
                return trail
            for c in node.children.values():
                r = find(c, trail + [c.name])
                if r:
                    return r
            return None
        return '/' + '/'.join([ROOT] + find(geo, []))

    link_path = {n: path_of(n) for n in links}
    rel = {n: p[len(ROOT) + 2:] for n, p in link_path.items()}  # path below /factrio

    # ---- meshes -> geometries.usd
    pay.mkdir(parents=True, exist_ok=True)
    chunks, obj_colors, subset_names, ntri = [], {}, {}, 0
    for name, p in meshes.items():
        if p.suffix.lower() == '.obj':
            tris, groups, mcol = load_obj(p)
            obj_colors[name] = mcol
        else:
            tris, groups = load_stl(p), None
        pts, normals, idx, faces = weld(tris, groups)
        text, subset_names[name] = mesh_text(name, pts, normals, idx, faces)
        chunks.append(text)
        ntri += len(idx) // 3
        print(f'  mesh {name}: {len(idx) // 3} triangles, {len(pts)} vertices', flush=True)
    gpath = pay / 'geometries.usd'
    gpath.write_text('#usda 1.0\n(\n    doc = """Factrio mesh data (millimetres; visual/collision prims scale it), built by '
                     'sim/robot/tools/build_factrio.py from the factrio_description meshes"""\n    metersPerUnit = 1\n'
                     '    upAxis = "Z"\n)\n\ndef Scope "Meshes"\n{\n' + '\n\n'.join(chunks) + '\n}\n')
    for prim, mname in obj_subsets.items():
        for g in subset_names[mname]:
            look = ident(g)
            looks.setdefault(look, tuple(obj_colors[mname].get(g, (0.8, 0.8, 0.8, 1.0))))
            s = prim.child(look).api('MaterialBindingAPI')
            s.attrs.append(f'rel material:binding = </{ROOT}/Looks/{look}>')

    # ---- materials.usda
    mats = Prim(ROOT)
    lk = mats.child('Looks', 'def', 'Scope')
    for name, rgba in looks.items():
        m = lk.child(name, 'def', 'Material')
        m.attrs.append(f'token outputs:surface.connect = </{ROOT}/Looks/{name}/Shader.outputs:surface>')
        s = m.child('Shader', 'def', 'Shader')
        s.attrs += ['uniform token info:id = "UsdPreviewSurface"', f'color3f inputs:diffuseColor = {vec(rgba[:3])}',
                    'float inputs:metallic = 0', f'float inputs:opacity = {f(rgba[3])}', 'float inputs:roughness = 0.5',
                    'token outputs:surface']
    write_layer(pay / 'materials.usda', 'Factrio looks: URDF material colours and the OBJ .mtl diffuse colours', [mats])

    # ---- sensors.usda: cameras under their optical frames
    sens = Prim(ROOT)
    for frame, cam in CAMERAS.items():
        if frame not in links:
            continue
        w, h = cam['size']
        focal = cam['fx'] * CAMERA_APERTURE / w
        c = sens.at(rel[frame]).child(cam['prim'], 'def', 'Camera')
        c.attrs += [f'float2 clippingRange = {vec(cam["clip"])}', f'float focalLength = {f(focal)}',
                    f'float horizontalAperture = {f(CAMERA_APERTURE)}',
                    f'float verticalAperture = {f(CAMERA_APERTURE * h / w)}', 'token projection = "perspective"',
                    f'custom string[] ros:frame_ids = ["{frame}"]', f'custom int2 ros:resolution = ({w}, {h})',
                    'custom string[] ros:topics = [' + ', '.join(f'"{t}"' for t in cam['topics']) + ']',
                    'custom token[] ros:encodings = [' + ', '.join(f'"{e}"' for e in cam['encodings']) + ']',
                    # USD cameras look down -Z with +Y up; the ROS optical frame looks down +Z with +Y down
                    'float xformOp:rotateX = 180', 'uniform token[] xformOpOrder = ["xformOp:rotateX"]']
    # lidar and IMU as in waffle-rmx52: child prims (identity pose) of the existing URDF frames
    if LIDAR_FRAME in links:
        c = sens.at(rel[LIDAR_FRAME]).child(LIDAR_PRIM, 'def', 'OmniLidar').api(*LIDAR_APIS)
        c.attrs += [f'{t} {n} = {v}' for t, n, v in LIDAR]
    if IMU_FRAME in links:
        c = sens.at(rel[IMU_FRAME]).child(IMU_PRIM, 'def', 'IsaacImuSensor')
        c.attrs += [f'{t} {n} = {f(v)}' for t, n, v in IMU]
    write_layer(pay / 'sensors.usda', 'Factrio sensors: cameras under their URDF optical frames (ROS optical convention), '
                'RTX lidar under base_scan, IMU under imu_link', [sens])

    # ---- physics.usda (engine-neutral) and physx.usda
    phys, px = Prim(ROOT), Prim(ROOT)
    bodies = [n for n in links if is_body[n]]
    for n in bodies:
        (com, q), mass, inertia = links[n]['inertial']
        r = qmat(q)
        it = [[sum(r[i][a] * inertia[a][b] * r[k][b] for a in range(3) for b in range(3)) for k in range(3)]
              for i in range(3)]
        diag, axes = eig_sym3(it)
        b = phys.at(rel[n]).api('PhysicsRigidBodyAPI', 'PhysicsMassAPI')
        if n == top:
            b.api('PhysicsArticulationRootAPI')
        b.attrs += [f'point3f physics:centerOfMass = {vec(com)}', f'float3 physics:diagonalInertia = {vec(diag)}',
                    f'float physics:mass = {f(mass)}', f'quatf physics:principalAxes = {vec(matq(axes))}']
        for cname, (o, g) in zip(links[n]['collision_names'], links[n]['collisions']):
            c = phys.at(rel[n]).child(cname).api('PhysicsCollisionAPI')
            if g[0] == 'mesh':
                c.api('PhysicsMeshCollisionAPI')
                approx = MESH_APPROXIMATION.get(ident(Path(g[1]).stem), 'convexHull')
                c.attrs.append(f'uniform token physics:approximation = "{approx}"')
    for n, others in FILTERED_PAIRS.items():
        if n in links and is_body[n]:
            b = phys.at(rel[n]).api('PhysicsFilteredPairsAPI')
            b.attrs.append('rel physics:filteredPairs = [' + ', '.join(
                f'<{link_path[o]}>' for o in others if o in links and is_body[o]) + ']')
    pm = phys.child('PhysicsMaterials', 'def', 'Scope')
    pxm = px.child('PhysicsMaterials')
    for name, (st, dy, combine, owners) in PHYSICS_MATERIALS.items():
        m = pm.child(name, 'def', 'Material').api('PhysicsMaterialAPI')
        m.attrs += [f'float physics:dynamicFriction = {f(dy)}', 'float physics:restitution = 0',
                    f'float physics:staticFriction = {f(st)}']
        pxm.child(name).api('PhysxMaterialAPI').attrs.append(
            f'uniform token physxMaterial:frictionCombineMode = "{combine}"')
        for o in owners:
            for cname in links.get(o, {}).get('collision_names', []):
                c = phys.at(rel[o]).child(cname).api('MaterialBindingAPI')
                c.attrs.append(f'rel material:binding:physics = </{ROOT}/PhysicsMaterials/{name}>')

    pj = phys.child('Physics', 'def', 'Scope')
    pxj = px.child('Physics')
    mimic_names = {j['name'] for j in joints if j['mimic']} | {j['mimic'][0] for j in joints if j['mimic']}
    movable = []
    for j in joints:
        if j is reroot or not is_body[j['child']]:
            continue  # frame links are plain Xforms
        jt = j['type']
        b0 = body_of[j['parent']]
        local0 = compose(pose_in_body[j['parent']], j['origin'])
        if jt == 'fixed':
            align, token = (1.0, 0.0, 0.0, 0.0), None
            typ = 'PhysicsFixedJoint'
        else:
            a = j['axis']
            n_ = math.sqrt(sum(c * c for c in a))
            a = tuple(c / n_ for c in a)
            prin = [i for i in range(3) if abs(abs(a[i]) - 1) < 1e-9 and a[i] > 0]
            if prin and j['name'] not in mimic_names:
                token, align = 'XYZ'[prin[0]], (1.0, 0.0, 0.0, 0.0)
            else:  # map the joint's X axis onto the URDF axis (mimic joints then always use joint axis X)
                token = 'X'
                d = max(-1.0, min(1.0, a[0]))
                cx = (0.0, -a[2], a[1])
                ln = math.sqrt(cx[1] ** 2 + cx[2] ** 2)
                align = qaxis((0, 0, 1), math.pi) if ln < 1e-12 and d < 0 else (
                    (1.0, 0.0, 0.0, 0.0) if ln < 1e-12 else qaxis(tuple(c / ln for c in cx), math.acos(d)))
            typ = 'PhysicsPrismaticJoint' if jt == 'prismatic' else 'PhysicsRevoluteJoint'
        p = pj.child(j['name'], 'def', typ)
        p.attrs += [f'rel physics:body0 = <{link_path[b0]}>', f'rel physics:body1 = <{link_path[j["child"]]}>',
                    f'point3f physics:localPos0 = {vec(local0[0])}', f'quatf physics:localRot0 = {vec(qmul(local0[1], align))}',
                    'point3f physics:localPos1 = (0, 0, 0)', f'quatf physics:localRot1 = {vec(align)}']
        if jt == 'fixed':
            continue
        movable.append(j['name'])
        lin = jt == 'prismatic'
        kind, unit = ('linear', 1.0) if lin else ('angular', DEG)
        p.attrs.insert(0, f'uniform token physics:axis = "{token}"')
        lim = j['limit']
        if jt != 'continuous' and 'lower' in lim:
            p.attrs += [f'float physics:lowerLimit = {f(lim["lower"] / unit)}',
                        f'float physics:upperLimit = {f(lim["upper"] / unit)}']
        p.api(f'PhysicsJointStateAPI:{kind}')
        p.attrs += [f'float state:{kind}:physics:position = 0', f'float state:{kind}:physics:velocity = 0']
        drive = next((d for pat, d in DRIVES.items() if re.fullmatch(pat, j['name'])), None)
        if drive and not j['mimic']:
            mode, k, d = drive
            p.api(f'PhysicsDriveAPI:{kind}')
            p.attrs += [f'float drive:{kind}:physics:damping = {f(d * unit)}',
                        f'float drive:{kind}:physics:maxForce = {f(lim.get("effort", 1e6))}',
                        f'float drive:{kind}:physics:stiffness = {f(k * unit)}',
                        f'float drive:{kind}:physics:{"targetVelocity" if mode == "velocity" else "targetPosition"} = 0']
        p.attrs.append(f'custom float urdf:dynamics:damping = {f(j["damping"])}')
        x = pxj.child(j['name']).api('PhysxJointAPI')
        if 'velocity' in lim:
            x.attrs.append(f'float physxJoint:maxJointVelocity = {f(lim["velocity"] / unit)}')
        arm = next((v for pat, v in ARMATURE.items() if re.fullmatch(pat, j['name'])), None)
        if arm is not None:
            x.attrs.append(f'float physxJoint:armature = {f(arm)}')
        if j['mimic']:
            ref, mult, off = j['mimic']
            # PhysxMimicJointAPI instance names are only rotX/rotY/rotZ; for a single-DOF joint (revolute or
            # prismatic) the DOF is implicit, so rotX is used for both, and for the reference axis too.
            ax = 'rotX'
            x.api(f'PhysxMimicJointAPI:{ax}')
            # PhysX mimic: q + gearing * q_ref + offset = 0, URDF mimic: q = multiplier * q_ref + offset
            x.attrs += [f'rel physxMimicJoint:{ax}:referenceJoint = </{ROOT}/Physics/{ref}>',
                        f'uniform token physxMimicJoint:{ax}:referenceJointAxis = "{ax}"',
                        f'float physxMimicJoint:{ax}:gearing = {f(-mult)}',
                        f'float physxMimicJoint:{ax}:offset = {f(-off / (1.0 if lin else DEG))}']
    art = px.at(rel[top]).api('PhysxArticulationAPI')
    art.attrs += ['bool physxArticulation:enabledSelfCollisions = 1',
                  f'int physxArticulation:solverPositionIterationCount = {ARTICULATION_POSITION_ITERATIONS}',
                  'int physxArticulation:solverVelocityIterationCount = 1']
    write_layer(pay / 'Physics' / 'physics.usda', 'Factrio engine-neutral physics: rigid bodies with the URDF masses and '
                'inertias, collision approximations, joints with URDF limits, drives, physics materials', [phys])
    write_layer(pay / 'Physics' / 'physx.usda', 'Factrio PhysX physics: physics.usda + articulation settings, joint '
                'velocity limits / armature and the gripper mimic joint', [px], sublayers=['./physics.usda'])

    # ---- robot.usda (Isaac robot schema)
    rob = Prim(ROOT).api('IsaacRobotAPI')
    rob.attrs += ['prepend rel isaac:physics:robotJoints = [' + ', '.join(f'</{ROOT}/Physics/{n}>' for n in movable) + ']',
                  'prepend rel isaac:physics:robotLinks = [' + ', '.join(f'<{link_path[n]}>' for n in bodies) + ']',
                  'token isaac:robotType = "Default"']
    for n in bodies:
        rob.at(rel[n]).api('IsaacLinkAPI')
    for n in movable:
        rob.at(f'Physics/{n}').api('IsaacJointAPI')
    write_layer(pay / 'robot.usda', 'Factrio Isaac robot schema', [rob])

    write_layer(pay / 'base.usda', 'Factrio link hierarchy: one Xform per URDF link (link frame = prim frame), visuals '
                'and collision shapes (purpose guide) at their URDF origins', [geo],
                sublayers=['./robot.usda', './sensors.usda', './materials.usda'])

    entry = Prim(ROOT, 'def', 'Xform', ['prepend references = @./payloads/base.usda@',
                                        'variants = {\n        string Physics = "physx"\n    }',
                                        'prepend variantSets = "Physics"'])
    entry.attrs.append('variantSet "Physics" = {\n    "none" {\n\n    }\n'
                       '    "physics" (\n        prepend payload = @./payloads/Physics/physics.usda@\n    ) {\n\n    }\n'
                       '    "physx" (\n        prepend payload = @./payloads/Physics/physx.usda@\n    ) {\n\n    }\n}')
    write_layer(out / 'factrio.usda', 'Factrio (TurtleBot3 Waffle Pi + OpenMANIPULATOR-X + wrist D435 + Pi Camera V2) '
                'robot asset, built by sim/robot/tools/build_factrio.py from the factrio_description xacro '
                '(use_sim:=true). Physics variant: physx by default (none: visual only; physics: engine-neutral).', [entry])

    lic = out / 'LICENSES'
    lic.mkdir(exist_ok=True)
    for src, dst in NOTICES.items():
        if (desc / src).exists():
            shutil.copyfile(desc / src, lic / dst)

    if not args.ascii:
        try:
            from pxr import Sdf
            layer = Sdf.Layer.FindOrOpen(str(gpath))
            layer.Export(str(gpath), args={'format': 'usdc'})
            print('  geometries.usd saved as crate', flush=True)
        except ImportError:
            pass
    print(f'built {out / "factrio.usda"}: {len(links)} links ({len(bodies)} bodies), {len(movable)} movable joints, '
          f'{len(meshes)} meshes, {ntri} triangles', flush=True)


if __name__ == '__main__':
    sys.exit(main())
