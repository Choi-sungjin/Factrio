import json
import os
import re
import threading
import time
import traceback

from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

SCHEMA = 'astra.measure/1'
ROBOT = '/World/Robot'
ITEMS = '/World/MissionProps/set_1/Items'
TRACKED = ('base_link', 'link5', 'gripper_left_link', 'gripper_right_link')
PERIOD = 0.05
VALIDATE_AT = 1.0
TOUCH_SEP = 1e-4
TOUCH_IMP = 1e-6


def vec(o, n=3):
    try:
        return [float(o.x), float(o.y), float(o.z)] if n == 3 else [float(o.x), float(o.y), float(o.z), float(o.w)]
    except AttributeError:
        return [float(v) for v in list(o)[:n]]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw]


def qrot(q, v):
    w, x, y, z = qmul(qmul(q, [0.0, *v]), [q[0], -q[1], -q[2], -q[3]])
    return [x, y, z]


def part_of(collider, body):
    c = collider.lower()
    for key, name in (('wheel_left', 'wheel_left'), ('wheel_right', 'wheel_right'), ('caster', 'caster'),
                      ('gripper_left', 'finger_left'), ('gripper_right', 'finger_right'),
                      ('wrist_bracket', 'wrist'), ('camera_link', 'wrist'), ('link5', 'link5'),
                      ('link4', 'arm'), ('link3', 'arm'), ('link2', 'arm'), ('link1', 'arm')):
        if key in c:
            return name
    return 'base' if body.endswith('base_link') else 'other'


class Measure:
    def __init__(self, stage, path):
        self.lock = threading.Lock()
        self.file = open(path, 'a', buffering=1)
        self.t0 = time.monotonic()
        self.sim = 0.0
        self.step = 0
        self.next_sample = 0.0
        self.validated = False
        self.active = {}
        self.prox = {}
        self.counts = {'found': 0, 'lost': 0, 'persist': 0, 'samples': 0, 'errors': 0,
                       'prox_found': 0, 'prox_lost': 0, 'prox_persist': 0, 'speculative': 0}
        self.errors = {}
        self.subs = []
        self.floor = re.compile(os.environ.get('ASTRA_MEASURE_FLOOR') or r'(?i)floor|ground')
        self.target = (os.environ.get('ASTRA_MEASURE_TARGET') or '').strip('/') or None
        self.bodies = {}
        self.reported = []
        robot = stage.GetPrimAtPath(ROBOT)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for prim in Usd.PrimRange(robot):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                    api.CreateThresholdAttr().Set(0.0)
                    self.reported.append(str(prim.GetPath()))
                    self.bodies.setdefault(prim.GetName(), str(prim.GetPath()))
        self.items = {}
        root = stage.GetPrimAtPath(ITEMS)
        for child in (root.GetChildren() if root else []):
            if not child.GetName().lower().startswith('item'):
                continue
            body = next((p for p in Usd.PrimRange(child) if p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
            self.items[f'set_1/{child.GetName()}'] = (str(child.GetPath()), str(body.GetPath()) if body else None)
        self.tcp = None
        link5 = stage.GetPrimAtPath(self.bodies.get('link5', ''))
        ee = next((p for p in Usd.PrimRange(link5) if p.GetName() == 'end_effector_link'), None) if link5 else None
        if ee:
            m, _ = UsdGeom.XformCache().ComputeRelativeTransform(ee, link5)
            t, r = m.ExtractTranslation(), m.ExtractRotationQuat()
            self.tcp = ([t[0], t[1], t[2]], [r.GetReal(), *r.GetImaginary()])
        import omni.physx
        from omni.physx.bindings._physx import ContactEventType
        self.kinds = {getattr(ContactEventType, n): n.split('_')[-1].lower()
                      for n in ('CONTACT_FOUND', 'CONTACT_LOST', 'CONTACT_PERSIST') if hasattr(ContactEventType, n)}
        self.physx = omni.physx.get_physx_interface()
        self.emit('meta', robot=ROBOT, reported_bodies=self.reported, tracked={k: self.bodies.get(k) for k in TRACKED},
                  items={k: {'prim': v[0], 'body': v[1]} for k, v in self.items.items()}, target=self.target,
                  tcp_offset_link5={'p': self.tcp[0], 'q_wxyz': self.tcp[1]} if self.tcp else None,
                  floor_regex=self.floor.pattern, sample_period_s=PERIOD,
                  contact_touch={'separation_max_m': TOUCH_SEP, 'impulse_abs_sum_min_ns': TOUCH_IMP,
                                 'rule': 'touch if min point separation <= separation_max_m or sum of per-point '
                                         '|impulse| > impulse_abs_sum_min_ns; contact found/lost and active/sample '
                                         'contacts are physical-touch intervals; a persist that is no longer touching '
                                         'ends the interval (end_reason=separated), PhysX lost ends it (end_reason=lost); '
                                         'zero-impulse positive-separation manifolds (contact offset) are proximity only, '
                                         'counted in counts.prox_* and sample.proximity_pairs'}, pose_source='physx.get_rigidbody_transformation',
                  units={'length': 'm', 'time': 's', 'impulse': 'N*s', 'quat': 'wxyz', 'frame': 'world'})
        self.subs.append(self.physx.subscribe_physics_step_events(self.on_step))
        self.subs.append(omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.on_contact))

    @classmethod
    def start(cls, stage, path):
        try:
            return cls(stage, path)
        except Exception as e:
            try:
                with open(path, 'a') as f:
                    f.write(json.dumps({'schema': SCHEMA, 'type': 'error', 't_mono': 0.0,
                                        'host_mono': round(time.monotonic(), 6), 't_sim': 0.0,
                                        'step': 0, 'where': 'setup', 'error': repr(e),
                                        'trace': traceback.format_exc(limit=4)}) + '\n')
            except Exception:
                pass
            print(f'[astra] measurement disabled: {e}', flush=True)
            return None

    def emit(self, record_type, **fields):
        if self.file.closed:
            return
        now = time.monotonic()
        rec = {'schema': SCHEMA, 'type': record_type, 't_mono': round(now - self.t0, 6), 'host_mono': round(now, 6),
               't_sim': round(self.sim, 6), 'step': self.step}
        rec.update(fields)
        self.file.write(json.dumps(rec, separators=(',', ':')) + '\n')

    def error(self, where, e):
        self.counts['errors'] += 1
        key = (where, repr(e))
        n = self.errors[key] = self.errors.get(key, 0) + 1
        if n <= 3 or n % 1000 == 0:
            self.emit('error', where=where, error=repr(e), count=n, trace=traceback.format_exc(limit=4))

    def pose(self, path):
        if not path:
            return None
        r = self.physx.get_rigidbody_transformation(path)
        if not r or not r.get('ret_val'):
            return None
        x, y, z, w = vec(r['rotation'], 4)
        return {'p': [round(v, 6) for v in vec(r['position'])], 'q_wxyz': [round(v, 7) for v in (w, x, y, z)]}

    def classify(self, path):
        for item, (root, _) in self.items.items():
            if path == root or path.startswith(root + '/'):
                return 'item', item
        if self.floor.search(path):
            return 'floor', None
        if '/Obstacles' in path:
            return 'obstacle', None
        return 'other', None

    def on_step(self, dt):
        with self.lock:
            try:
                self.sim += dt
                self.step += 1
                if self.sim + 1e-9 >= self.next_sample:
                    self.next_sample += PERIOD * max(1, int((self.sim - self.next_sample) / PERIOD) + 1)
                    self.sample()
                if not self.validated and self.sim >= VALIDATE_AT:
                    self.validated = True
                    self.validate('startup')
            except Exception as e:
                self.error('on_step', e)

    def sample(self):
        poses = {k: self.pose(self.bodies.get(k)) for k in TRACKED}
        l5 = poses.get('link5')
        if self.tcp and l5:
            p = [a + b for a, b in zip(l5['p'], qrot(l5['q_wxyz'], self.tcp[0]))]
            poses['tcp'] = {'p': [round(v, 6) for v in p], 'q_wxyz': [round(v, 7) for v in qmul(l5['q_wxyz'], self.tcp[1])]}
        else:
            poses['tcp'] = None
        fl, fr = poses.get('gripper_left_link'), poses.get('gripper_right_link')
        gap = round(sum((a - b) ** 2 for a, b in zip(fl['p'], fr['p'])) ** 0.5, 6) if fl and fr else None
        items = {k: self.pose(v[1]) for k, v in self.items.items()}
        contacts = [dict(c) for c in self.active.values()]
        self.counts['samples'] += 1
        self.emit('sample', poses=poses, finger_link_gap_m=gap, items=items, contacts=contacts,
                  proximity_pairs=len(self.prox),
                  support_floor=sorted({c['part'] for c in contacts if c['support']}),
                  nonsupport_floor=sorted({c['part'] for c in contacts if c['kind'] == 'floor' and not c['support']}),
                  target_parts=sorted({c['part'] for c in contacts if c['target']}),
                  nontarget_contacts=sum(1 for c in contacts if c['kind'] not in ('floor', 'self') and not c['target']))

    def validate(self, phase):
        wheels = sorted({c['part'] for c in self.active.values() if c['support'] and c['part'].startswith('wheel')})
        self.emit('validation', phase=phase, ok=bool(wheels) and self.counts['found'] > 0, wheels_on_floor=wheels,
                  support_floor=sorted({c['part'] for c in self.active.values() if c['support']}),
                  counts=dict(self.counts))

    def on_contact(self, headers, data):
        with self.lock:
            try:
                for h in headers:
                    event = self.kinds.get(h.type, str(h.type))
                    a = [str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
                    c = [str(PhysicsSchemaTools.intToSdfPath(h.collider0)), str(PhysicsSchemaTools.intToSdfPath(h.collider1))]
                    mine = [p.startswith(ROBOT + '/') for p in a]
                    if not any(mine):
                        continue
                    i = 0 if mine[0] else 1
                    o = 1 - i
                    pts = [data[k] for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)]
                    imp = [0.0, 0.0, 0.0]
                    imp_abs = 0.0
                    pos = [0.0, 0.0, 0.0]
                    sep = None
                    for d in pts:
                        pi = vec(d.impulse)
                        imp_abs += sum(v * v for v in pi) ** 0.5
                        for k, v in enumerate(pi):
                            imp[k] += v
                        for k, v in enumerate(vec(d.position)):
                            pos[k] += v / len(pts)
                        sep = d.separation if sep is None else min(sep, d.separation)
                    if mine[o]:
                        kind, item = 'self', None
                    else:
                        kind, item = self.classify(c[o])
                        if kind == 'other':
                            kind, item = self.classify(a[o])
                    part = part_of(c[i], a[i])
                    key = (c[i], c[o])
                    sign = 1.0 if i == 0 else -1.0
                    info = {'robot_body': a[i], 'robot_collider': c[i], 'part': part, 'other_body': a[o],
                            'other_collider': c[o], 'kind': kind, 'item': item,
                            'target': bool(item and self.target and item.lower() == self.target.lower()),
                            'support': kind == 'floor' and part in ('wheel_left', 'wheel_right', 'caster'),
                            'n_points': len(pts), 'impulse_on_other_ns': [round(sign * v, 7) for v in imp],
                            'impulse_norm_ns': round(sum(v * v for v in imp) ** 0.5, 7),
                            'impulse_abs_sum_ns': round(imp_abs, 7),
                            'mean_point_m': [round(v, 5) for v in pos] if pts else None,
                            'min_separation_m': round(float(sep), 6) if sep is not None else None,
                            'manifold_event': event}
                    touch = bool(pts) and ((sep is not None and sep <= TOUCH_SEP) or imp_abs > TOUCH_IMP)
                    now = round(self.sim, 6)
                    prev = self.active.get(key)
                    if event == 'lost':
                        self.counts['prox_lost'] += 1
                        self.prox.pop(key, None)
                    else:
                        self.counts['prox_' + ('found' if event == 'found' else 'persist')] += 1
                        self.prox[key] = now
                    if event != 'lost' and touch:
                        if prev is None:
                            self.counts['found'] += 1
                            info.update(since_sim=now, last_sim=now)
                            self.active[key] = info
                            self.emit('contact', event='found', **info)
                        else:
                            if event != 'found':
                                self.counts['persist'] += 1
                            info.update(since_sim=prev['since_sim'], last_sim=now)
                            self.active[key] = info
                    elif prev is not None:
                        self.active.pop(key)
                        self.counts['lost'] += 1
                        if not pts:
                            info = dict(prev, manifold_event=event, n_points=0)
                        info.update(since_sim=prev['since_sim'], last_sim=now,
                                    duration_s=round(self.sim - prev['since_sim'], 6),
                                    end_reason='lost' if event == 'lost' else 'separated')
                        self.emit('contact', event='lost', **info)
                    elif event != 'lost':
                        self.counts['speculative'] += 1
            except Exception as e:
                self.error('on_contact', e)

    def close(self):
        with self.lock:
            try:
                self.validate('end')
                self.emit('end', counts=dict(self.counts), active=len(self.active))
            except Exception:
                pass
            self.subs.clear()
            self.file.close()
