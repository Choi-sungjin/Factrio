"""집기(grasp) 에피소드 RAG: 미션 노드(brain_mission_node)가 남긴 집기 기록을 찾아 두뇌·정책 프롬프트에 넣는다.

기록 한 건(grasp_rag_index.jsonl 한 줄)은 집기 시도·성공·수거함 투입 하나다. 주요 필드:
  episode_id, timestamp, instruction, target_kind(can/bottle/carton), pose_type(upright/lying), axis_deg,
  approach_base_xyzyaw, odom_pose, arm_mode(ik/smolvla), joint_waypoints, matched_bin_tag(30/31/32),
  grasp_result(PICK_SUCCESS/PICK_MISSED/PLACED_IN_BIN/PLACE_FAILED), attempts, estops,
  bag_uri, grasp_window_ns([시작, 끝] ns, bag 메시지 시각과 같은 시계), wrist_image_path

저장소(SQLite, 로봇 노드의 C++ GraspRagStore와 같은 표):
  grasp     구조화 표(+ 특징 벡터 vec, 원본 기록 record)
  grasp_fts FTS5 전문 검색(종류·자세·결과·명령 문장)
검색 = 조건(종류·자세·결과·dry_run 제외) + FTS 질의 + 특징 벡터 코사인 유사도.

사용:
  python3 grasp_rag.py ingest ~/brain_rag/grasp_rag_index.jsonl [--db DB]     # JSONL을 DB에 넣기(중복은 덮어씀)
  python3 grasp_rag.py query --kind can --pose lying --result PICK_SUCCESS [--text "..."] [--k 5]
  python3 grasp_rag.py extract EPISODE_ID [--out DIR]                       # bag에서 그 집기 구간 메시지를 꺼냄(rosbag2_py)
  python3 grasp_rag.py stats
"""
import argparse
import json
import math
import os
import sqlite3
import sys
from pathlib import Path

DEFAULT_DB = Path(os.environ.get('GRASP_RAG_DB', Path.home() / 'waffle_mpx/learning_runs/grasp_rag/grasp_rag.db'))
KINDS = ('can', 'bottle', 'carton')
KIND_KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
POSE_KO = {'upright': '선', 'lying': '누운'}
SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS grasp (
 episode_id TEXT PRIMARY KEY, ts TEXT, instruction TEXT, target_kind TEXT, pose_type TEXT,
 grasp_result TEXT, matched_bin_tag INTEGER, attempts INTEGER, estops INTEGER, arm_mode TEXT,
 bag_uri TEXT, t_start_ns INTEGER, t_end_ns INTEGER, wrist_image_path TEXT, dry_run INTEGER,
 vec TEXT, record TEXT);
CREATE INDEX IF NOT EXISTS grasp_kind ON grasp(target_kind, pose_type, grasp_result);
CREATE VIRTUAL TABLE IF NOT EXISTS grasp_fts USING fts5(episode_id UNINDEXED, text);
"""


def features(r):
    """C++ GraspRagStore::features와 같은 정의(종류 3 + 누움 + 축 각 2 + 접근 위치 3 + 높이)."""
    kind, pose = r.get('target_kind'), r.get('pose_type')
    rel = float(r.get('axis_rel_rad') or 0.)
    a = list(r.get('approach_base_xyzyaw') or [])
    a += [0.] * (3 - len(a))
    lying = pose == 'lying'
    return [float(kind == 'can'), float(kind == 'bottle'), float(kind == 'carton'), float(lying),
            math.cos(2 * rel) if lying else 0., math.sin(2 * rel) if lying else 0.,
            float(a[0]) / .3, float(a[1]) / .1, float(a[2]) / .1, float(r.get('height_m') or 0.) / .2]


def fts_text(r):
    return ' '.join(str(x) for x in (
        r.get('target_kind', ''), r.get('pose_type', ''), r.get('grasp_result', ''), r.get('arm_mode', ''),
        f"bin{r.get('matched_bin_tag', 0)}", f"attempts{r.get('attempts', 0)}", r.get('instruction', ''),
        'dry_run' if r.get('dry_run') else 'real', r.get('source', '')))


def cosine(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.


class GraspRag:
    def __init__(self, db=DEFAULT_DB):
        self.db = Path(db)
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.db), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)

    def ingest(self, r):
        if not r.get('episode_id'):
            raise ValueError('episode_id 없음')
        w = list(r.get('grasp_window_ns') or [0, 0]) + [0, 0]
        self.con.execute(
            'INSERT OR REPLACE INTO grasp VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (r['episode_id'], r.get('timestamp'), r.get('instruction'), r.get('target_kind'), r.get('pose_type'),
             r.get('grasp_result'), int(r.get('matched_bin_tag') or 0), int(r.get('attempts') or 0), int(r.get('estops') or 0),
             r.get('arm_mode'), r.get('bag_uri'), int(w[0] or 0), int(w[1] or 0), r.get('wrist_image_path'),
             int(bool(r.get('dry_run'))), json.dumps(features(r)), json.dumps(r, ensure_ascii=False)))
        self.con.execute('DELETE FROM grasp_fts WHERE episode_id = ?', (r['episode_id'],))
        self.con.execute('INSERT INTO grasp_fts(episode_id, text) VALUES (?, ?)', (r['episode_id'], fts_text(r)))
        self.con.commit()
        return r['episode_id']

    def ingest_jsonl(self, path):
        n = 0
        for line in Path(path).read_text().splitlines():
            if line.strip():
                self.ingest(json.loads(line))
                n += 1
        return n

    def count(self):
        return self.con.execute('SELECT COUNT(*) FROM grasp').fetchone()[0]

    def retrieve(self, kind=None, pose_type=None, result=None, text=None, near=None, k=5, include_dry_run=True):
        """조건에 맞는 기록을 유사도 순으로. near: 지금 상황 기록(같은 필드), 없으면 kind·pose_type으로 만든다."""
        where, args = [], []
        for col, val in (('target_kind', kind), ('pose_type', pose_type), ('grasp_result', result)):
            if val:
                where.append(f'{col} = ?')
                args.append(val)
        if not include_dry_run:
            where.append('dry_run = 0')
        sql = 'SELECT * FROM grasp' + (' WHERE ' + ' AND '.join(where) if where else '')
        rows = {r['episode_id']: r for r in self.con.execute(sql, args)}
        fts_rank = {}
        if text and rows:
            q = ' OR '.join(t for t in text.replace('"', ' ').split() if t)
            try:
                for i, (eid,) in enumerate(self.con.execute(
                        'SELECT episode_id FROM grasp_fts WHERE grasp_fts MATCH ? ORDER BY rank LIMIT 200', (q,))):
                    fts_rank[eid] = 1. / (1 + i)
            except sqlite3.OperationalError:
                pass
        ref = features(near or dict(target_kind=kind, pose_type=pose_type, approach_base_xyzyaw=[.22, 0., .05 if pose_type != 'lying' else .03]))
        scored = []
        for eid, r in rows.items():
            sim = cosine(ref, json.loads(r['vec']))
            score = sim + .5 * fts_rank.get(eid, 0.) + (.2 if r['grasp_result'] in ('PICK_SUCCESS', 'PLACED_IN_BIN') else 0.) \
                - (.1 if r['dry_run'] else 0.)
            scored.append((score, r))
        scored.sort(key=lambda x: -x[0])
        out = []
        for score, r in scored[:k]:
            rec = json.loads(r['record'])
            rec['score'] = round(score, 4)
            out.append(rec)
        return out

    @staticmethod
    def prompt(cases):
        """두뇌·정책 프롬프트에 넣을 짧은 한국어 사례 요약."""
        if not cases:
            return ''
        lines = []
        for c in cases:
            a = c.get('approach_base_xyzyaw') or []
            off = c.get('approach_offset_m') or []
            parts = [f"{POSE_KO.get(c.get('pose_type'), '')} {KIND_KO.get(c.get('target_kind'), c.get('target_kind'))}",
                     f"{c.get('grasp_result')}"]
            if int(c.get('attempts') or 0) > 0:
                parts.append(f"{c['attempts']}번째 시도")
            parts.append(f"팔 {c.get('arm_mode')}")
            if len(a) >= 3:
                parts.append(f'손끝 x={a[0]:.2f} z={a[2]:.3f} m')
            if len(off) >= 2:
                parts.append(f'정렬 오차 {off[0]:+.2f}/{off[1]:+.2f} m')
            if c.get('pose_type') == 'lying' and c.get('axis_rel_rad') is not None:
                parts.append(f"축-접근 각 {math.degrees(float(c['axis_rel_rad'])):.0f}°")
            if c.get('action_type') == 'OVERHEAD_THROW_IN_BIN':
                tb = c.get('throw_base_pose') or {}
                gt = c.get('gripper_and_torque_release') or {}
                ta = c.get('throw_angular_velocities') or {}
                parts.append(f"오버헤드투척(거리 {tb.get('throw_distance_m', 0.5):.2f}m, 각 {tb.get('relative_bearing_deg', 0.0):+.0f}°)")
                parts.append(f"그리퍼토크 {gt.get('gripper_motor_torque_nm', 0.0):.3f}Nm, 환산무게 {gt.get('torque_estimated_mass_g', 0.0):.0f}g")
                parts.append(f"스윙 {ta.get('swing_duration_s', 0.2):.3f}s, 개방 {gt.get('release_phase_fraction', 0.5)*100:.1f}%")
            if c.get('dry_run'):
                parts.append('시험 모드 기록')
            lines.append('- ' + ', '.join(parts))
        return '과거 집기 사례:\n' + '\n'.join(lines)

    def get(self, episode_id):
        r = self.con.execute('SELECT record FROM grasp WHERE episode_id = ?', (episode_id,)).fetchone()
        return json.loads(r['record']) if r else None


def extract(rec, out_dir, margin_s=1.0):
    """기록의 bag 구간(grasp_window_ns ± margin)에서 메시지를 꺼내 요약 JSON과 손목 JPEG를 쓴다(rosbag2_py 필요)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    bag = rec.get('bag_uri')
    if not bag or not Path(bag).exists():
        raise FileNotFoundError(f'bag 없음: {bag}')
    t0, t1 = (rec.get('grasp_window_ns') or [0, 0])[:2]
    t0, t1 = int(t0 - margin_s * 1e9), int(t1 + margin_s * 1e9)
    meta = rosbag2_py.Info().read_metadata(bag, '')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=meta.storage_identifier), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts, joints, frames = {}, [], 0
    while reader.has_next():
        if hasattr(reader, 'read_next_ext'):                  # 새 API: (토픽, 데이터, 받은 시각, 보낸 시각)
            msg = reader.read_next_ext()
            topic, data, t = msg[0], msg[1], msg[2]
        else:
            topic, data, t = reader.read_next()
        if t < t0 or t > t1:
            continue
        counts[topic] = counts.get(topic, 0) + 1
        if topic == '/joint_states':
            m = deserialize_message(data, get_message(types[topic]))
            joints.append(dict(t=t, name=list(m.name), position=[round(p, 4) for p in m.position]))
        elif topic == '/brain_mission/wrist/compressed':
            m = deserialize_message(data, get_message(types[topic]))
            (out / f'wrist_{t}.jpg').write_bytes(bytes(m.data))
            frames += 1
    summary = dict(episode_id=rec.get('episode_id'), bag=bag, window_ns=[t0, t1], topic_counts=counts,
                   wrist_frames=frames, joint_states=joints[:: max(1, len(joints) // 50)])
    (out / 'episode.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=str(DEFAULT_DB))
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('ingest')
    p.add_argument('jsonl', nargs='+')
    p = sub.add_parser('query')
    p.add_argument('--kind', choices=KINDS)
    p.add_argument('--pose', choices=('upright', 'lying'))
    p.add_argument('--result')
    p.add_argument('--text')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--no-dry-run', action='store_true')
    p = sub.add_parser('extract')
    p.add_argument('episode_id')
    p.add_argument('--out', default='grasp_extract')
    sub.add_parser('stats')
    a = ap.parse_args()
    rag = GraspRag(a.db)
    if a.cmd == 'ingest':
        n = sum(rag.ingest_jsonl(f) for f in a.jsonl)
        print(f'{n}건 넣음, DB 전체 {rag.count()}건 ({rag.db})')
    elif a.cmd == 'query':
        cases = rag.retrieve(a.kind, a.pose, a.result, a.text, k=a.k, include_dry_run=not a.no_dry_run)
        for c in cases:
            print(json.dumps({k: c.get(k) for k in ('episode_id', 'score', 'target_kind', 'pose_type', 'grasp_result', 'attempts',
                                                     'arm_mode', 'bag_uri', 'grasp_window_ns', 'wrist_image_path')}, ensure_ascii=False))
        print(rag.prompt(cases))
    elif a.cmd == 'extract':
        rec = rag.get(a.episode_id)
        if not rec:
            sys.exit(f'기록 없음: {a.episode_id}')
        print(json.dumps(extract(rec, a.out), ensure_ascii=False, indent=1)[:2000])
    else:
        rows = rag.con.execute('SELECT target_kind, pose_type, grasp_result, COUNT(*) n FROM grasp GROUP BY 1,2,3').fetchall()
        print(f'{rag.db}: {rag.count()}건')
        for r in rows:
            print(dict(r))


if __name__ == '__main__':
    main()
