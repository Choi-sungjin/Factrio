"""실측 파지 토크(τ_grip, Δτ_j2, Δτ_j4), 객체 종류, 수거함 거리·각도로 최적 투척 궤적을 검색·보간하는 RAG 도구."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RAG_DIR = Path(__file__).resolve().parent
TORQUE12_JSONL = RAG_DIR / 'torque_throw_knowledge_12.jsonl'
MAIN_JSONL = RAG_DIR / 'throw_knowledge.jsonl'
# ARM_KP_RAD=36.0 N·m/rad 물리 보정 후 실측 18g~165g 선형 토크 계수 (Δτ_j2 / mass_g = 0.00220 N·m/g, R^2=0.998)
K_EMP_J2_NM_PER_G = 0.00220
JOINT1_X_OFFSET_M = -0.080  # waffle.usda base_footprint 기준 joint1 터렛 피벗 x 오프셋


def turret_aim_rad(bin_dist_m: float, bin_angle_deg: float) -> float:
    ar = math.radians(bin_angle_deg)
    return math.atan2(bin_dist_m * math.sin(ar), bin_dist_m * math.cos(ar) + abs(JOINT1_X_OFFSET_M))


def query_throw_policy(
    prop: str | None = None,
    mass_g: float | None = None,
    delta_tau_j2_nm: float | None = None,
    grip_torque_nm: float | None = None,
    bin_dist_m: float = 0.46,
    bin_angle_deg: float = -35.0,
    grasp_pose: str | None = None,
    interpolate: bool = True,
):
    src = TORQUE12_JSONL if TORQUE12_JSONL.exists() else MAIN_JSONL
    docs = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    if mass_g is None and delta_tau_j2_nm is not None:
        mass_g = delta_tau_j2_nm / K_EMP_J2_NM_PER_G

    scored = []
    for d in docs:
        m = d['metadata']
        mt = m.get('measured_torques', {})
        prop_d = 0.0 if (prop is None or m.get('prop') == prop) else 2.5
        pose_d = 0.0 if (grasp_pose is None or not m.get('grasp_pose') or m.get('grasp_pose') == grasp_pose) else 2.8
        mass_d = abs(m.get('true_mass_g', 50.0) - mass_g) / 60.0 if mass_g is not None else 0.0
        tau_d = abs(mt.get('delta_tau_j2_nm', 0.0) - delta_tau_j2_nm) / 0.08 if delta_tau_j2_nm is not None else 0.0
        grip_d = abs(mt.get('grip_torque_nm', 0.0) - grip_torque_nm) / 0.10 if grip_torque_nm is not None else 0.0
        dist_d = abs(m.get('bin_dist_m', 0.46) - bin_dist_m) / 0.05
        ang_d = abs(m.get('bin_angle_deg', -35.0) - bin_angle_deg) / 15.0
        total_d = math.sqrt(prop_d**2 + pose_d**2 + mass_d**2 + tau_d**2 + grip_d**2 + dist_d**2 + ang_d**2)
        scored.append((total_d, d))

    scored.sort(key=lambda x: x[0])
    top = scored[0][1]
    params = dict(top['metadata']['best_params'])

    # 상위 유사 태스크(동일 품목 + 동일 파지자세 + 검증 성공률 가중!) 커널 보간 + joint1 터렛 피벗(-0.080m) 기하 조준각 정밀 보정
    if interpolate and len(scored) >= 2:
        same_prop = [
            (dist, d) for dist, d in scored
            if (prop is None or d['metadata'].get('prop') == prop)
            and (grasp_pose is None or not d['metadata'].get('grasp_pose') or d['metadata'].get('grasp_pose') == grasp_pose)
        ][:2]
        if len(same_prop) >= 2:
            ws = [
                (max(0.25, float(d['metadata'].get('validation', {}).get('success_rate', 0.8))) ** 2) / ((dist + 0.08) ** 2)
                for dist, d in same_prop
            ]
            wsum = sum(ws)
            interp = {}
            for k in params:
                interp[k] = sum(w * d['metadata']['best_params'][k] for w, (_, d) in zip(ws, same_prop)) / wsum
            # 각 참조 정책의 기하 터렛각 대비 RL 편차(코리올리/편심 보정치)만 보존하고 현재 목표 터렛각에 정확히 투영!
            dq1_bias = sum(
                w * (
                    d['metadata']['best_params']['q1_aim']
                    - turret_aim_rad(d['metadata'].get('bin_dist_m', bin_dist_m), d['metadata'].get('bin_angle_deg', bin_angle_deg))
                )
                for w, (_, d) in zip(ws, same_prop)
            ) / wsum
            interp['q1_aim'] = turret_aim_rad(bin_dist_m, bin_angle_deg) + dq1_bias
            params = {k: round(float(v), 4) for k, v in interp.items()}

    val = top['metadata'].get('validation', top['metadata'].get('best', {}))
    return {
        'estimated_mass_g': round(mass_g, 1) if mass_g is not None else top['metadata'].get('true_mass_g'),
        'matched_id': top['id'],
        'matched_title': top['title'],
        'similarity_distance': round(scored[0][0], 4),
        'reference_success_rate': val.get('success_rate'),
        'reference_mean_dist_cm': val.get('mean_dist_cm'),
        'recommended_params': params,
        'reference_torques': top['metadata'].get('measured_torques'),
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='토크·무게·거리·각도 기반 던지기 정책 RAG 검색/보간')
    ap.add_argument('--prop', type=str, default=None, choices=['paper_pack', 'can_slim', 'pet_bottle'])
    ap.add_argument('--mass-g', type=float, default=None)
    ap.add_argument('--delta-tau', type=float, default=None, help='joint2 부하 토크 변화량 [N·m]')
    ap.add_argument('--grip-tau', type=float, default=None, help='그리퍼 파지 모터 토크 [N·m]')
    ap.add_argument('--dist-m', type=float, default=0.50)
    ap.add_argument('--angle-deg', type=float, default=-35.0)
    ap.add_argument('--no-interp', action='store_true')
    a = ap.parse_args()
    out = query_throw_policy(
        prop=a.prop,
        mass_g=a.mass_g,
        delta_tau_j2_nm=a.delta_tau,
        grip_torque_nm=a.grip_tau,
        bin_dist_m=a.dist_m,
        bin_angle_deg=a.angle_deg,
        interpolate=not a.no_interp,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
