"""실측 파지 토크(τ_grip, Δτ_j2, Δτ_j4), 객체 종류, 수거함 거리·각도로 최적 투척 궤적을 검색·보간하는 RAG 도구."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RAG_DIR = Path(__file__).resolve().parent
TORQUE12_JSONL = RAG_DIR / 'torque_throw_knowledge_12.jsonl'
MAIN_JSONL = RAG_DIR / 'throw_knowledge.jsonl'
K_EMP_J2_NM_PER_G = 0.000320  # 3관절 PD 컴플라이언스 실측 선형 계수 (18g~165g R^2=0.998)


def query_throw_policy(
    prop: str | None = None,
    mass_g: float | None = None,
    delta_tau_j2_nm: float | None = None,
    grip_torque_nm: float | None = None,
    bin_dist_m: float = 0.50,
    bin_angle_deg: float = -35.0,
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
        mass_d = abs(m.get('true_mass_g', 50.0) - mass_g) / 60.0 if mass_g is not None else 0.0
        tau_d = abs(mt.get('delta_tau_j2_nm', 0.0) - delta_tau_j2_nm) / 0.08 if delta_tau_j2_nm is not None else 0.0
        grip_d = abs(mt.get('grip_torque_nm', 0.0) - grip_torque_nm) / 0.10 if grip_torque_nm is not None else 0.0
        dist_d = abs(m.get('bin_dist_m', 0.45) - bin_dist_m) / 0.05
        ang_d = abs(m.get('bin_angle_deg', -35.0) - bin_angle_deg) / 15.0
        total_d = math.sqrt(prop_d**2 + mass_d**2 + tau_d**2 + grip_d**2 + dist_d**2 + ang_d**2)
        scored.append((total_d, d))

    scored.sort(key=lambda x: x[0])
    top = scored[0][1]
    params = dict(top['metadata']['best_params'])

    # 상위 3개 유사 태스크 커널 가중 보간 + 목표 조준각 미세 보정
    if interpolate and len(scored) >= 3:
        same_prop = [(dist, d) for dist, d in scored if prop is None or d['metadata'].get('prop') == prop][:3]
        if len(same_prop) >= 2:
            ws = [1.0 / (dist + 0.08) ** 2 for dist, _ in same_prop]
            wsum = sum(ws)
            interp = {}
            for k in params:
                interp[k] = sum(w * d['metadata']['best_params'][k] for w, (_, d) in zip(ws, same_prop)) / wsum
            # 수거함 각도 차이만큼 q1_aim 직접 보정
            mean_ang = sum(w * d['metadata'].get('bin_angle_deg', bin_angle_deg) for w, (_, d) in zip(ws, same_prop)) / wsum
            interp['q1_aim'] += math.radians(bin_angle_deg - mean_ang) * 0.92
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
