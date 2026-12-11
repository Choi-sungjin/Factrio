#!/usr/bin/env python3
"""Re-applies Material-Aware Shell Mechanics (`crumple_physics.py`) across ALL 48 Trash Variants
in `logs/opensource_trash_assets/manifest.json` and updates per-variant physical parameters
(`mass_kg`, `friction`, `restitution`, `contact_stiffness_npm`, `contact_damping_nspm`, `material_profile`).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.crumple_physics import (
    MATERIAL_PHYSICS_DEFAULTS,
    crease_angle_for_profile,
    deform_thin_shell,
    infer_material_profile,
    write_obj_with_crease_normals,
)
from learning.synth.fetch_opensource_trash_assets import ALL_DEFORM_MODES, parse_obj_preserve_uv


def main() -> None:
    # 1. Rebuild rigid `real_pokemon_soda_labeled` & `real_pokemon_soda_clear` first
    subprocess.run([sys.executable, str(REPO_ROOT / "learning/tools/build_real_pokemon_pet.py")], check=True)

    out_root = REPO_ROOT / "logs/opensource_trash_assets"
    manifest_p = out_root / "manifest.json"
    manifest: Dict = json.loads(manifest_p.read_text(encoding="utf-8"))

    processed_names: Set[str] = set()
    profile_counts: Dict[str, int] = {}

    for cls_name, entries in manifest.items():
        for ent in entries:
            vname = ent["name"]
            clean_p = Path(ent["meshes"]["clean"])
            v_clean, vts, faces = parse_obj_preserve_uv(clean_p)
            v_z0 = v_clean.copy()
            v_z0[:, 2] -= float(v_z0[:, 2].min())

            h = max(1e-4, float(v_z0[:, 2].max() - v_z0[:, 2].min()))
            w_min = max(1e-4, float(min(v_z0[:, :2].max(axis=0) - v_z0[:, :2].min(axis=0))))
            profile = infer_material_profile(vname, cls_name, aspect=h / w_min)
            ent["material_profile"] = profile

            # Populate physical mass/friction/restitution/compliance defaults unless explicitly user-specified!
            phys_def = MATERIAL_PHYSICS_DEFAULTS[profile]
            if vname in ("real_matcha_emong_pack", "real_choco_emong_pack"):
                ent["mass_kg"] = 0.009
                ent["friction"] = 0.50
                ent["restitution"] = 0.08
                ent["contact_stiffness_npm"] = 18000.0
                ent["contact_damping_nspm"] = 220.0
            elif vname in ("real_pokemon_soda_labeled", "real_pokemon_soda_clear"):
                ent["rigid_only"] = True
            else:
                if float(ent.get("mass_kg", 0.0)) <= 1e-4:
                    ent["mass_kg"] = phys_def["mass_kg"]
                ent["friction"] = phys_def["friction"]
                ent["restitution"] = phys_def["restitution"]
                ent["contact_stiffness_npm"] = phys_def["contact_stiffness_npm"]
                ent["contact_damping_nspm"] = phys_def["contact_damping_nspm"]

            if vname in processed_names:
                continue
            processed_names.add(vname)
            profile_counts[profile] = profile_counts.get(profile, 0) + 1

            if ent.get("rigid_only", False):
                continue

            sub = clean_p.parent
            for idx_m, mode in enumerate(ALL_DEFORM_MODES):
                if mode == "clean":
                    continue
                vd = deform_thin_shell(
                    v_z0,
                    mode=mode,
                    cls_name=cls_name,
                    seed=2000 + ( abs(hash(vname)) % 997 ) + idx_m * 37,
                    variant_name=vname,
                )
                out_obj = sub / f"model_{mode}.obj"
                write_obj_with_crease_normals(
                    out_obj,
                    vd,
                    vts,
                    faces,
                    crease_deg=crease_angle_for_profile(profile, mode),
                )
                ent["meshes"][mode] = str(out_obj)

    # Clear stale deformed CoACD cache so physics verifier builds hulls from the updated material-aware meshes
    coacd_dir = out_root / "_coacd_cache"
    if coacd_dir.exists():
        shutil.rmtree(coacd_dir)

    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Rebuilt {len(processed_names)} unique variants across material profiles: {profile_counts}")


if __name__ == "__main__":
    main()
