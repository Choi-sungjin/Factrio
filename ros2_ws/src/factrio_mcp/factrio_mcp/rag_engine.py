#!/usr/bin/env python3
"""Unified Hybrid RAG Engine for Astra Real Robot.

Combines two complementary knowledge backends with zero GPU/API dependency (< 1 ms):
1. Domain Rules & Spec RAG (`factrio_mcp/rag/docs/*.md` -> SQLite FTS5 BM25 + 128D hashed vector hybrid)
   with automatic mtime-based index rebuild, in-memory chunk cache, and category filtering.
2. cuRobo 3D Smooth-Arc Trajectory RAG (`factrio_mcp/rag/store/curobo_smooth_arc_rag.sqlite`)
   providing 1,101 URDF-verified, real-hardware sag-compensated 3D grasp trajectories with in-memory spatial index.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import sys
from typing import Any, Sequence
import unicodedata

def _resolve_pkg_root() -> Path:
    src_root = Path(__file__).resolve().parents[1]
    if (src_root / "rag" / "docs").exists():
        return src_root
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("factrio_mcp"))
    except Exception:
        return src_root


PKG_ROOT = _resolve_pkg_root()
RAG_DIR = PKG_ROOT / "rag"
DOCS_DIR = RAG_DIR / "docs"
DOC_DB_PATH = Path("/tmp/factrio_mcp_knowledge.sqlite")
_RUNTIME_DIR = PKG_ROOT.parents[2] / "runtime"
_MEM_DIR = _RUNTIME_DIR if _RUNTIME_DIR.parent.exists() else Path("/tmp")
BIN_MEMORY_PATH = _MEM_DIR / "factrio_bin_memory.json"
ITEM_MEMORY_PATH = _MEM_DIR / "factrio_item_memory.json"
CUROBO_DB_PATH = RAG_DIR / "store" / "curobo_smooth_arc_rag.sqlite"
ROOT_DIR = PKG_ROOT

VEC_DIM = 128
MAX_CHUNK_CHARS = 950
WORD_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*|[가-힣]+")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
CATEGORY_RE = re.compile(r"category:\s*([a-z_]+)", re.IGNORECASE)

STOP_WORDS = frozenset(
    "a an the to of and or in on at for with by is are be it this that how what when where why do does i you me my we".split()
)

SYNONYMS = (
    ("map", "nav2", "amcl", "navigate_to", "costmap", "trashmarklayer", "지도", "맵", "내비게이션", "주행", "경로"),
    ("stop", "cancel", "halt", "abort", "정지", "중단", "멈춤", "취소"),
    ("camera", "image", "frame", "pi", "wrist", "d435", "카메라", "이미지", "영상", "프레임", "손목", "3층"),
    ("observe", "look", "see", "관찰", "관측"),
    ("grasp", "pick", "grab", "grasp_at", "잡기", "파지", "집기"),
    ("place", "drop", "put", "놓기", "투입", "넣기", "안착"),
    ("bin", "tag", "apriltag", "isaac", "통", "쓰레기통", "태그", "하얀색", "정면", "옆벽"),
    ("object", "item", "trash", "물체", "물건", "쓰레기"),
    ("mission", "sort", "recycling", "분류", "분리수거", "미션"),
    ("safety", "safe", "collision", "self_collision", "안전", "충돌", "자가충돌", "금지"),
    ("search", "scan", "panorama", "explore", "탐색", "파노라마", "순찰", "찾기"),
    ("move", "advance", "approach", "drive", "move_base", "이동", "전진", "접근", "후진"),
    ("can", "캔"),
    ("pet", "bottle", "transparent", "페트", "페트병", "병", "투명", "뚜껑", "라벨"),
    ("paper", "carton", "paper_pack", "종이", "종이팩"),
    ("depth", "grayscale", "wrist_depth", "깊이", "뎁스", "흑백"),
    ("arm", "manipulator", "kinematics", "ik", "joint", "joints", "move_arm", "팔", "로봇팔", "관절", "기구학"),
    ("pitch", "angle", "orientation", "pose", "피치", "각도", "방향", "자세", "포즈"),
    ("reach", "workspace", "standoff", "distance", "도달", "작업공간", "거리", "근접"),
    ("gripper", "jaw", "pad", "open", "close", "set_gripper", "그리퍼", "집게", "패드", "열기", "닫기"),
    ("stow", "carry", "lift", "pregrasp", "tuck", "preset", "접힘", "운반", "고상", "들기", "프리셋"),
    ("lidar", "laser", "scan", "scan_m", "라이다", "스캔", "높이"),
    ("retry", "fail", "recover", "empty_close", "실패", "재시도", "복구"),
    ("adjust", "reorient", "push", "nudge", "carpet", "friction", "수정", "밀기", "카펫", "마찰", "속도"),
    ("obstacle", "box", "brown", "avoid", "detour", "장애물", "박스", "갈색", "회피", "우회"),
    ("trajectory", "arc", "curobo", "sag", "궤적", "호", "처짐", "보정"),
    ("throw", "toss", "toss_item", "parabolic", "whip", "던지기", "투척", "포물선", "채찍"),
)


def _stem(word: str) -> str:
    for suf in ("ing", "ed", "s"):
        if len(word) > len(suf) + 3 and word.endswith(suf):
            return word[: -len(suf)]
    return word


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    norm = unicodedata.normalize("NFKC", text).lower()
    for word in WORD_RE.findall(norm):
        if word.isascii():
            parts = word.split("_")
            if len(parts) > 1:
                out.append(word)
            out.extend(_stem(p) for p in parts if p and p not in STOP_WORDS)
        elif len(word) == 1:
            out.append(word)
        else:
            out.append(word)
            out.extend(word[i : i + 2] for i in range(len(word) - 1))
    return out


EXPAND_MAP: dict[str, set[str]] = {}
for _grp in SYNONYMS:
    _toks = {t for phrase in _grp for t in tokenize(phrase)}
    for _t in _toks:
        EXPAND_MAP.setdefault(_t, set()).update(_toks)


def _embed_tokens(tokens: Sequence[str]) -> list[float]:
    vec = [0.0] * VEC_DIM
    for tok in tokens:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % VEC_DIM
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-12:
        vec = [v / norm for v in vec]
    return vec


def _pack_vec(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vec(blob: bytes) -> tuple[float, ...]:
    return struct.unpack(f"<{len(blob) // 4}f", blob)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _iter_doc_files() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    if DOCS_DIR.exists():
        for p in sorted(DOCS_DIR.glob("*.md")):
            files.append((p, p.stem))
    return files


def _source_signature(files: Sequence[tuple[Path, str]]) -> str:
    parts = []
    for p, _ in files:
        st = p.stat()
        parts.append(f"{p.name}:{int(st.st_mtime_ns)}:{st.st_size}")
    return "|".join(parts)


def _parse_markdown_chunks(path: Path, default_cat: str) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    category = default_cat
    if lines:
        m_cat = CATEGORY_RE.search(lines[0])
        if m_cat:
            category = m_cat.group(1).lower()
    rel = str(path.relative_to(ROOT_DIR)) if path.is_relative_to(ROOT_DIR) else path.name

    chunks: list[dict[str, Any]] = []
    heading = path.stem
    buf: list[str] = []
    start_line = 1
    fenced = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        buf.clear()
        if not text:
            return
        # Split oversized sections cleanly on paragraph/bullet boundaries
        if len(text) <= MAX_CHUNK_CHARS:
            chunks.append({"rel": rel, "category": category, "heading": heading, "line": start_line, "text": text})
            return
        cur: list[str] = []
        cur_len = 0
        for ln in text.splitlines():
            if cur and cur_len + len(ln) + 1 > MAX_CHUNK_CHARS:
                chunks.append({"rel": rel, "category": category, "heading": heading, "line": start_line, "text": "\n".join(cur)})
                cur = [ln]
                cur_len = len(ln)
            else:
                cur.append(ln)
                cur_len += len(ln) + 1
        if cur:
            chunks.append({"rel": rel, "category": category, "heading": heading, "line": start_line, "text": "\n".join(cur)})

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        mh = HEADING_RE.match(stripped)
        if mh:
            flush()
            level = len(mh.group(1))
            title = mh.group(2).strip()
            if level == 1:
                m_cat = CATEGORY_RE.search(title)
                if m_cat:
                    category = m_cat.group(1).lower()
            heading = title
            start_line = idx
            continue
        if not stripped:
            if buf:
                buf.append("")
            continue
        if not buf:
            start_line = idx
        buf.append(stripped)
    flush()
    return chunks


class UnifiedRAG:
    def __init__(self, doc_db: Path = DOC_DB_PATH, curobo_db: Path = CUROBO_DB_PATH):
        self.doc_db = doc_db
        self.curobo_db = curobo_db
        self._doc_sig: str = ""
        self._doc_chunks_cache: list[tuple[int, str, str, str, int, str, tuple[float, ...], set[str]]] = []
        self._curobo_spatial_cache: list[tuple[str, str, str, str, str, float, float, float, float, float, str, str, str, bool]] | None = None
        self._ensure_doc_index()

    def _load_doc_chunks_cache(self) -> None:
        conn = sqlite3.connect(self.doc_db)
        rows = conn.execute("SELECT id, rel, category, heading, line, text, vec FROM chunks").fetchall()
        conn.close()
        self._doc_chunks_cache = [
            (int(cid), rel, cat, heading, int(line), text, _unpack_vec(vec_blob), set(tokenize(heading)))
            for cid, rel, cat, heading, line, text, vec_blob in rows
        ]

    def _ensure_curobo_cache(self) -> list[tuple[str, str, str, str, str, float, float, float, float, float, str, str, str, bool]]:
        if self._curobo_spatial_cache is not None:
            return self._curobo_spatial_cache
        if not self.curobo_db.exists():
            self._curobo_spatial_cache = []
            return self._curobo_spatial_cache
        conn = sqlite3.connect(self.curobo_db)
        raw = conn.execute(
            """SELECT record_id, scenario_type, decision_action, target_class, orientation,
                      x_m, y_m, z_m, pitch_deg, hw_sag_lift_z_mm, q_grasp_json, q_grasp_sag_json,
                      summary_ko, (keyframes_json IS NOT NULL) AS has_kf
               FROM rag_records
               WHERE candidate_count = 1"""
        ).fetchall()
        conn.close()
        self._curobo_spatial_cache = [
            (r[0], r[1], r[2], r[3], r[4], float(r[5]), float(r[6]), float(r[7]), float(r[8]), float(r[9]), r[10], r[11], r[12] or "", bool(r[13]))
            for r in raw
        ]
        return self._curobo_spatial_cache

    def _ensure_doc_index(self) -> None:
        files = _iter_doc_files()
        sig = _source_signature(files)
        if sig == self._doc_sig and self._doc_chunks_cache and self.doc_db.exists():
            return
        if self.doc_db.exists():
            try:
                conn = sqlite3.connect(self.doc_db)
                row = conn.execute("SELECT value FROM meta WHERE key='sig'").fetchone()
                conn.close()
                if row and row[0] == sig:
                    self._doc_sig = sig
                    self._load_doc_chunks_cache()
                    return
            except sqlite3.Error:
                pass
        self._rebuild_doc_index(files, sig)
        self._doc_sig = sig
        self._load_doc_chunks_cache()

    def _rebuild_doc_index(self, files: Sequence[tuple[Path, str]], sig: str) -> None:
        self.doc_db.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.doc_db.with_suffix(".sqlite.tmp")
        if tmp.exists():
            tmp.unlink()
        conn = sqlite3.connect(tmp)
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            """CREATE TABLE chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rel TEXT NOT NULL,
                category TEXT NOT NULL,
                heading TEXT NOT NULL,
                line INTEGER NOT NULL,
                text TEXT NOT NULL,
                vec BLOB NOT NULL
            )"""
        )
        conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(heading, body, tokens)")
        for path, default_cat in files:
            for ch in _parse_markdown_chunks(path, default_cat):
                toks = tokenize(ch["heading"] + "\n" + ch["text"])
                expanded = list(toks)
                for t in set(toks):
                    expanded.extend(EXPAND_MAP.get(t, ()))
                vec = _embed_tokens(toks)
                cur = conn.execute(
                    "INSERT INTO chunks (rel, category, heading, line, text, vec) VALUES (?, ?, ?, ?, ?, ?)",
                    (ch["rel"], ch["category"], ch["heading"], ch["line"], ch["text"], _pack_vec(vec)),
                )
                cid = cur.lastrowid
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, heading, body, tokens) VALUES (?, ?, ?, ?)",
                    (cid, ch["heading"], ch["text"], " ".join(expanded)),
                )
        conn.execute("INSERT INTO meta (key, value) VALUES ('sig', ?)", (sig,))
        conn.commit()
        conn.close()
        tmp.replace(self.doc_db)

    def search_docs(self, query: str, category: str = "all", limit: int = 3) -> list[dict[str, Any]]:
        self._ensure_doc_index()
        q_toks = tokenize(query)
        if not q_toks:
            return []
        q_exp = list(q_toks)
        for t in set(q_toks):
            for alt in EXPAND_MAP.get(t, ()):
                if alt not in q_exp:
                    q_exp.append(alt)
        q_vec = _embed_tokens(q_exp)
        fts_terms = [re.sub(r"[^a-z0-9_가-힣]", "", t) for t in q_exp if len(t) >= 2]
        fts_terms = list(dict.fromkeys(fts_terms))[:24]

        conn = sqlite3.connect(self.doc_db)
        fts_scores: dict[int, float] = {}
        if fts_terms:
            fts_q = " OR ".join(f'"{t}"' for t in fts_terms)
            try:
                rows = conn.execute(
                    "SELECT rowid, bm25(chunks_fts, 2.5, 1.0, 1.2) AS b FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY b LIMIT 30",
                    (fts_q,),
                ).fetchall()
                for rank, (rid, b) in enumerate(rows, 1):
                    # Convert FTS5 bm25 (lower=better) + rank into positive [0..1] signal
                    fts_scores[int(rid)] = 1.0 / (1.0 + 0.35 * (rank - 1)) + min(1.0, max(0.0, -float(b)) / 10.0)
            except sqlite3.Error:
                pass

        conn.close()

        cat_filter = None if (not category or category in ("all", "trajectory")) else category.lower()
        scored: list[tuple[float, dict[str, Any]]] = []
        q_set = set(q_toks)
        for cid, rel, cat, heading, line, text, vec_tup, h_toks in self._doc_chunks_cache:
            if cat_filter and cat != cat_filter:
                continue
            cos = max(0.0, _cosine(q_vec, vec_tup))
            fts = fts_scores.get(cid, 0.0)
            h_bonus = 0.25 if (q_set & h_toks) else 0.0
            score = 0.65 * fts + 0.35 * cos + h_bonus
            if score > 0.12:
                scored.append((
                    score,
                    {"id": cid, "rel": rel, "category": cat, "heading": heading, "line": line, "text": text, "score": round(score, 3)},
                ))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:limit]]

    def search_curobo(
        self,
        xyz: Sequence[float] | None = None,
        target_class: str = "any",
        query: str = "",
        limit: int = 2,
    ) -> list[dict[str, Any]]:
        if not self.curobo_db.exists():
            return []
        rows = []
        if xyz is not None and len(xyz) == 3:
            tx, ty, tz = float(xyz[0]), float(xyz[1]), float(xyz[2])
            tcls = str(target_class or "any").lower()
            # Spatial nearest neighbors from in-memory lightweight index (< 0.2 ms)
            scored = []
            for r in self._ensure_curobo_cache():
                dist = math.sqrt((r[5] - tx) ** 2 + (r[6] - ty) ** 2 + (r[7] - tz) ** 2)
                cls_pen = 0.0 if (tcls in ("any", "unknown") or r[3] in (tcls, "any")) else 0.035
                scored.append((dist + cls_pen, dist, r))
            scored.sort(key=lambda item: item[0])
            for _, dist, r in scored[:limit]:
                rows.append({
                    "record_id": r[0],
                    "scenario_type": r[1],
                    "decision_action": r[2],
                    "target_class": r[3],
                    "orientation": r[4],
                    "xyz_m": [round(r[5], 3), round(r[6], 3), round(r[7], 3)],
                    "dist_m": round(dist, 4),
                    "pitch_deg": round(r[8], 1),
                    "hw_sag_lift_z_mm": round(r[9], 1),
                    "q_grasp_sag": [round(v, 4) for v in json.loads(r[11])],
                    "summary_ko": r[12][:280],
                })
        elif query.strip():
            toks = [re.sub(r"[^a-z0-9_가-힣]", "", t) for t in tokenize(query) if len(t) >= 2]
            toks = list(dict.fromkeys(toks))[:12]
            if toks:
                fts_q = " OR ".join(f'"{t}"' for t in toks)
                conn = sqlite3.connect(self.curobo_db)
                try:
                    raw = conn.execute(
                        """SELECT r.record_id, r.scenario_type, r.decision_action, r.target_class, r.orientation,
                                  r.x_m, r.y_m, r.z_m, r.pitch_deg, r.hw_sag_lift_z_mm, r.q_grasp_json, r.q_grasp_sag_json, r.summary_ko
                           FROM rag_fts f
                           JOIN rag_records r ON r.rowid = f.rowid
                           WHERE rag_fts MATCH ?
                           ORDER BY bm25(rag_fts)
                           LIMIT ?""",
                        (fts_q, limit),
                    ).fetchall()
                    for r in raw:
                        rows.append({
                            "record_id": r[0],
                            "scenario_type": r[1],
                            "decision_action": r[2],
                            "target_class": r[3],
                            "orientation": r[4],
                            "xyz_m": [round(r[5], 3), round(r[6], 3), round(r[7], 3)],
                            "pitch_deg": round(r[8], 1),
                            "hw_sag_lift_z_mm": round(r[9], 1),
                            "q_grasp_sag": [round(v, 4) for v in json.loads(r[11])],
                            "summary_ko": r[12][:280],
                        })
                except sqlite3.Error:
                    pass
                finally:
                    conn.close()
        return rows

    def lookup_curobo_sag(
        self,
        x: float,
        y: float,
        z: float,
        target_class: str = "any",
        max_dist_m: float = 0.06,
    ) -> dict[str, Any] | None:
        hits = self.search_curobo(xyz=(x, y, z), target_class=target_class, limit=1)
        if not hits:
            return None
        best = hits[0]
        if float(best.get("dist_m", 9.9)) > float(max_dist_m):
            return None
        return best

    def lookup_curobo_arc(
        self,
        x: float,
        y: float,
        z: float,
        decision_action: str = "EXECUTE_ARC",
        target_class: str = "any",
        max_dist_m: float = 0.045,
    ) -> dict[str, Any] | None:
        """Return nearest cuRobo smooth-arc record with full approach/lift keyframes."""
        if not self.curobo_db.exists():
            return None
        tx, ty, tz = float(x), float(y), float(z)
        tcls = str(target_class or "any").lower()
        best_score = float("inf")
        best_dist = float("inf")
        best_row = None
        for r in self._ensure_curobo_cache():
            if r[2] != decision_action or not r[13]:
                continue
            dist = math.sqrt((r[5] - tx) ** 2 + (r[6] - ty) ** 2 + (r[7] - tz) ** 2)
            cls_pen = 0.0 if (tcls in ("any", "unknown") or r[3] in (tcls, "any")) else 0.015
            score = dist + cls_pen
            if score < best_score:
                best_score = score
                best_dist = dist
                best_row = r
        if best_row is None or best_dist > float(max_dist_m):
            return None
        conn = sqlite3.connect(self.curobo_db)
        kf_row = conn.execute("SELECT keyframes_json FROM rag_records WHERE record_id = ?", (best_row[0],)).fetchone()
        conn.close()
        kf = json.loads(kf_row[0]) if (kf_row and kf_row[0]) else {}
        if not kf.get("approach_keyframes_rad"):
            return None
        return {
            "record_id": best_row[0],
            "scenario_type": best_row[1],
            "decision_action": best_row[2],
            "target_class": best_row[3],
            "orientation": best_row[4],
            "xyz_m": [round(best_row[5], 4), round(best_row[6], 4), round(best_row[7], 4)],
            "dist_m": round(best_dist, 4),
            "pitch_deg": round(best_row[8], 1),
            "hw_sag_lift_z_mm": round(best_row[9], 1),
            "q_grasp": json.loads(best_row[10]),
            "q_grasp_sag": json.loads(best_row[11]),
            "approach_keyframes_rad": kf.get("approach_keyframes_rad") or [],
            "approach_keyframes_sag_rad": kf.get("approach_keyframes_sag_rad") or kf.get("approach_keyframes_rad") or [],
            "lift_keyframes_rad": kf.get("lift_keyframes_rad") or [],
        }

    def search(
        self,
        query: str,
        limit: int = 3,
        category: str = "all",
        xyz: Sequence[float] | None = None,
        target_class: str = "any",
    ) -> str:
        limit = max(1, min(int(limit), 6))
        blocks: list[str] = []
        sources: list[str] = []

        # Live observed + inferred bin map memory (auto-populated by scan_panorama/observe when >=2 tags seen)
        q_low = (query or "").lower()
        want_bins = category == "bins" or (
            category == "all"
            and any(k in q_low for k in ("bin", "tag", "30", "31", "32", "통", "태그", "수거", "투입"))
        )
        if want_bins and BIN_MEMORY_PATH.is_file():
            try:
                bm = json.loads(BIN_MEMORY_PATH.read_text(encoding="utf-8"))
                if isinstance(bm, dict) and bm:
                    sources.append("LIVE_BIN_MEMORY")
                    lines = ["[LIVE BIN MEMORY | /tmp/factrio_bin_memory.json]"]
                    for tid, info in sorted(bm.items()):
                        ap = info.get("approach_map")
                        ap_s = f" approach_map=({ap['x']}, {ap['y']}, yaw={ap['yaw']})" if isinstance(ap, dict) else ""
                        lines.append(
                            f"- tag {tid} ({info.get('kind')}): map_xy={info.get('map_xy')}{ap_s} [{info.get('source')}]"
                        )
                    blocks.append("\n".join(lines))
            except Exception:
                pass

        want_items = category in ("bins", "grasp") or (
            category == "all"
            and any(k in q_low for k in ("item", "can", "pet", "paper", "trash", "물체", "캔", "페트", "종이", "쓰레기", "좌표"))
        )
        if want_items and ITEM_MEMORY_PATH.is_file():
            try:
                im = json.loads(ITEM_MEMORY_PATH.read_text(encoding="utf-8"))
                if isinstance(im, dict) and im:
                    sources.append("LIVE_ITEM_MEMORY")
                    lines = ["[LIVE ITEM MEMORY | /tmp/factrio_item_memory.json]"]
                    for kind, info in sorted(im.items()):
                        w_s = f" width={info['width_mm']}mm" if info.get("width_mm") is not None else ""
                        lines.append(
                            f"- {kind}: map_xy={info.get('map_xy')} status={info.get('status')}{w_s}"
                        )
                    blocks.append("\n".join(lines))
            except Exception:
                pass

        if category != "trajectory":
            doc_hits = self.search_docs(query, category=category, limit=limit)
            for idx, h in enumerate(doc_hits, 1):
                sources.append(f"{Path(h['rel']).name} § {h['heading']}")
                blocks.append(
                    f"[DOC {idx} | {h['category']} | score={h['score']}] {h['rel']}:{h['line']} § {h['heading']}\n{h['text']}"
                )

        if xyz is not None or category == "trajectory":
            traj_hits = self.search_curobo(xyz=xyz, target_class=target_class, query=query, limit=min(limit, 3))
            for idx, t in enumerate(traj_hits, 1):
                sources.append(f"CUROBO:{t['record_id']}")
                dist_str = f" dist={t['dist_m']*1000:.1f}mm" if "dist_m" in t else ""
                blocks.append(
                    f"[CUROBO {idx} | {t['decision_action']} | {t['record_id']}{dist_str}] "
                    f"xyz={t['xyz_m']} ({t['orientation']}, {t['target_class']}) "
                    f"pitch={t['pitch_deg']}deg sag_lift=+{t['hw_sag_lift_z_mm']}mm\n"
                    f"q_grasp_sag={t['q_grasp_sag']}\n{t['summary_ko']}"
                )

        if not blocks:
            return f"No matching Astra RAG knowledge for query={query!r} category={category!r}."
        header = "[RAG SOURCES] " + " | ".join(sources) if sources else ""
        return (header + "\n\n" + "\n\n".join(blocks)) if header else "\n\n".join(blocks)


_ENGINE: UnifiedRAG | None = None


def get_engine() -> UnifiedRAG:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = UnifiedRAG()
    return _ENGINE


def search(
    query: str,
    limit: int = 3,
    category: str = "all",
    xyz: Sequence[float] | None = None,
    target_class: str = "any",
) -> str:
    return get_engine().search(query=query, limit=limit, category=category, xyz=xyz, target_class=target_class)


def main() -> None:
    q = " ".join(sys.argv[1:]) or "쓰레기통 하얀색 정면 태그"
    print(search(q))


if __name__ == "__main__":
    main()
