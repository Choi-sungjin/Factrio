from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
README_DENY = re.compile(
    r"ros2 |docker|readlink|bash|ssh|colcon|apt-get|run\.sh|oracle|spawn|pose|coordinat|좌표|스폰|오라클"
    r"|-?\d+\.\d+\s*,\s*-?\d+\.\d+",
    re.IGNORECASE,
)
SOURCES = (
    ("astra_console/sim/arm_kinematics_rag.md", None, None),
    ("astra_console/sim/AGENTS.md", None, None),
    ("src/README.md", frozenset({"Runtime", "Cameras"}), README_DENY),
)
LIMIT_MAX = 5
SNIPPET_MAX = 480
RELEVANCE = 0.25
WORD = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*|[가-힣]+")
ITEM = re.compile(r"(?:[-*+]|\d+[.)])\s")
HEADING = re.compile(r"(#{1,6})\s+(.*)")
STOP = frozenset(
    "a an the to of and or in on at for with by is are be it this that how what when where why do does i you me my we".split()
)
SYNONYMS = (
    ("map", "lookup_map", "arena", "wall", "partition", "slot", "layout", "지도", "맵", "아레나", "벽", "칸막이", "슬롯", "배치"),
    ("stop", "cancel", "halt", "abort", "정지", "중단", "멈춤", "멈추", "멈춰", "취소"),
    ("camera", "image", "frame", "view", "카메라", "이미지", "영상", "프레임", "시점"),
    ("observe", "look", "see", "관찰", "관측"),
    ("grasp", "pick", "grab", "잡기", "파지", "집기"),
    ("place", "drop", "put", "놓기", "투입", "넣기"),
    ("bin", "tag", "통", "태그"),
    ("object", "item", "물체", "물건"),
    ("mission", "sort", "task", "분류", "임무", "작업"),
    ("safety", "safe", "scope", "안전", "범위"),
    ("status", "state", "상태"),
    ("search", "scan", "turn", "탐색", "회전", "찾기"),
    ("move", "advance", "approach", "drive", "이동", "전진", "접근"),
    ("can", "캔"),
    ("pet", "bottle", "페트", "병"),
    ("paper", "carton", "종이", "종이팩"),
    ("depth", "깊이"),
    ("timestamp", "time", "latency", "시간", "지연"),
    ("container", "runtime", "컨테이너", "런타임"),
    ("rtsp", "stream", "transport", "스트림", "전송"),
    ("arm", "manipulator", "kinematics", "ik", "joint", "joints", "팔", "로봇팔", "관절", "기구학"),
    ("pitch", "angle", "direction", "orientation", "pose", "피치", "각도", "방향", "자세", "포즈"),
    ("reach", "workspace", "standoff", "distance", "도달", "작업공간", "거리", "근접"),
    ("gripper", "jaw", "pad", "open", "close", "그리퍼", "집게", "패드", "열기", "닫기"),
    ("stow", "carry", "lift", "pregrasp", "tuck", "접힘", "운반", "들기", "사전파지", "당겨"),
    ("lidar", "laser", "scan", "occlusion", "height", "라이다", "레이저", "스캔", "가림", "높이"),
    ("retry", "fail", "repeat", "recover", "loop", "실패", "재시도", "반복", "무한", "복구", "다시"),
    ("predict", "forecast", "plan", "lookahead", "future", "sweep", "예측", "미래", "미리", "계획", "경로", "스윕"),
    ("adjust", "reorient", "push", "nudge", "align", "spec", "width", "수정", "보정", "밀기", "정렬", "사양", "폭", "간격"),
    ("obstacle", "box", "brown", "avoid", "detour", "collision", "장애물", "박스", "상자", "갈색", "회피", "우회", "피해", "충돌"),
)


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> list[str]:
    out = []
    for word in WORD.findall(unicodedata.normalize("NFKC", text).lower()):
        if word.isascii():
            parts = word.split("_")
            if len(parts) > 1:
                out.append(word)
            out.extend(_stem(part) for part in parts if part not in STOP)
        elif len(word) == 1:
            out.append(word)
        else:
            out.extend(word[i : i + 2] for i in range(len(word) - 1))
    return out


EXPAND: dict[str, set[str]] = {}
for _group in SYNONYMS:
    _members = {token for phrase in _group for token in _tokens(phrase)}
    for _token in _members:
        EXPAND.setdefault(_token, set()).update(_members)


def _chunks(rel: str, allowed, deny) -> list[tuple[str, str, int, str]]:
    try:
        lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    out = []
    block: list[str] = []
    heading = ""
    active = allowed is None
    fenced = False
    start = 0

    def flush() -> None:
        text = "\n".join(block).strip()
        if active and text and not (deny and deny.search(text)):
            out.append((rel, heading, start, text))
        block.clear()

    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            fenced = not fenced
            continue
        if fenced:
            continue
        match = HEADING.match(stripped)
        if match:
            flush()
            heading = match.group(2).strip()
            if allowed is not None:
                active = heading in allowed
            continue
        if not stripped:
            flush()
            continue
        if block and ITEM.match(line):
            flush()
        if not block:
            start = number
        block.append(stripped)
    flush()
    return out


def _snippet(text: str, terms: list[str]) -> str:
    if len(text) <= SNIPPET_MAX:
        return text
    lower = unicodedata.normalize("NFKC", text).lower()
    hits = [pos for pos in (lower.find(term) for term in terms) if pos >= 0]
    begin = max(0, min(hits) - 150) if hits else 0
    end = min(len(text), begin + SNIPPET_MAX)
    begin = max(0, end - SNIPPET_MAX)
    return ("…" if begin else "") + text[begin:end].strip() + ("…" if end < len(text) else "")


def search(query: str, limit: int = 3) -> str:
    query = str(query or "").strip()
    try:
        limit = max(1, min(int(limit), LIMIT_MAX))
    except (TypeError, ValueError):
        limit = 3
    terms = {token: 1.0 for token in _tokens(query)}
    for token in list(terms):
        for alt in EXPAND.get(token, ()):
            terms.setdefault(alt, 0.5)
    chunks = [chunk for source in SOURCES for chunk in _chunks(*source)]
    miss = f"No matching Astra guidance for {query[:80]!r}."
    if not terms or not chunks:
        return miss
    docs = [Counter(_tokens(heading + "\n" + text)) for _, heading, _, text in chunks]
    df = Counter(token for doc in docs for token in set(doc) if token in terms)
    scored = []
    for chunk, doc in zip(chunks, docs):
        score = sum(
            weight * math.log(1 + len(docs) / df[token]) * (1 + math.log(doc[token]))
            for token, weight in terms.items()
            if doc[token]
        )
        if score > 0:
            scored.append((score / math.sqrt(1 + sum(doc.values()) / 80), chunk))
    if not scored:
        return miss
    scored.sort(key=lambda item: -item[0])
    floor = scored[0][0] * RELEVANCE
    primary = sorted((t for t, w in terms.items() if w == 1.0), key=len, reverse=True)
    results = []
    for rank, (score, (rel, heading, line, text)) in enumerate(
        [item for item in scored if item[0] >= floor][:limit], 1
    ):
        results.append(f"[{rank}] {rel}:{line} § {heading or '-'}\n{_snippet(text, primary)}")
    return "\n\n".join(results)


if __name__ == "__main__":
    print(search(" ".join(sys.argv[1:])))
