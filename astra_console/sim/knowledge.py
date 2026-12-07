"""Thin facade delegating to the Unified Hybrid RAG Engine (`astra_console/rag/rag_engine.py`)."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

_RAG_DIR = str(Path(__file__).resolve().parents[1] / "rag")
if _RAG_DIR not in sys.path:
    sys.path.insert(0, _RAG_DIR)

from rag_engine import get_engine, search as _rag_search  # noqa: E402


def search(
    query: str,
    limit: int = 3,
    category: str = "all",
    xyz: Sequence[float] | None = None,
    target_class: str = "any",
) -> str:
    return _rag_search(query=query, limit=limit, category=category, xyz=xyz, target_class=target_class)


if __name__ == "__main__":
    print(search(" ".join(sys.argv[1:])))
