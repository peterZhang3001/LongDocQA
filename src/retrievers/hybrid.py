"""Reciprocal Rank Fusion for the Hybrid RAG baseline.

RRF (Cormack et al., 2009):
    S(d) = sum_i 1 / (c + rank_i(d))
with c = 60 as the literature default (see docs/DECISIONS.md D-005).
Documents missing from a ranking contribute 0 for that ranking.
"""
from __future__ import annotations

from typing import Mapping, Sequence

__all__ = ["rrf_fuse"]


def rrf_fuse(
    rankings: Mapping[str, Sequence[str]],
    c: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse several ranked id lists.

    rankings: {"bm25": [id0, id1, ...], "dense": [...]} -- rank is 1-based
              (position in the list + 1).
    Returns [(doc_id, fused_score)] sorted by descending score, ties broken by
    first appearance order for determinism.
    """
    if c < 0:
        raise ValueError("c must be >= 0")
    first_seen: dict[str, int] = {}
    scores: dict[str, float] = {}
    order = 0
    for name, ranked in rankings.items():
        w = 1.0 if weights is None else float(weights.get(name, 1.0))
        for pos, doc_id in enumerate(ranked, start=1):
            if doc_id not in first_seen:
                first_seen[doc_id] = order
                order += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (c + pos)
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
