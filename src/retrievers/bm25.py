"""Self-contained Okapi BM25.

Design decision D-001: we do not depend on `rank_bm25`.  That library has not
been updated since 2022 (0.2.2) and we only need ~60 lines.  A local
implementation removes a stale dependency, is unit-testable offline, and makes
the tokenisation explicit in the paper's implementation section.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

__all__ = ["tokenize", "BM25"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")

STOPWORDS = frozenset(
    """
    a an and are as at be been being by for from has have had he her his i in
    into is it its of on or that the their them then there these they this to
    was were what when where which who will with would you your
    """.split()
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokens; keeps intra-word hyphens and apostrophes."""
    toks = [t.lower() for t in _TOKEN_RE.findall(text or "")]
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


class BM25:
    """Okapi BM25 with the standard k1=1.5, b=0.75 defaults."""

    def __init__(
        self,
        corpus_tokens: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
        drop_stopwords: bool = True,
    ):
        self.k1 = k1
        self.b = b
        self.drop_stopwords = drop_stopwords
        self.doc_tokens = [list(d) for d in corpus_tokens]
        self.n_docs = len(self.doc_tokens)
        self.doc_len = [len(d) for d in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for doc in self.doc_tokens:
            counts: dict[str, int] = {}
            for tok in doc:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        self.df = df
        # BM25+ style non-negative idf
        self.idf = {
            tok: math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))
            for tok, n in df.items()
        }

    def _score(self, q_tokens: Iterable[str], i: int) -> float:
        score = 0.0
        dl = self.doc_len[i] or 1
        denom_norm = self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
        tf_i = self.tf[i]
        for tok in q_tokens:
            f = tf_i.get(tok, 0)
            if not f:
                continue
            score += self.idf[tok] * (f * (self.k1 + 1.0)) / (f + denom_norm)
        return score

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Return [(doc_index, score)] sorted by descending score."""
        q_tokens = tokenize(query, self.drop_stopwords)
        if not q_tokens or not self.n_docs:
            return []
        scores = [(i, self._score(q_tokens, i)) for i in range(self.n_docs)]
        scores = [s for s in scores if s[1] > 0.0]
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]
