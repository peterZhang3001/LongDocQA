"""Context construction for every method.

Rules that must stay identical across methods (course fairness clause):
  * the same `format_context` page prefixing,
  * the same token budget enforcement,
  * evidence handed to the generator in *document order*, not retrieval order,
    so that "lost in the middle" effects are comparable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from src.prompts import format_context
from src.retrievers.bm25 import BM25, tokenize
from src.retrievers.dense import DenseRetriever
from src.retrievers.hybrid import rrf_fuse


def load_chunks(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def reconstruct_pages(chunks: Sequence[dict]) -> list[tuple[int, str]]:
    """Stitch page-local, overlapping chunks back into page text.

    Chunks carry `start_word`/`end_word` offsets inside their page, so we place
    each word at its absolute position and let overlaps collapse.
    """
    by_page: dict[int, list[dict]] = {}
    for c in chunks:
        by_page.setdefault(int(c["page"]), []).append(c)

    out: list[tuple[int, str]] = []
    for page in sorted(by_page):
        group = by_page[page]
        max_end = max(int(c["end_word"]) for c in group)
        slots: list[str | None] = [None] * max_end
        for c in group:
            words = str(c["text"]).split()
            start = int(c["start_word"])
            for j, w in enumerate(words):
                pos = start + j
                if 0 <= pos < max_end and slots[pos] is None:
                    slots[pos] = w
        text = " ".join(w for w in slots if w)
        if text:
            out.append((page, text))
    return out


@dataclass
class ContextBundle:
    blocks: list[tuple[int, str]]
    context: str
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    retrieved_pages: list[int] = field(default_factory=list)
    input_chars: int = 0
    truncated: bool = False
    truncation_ratio: float = 0.0
    router_decision: str = ""


class RetrieverKit:
    """Holds per-document BM25 indexes and the shared dense retriever."""

    def __init__(self, cfg: dict, dry_run: bool = False, cache_dir: str | Path = "cache"):
        r = cfg.get("retrieval", {}) or {}
        b = r.get("bm25", {}) or {}
        self.top_k = int(r.get("top_k", 5))
        self.rrf_c = int(r.get("rrf_c", 60))
        self.k1 = float(b.get("k1", 1.5))
        self.b = float(b.get("b", 0.75))
        self.dry_run = dry_run
        rr = r.get("reranker", {}) or {}
        self.rerank_model = str(rr.get("model", "BAAI/bge-reranker-base"))
        self.rerank_top_n = int(rr.get("top_n", 20))
        self.rerank_max_length = int(rr.get("max_length", 512))
        self.rerank_batch_size = int(rr.get("batch_size", 32))
        self.rerank_device = str(rr.get("device", "cpu"))
        self._reranker = None
        from src.utils import resolve_model

        self.dense = DenseRetriever(
            model_name=resolve_model(str(r.get("embedding_model", "BAAI/bge-small-en-v1.5"))),
            query_instruction=str(r.get("query_instruction", "")),
            cache_dir=Path(cache_dir) / "dense",
            dry_run=dry_run,
        )
        self._bm25: dict[str, tuple[BM25, list[str]]] = {}

    # -- BM25 -------------------------------------------------------------
    def bm25_index(self, doc_id: str, chunks: Sequence[dict]) -> tuple[BM25, list[str]]:
        if doc_id not in self._bm25:
            ids = [c["chunk_id"] for c in chunks]
            corpus = [tokenize(c["text"]) for c in chunks]
            self._bm25[doc_id] = (BM25(corpus, k1=self.k1, b=self.b), ids)
        return self._bm25[doc_id]

    def bm25_search(self, doc_id: str, chunks: Sequence[dict], q: str, k: int) -> list[tuple[str, float]]:
        idx, ids = self.bm25_index(doc_id, chunks)
        return [(ids[i], s) for i, s in idx.search(q, top_k=k)]

    def dense_search(self, doc_id: str, chunks: Sequence[dict], q: str, k: int) -> list[tuple[str, float]]:
        return self.dense.search(doc_id, chunks, q, top_k=k)

    def hybrid_search(self, doc_id: str, chunks: Sequence[dict], q: str, k: int) -> list[tuple[str, float]]:
        cand = max(k * 4, 20)
        bm = [cid for cid, _ in self.bm25_search(doc_id, chunks, q, cand)]
        de = [cid for cid, _ in self.dense_search(doc_id, chunks, q, cand)]
        fused = rrf_fuse({"bm25": bm, "dense": de}, c=self.rrf_c)
        return fused[:k]

    @property
    def reranker(self):
        if self._reranker is None:
            from src.retrievers.reranker import CrossEncoderReranker
            from src.utils import resolve_model

            self._reranker = CrossEncoderReranker(
                model_name=resolve_model(self.rerank_model),
                max_length=self.rerank_max_length,
                batch_size=self.rerank_batch_size,
                device=self.rerank_device,
            ).load()
        return self._reranker

    def rerank_hybrid_search(
        self,
        doc_id: str,
        chunks: Sequence[dict],
        q: str,
        k: int,
        top_n: int | None = None,
    ) -> list[tuple[str, float]]:
        """Hybrid top-N candidates, then a cross-encoder top-k rerank."""
        n = max(k, int(top_n or self.rerank_top_n))
        cand = self.hybrid_search(doc_id, chunks, q, n)
        if self.dry_run or not cand:
            return cand[:k]
        by_id = {c["chunk_id"]: c for c in chunks}
        ids = [cid for cid, _ in cand if cid in by_id]
        if not ids:
            return []
        scores = self.reranker.score(q, [str(by_id[cid]["text"]) for cid in ids])
        ranked = sorted(zip(ids, scores), key=lambda kv: -kv[1])
        return ranked[:k]


def _fits(blocks: Sequence[tuple[int, str]], count: Callable[[str], int], budget: int) -> tuple[bool, int]:
    n = count(format_context(blocks))
    return n <= budget, n


def fit_direct(
    pages: Sequence[tuple[int, str]],
    count: Callable[[str], int],
    budget: int,
    mode: str = "head",
) -> ContextBundle:
    """Greedy page-prefix fitting.  Documents that do not fit are explicitly
    reported as truncated (the course forbids calling this 'full context')."""
    total_full = count(format_context(pages))
    kept: list[tuple[int, str]] = []
    for page in pages:
        ok, _ = _fits(list(kept) + [page], count, budget)
        if ok:
            kept.append(page)
        else:
            if not kept:
                # single page too large: hard-truncate by words
                words = page[1].split()
                lo, hi = 0, len(words)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if count(" ".join(words[:mid])) <= budget:
                        lo = mid
                    else:
                        hi = mid - 1
                kept.append((page[0], " ".join(words[:lo])))
            break
    if mode == "uniform" and len(pages) > 1:
        # keep pages evenly spread instead of a head prefix
        step = max(1, len(pages) // max(1, len(kept)))
        kept = [pages[i] for i in range(0, len(pages), step)][: max(1, len(kept))]
        kept = kept[: len(pages)]
    ctx = format_context(kept)
    n = count(ctx)
    return ContextBundle(
        blocks=list(kept),
        context=ctx,
        input_chars=len(ctx),
        truncated=n < total_full,
        truncation_ratio=round(1 - n / total_full, 4) if total_full else 0.0,
        router_decision="direct",
    )


def fit_ranked(
    ranked: Sequence[tuple[dict, float]],
    count: Callable[[str], int],
    budget: int,
    max_k: int,
) -> ContextBundle:
    """Add chunks in rank order until the budget is hit, then restore document
    order before prompting."""
    chosen: list[dict] = []
    for chunk, _score in ranked[:max_k]:
        ok, _ = _fits([(c["page"], c["text"]) for c in chosen + [chunk]], count, budget)
        if ok:
            chosen.append(chunk)
        else:
            break
    chosen.sort(key=lambda c: (int(c["page"]), int(c["start_word"])))
    blocks = [(int(c["page"]), c["text"]) for c in chosen]
    ctx = format_context(blocks)
    return ContextBundle(
        blocks=blocks,
        context=ctx,
        retrieved_chunk_ids=[c["chunk_id"] for c in chosen],
        retrieved_pages=sorted({int(c["page"]) for c in chosen}),
        input_chars=len(ctx),
        router_decision="rag",
    )


def build_context(
    method: str,
    sample: dict,
    chunks: Sequence[dict],
    kit: RetrieverKit,
    count: Callable[[str], int],
    cfg: dict,
    query: str | None = None,
) -> ContextBundle:
    budget = int((cfg.get("generation", {}) or {}).get("max_context_tokens", 8192))
    trunc = str((cfg.get("generation", {}) or {}).get("truncation", "head"))

    if method == "direct":
        return fit_direct(reconstruct_pages(chunks), count, budget, mode=trunc)

    k = int((cfg.get("retrieval", {}) or {}).get("top_k", 5))
    q = query if query is not None else sample["question"]
    doc_id = sample["doc_id"]
    by_id = {c["chunk_id"]: c for c in chunks}

    if method == "bm25":
        ranked = kit.bm25_search(doc_id, chunks, q, k)
    elif method == "dense":
        ranked = kit.dense_search(doc_id, chunks, q, k)
    elif method == "hybrid":
        ranked = kit.hybrid_search(doc_id, chunks, q, k)
    elif method == "rerank":
        ranked = kit.rerank_hybrid_search(doc_id, chunks, q, k)
    else:
        raise ValueError(f"unknown method: {method}")

    pairs = [(by_id[cid], s) for cid, s in ranked if cid in by_id]
    return fit_ranked(pairs, count, budget, max_k=k)
