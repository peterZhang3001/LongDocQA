"""Dense retrieval with BGE-small-en-v1.5 (cosine on normalised vectors).

Document vectors are computed once per (model, doc) and cached under
cache/dense/.  Following the BGE model card, the *query* gets the instruction
prefix while passages do not.

`dry_run=True` replaces the encoder with a deterministic hashing bag-of-words
so the whole experiment loop can be exercised without downloading weights.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _hash_vector(text: str, dim: int = 384) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for tok in _TOKEN_RE.findall((text or "").lower()):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        v[h % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class DenseRetriever:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = QUERY_INSTRUCTION,
        cache_dir: str | Path = "cache/dense",
        dry_run: bool = False,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.cache_dir = Path(cache_dir)
        self.dry_run = dry_run
        self.batch_size = batch_size
        self._model = None
        self._index: dict[str, tuple[list[str], np.ndarray]] = {}

    # -- encoding ----------------------------------------------------------
    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        if self.dry_run:
            return np.vstack([_hash_vector(t) for t in texts]) if texts else np.zeros((0, 384), np.float32)
        model = self._load()
        if is_query:
            texts = [self.query_instruction + t for t in texts]
        emb = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32)

    # -- per-document index ------------------------------------------------
    def _cache_path(self, doc_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", doc_id)[:100]
        return self.cache_dir / f"{safe}.npz"

    def index_document(self, doc_id: str, chunks: Sequence[dict]) -> tuple[list[str], np.ndarray]:
        if doc_id in self._index:
            return self._index[doc_id]

        path = self._cache_path(doc_id)
        ids = [c["chunk_id"] for c in chunks]
        if path.exists():
            data = np.load(path, allow_pickle=True)
            if list(data["ids"]) == ids:
                emb = data["emb"].astype(np.float32)
                self._index[doc_id] = (ids, emb)
                return self._index[doc_id]

        emb = self._encode([c["text"] for c in chunks]) if chunks else np.zeros((0, 384), np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, ids=np.array(ids, dtype=object), emb=emb)
        self._index[doc_id] = (ids, emb)
        return self._index[doc_id]

    def search(
        self,
        doc_id: str,
        chunks: Sequence[dict],
        question: str,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        ids, emb = self.index_document(doc_id, chunks)
        if not ids:
            return []
        q = self._encode([question], is_query=True)[0]
        scores = emb @ q
        order = np.argsort(-scores)[:top_k]
        return [(ids[i], float(scores[i])) for i in order]
