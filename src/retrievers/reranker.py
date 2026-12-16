"""Cross-encoder reranking for the strong retrieval baseline.

The interface mirrors FlashRAG's CrossReranker (RUC-NLPIR/FlashRAG,
flashrag/retriever/reranker.py): score each (query, passage) pair with an
AutoModelForSequenceClassification checkpoint and keep the highest-scoring
passages.  The reranker is intentionally lazy-loaded so the normal
BM25/dense/hybrid runs do not pay for it.
"""
from __future__ import annotations

from typing import Sequence


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        max_length: int = 512,
        batch_size: int = 32,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
        self.device = device or "cpu"
        self._tokenizer = None
        self._model = None

    def load(self) -> "CrossEncoderReranker":
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name)
        self._model.eval()
        if self.device != "cpu":
            self._model.to(self.device)
        return self

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None or self._tokenizer is None:
            self.load()
        import torch

        scores: list[float] = []
        pairs = [[query, p] for p in passages]
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self._model(**inputs).logits.reshape(-1).float().cpu()
            scores.extend(float(x) for x in logits)
        return scores
