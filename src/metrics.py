"""Evaluation metrics for LongDocQA.

Deliberately implemented with the Python standard library only, so that the
metric code can be unit-tested on a CPU-only machine without torch,
transformers or any network access.

Metric protocol (see docs/DECISIONS.md D-002):
  * MultiFieldQA-en  -> LongBench-compatible English token-level F1.
  * MMLongBench-Doc  -> ANLS (tau=0.5) for string answers, exact/tolerant
                        matching for numeric answers, per-item matching for
                        lists.  This mirrors the official `eval_score.py`
                        scoring rules but replaces the GPT-4o answer
                        extraction stage with a deterministic extractor, so
                        numbers are NOT directly comparable to the official
                        leaderboard.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, Sequence

__all__ = [
    "normalize_answer",
    "exact_match",
    "token_f1",
    "answer_f1",
    "levenshtein",
    "anls",
    "numeric_match",
    "answer_score",
    "page_recall",
    "all_evidence_hit",
    "citation_prf",
    "refusal_scores",
    "aggregate",
]

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)


def _strip_punct(s: str) -> str:
    return "".join(ch for ch in s if ch not in _PUNCT)


def normalize_answer(s: str) -> str:
    """LongBench's English normalisation: lowercase, drop punctuation and
    articles, collapse whitespace."""
    s = (s or "").lower()
    s = _strip_punct(s)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


# --------------------------------------------------------------------------
# Token-level F1 (LongBench protocol)
# --------------------------------------------------------------------------
def _f1_one(pred: str, gold: str) -> float:
    p_tokens = normalize_answer(pred).split()
    g_tokens = normalize_answer(gold).split()
    if not p_tokens and not g_tokens:
        return 1.0
    if not p_tokens or not g_tokens:
        return 0.0
    common = Counter(p_tokens) & Counter(g_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_tokens)
    recall = num_same / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred: str, gold: str) -> float:
    return _f1_one(pred, gold)


def answer_f1(pred: str, golds: Sequence[str]) -> float:
    """LongBench takes the max over the reference answers."""
    if not golds:
        return 0.0
    return max(_f1_one(pred, g) for g in golds)


def exact_match(pred: str, golds: Sequence[str]) -> float:
    if not golds:
        return 0.0
    p = normalize_answer(pred)
    return 1.0 if any(p == normalize_answer(g) for g in golds) else 0.0


# --------------------------------------------------------------------------
# ANLS (Average Normalised Levenshtein Similarity), MMLongBench-Doc style
# --------------------------------------------------------------------------
def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _norm_for_anls(s: str) -> str:
    return " ".join(_strip_punct((s or "").lower()).split())


def anls(pred: str, gold: str, threshold: float = 0.5) -> float:
    p = _norm_for_anls(pred)
    g = _norm_for_anls(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    dist = levenshtein(p, g)
    sim = 1.0 - dist / max(len(p), len(g))
    return sim if sim >= threshold else 0.0


_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def _to_float(s: str):
    m = _NUM_RE.search((s or "").replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def numeric_match(pred: str, gold: str, rel_tol: float = 1e-3) -> float:
    p = _to_float(pred)
    g = _to_float(gold)
    if p is None or g is None:
        return 0.0
    if g == 0:
        return 1.0 if p == 0 else 0.0
    return 1.0 if abs(p - g) <= rel_tol * abs(g) + 1e-9 else 0.0


def answer_score(pred: str, golds: Sequence[str], answer_format: str | None) -> float:
    """Type-aware score mirroring MMLongBench-Doc's eval_score.py.

    answer_format is one of {"Str", "Int", "Float", "List", None}.
    """
    if not golds:
        return 0.0
    fmt = (answer_format or "Str").strip().lower()
    if fmt == "int":
        return max(numeric_match(pred, g) for g in golds)
    if fmt == "float":
        return max(numeric_match(pred, g) for g in golds)
    if fmt == "list":
        # Per-item ANLS, averaged over reference items.
        return max(anls(pred, g) for g in golds)
    return max(anls(pred, g) for g in golds)


# --------------------------------------------------------------------------
# Evidence / citation metrics
# --------------------------------------------------------------------------
def page_recall(retrieved_pages: Iterable[int], gold_pages: Iterable[int]) -> float:
    gold = set(gold_pages)
    if not gold:
        return float("nan")
    got = set(retrieved_pages)
    return len(got & gold) / len(gold)


def all_evidence_hit(retrieved_pages: Iterable[int], gold_pages: Iterable[int]) -> float:
    gold = set(gold_pages)
    if not gold:
        return float("nan")
    return 1.0 if gold.issubset(set(retrieved_pages)) else 0.0


def citation_prf(cited_pages: Iterable[int], gold_pages: Iterable[int]) -> tuple[float, float, float]:
    cited, gold = set(cited_pages), set(gold_pages)
    if not cited and not gold:
        return (float("nan"), float("nan"), float("nan"))
    tp = len(cited & gold)
    precision = tp / len(cited) if cited else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return (precision, recall, f1)


# --------------------------------------------------------------------------
# Refusal metrics
# --------------------------------------------------------------------------
def refusal_scores(records: Sequence[dict]) -> dict:
    """Expects records with keys: is_answerable (bool|None), refused (bool).

    Returns the refusal confusion matrix plus precision / recall / F1 where
    "positive" == the system refused.  Records with is_answerable=None are
    skipped (no ground-truth refusal label available).
    """
    tp = fp = tn = fn = 0
    for r in records:
        if r.get("is_answerable") is None:
            continue
        if r["is_answerable"]:
            if r["refused"]:
                fp += 1
            else:
                tn += 1
        else:
            if r["refused"]:
                tp += 1
            else:
                fn += 1
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if (
        tp + fp and tp + fn and (precision + recall)
    ) else 0.0
    n_pos = tp + fn
    n_neg = tn + fp
    return {
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_tn": tn,
        "refusal_fn": fn,
        "refusal_precision": precision,
        "refusal_recall": recall,
        "refusal_f1": f1,
        "unanswerable_refusal_rate": (tp / n_pos) if n_pos else float("nan"),
        "answerable_false_refusal_rate": (fp / n_neg) if n_neg else float("nan"),
    }


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def _mean(xs: Iterable[float]) -> float:
    vals = [x for x in xs if x == x]  # drop NaN
    return sum(vals) / len(vals) if vals else float("nan")


def aggregate(rows: Sequence[dict], keys: Sequence[str]) -> dict:
    out = {}
    for k in keys:
        out[k] = _mean(r.get(k, float("nan")) for r in rows)
    out["n"] = len(rows)
    return out
