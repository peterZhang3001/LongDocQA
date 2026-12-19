"""Prompts shared by *every* method.

Fairness requirement from the course spec: all baselines and the proposed method
must use the same task instruction, the same answer format and the same refusal
string.  Only the context differs.  Do not fork this file per method.
"""
from __future__ import annotations

import re
from typing import Iterable

REFUSAL = "Not answerable"

SYSTEM = (
    "You are a careful question answering assistant working on long documents. "
    "Answer only from the provided context. If the context does not contain the "
    "answer, say so instead of guessing."
)

ANSWER_SPEC = (
    "Instructions:\n"
    "1. Give a short, direct answer (a phrase, number or list). Do not explain.\n"
    f"2. If the context does not contain the answer, output exactly: {REFUSAL}\n"
    "3. After the answer, list the page numbers you actually used as: [Pages: 3, 7]\n"
    "4. Never cite a page that is not in the context.\n"
)

# Variant v2: same task / answer format / refusal string, but removes the
# conservative bias of v1 ("If the context does not contain the answer, say so")
# and makes the page-citation format requirement explicit.  Used only when a
# config sets ``prompt_variant: v2``; all methods share the same variant.
SYSTEM_V2 = (
    "You are a careful question answering assistant working on long documents. "
    "Answer only from the provided context. Search the context carefully before "
    "deciding; only refuse when the information needed is truly absent."
)

ANSWER_SPEC_V2 = (
    "Instructions:\n"
    "1. Give a short, direct answer (a phrase, number or list). Do not explain.\n"
    "2. Most questions have an answer in the context. If the context contains "
    "relevant evidence, give the best short answer it supports instead of refusing.\n"
    f"3. Output exactly '{REFUSAL}' only if the context contains no information "
    "that can answer the question.\n"
    "4. Every answer must end with the page number(s) you used, copied from the "
    "[Page N] markers in the context, in the form [Pages: N] or [Pages: N, M].\n"
    "5. Never cite a page that is not in the context.\n"
)

PROMPT_VARIANTS = {
    "v1": (SYSTEM, ANSWER_SPEC),
    "v2": (SYSTEM_V2, ANSWER_SPEC_V2),
}

CONTEXT_HEADER = "Context (each block is prefixed with its page number):\n"

TEMPLATE = (
    "{system}\n\n"
    "{context_header}"
    "{context}\n\n"
    "Question: {question}\n\n"
    "{answer_spec}"
    "Answer:"
)

_CITE_RE = re.compile(r"\[\s*pages?\s*:?\s*([0-9][0-9,\s\-]*)\]", re.IGNORECASE)
_BARE_PAGES_RE = re.compile(r"\bpages?\s*:?\s*([0-9][0-9,\s\-]*)\b", re.IGNORECASE)
_EMPTY_CITE_RE = re.compile(r"\[\s*pages?\s*:?\s*\]", re.IGNORECASE)


def build_prompt(question: str, context: str, system: str | None = None,
                 answer_spec: str | None = None) -> str:
    return TEMPLATE.format(
        system=SYSTEM if system is None else system,
        context_header=CONTEXT_HEADER,
        context=context,
        question=question.strip(),
        answer_spec=ANSWER_SPEC if answer_spec is None else answer_spec,
    )


def build_prompt_for_cfg(cfg: dict | None, question: str, context: str) -> str:
    """Build the shared prompt using the variant selected in the config.

    ``prompt_variant`` is a top-level config key (default ``v1``).  Keeping this
    lookup in one place guarantees every method sees the same instruction.
    """
    variant = str((cfg or {}).get("prompt_variant", "v1") or "v1")
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown prompt_variant {variant!r}; "
                         f"choose from {sorted(PROMPT_VARIANTS)}")
    system, spec = PROMPT_VARIANTS[variant]
    return build_prompt(question, context, system=system, answer_spec=spec)


def format_context(blocks: Iterable[tuple[int, str]]) -> str:
    """blocks: iterable of (page_number_0based, text).  Pages are shown
    1-based to the model, which is what humans expect; the harness converts
    back before scoring."""
    parts = []
    for page, text in blocks:
        parts.append(f"[Page {page + 1}]\n{text.strip()}")
    return "\n\n".join(parts)


def parse_output(text: str) -> dict:
    """Split the raw model output into answer + cited pages + refusal flag."""
    raw = (text or "").strip()
    body = raw
    if body.lower().startswith("answer:"):
        body = body[len("answer:"):].strip()

    pages: list[int] = []
    for m in _CITE_RE.finditer(body):
        pages.extend(_parse_page_list(m.group(1)))
    if not pages:
        for m in _BARE_PAGES_RE.finditer(body):
            pages.extend(_parse_page_list(m.group(1)))
            if pages:
                break

    answer = _CITE_RE.sub("", body)
    # Models sometimes emit an empty citation marker ("[Pages: ]"); strip it so
    # refusal detection and answer scoring see the bare answer.
    answer = _EMPTY_CITE_RE.sub("", answer)
    answer = _BARE_PAGES_RE.sub("", answer).strip().strip(".")

    refused = answer.strip().lower().rstrip(".") == REFUSAL.lower()
    return {
        "answer": answer,
        "cited_pages_1based": sorted(set(pages)),
        "refused": refused,
        "raw_output": raw,
    }


def _parse_page_list(s: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"[,\s]+", s.strip()):
        if not part:
            continue
        if "-" in part:
            a, _, b = part.partition("-")
            try:
                lo, hi = int(a), int(b)
            except ValueError:
                continue
            if 0 < hi - lo <= 50:
                out.extend(range(lo, hi + 1))
        else:
            try:
                out.append(int(part))
            except ValueError:
                continue
    return [p for p in out if p > 0]
