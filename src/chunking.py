"""Page-aware text chunking.

Design decision D-003: chunks never span two PDF pages.  MMLongBench-Doc
annotates evidence at *page* granularity, so a chunk that straddles pages
would make "retrieved page" ambiguous and inflate evidence-page recall.  The
cost is that very sparse pages produce short chunks; that is acceptable and is
reported in the data statistics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Iterable, Sequence

__all__ = ["Chunk", "clean_text", "chunk_pages", "chunk_document"]

_WS_RE = re.compile(r"[ \t\u00a0]+")
_NL_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Light normalisation that keeps wording intact (no lowercasing).

    Also strips lone surrogates produced by broken PDF font encodings
    (pypdf/PyMuPDF occasionally emit them and json.dumps then fails).
    """
    try:
        text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    # drop hyphenation at line breaks: "infor-\nmation" -> "information"
    text = re.sub(r"-\n(?=[a-z])", "", text)
    return text.strip()


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int          # 0-based page index as stored by the dataset
    text: str
    start_word: int
    end_word: int

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_pages(
    doc_id: str,
    pages: Sequence[tuple[int, str]],
    chunk_words: int = 180,
    overlap_words: int = 30,
    min_words: int = 8,
) -> list[Chunk]:
    """Split a document into page-local word windows.

    pages: sequence of (page_index_0based, raw_text).
    chunk_words: target window size in whitespace words.  180 words is roughly
        250 BGE tokens for English prose (see docs/DECISIONS.md D-004).
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("need 0 <= overlap_words < chunk_words")

    chunks: list[Chunk] = []
    for page, raw in pages:
        text = clean_text(raw)
        if not text:
            continue
        words = text.split()
        if len(words) <= min_words:
            cid = f"{doc_id}:p{page}:c0"
            chunks.append(Chunk(cid, doc_id, page, text, 0, len(words)))
            continue
        step = chunk_words - overlap_words
        start = 0
        idx = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            piece = " ".join(words[start:end])
            cid = f"{doc_id}:p{page}:c{idx}"
            chunks.append(Chunk(cid, doc_id, page, piece, start, end))
            idx += 1
            if end == len(words):
                break
            start += step
    return chunks


def chunk_document(
    doc_id: str,
    text: str,
    chunk_words: int = 180,
    overlap_words: int = 30,
) -> list[Chunk]:
    """Chunk a plain long text (MultiFieldQA-en has no page structure).

    Pages are synthesised every `chunk_words * 4` words so that the chunker and
    the downstream evidence bookkeeping stay identical across datasets.
    """
    text = clean_text(text)
    words = text.split()
    if not words:
        return []
    page_size = max(chunk_words * 4, 1)
    pages = []
    for p, start in enumerate(range(0, len(words), page_size)):
        pages.append((p, " ".join(words[start:start + page_size])))
    return chunk_pages(doc_id, pages, chunk_words, overlap_words)
