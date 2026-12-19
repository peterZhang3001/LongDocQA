#!/usr/bin/env python
"""Turn the raw datasets into page-aware, filterable, splittable question and
chunk files.

    python scripts/prepare_data.py --dataset mmlong
    python scripts/prepare_data.py --dataset multifieldqa
    python scripts/prepare_data.py --dataset all --limit 5   # smoke run

Requires PyMuPDF (`pip install pymupdf`) for the MMLongBench-Doc branch only.

Outputs
  data/processed/<dataset>/questions.jsonl      one row per question
  data/processed/<dataset>/chunks/<doc>.jsonl   retrieval units, page-local
  data/processed/<dataset>/docs.jsonl           per-document meta
  data/processed/<dataset>/stats.json           filtering + parse statistics
  data/splits/<dataset>_split.json              doc-level dev/test assignment
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import chunk_document, chunk_pages, clean_text  # noqa: E402
from src.metrics import normalize_answer  # noqa: E402

UNANSWERABLE = "Not answerable"
_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


def safe_name(s: str) -> str:
    return _SAFE_RE.sub("_", s)[:120]


def parse_list_field(value) -> list:
    """MMLongBench-Doc stores evidence_pages / evidence_sources as strings
    such as "[0, 3]" and "['Text', 'Table']"."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
        except (ValueError, SyntaxError):
            return [text]
    return [value]


def page_texts(pdf_path: Path, backend: str = "auto") -> list[tuple[int, str]]:
    """Extract (0-based page index, text) pairs.

    Backend order: PyMuPDF (best layout handling) -> pypdf (pure Python, slower
    and weaker on multi-column pages).  Use --pdf-backend to force one.
    """
    if backend in ("auto", "pymupdf"):
        try:
            import fitz  # type: ignore

            pages: list[tuple[int, str]] = []
            with fitz.open(str(pdf_path)) as doc:
                for i, page in enumerate(doc):
                    pages.append((i, page.get_text("text")))
            return pages
        except ImportError:
            if backend == "pymupdf":
                raise RuntimeError("PyMuPDF not installed: pip install pymupdf")

    if backend in ("auto", "pypdf"):
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "No PDF backend available. Install PyMuPDF (`pip install pymupdf`) "
                "or pypdf (`pip install pypdf`)."
            ) from exc
        reader = PdfReader(str(pdf_path))
        return [(i, (page.extract_text() or "")) for i, page in enumerate(reader.pages)]

    raise ValueError(f"unknown pdf backend: {backend}")


# --------------------------------------------------------------------------
# MMLongBench-Doc
# --------------------------------------------------------------------------
def find_docs_dir(root: Path) -> Path:
    """Locate the PDF directory.

    GitHub layout:  <root>/data/documents/*.pdf
    HF mirror    :  <root>/documents/*.pdf
    """
    for cand in (root / "data" / "documents", root / "documents", root):
        if cand.is_dir() and next(cand.glob("*.pdf"), None) is not None:
            return cand
    return root / "data" / "documents"


def find_samples_json(root: Path) -> Path:
    for cand in (root / "data" / "samples.json", root / "samples.json"):
        if cand.exists():
            return cand
    return root / "data" / "samples.json"


def build_mmlong(raw: Path, out: Path, args) -> dict:
    samples_path = find_samples_json(raw)
    docs_dir = find_docs_dir(raw)
    if not samples_path.exists():
        raise FileNotFoundError(f"{samples_path} not found; run download_data.py first")

    samples = json.loads(samples_path.read_text(encoding="utf-8-sig"))
    log(f"loaded {len(samples)} raw questions")

    stats = Counter()
    page_base_votes = Counter()
    kept_questions: list[dict] = []
    doc_meta: dict[str, dict] = {}
    doc_page_chars: dict[str, dict[int, int]] = {}
    chunk_store: dict[str, list[dict]] = {}
    parse_failures: list[str] = []
    answer_in_evidence_hits = 0
    answer_in_evidence_total = 0

    doc_ids = []
    for s in samples:
        did = s.get("doc_id")
        if did and did not in doc_ids:
            doc_ids.append(did)

    if args.limit:
        doc_ids = doc_ids[: args.limit]
        log(f"--limit {args.limit}: restricted to {len(doc_ids)} documents")

    for did in doc_ids:
        pdf = docs_dir / (did if str(did).lower().endswith(".pdf") else f"{did}.pdf")
        if not pdf.exists():
            parse_failures.append(did)
            stats["missing_pdf"] += 1
            continue
        try:
            pages = page_texts(pdf, backend=getattr(args, "pdf_backend", "auto"))
        except Exception as exc:  # noqa: BLE001
            parse_failures.append(did)
            stats["pdf_parse_failed"] += 1
            log(f"parse failed {did}: {exc}")
            continue

        empty_pages = sum(1 for _, t in pages if not t.strip())
        n_pages = len(pages)
        page_chars = {i: len(t.strip()) for i, t in pages}
        chunks = chunk_pages(did, pages, args.chunk_words, args.overlap_words)
        chunk_store[did] = [c.to_dict() for c in chunks]
        words = sum(len(clean_text(t).split()) for _, t in pages)
        doc_meta[did] = {
            "doc_id": did,
            "n_pages": n_pages,
            "n_empty_pages": empty_pages,
            "empty_page_ratio": round(empty_pages / n_pages, 3) if n_pages else None,
            "mean_chars_per_page": round(sum(page_chars.values()) / n_pages, 1) if n_pages else None,
            "n_words": words,
            "n_chunks": len(chunks),
            "word_to_chunk_ratio": round(words / len(chunks), 1) if chunks else None,
            "doc_type": next((s.get("doc_type") for s in samples if s.get("doc_id") == did), None),
        }
        doc_page_chars[did] = page_chars
        stats["docs_parsed"] += 1
        stats["empty_pages"] += empty_pages
        stats["words"] += words

        # ---- page-base detection: evidence_pages must be 0-based ----
        idxs = [i for i, s in enumerate(samples) if s.get("doc_id") == did]
        for j in idxs:
            for p in parse_list_field(samples[j].get("evidence_pages")):
                try:
                    p = int(p)
                except (TypeError, ValueError):
                    continue
                if p >= n_pages:
                    page_base_votes["one_based"] += 1
                else:
                    page_base_votes["zero_based"] += 1

    # Decide the page base once for the whole dataset, not per document.
    offset = 1 if page_base_votes["one_based"] > page_base_votes["zero_based"] else 0
    stats["page_offset_applied"] = offset
    if page_base_votes["one_based"] and page_base_votes["zero_based"]:
        log(f"WARNING: ambiguous page base votes {dict(page_base_votes)}; using offset={offset}")

    # ---- question-level annotation ----
    # Design decision D-011: keep *every* answerable question instead of
    # hard-filtering on evidence modality.  Each question is tagged with
    # `modality` and `parse_ok` so that the main table can use all 859
    # answerable questions while the headline claims can be restricted to the
    # subset our text-only pipeline can actually see.
    MODALITY = {
        "pure-text (plain-text)": "text",
        "generalized-text (layout)": "layout",
        "table": "table",
        "chart": "chart",
        "figure": "figure",
    }
    allowed = {t.strip().lower() for t in args.text_sources.split("|") if t.strip()}

    for idx, s in enumerate(samples):
        did = s.get("doc_id")
        if did not in doc_meta:
            continue
        ev_pages = [int(p) - offset for p in parse_list_field(s.get("evidence_pages"))]
        ev_src = [str(x).strip().lower() for x in parse_list_field(s.get("evidence_sources"))]
        answer = s.get("answer")
        is_answerable = str(answer).strip().lower() != UNANSWERABLE.lower()
        stats["questions_total"] += 1
        stats["answerable" if is_answerable else "unanswerable"] += 1

        if not is_answerable and not args.keep_unanswerable:
            continue

        ev_set = set(ev_src)
        mods = sorted({MODALITY.get(x, "other") for x in ev_set})
        modality = mods[0] if len(mods) == 1 else ("mixed" if mods else "unknown")
        if ev_set == {"pure-text (plain-text)"}:
            subset = "purist"
        elif ev_set & allowed:
            subset = "text_involved"
        elif is_answerable:
            subset = "visual"
        else:
            subset = "unanswerable"

        # ---- objective pipeline-visibility signal: how many characters did
        # text extraction actually recover on each evidence page?  Unlike
        # "does the gold answer appear verbatim" (which also fails on
        # paraphrased answers and List answers), this only measures whether the
        # text-only pipeline can see the page at all. ----
        ev_page_chars = [doc_page_chars.get(did, {}).get(p, 0) for p in ev_pages]
        evidence_extractable = (
            all(c >= args.min_page_chars for c in ev_page_chars) if ev_pages else None
        )
        if evidence_extractable is not None:
            stats[f"extractable_{str(evidence_extractable).lower()}"] += 1
            stats[f"extractable_{str(evidence_extractable).lower()}_modality_{modality}"] += 1

        # ---- diagnostic: is the gold answer verbatim on the evidence pages? ----
        # Noisy (paraphrase / list answers / figures), so NOT used for filtering.
        parse_ok = None
        if is_answerable and ev_pages:
            gold = normalize_answer(str(answer))
            probe = " ".join(gold.split()[:8])
            page_text = " ".join(
                c["text"] for c in chunk_store.get(did, []) if c["page"] in set(ev_pages)
            )
            parse_ok = bool(probe) and probe in normalize_answer(page_text)
            answer_in_evidence_total += 1
            if parse_ok:
                answer_in_evidence_hits += 1
            else:
                stats["answer_not_found_on_evidence_page"] += 1
            stats["verbatim_ok" if parse_ok else "verbatim_fail"] += 1

        stats[f"modality_{modality}"] += 1
        stats[f"subset_{subset}"] += 1
        if parse_ok is not None:
            key = "ok" if parse_ok else "fail"
            stats[f"parse_{key}"] += 1
            stats[f"parse_{key}_modality_{modality}"] += 1

        kept_questions.append({
            "sample_id": f"mmlong:{did}:{idx}",
            "dataset": "mmlong",
            "doc_id": did,
            "doc_type": s.get("doc_type"),
            "question": s.get("question"),
            "reference_answer": answer,
            "answer_format": s.get("answer_format"),
            "evidence_pages": ev_pages,
            "evidence_sources": ev_src,
            "is_answerable": is_answerable,
            "n_evidence_pages": len(ev_pages),
            "cross_page": len(ev_pages) > 1,
            "modality": modality,
            "subset": subset,
            "evidence_page_chars": ev_page_chars,
            "evidence_extractable": evidence_extractable,
            "answer_verbatim_on_page": parse_ok,
            "parse_ok": evidence_extractable,
            "split": None,
        })

    # ---- doc-level split, stratified by doc_type ----
    by_type: dict[str, list[str]] = defaultdict(list)
    for did, meta in doc_meta.items():
        by_type[str(meta.get("doc_type"))].append(did)
    rng = random.Random(args.seed)
    dev_docs: set[str] = set()
    for _, ids in sorted(by_type.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_dev = max(1, math.ceil(len(ids) * args.dev_ratio)) if len(ids) > 1 else 0
        dev_docs.update(ids[:n_dev])
    for q in kept_questions:
        q["split"] = "dev" if q["doc_id"] in dev_docs else "test"

    stats["kept"] = len(kept_questions)
    stats["kept_dev"] = sum(1 for q in kept_questions if q["split"] == "dev")
    stats["kept_test"] = sum(1 for q in kept_questions if q["split"] == "test")
    stats["answer_in_evidence_rate"] = (
        round(answer_in_evidence_hits / answer_in_evidence_total, 3)
        if answer_in_evidence_total else None
    )
    n_ok = stats.get("extractable_true", 0)
    n_fail = stats.get("extractable_false", 0)
    stats["extractable_rate"] = round(n_ok / (n_ok + n_fail), 3) if (n_ok + n_fail) else None
    stats["parse_failures"] = parse_failures
    stats["n_docs_total"] = len(doc_ids)
    stats["n_docs_used"] = len(doc_meta)
    stats["avg_pages_per_doc"] = round(
        sum(m["n_pages"] for m in doc_meta.values()) / len(doc_meta), 1
    ) if doc_meta else None

    _write_outputs(out, kept_questions, chunk_store, doc_meta, stats,
                   {"dev_docs": sorted(dev_docs), "seed": args.seed,
                    "dev_ratio": args.dev_ratio, "unit": "doc_id"})
    return dict(stats)


# --------------------------------------------------------------------------
# MultiFieldQA-en
# --------------------------------------------------------------------------
def build_multifieldqa(raw: Path, out: Path, args) -> dict:
    path = raw / "LongBench" / "multifieldqa_en.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run download_data.py first")
    rows = [json.loads(line) for line in
            path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    log(f"loaded {len(rows)} samples")

    stats = Counter()
    questions, chunk_store, doc_meta = [], {}, {}
    for i, r in enumerate(rows):
        did = f"mfqa_{r.get('_id', i)}"
        context = r.get("context") or ""
        chunks = chunk_document(did, context, args.chunk_words, args.overlap_words)
        chunk_store[did] = [c.to_dict() for c in chunks]
        doc_meta[did] = {
            "doc_id": did,
            "n_pages": len(chunks),
            "n_words": len(context.split()),
            "n_chunks": len(chunks),
            "doc_type": r.get("dataset"),
        }
        answers = r.get("answers") or []
        questions.append({
            "sample_id": f"mfqa:{r.get('_id', i)}",
            "dataset": "multifieldqa",
            "doc_id": did,
            "doc_type": r.get("dataset"),
            "question": r.get("input"),
            "reference_answer": answers[0] if answers else "",
            "reference_answers": answers,
            "answer_format": "Str",
            "evidence_pages": [],
            "evidence_sources": [],
            "is_answerable": True,
            "n_evidence_pages": 0,
            "cross_page": False,
            "split": None,
        })
        stats["words"] += len(context.split())

    rng = random.Random(args.seed)
    order = list(range(len(questions)))
    rng.shuffle(order)
    n_dev = max(1, math.ceil(len(questions) * args.dev_ratio))
    for pos, qi in enumerate(order):
        questions[qi]["split"] = "dev" if pos < n_dev else "test"

    stats["kept"] = len(questions)
    stats["kept_dev"] = sum(1 for q in questions if q["split"] == "dev")
    stats["kept_test"] = sum(1 for q in questions if q["split"] == "test")
    stats["n_docs_used"] = len(doc_meta)
    stats["avg_words_per_doc"] = round(stats["words"] / max(1, len(doc_meta)), 1)

    _write_outputs(out, questions, chunk_store, doc_meta, stats,
                   {"seed": args.seed, "dev_ratio": args.dev_ratio, "unit": "sample"})
    return dict(stats)


# --------------------------------------------------------------------------
# LongBench NarrativeQA (single-document long story/script QA, token F1)
# --------------------------------------------------------------------------
def build_narrativeqa(raw: Path, out: Path, args) -> dict:
    path = raw / "LongBench" / "narrativeqa.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run download_data.py first")
    rows = [json.loads(line) for line in
            path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    log(f"loaded {len(rows)} samples")

    stats = Counter()
    questions, chunk_store, doc_meta = [], {}, {}
    for i, r in enumerate(rows):
        did = f"nqa_{r.get('_id', i)}"
        context = r.get("context") or ""
        chunks = chunk_document(did, context, args.chunk_words, args.overlap_words)
        chunk_store[did] = [c.to_dict() for c in chunks]
        doc_meta[did] = {
            "doc_id": did,
            "n_pages": len(chunks),
            "n_words": len(context.split()),
            "n_chunks": len(chunks),
            "doc_type": r.get("dataset"),
        }
        answers = [str(a) for a in (r.get("answers") or []) if str(a).strip()]
        questions.append({
            "sample_id": f"nqa:{r.get('_id', i)}",
            "dataset": "narrativeqa",
            "doc_id": did,
            "doc_type": r.get("dataset"),
            "question": r.get("input"),
            "reference_answer": answers[0] if answers else "",
            "reference_answers": answers,
            "answer_format": "Str",
            "evidence_pages": [],
            "evidence_sources": [],
            "is_answerable": True,
            "n_evidence_pages": 0,
            "cross_page": False,
            "split": None,
        })
        stats["words"] += len(context.split())

    rng = random.Random(args.seed)
    order = list(range(len(questions)))
    rng.shuffle(order)
    n_dev = max(1, math.ceil(len(questions) * args.dev_ratio))
    for pos, qi in enumerate(order):
        questions[qi]["split"] = "dev" if pos < n_dev else "test"

    stats["kept"] = len(questions)
    stats["kept_dev"] = sum(1 for q in questions if q["split"] == "dev")
    stats["kept_test"] = sum(1 for q in questions if q["split"] == "test")
    stats["n_docs_used"] = len(doc_meta)
    stats["avg_words_per_doc"] = round(stats["words"] / max(1, len(doc_meta)), 1)

    _write_outputs(out, questions, chunk_store, doc_meta, stats,
                   {"seed": args.seed, "dev_ratio": args.dev_ratio, "unit": "sample"})
    return dict(stats)


# --------------------------------------------------------------------------
def _write_outputs(out: Path, questions, chunk_store, doc_meta, stats, split_info) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunks").mkdir(exist_ok=True)

    with (out / "questions.jsonl").open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    with (out / "docs.jsonl").open("w", encoding="utf-8") as f:
        for did in sorted(doc_meta):
            f.write(json.dumps(doc_meta[did], ensure_ascii=False) + "\n")

    for did, chunks in chunk_store.items():
        with (out / "chunks" / f"{safe_name(str(did))}.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    split_dir = out.parent.parent / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_info["n_docs"] = len(doc_meta)
    split_info["n_questions"] = len(questions)
    (split_dir / f"{out.name}_split.json").write_text(
        json.dumps(split_info, indent=2), encoding="utf-8")

    (out / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    log(f"questions: {len(questions)}  docs: {len(doc_meta)}")
    log(f"dev/test: {stats.get('kept_dev')}/{stats.get('kept_test')}")
    log(f"written -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["all", "mmlong", "multifieldqa", "narrativeqa"], default="all")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--chunk-words", type=int, default=180)
    ap.add_argument("--overlap-words", type=int, default=30)
    ap.add_argument("--dev-ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-unanswerable", action="store_true", default=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="only process the first N documents (smoke testing)")
    ap.add_argument("--pdf-backend", choices=["auto", "pymupdf", "pypdf"], default="auto")
    ap.add_argument("--text-sources", default="pure-text (plain-text)",
                    help="evidence_sources labels accepted as text, separated by |")
    ap.add_argument("--min-page-chars", type=int, default=50,
                    help="min extracted chars per evidence page to count as text-extractable")
    args = ap.parse_args()

    raw = Path(args.raw).resolve()
    processed = Path(args.processed).resolve()

    reports = {}
    if args.dataset in ("all", "mmlong"):
        if not raw.exists():
            log(f"missing raw dir {raw}")
            return 1
        # accept either <raw>/MMLongBench-Doc or <raw> itself as the dataset root
        nested = raw / "MMLongBench-Doc"
        root = nested if (nested / "data" / "samples.json").exists() or (nested / "samples.json").exists() else raw
        reports["mmlong"] = build_mmlong(root, processed / "mmlong", args)
    if args.dataset in ("all", "multifieldqa"):
        reports["multifieldqa"] = build_multifieldqa(raw, processed / "multifieldqa", args)
    if args.dataset in ("all", "narrativeqa"):
        reports["narrativeqa"] = build_narrativeqa(raw, processed / "narrativeqa", args)

    print("\n=== summary ===")
    print(json.dumps(reports, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
