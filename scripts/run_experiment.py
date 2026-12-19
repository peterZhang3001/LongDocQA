#!/usr/bin/env python
"""Run one or more methods over one split and write resumable JSONL predictions.

    python scripts/run_experiment.py --config configs/smoke_test.yaml --dry-run
    python scripts/run_experiment.py --config configs/default.yaml \
        --dataset mmlong --split dev --methods direct bm25 dense hybrid \
        --limit 20

Every record carries the fields required by the course spec (run_id, sample_id,
dataset, method, model, question, reference_answer, predicted_answer,
retrieved_chunk_ids, retrieved_pages, cited_pages, routing_decision,
input_tokens, output_tokens, retrieval_time, generation_time, total_latency,
peak_device_memory, status, error) plus scoring columns.

Resume: records already present for (run_id, sample_id) are skipped, so an
interrupted run can always be restarted safely.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.generator import build_generator  # noqa: E402
from src.methods.active import run_ircot, run_iterretgen  # noqa: E402
from src.methods.pipeline import RetrieverKit, build_context, load_chunks  # noqa: E402
from src.metrics import all_evidence_hit, answer_f1, answer_score, page_recall  # noqa: E402
from src.prompts import build_prompt_for_cfg, parse_output  # noqa: E402
from src.utils import (load_config, load_dotenv, load_sample_ids, read_jsonl,  # noqa: E402
                       sha256_short)


def log(msg: str) -> None:
    print(f"[run] {msg}", flush=True)


def load_questions(dataset: str, split: str, processed: Path) -> list[dict]:
    path = processed / dataset / "questions.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run prepare_data.py first")
    rows = read_jsonl(path)
    if split != "all":
        rows = [r for r in rows if r.get("split") == split]
    return rows


def chunks_for(dataset: str, doc_id: str, processed: Path, cache: dict) -> list[dict]:
    if doc_id in cache:
        return cache[doc_id]
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(doc_id))[:120]
    path = processed / dataset / "chunks" / f"{safe}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"chunks missing for {doc_id}")
    cache[doc_id] = load_chunks(path)
    return cache[doc_id]


def score_record(dataset: str, sample: dict, parsed: dict, cited_pages_0: list[int]) -> dict:
    pred = parsed["answer"]
    if dataset in ("multifieldqa", "narrativeqa"):
        golds = sample.get("reference_answers") or [sample.get("reference_answer", "")]
        f1 = answer_f1(pred, golds)
        return {"score_f1": round(f1, 4), "score_metric": "token_f1"}
    golds = [str(sample.get("reference_answer", ""))]
    a = answer_score(pred, golds, sample.get("answer_format"))
    gold_pages = sample.get("evidence_pages") or []
    return {
        "score_answer": round(a, 4),
        "score_metric": "anls_intfloat_list",
        "page_recall": None if not gold_pages else round(page_recall(cited_pages_0, gold_pages), 4),
        "all_evidence_hit": None if not gold_pages else all_evidence_hit(cited_pages_0, gold_pages),
    }


def run_one(args, cfg, questions, method: str, run_id: str, out_path: Path,
            generator, kit, processed: Path) -> dict:
    done = set()
    if out_path.exists():
        existing = read_jsonl(out_path)
        ok_rows = [r for r in existing if r.get("status") == "ok"]
        err_rows = [r for r in existing if r.get("status") != "ok"]
        done = {r["sample_id"] for r in ok_rows}
        if err_rows:
            # Retry errors: drop them from the file so a rerun produces exactly
            # one record per sample instead of appending duplicates.
            log(f"retry: {len(err_rows)} errored records will be re-run")
            with out_path.open("w", encoding="utf-8") as wf:
                for r in ok_rows:
                    wf.write(json.dumps(r, ensure_ascii=False) + "\n")
        if done:
            log(f"resume: {len(done)} ok records already present")

    chunk_cache: dict[str, list[dict]] = {}
    n_ok = n_err = n_skip = 0
    t_start = time.perf_counter()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for i, sample in enumerate(questions, 1):
            sid = sample["sample_id"]
            if sid in done:
                n_skip += 1
                continue
            record = {
                "run_id": run_id,
                "sample_id": sid,
                "dataset": args.dataset,
                "method": method,
                "model": (cfg.get("generation", {}) or {}).get("model", "stub"),
                "generation_backend": getattr(generator, "backend", None),
                "split": sample.get("split"),
                "question": sample.get("question"),
                "reference_answer": sample.get("reference_answer"),
                "predicted_answer": None,
                "retrieved_chunk_ids": [],
                "retrieved_pages": [],
                "cited_pages": [],
                "routing_decision": "",
                "input_tokens": 0,
                "output_tokens": 0,
                "retrieval_time": 0.0,
                "generation_time": 0.0,
                "total_latency": 0.0,
                "peak_device_memory": None,
                "truncated": False,
                "truncation_ratio": 0.0,
                "finish_reason": None,
                "returned_model": None,
                "api_request_id": None,
                "api_attempts": 0,
                "reasoning_chars": 0,
                "intermediate_steps": [],
                "dry_run": bool(args.dry_run),
                "status": "ok",
                "error": None,
            }
            t0 = time.perf_counter()
            try:
                chunks = chunks_for(args.dataset, sample["doc_id"], processed, chunk_cache)
                if method == "iterretgen":
                    active = run_iterretgen(
                        sample, chunks, kit, generator.count_tokens, cfg, generator)
                    bundle = active["bundle"]
                    res = active["generation"]
                    intermediate = active["intermediate"]
                    t_retr = active["retrieval_time"]
                elif method == "ircot":
                    active = run_ircot(
                        sample, chunks, kit, generator.count_tokens, cfg, generator)
                    bundle = active["bundle"]
                    res = active["generation"]
                    intermediate = active["intermediate"]
                    t_retr = active["retrieval_time"]
                else:
                    t_r0 = time.perf_counter()
                    bundle = build_context(method, sample, chunks, kit,
                                           generator.count_tokens, cfg)
                    t_retr = time.perf_counter() - t_r0
                    prompt = build_prompt_for_cfg(cfg, sample["question"], bundle.context)
                    res = generator.generate(prompt, max_new_tokens=int(
                        (cfg.get("generation", {}) or {}).get("max_new_tokens", 128)))
                    intermediate = []
                parsed = parse_output(res.text)

                cited_0 = [p - 1 for p in parsed["cited_pages_1based"]]

                record.update({
                    "predicted_answer": parsed["answer"],
                    "raw_output": parsed["raw_output"],
                    "refused": parsed["refused"],
                    "is_answerable": sample.get("is_answerable"),
                    "retrieved_chunk_ids": bundle.retrieved_chunk_ids,
                    "retrieved_pages": bundle.retrieved_pages,
                    "cited_pages": cited_0,
                    "routing_decision": bundle.router_decision,
                    "input_tokens": res.input_tokens,
                    "output_tokens": res.output_tokens,
                    "retrieval_time": round(t_retr, 4),
                    "generation_time": round(res.generation_time, 4),
                    "total_latency": round(time.perf_counter() - t0, 4),
                    "peak_device_memory": res.peak_memory_gb,
                    "truncated": bundle.truncated,
                    "truncation_ratio": bundle.truncation_ratio,
                    "finish_reason": getattr(res, "finish_reason", None),
                    "returned_model": getattr(res, "returned_model", None),
                    "api_request_id": getattr(res, "request_id", None),
                    "api_attempts": int(getattr(res, "attempts", 0) or 0),
                    "reasoning_chars": int(getattr(res, "reasoning_chars", 0) or 0),
                    "intermediate_steps": intermediate,
                })
                record.update(score_record(args.dataset, sample, parsed, cited_0))
                n_ok += 1
            except Exception as exc:  # noqa: BLE001
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["total_latency"] = round(time.perf_counter() - t0, 4)
                n_err += 1
                log(f"ERROR {sid}: {record['error']}")
                if args.debug:
                    traceback.print_exc()
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(questions):
                log(f"{method} {i}/{len(questions)}  ok={n_ok} err={n_err} skip={n_skip}")

    return {
        "run_id": run_id,
        "method": method,
        "n_total": len(questions),
        "n_ok": n_ok,
        "n_error": n_err,
        "n_skipped": n_skip,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "out": str(out_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--dataset", choices=["mmlong", "multifieldqa", "narrativeqa"], default="mmlong")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--methods", nargs="+", default=["direct", "bm25", "dense", "hybrid"])
    ap.add_argument("--limit", type=int, default=0, help="first N questions only")
    ap.add_argument("--only", default="",
                    help="keep only questions whose sample_id/doc_id contains this substring")
    ap.add_argument("--sample-file", default="",
                    help="JSON/text list of sample_ids to run (exact subset, keeps file order)")
    ap.add_argument("--max-context", type=int, default=0,
                    help="override generation.max_context_tokens (for budget probes)")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="override generation.max_new_tokens")
    ap.add_argument("--dry-run", action="store_true", help="stub generator, no model, no GPU")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    loaded_env = load_dotenv()
    if loaded_env:
        log(f".env loaded env vars: {', '.join(loaded_env)}")
    cfg = load_config(ROOT / args.config)
    if args.max_context:
        cfg.setdefault("generation", {})["max_context_tokens"] = int(args.max_context)
    if args.max_new_tokens:
        cfg.setdefault("generation", {})["max_new_tokens"] = int(args.max_new_tokens)
    processed = ROOT / str((cfg.get("paths", {}) or {}).get("processed_dir", "data/processed"))
    out_root = ROOT / args.out_dir

    questions = load_questions(args.dataset, args.split, processed)
    sample_ids = None
    if args.sample_file:
        sample_path = Path(args.sample_file)
        if not sample_path.is_absolute():
            sample_path = ROOT / sample_path
        sample_ids = load_sample_ids(sample_path)
        by_id = {q["sample_id"]: q for q in questions}
        missing = [sid for sid in sample_ids if sid not in by_id]
        if missing:
            log(f"{len(missing)} sample IDs from {args.sample_file} are not in "
                f"{args.dataset}/{args.split}: {missing[:5]}")
            return 1
        questions = [by_id[sid] for sid in sample_ids]
    if args.only:
        questions = [q for q in questions
                     if args.only in str(q.get("sample_id", ""))
                     or args.only in str(q.get("doc_id", ""))]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        log(f"no questions for {args.dataset}/{args.split}")
        return 1

    gen_cfg = cfg.get("generation", {}) or {}
    backend = str(gen_cfg.get("backend", "hf")).strip().lower() or "hf"
    log(f"config={args.config} dataset={args.dataset} split={args.split} n={len(questions)} "
        f"dry_run={args.dry_run} backend={backend} "
        f"max_ctx={gen_cfg.get('max_context_tokens')} "
        f"max_new_tokens={gen_cfg.get('max_new_tokens')}")
    generator = build_generator(cfg, dry_run=args.dry_run)
    log("generator: " + json.dumps(generator.describe(), ensure_ascii=False))
    kit = RetrieverKit(cfg, dry_run=args.dry_run, cache_dir=ROOT / str(
        (cfg.get("paths", {}) or {}).get("cache_dir", "cache")))

    model_name = (cfg.get("generation", {}) or {}).get("model", "stub")
    hash_payload = {
        "model": model_name,
        "top_k": (cfg.get("retrieval", {}) or {}).get("top_k"),
        "rrf_c": (cfg.get("retrieval", {}) or {}).get("rrf_c"),
        "chunk_words": (cfg.get("data", {}) or {}).get("chunk_words"),
        "max_ctx": (cfg.get("generation", {}) or {}).get("max_context_tokens"),
        "max_new_tokens": (cfg.get("generation", {}) or {}).get("max_new_tokens"),
        "trunc": (cfg.get("generation", {}) or {}).get("truncation"),
        # dry-run must never share a run_id with a real run: otherwise resume
        # treats stub records as "already done" and the real model is skipped.
        "dry_run": bool(args.dry_run),
    }
    if sample_ids is not None:
        # A subset experiment must never share a run_id with the full split.
        hash_payload["sample_ids"] = sample_ids
    if backend != "hf":
        # Keep the original hash for the local HF backbone so archived dev
        # results stay reproducible, but give API backbones their own run ids.
        hash_payload.update({
            "backend": backend,
            "api_base_url": gen_cfg.get("api_base_url"),
            "api_extra_body": gen_cfg.get("api_extra_body") or {},
            "temperature": float(gen_cfg.get("temperature", 0.0)),
            "top_p": (None if gen_cfg.get("top_p") is None
                      else float(gen_cfg.get("top_p"))),
            "tokenizer": gen_cfg.get("tokenizer"),
        })
    cfg_hash = sha256_short(hash_payload)

    def method_specific_config(method: str) -> dict | None:
        r = cfg.get("retrieval", {}) or {}
        if method == "rerank":
            rr = r.get("reranker", {}) or {}
            return {
                "algorithm": "rerank",
                "first_stage": "hybrid",
                "reranker": {
                    "model": str(rr.get("model", "BAAI/bge-reranker-base")),
                    "top_n": int(rr.get("top_n", 20)),
                    "max_length": int(rr.get("max_length", 512)),
                    "batch_size": int(rr.get("batch_size", 32)),
                    "device": str(rr.get("device", "cpu")),
                },
            }
        if method == "iterretgen":
            ir = r.get("iterretgen", {}) or {}
            return {
                "algorithm": "iterretgen",
                "first_stage": str(ir.get("first_stage", "hybrid")),
                "rounds": int(ir.get("rounds", 2)),
            }
        if method == "ircot":
            ic = r.get("ircot", {}) or {}
            return {
                "algorithm": "ircot",
                "first_stage": str(ic.get("first_stage", "hybrid")),
                "max_iter": int(ic.get("max_iter", 2)),
                "thought_max_new_tokens": int(
                    ic.get("thought_max_new_tokens", 64)),
            }
        return None

    summaries = []
    run_hashes: dict[str, str] = {}
    for method in args.methods:
        payload = dict(hash_payload)
        extra = method_specific_config(method)
        if extra:
            payload["method_config"] = extra
        method_hash = sha256_short(payload)
        run_hashes[method] = method_hash
        run_id = f"{args.dataset}:{method}:{method_hash}"
        # run_id keeps ':' for readability in records, but Windows forbids it in
        # directory names -> sanitise only the path component.
        out_path = out_root / run_id.replace(":", "_") / "predictions.jsonl"
        summaries.append(run_one(args, cfg, questions, method, run_id, out_path,
                                 generator, kit, processed))

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_file": args.config,
        "config": cfg,
        "config_hash": cfg_hash,
        "run_hashes": run_hashes,
        "methods": args.methods,
        "dataset": args.dataset,
        "split": args.split,
        "limit": args.limit,
        "sample_file": args.sample_file,
        "sample_ids": sample_ids,
        "dry_run": bool(args.dry_run),
        "generator": generator.describe(),
        "summaries": summaries,
    }
    meta_path = out_root / f"meta_{args.dataset}_{args.split}_{cfg_hash}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"meta -> {meta_path}")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    return 0 if all(s["n_error"] == 0 for s in summaries) else 2


if __name__ == "__main__":
    raise SystemExit(main())
