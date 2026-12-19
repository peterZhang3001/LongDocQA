"""Strong active-retrieval baselines adapted from FlashRAG.

The concrete algorithms follow FlashRAG's IterativePipeline:
  1. retrieve with the question,
  2. generate an intermediate answer,
  3. retrieve again with question + intermediate answer,
  4. generate the final answer with the **same** common answer prompt.

Only the intermediate query is active.  The final prompt, page citation
format, 32K budget and scorer stay identical to the other baselines.
"""
from __future__ import annotations

import time
from typing import Any

from src.generator import GenerationResult
from src.methods.pipeline import ContextBundle, build_context, fit_ranked
from src.prompts import build_prompt_for_cfg, parse_output
from src.retrievers.hybrid import rrf_fuse


def _max_new_tokens(cfg: dict) -> int:
    return int((cfg.get("generation", {}) or {}).get("max_new_tokens", 128))


def aggregate_generations(results: list[GenerationResult]) -> GenerationResult:
    """Keep the final text but report summed cost/latency of all calls."""
    if not results:
        raise ValueError("no generation results")
    last = results[-1]
    peaks = [r.peak_memory_gb for r in results if r.peak_memory_gb is not None]
    return GenerationResult(
        text=last.text,
        input_tokens=sum(r.input_tokens for r in results),
        output_tokens=sum(r.output_tokens for r in results),
        generation_time=round(sum(r.generation_time for r in results), 6),
        peak_memory_gb=max(peaks) if peaks else None,
        backend=last.backend,
        finish_reason=last.finish_reason,
        returned_model=last.returned_model,
        request_id=last.request_id,
        reasoning_chars=sum(r.reasoning_chars for r in results),
        attempts=sum(r.attempts for r in results),
    )


def run_iterretgen(
    sample: dict,
    chunks: list[dict],
    kit,
    count,
    cfg: dict,
    generator,
) -> dict[str, Any]:
    """Iter-RetGen: answer-augmented retrieval, then a final answer.

    ``rounds=2`` means one initial retrieve/generate plus one
    answer-augmented retrieve/generate.  The final answer is generated with
    the original question and the original common prompt.
    """
    r = cfg.get("retrieval", {}) or {}
    ir = r.get("iterretgen", {}) or {}
    rounds = max(1, int(ir.get("rounds", 2)))
    first_stage = str(ir.get("first_stage", "hybrid"))
    question = str(sample["question"])
    query = question
    results: list[GenerationResult] = []
    intermediate: list[dict] = []
    retrieval_time = 0.0
    bundle: ContextBundle | None = None

    for round_idx in range(rounds):
        t0 = time.perf_counter()
        bundle = build_context(
            first_stage, sample, chunks, kit, count, cfg, query=query)
        retrieval_time += time.perf_counter() - t0
        prompt = build_prompt_for_cfg(cfg, question, bundle.context)
        res = generator.generate(prompt, max_new_tokens=_max_new_tokens(cfg))
        results.append(res)
        parsed = parse_output(res.text)
        if round_idx < rounds - 1:
            intermediate.append({
                "round": round_idx,
                "query": query,
                "answer": parsed["answer"],
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "generation_time": round(res.generation_time, 6),
                "retrieved_chunk_ids": list(bundle.retrieved_chunk_ids),
                "retrieved_pages": list(bundle.retrieved_pages),
            })
            query = f"{question} {parsed['answer']}".strip()
            intermediate[-1]["next_query"] = query

    assert bundle is not None
    bundle.router_decision = "iterretgen"
    return {
        "bundle": bundle,
        "generation": aggregate_generations(results),
        "intermediate": intermediate,
        "retrieval_time": round(retrieval_time, 6),
    }


IRCOT_THOUGHT_INSTRUCTION = (
    "You are solving a question over long documents with iterative retrieval. "
    "Using the evidence and previous reasoning steps, write ONE short reasoning "
    "step (one sentence) about what is needed next. Do not give the final answer "
    "unless the evidence is sufficient; if it is, start the thought with "
    "'So the answer is:' followed by a short answer. Do not include page citations "
    "in the thought."
)


def build_ircot_thought_prompt(question: str, context: str,
                                thoughts: list[str]) -> str:
    previous = "\n".join(
        f"Thought {i + 1}: {t}" for i, t in enumerate(thoughts)) or "(none)"
    return (
        f"{IRCOT_THOUGHT_INSTRUCTION}\n\n"
        f"Question: {question}\n\n"
        f"Evidence so far:\n{context}\n\n"
        f"Previous thoughts:\n{previous}\n\n"
        "Next thought:"
    )


def _fuse_retrieval_bundles(
    bundles: list[ContextBundle],
    chunks: list[dict],
    count,
    cfg: dict,
    max_k: int,
) -> ContextBundle:
    by_id = {c["chunk_id"]: c for c in chunks}
    rankings = {
        f"step{i}": list(b.retrieved_chunk_ids) for i, b in enumerate(bundles)
    }
    fused = rrf_fuse(rankings, c=int((cfg.get("retrieval", {}) or {}).get(
        "rrf_c", 60)))
    pairs = [(by_id[cid], score) for cid, score in fused if cid in by_id]
    budget = int((cfg.get("generation", {}) or {}).get(
        "max_context_tokens", 8192))
    return fit_ranked(pairs, count, budget, max_k)


def run_ircot(
    sample: dict,
    chunks: list[dict],
    kit,
    count,
    cfg: dict,
    generator,
) -> dict[str, Any]:
    """IRCoT-style loop: thought -> retrieval -> thought -> final answer.

    FlashRAG's IRCOTPipeline generates reasoning thoughts and uses them as
    retrieval queries; the original method's final answer lives inside the last
    thought.  This project keeps the **same common answer prompt** for the final
    answer (and its page citations), so the only difference from the other
    baselines remains the retrieval process.
    """
    r = cfg.get("retrieval", {}) or {}
    ic = r.get("ircot", {}) or {}
    max_iter = max(1, int(ic.get("max_iter", 2)))
    first_stage = str(ic.get("first_stage", "hybrid"))
    thought_tokens = int(ic.get("thought_max_new_tokens", 64))
    max_k = int(r.get("top_k", 5))
    question = str(sample["question"])

    t0 = time.perf_counter()
    initial = build_context(
        first_stage, sample, chunks, kit, count, cfg, query=question)
    retrieval_time = time.perf_counter() - t0
    bundles = [initial]
    current = initial
    thoughts: list[str] = []
    results: list[GenerationResult] = []
    intermediate: list[dict] = []

    for round_idx in range(max_iter):
        prompt = build_ircot_thought_prompt(question, current.context, thoughts)
        res = generator.generate(prompt, max_new_tokens=thought_tokens)
        results.append(res)
        thought = res.text.strip()
        thoughts.append(thought)
        is_final = "So the answer is:" in thought
        intermediate.append({
            "round": round_idx,
            "thought": thought,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "generation_time": round(res.generation_time, 6),
            "retrieved_chunk_ids": list(current.retrieved_chunk_ids),
            "is_final_thought": is_final,
        })
        if is_final:
            break
        t0 = time.perf_counter()
        new_bundle = build_context(
            first_stage, sample, chunks, kit, count, cfg, query=thought)
        retrieval_time += time.perf_counter() - t0
        bundles.append(new_bundle)
        current = _fuse_retrieval_bundles(
            bundles, chunks, count, cfg, max_k=max_k)

    final_prompt = build_prompt_for_cfg(cfg, question, current.context)
    results.append(generator.generate(
        final_prompt, max_new_tokens=_max_new_tokens(cfg)))
    current.router_decision = "ircot"
    return {
        "bundle": current,
        "generation": aggregate_generations(results),
        "intermediate": intermediate,
        "retrieval_time": round(retrieval_time, 6),
    }
