#!/usr/bin/env python
"""Compare multiple backbone result directories on the same question subset.

    python scripts/analyze_backbones.py \
        --dirs results_pilot32k results_api_qwen36 results_api_deepseek \
        --labels Qwen3-4B Qwen3.6-27B DeepSeek-chat \
        --dataset mmlong --out results_api_pilot_analysis.md

Each directory is analysed like analyze_results.py: the run with the most ok
records is selected per method.  The first label is the paired-bootstrap
baseline for cross-backbone comparisons.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_sample_ids  # noqa: E402

METHODS = ("direct", "bm25", "dense", "hybrid", "rerank", "iterretgen",
           "ircot")


def bootstrap_ci(x, B: int = 5000, seed: int = 42):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pick_runs(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    counts = (ok.groupby(["method", "run_id"]).size().reset_index(name="n")
              .sort_values(["method", "n"], ascending=[True, False]))
    best = counts.groupby("method").head(1)
    keep = set(zip(best["method"], best["run_id"]))
    return df[[(m, r) in keep for m, r in zip(df["method"], df["run_id"])]].copy()


def load_dir(path: str | Path, dataset: str, label: str) -> pd.DataFrame:
    out_dir = Path(path)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    files = sorted(out_dir.glob(f"{dataset}_*/predictions.jsonl"))
    if not files:
        raise FileNotFoundError(f"no {dataset}_*/predictions.jsonl under {out_dir}")
    rows = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    rows["dry_run"] = rows["dry_run"].fillna(False).astype(bool)
    rows = rows[~rows["dry_run"]].copy()
    rows = pick_runs(rows)
    rows = rows[rows["status"] == "ok"].copy()
    rows["backbone"] = label
    return rows


def md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    lines = [head, sep]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)) and np.isnan(v):
                cells.append("")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summary_table(rows: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    score_col = "score_answer" if "score_answer" in rows.columns else "score_f1"
    rows = rows.copy()
    keys = ["backbone", "method"]
    t = pd.DataFrame({
        "n": rows.groupby(keys).size(),
        "tokens": rows.groupby(keys)["input_tokens"].mean().round(1),
        "gen_s": rows.groupby(keys)["generation_time"].mean().round(3),
        "score": rows.groupby(keys)[score_col].mean().round(3),
        "trunc_rate": rows.groupby(keys)["truncated"].mean().round(3),
    })
    if "refused" in rows.columns:
        rows["refused_b"] = rows["refused"].fillna(False).astype(bool)
        t["refused"] = rows.groupby(keys)["refused_b"].mean().round(3)
    if "cited_pages" in rows.columns:
        rows["cited_b"] = rows["cited_pages"].apply(
            lambda v: isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0)
        t["cite_rate"] = rows.groupby(keys)["cited_b"].mean().round(3)
    if "finish_reason" in rows.columns:
        fr = rows["finish_reason"]
        rows["length_b"] = np.where(
            fr.notna(), fr.eq("length").fillna(False).astype(float), np.nan)
        t["length_rate"] = rows.groupby(keys)["length_b"].mean().round(3)
    methods = [m for m in METHODS if m in set(rows["method"])]
    order = pd.MultiIndex.from_product([labels, methods], names=keys)
    t = t.reindex(order).dropna(how="all")
    t["n"] = t["n"].astype("Int64")
    return t


def coverage_lines(rows: pd.DataFrame, labels: list[str]) -> list[str]:
    lines = ["\n## Sample coverage\n"]
    common: set[str] | None = None
    for label in labels:
        sub = rows[rows["backbone"] == label]
        by_method = sub.groupby("method")["sample_id"].nunique().to_dict()
        ids = set(sub["sample_id"])
        common = ids if common is None else common & ids
        lines.append(f"- {label}: unique sample_ids per method = {by_method}")
    if common is not None:
        lines.append(f"- intersection of sample_ids across backbones: {len(common)}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=[])
    ap.add_argument("--dataset", default="mmlong")
    ap.add_argument("--out", default="")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--sample-file", default="",
                    help="restrict every backbone to these sample IDs")
    ap.add_argument("--min-n", type=int, default=1,
                    help="drop (backbone, method) groups with fewer ok rows than this")
    args = ap.parse_args()
    if not args.labels:
        args.labels = [Path(d).name for d in args.dirs]
    if len(args.labels) != len(args.dirs):
        raise SystemExit("--labels and --dirs must have the same length")

    rows = pd.concat(
        [load_dir(d, args.dataset, label) for d, label in zip(args.dirs, args.labels)],
        ignore_index=True)
    if args.sample_file:
        sample_path = Path(args.sample_file)
        if not sample_path.is_absolute():
            sample_path = ROOT / sample_path
        ids = set(load_sample_ids(sample_path))
        rows = rows[rows["sample_id"].astype(str).isin(ids)].copy()
    dropped: list[str] = []
    if args.min_n > 1:
        sizes = rows.groupby(["backbone", "method"])["sample_id"].transform("size")
        for (label, method), group in rows.groupby(["backbone", "method"]):
            if len(group) < args.min_n:
                dropped.append(f"{label}/{method} (n={len(group)})")
        rows = rows[sizes >= args.min_n].copy()

    qpath = ROOT / "data" / "processed" / args.dataset / "questions.jsonl"
    if qpath.exists():
        qs = pd.DataFrame([json.loads(line) for line in
                           open(qpath, encoding="utf-8") if line.strip()])
        cols = [c for c in ("modality", "evidence_extractable", "is_answerable")
                if c in qs.columns and c not in rows.columns]
        if cols and "sample_id" in qs.columns:
            rows = rows.merge(qs.set_index("sample_id")[cols],
                              left_on="sample_id", right_index=True, how="left")

    score_col = "score_answer" if "score_answer" in rows.columns else "score_f1"
    lines = [f"result dirs: {list(zip(args.labels, args.dirs))}"]
    if args.sample_file:
        lines.append(f"sample-file={args.sample_file} "
                     f"({len(load_sample_ids((ROOT / args.sample_file) if not Path(args.sample_file).is_absolute() else args.sample_file))} IDs)")
    if args.min_n > 1:
        lines.append(f"min-n={args.min_n}; dropped groups: {dropped or 'none'}")
    lines += coverage_lines(rows, args.labels)
    lines.append("\n## Overall by backbone and method\n")
    lines.append(md_table(summary_table(rows, args.labels)))
    lines.append(
        "\nNote: `tokens` are model-specific API/HF usage counts; the 32K context "
        "budget itself is selected with the fixed Qwen3-4B tokenizer (D-014). "
        "`length_rate` is the share of API responses hitting max_new_tokens; "
        "it is blank for local HF runs which did not record finish_reason.")

    lines.append("\n## Within-backbone paired bootstrap (direct - RAG)\n")
    for label in args.labels:
        sub = rows[rows["backbone"] == label]
        piv = sub.pivot_table(index="sample_id", columns="method",
                              values=score_col)
        if "direct" not in piv.columns:
            continue
        lines.append(f"\n### {label}\n")
        for m in piv.columns:
            if m == "direct":
                continue
            diff = (piv["direct"] - piv[m]).dropna().astype(float).values
            lo, hi = bootstrap_ci(diff, B=args.bootstrap)
            lines.append(f"- direct - {m:6s}: {diff.mean():+.3f}  "
                         f"95%CI=({lo:+.3f}, {hi:+.3f})  n={len(diff)}")

    baseline = args.labels[0]
    lines.append(f"\n## Cross-backbone paired bootstrap (backbone - {baseline})\n")
    for m in METHODS:
        sub = rows[rows["method"] == m]
        if baseline not in set(sub["backbone"]):
            continue
        piv = sub.pivot_table(index="sample_id", columns="backbone",
                              values=score_col)
        lines.append(f"\n### {m}\n")
        for label in args.labels[1:]:
            if label not in piv.columns or baseline not in piv.columns:
                continue
            diff = (piv[label] - piv[baseline]).dropna().astype(float).values
            lo, hi = bootstrap_ci(diff, B=args.bootstrap)
            lines.append(f"- {label} - {baseline}: {diff.mean():+.3f}  "
                         f"95%CI=({lo:+.3f}, {hi:+.3f})  n={len(diff)}")

    text = "\n".join(lines)
    print(text)
    if args.out:
        p = Path(args.out)
        if not p.is_absolute():
            p = ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print(f"\nwritten -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
