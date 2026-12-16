#!/usr/bin/env python
"""Summarize a results directory: overall, strata, paired bootstrap CIs.

    python scripts/analyze_results.py --dir results_dev
    python scripts/analyze_results.py --dir results_dev --out results_dev/analysis.md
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

META_COLS = ["modality", "evidence_extractable", "is_answerable"]


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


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
    """One run per method: the run with the most ok records (ties -> keep all)."""
    ok = df[df["status"] == "ok"]
    counts = (ok.groupby(["method", "run_id"]).size().reset_index(name="n")
                .sort_values(["method", "n"], ascending=[True, False]))
    best = counts.groupby("method").head(1)
    keep = set(zip(best["method"], best["run_id"]))
    chosen = df[[(m, r) in keep for m, r in zip(df["method"], df["run_id"])]].copy()
    return chosen


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    score_col = "score_answer" if "score_answer" in df.columns else "score_f1"
    ok = df[df["status"] == "ok"]
    t = pd.DataFrame({"n": df.groupby("method").size(),
                      "ok": ok.groupby("method").size()}).astype(int)
    t["errors"] = t["n"] - t["ok"]
    t["tokens"] = ok.groupby("method")["input_tokens"].mean().round(1)
    t["gen_s"] = ok.groupby("method")["generation_time"].mean().round(3)
    t["retrieval_s"] = ok.groupby("method")["retrieval_time"].mean().round(3)
    t["score"] = _num(ok.groupby("method")[score_col].mean()).round(3)
    t["trunc_rate"] = ok.groupby("method")["truncated"].mean().round(3)
    if "page_recall" in ok.columns:
        t["page_recall"] = _num(ok.groupby("method")["page_recall"].mean()).round(3)
    if "all_evidence_hit" in ok.columns:
        t["all_hit"] = _num(ok.groupby("method")["all_evidence_hit"].mean()).round(3)
    t["cite_rate"] = ok.groupby("method")["cited_pages"].apply(
        lambda s: s.apply(lambda v: isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0).mean()
    ).round(3)
    t["peak_gb"] = _num(ok.groupby("method")["peak_device_memory"].mean()).round(2)
    # keep method order
    order = [m for m in ["direct", "bm25", "dense", "hybrid", "rerank",
                         "iterretgen", "ircot"] if m in t.index]
    order += [m for m in t.index if m not in order]
    return t.loc[order]


def md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    lines = [head, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(
            f"{v:.3f}" if isinstance(v, float) and not np.isnan(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="results directory, e.g. results_dev")
    ap.add_argument("--extra-dir", action="append", default=[],
                    help="additional results directory (e.g. strong-baseline runs)")
    ap.add_argument("--dataset", default="mmlong")
    ap.add_argument("--out", default="", help="optional markdown output path")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--pair-reference", default="direct",
                    help="method used as the paired-bootstrap reference")
    ap.add_argument("--sample-file", default="",
                    help="restrict the analysis to these sample IDs")
    args = ap.parse_args()

    out_dirs = []
    for d in [args.dir, *args.extra_dir]:
        p = Path(d)
        if not p.is_absolute():
            p = ROOT / p
        out_dirs.append(p)
    files = []
    for out_dir in out_dirs:
        files.extend(sorted(out_dir.glob(f"{args.dataset}_*/predictions.jsonl")))
    if not files:
        print(f"no {args.dataset}_*/predictions.jsonl under {out_dirs}")
        return 1

    rows = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    rows["dry_run"] = rows["dry_run"].fillna(False).astype(bool)
    rows = rows[~rows["dry_run"]].copy()
    if "cited_pages" in rows.columns:
        rows["cited_pages"] = rows["cited_pages"].apply(
            lambda v: v if isinstance(v, list) else [])

    rows = pick_runs(rows)
    if args.sample_file:
        sample_path = Path(args.sample_file)
        if not sample_path.is_absolute():
            sample_path = ROOT / sample_path
        ids = set(load_sample_ids(sample_path))
        rows = rows[rows["sample_id"].astype(str).isin(ids)].copy()

    qpath = ROOT / "data" / "processed" / args.dataset / "questions.jsonl"
    if qpath.exists():
        qs = pd.DataFrame([json.loads(l) for l in open(qpath, encoding="utf-8")])
        # is_answerable is already in every prediction record; only merge the
        # metadata columns that are missing (modality / evidence_extractable ...)
        cols = [c for c in META_COLS if c in qs.columns and c not in rows.columns]
        if cols and "sample_id" in qs.columns:
            rows = rows.merge(qs.set_index("sample_id")[cols],
                              left_on="sample_id", right_index=True, how="left")

    lines = []
    lines.append(f"results dirs: {[str(d) for d in out_dirs]}")
    lines.append("selected runs:")
    for (m, rid), g in rows.groupby(["method", "run_id"]):
        lines.append(f"  {m:7s} {rid}  rows={len(g)}")

    lines.append("\n## Overall\n")
    overall = summary_table(rows)
    lines.append(md_table(overall))

    if "evidence_extractable" in rows.columns:
        sub = rows[rows["evidence_extractable"] == True]  # noqa: E712
        lines.append(f"\n## evidence_extractable=True (n={len(sub)} ok rows)\n")
        lines.append(md_table(summary_table(sub)) if len(sub) else "(none)")

    if "truncated" in rows.columns:
        sub = rows[(rows["truncated"] == False) & (rows["status"] == "ok")]  # noqa: E712
        lines.append(f"\n## trunc=False subset (n={len(sub)} ok rows)\n")
        lines.append(md_table(summary_table(sub)) if len(sub) else "(none)")

    if "modality" in rows.columns:
        ok = rows[rows["status"] == "ok"]
        piv = ok.pivot_table(index="modality", columns="method",
                             values="score_answer" if "score_answer" in ok else "score_f1",
                             aggfunc="mean").round(3)
        cnt = ok.groupby("modality").size().rename("n")
        lines.append("\n## score by modality\n")
        lines.append(md_table(piv.join(cnt)))

    if "is_answerable" in rows.columns:
        ok = rows[rows["status"] == "ok"]
        score_col = "score_answer" if "score_answer" in ok else "score_f1"
        piv = ok.pivot_table(index="is_answerable", columns="method",
                             values=score_col, aggfunc="mean").round(3)
        cnt = ok.groupby("is_answerable").size().rename("n")
        lines.append("\n## score by is_answerable\n")
        lines.append(md_table(piv.join(cnt)))

    if "refused" in rows.columns and "is_answerable" in rows.columns:
        ok2 = rows[rows["status"] == "ok"].copy()
        ok2["refused"] = ok2["refused"].fillna(False).astype(bool)
        ref = ok2.pivot_table(index="method", columns="is_answerable",
                              values="refused", aggfunc="mean").round(3)
        ref.columns = [f"refused(ans={c})" for c in ref.columns]
        lines.append("\n## refusal rate by is_answerable\n")
        lines.append(md_table(ref))

    # paired bootstrap
    ok = rows[rows["status"] == "ok"]
    score_col = "score_answer" if "score_answer" in ok else "score_f1"
    piv = ok.pivot_table(index="sample_id", columns="method", values=score_col)
    lines.append(f"\n## paired bootstrap (paired n={len(piv)})\n")
    for m in piv.columns:
        x = _num(piv[m]).values
        lo, hi = bootstrap_ci(x, B=args.bootstrap)
        lines.append(f"- {m:7s} mean={x[~np.isnan(x)].mean():.3f}  95%CI=({lo:.3f}, {hi:.3f})")
    ref = args.pair_reference
    if ref not in piv.columns:
        ref = "direct" if "direct" in piv.columns else piv.columns[0]
    for m in piv.columns:
        if m == ref:
            continue
        diff = _num(piv[ref] - piv[m]).dropna().values
        lo, hi = bootstrap_ci(diff, B=args.bootstrap)
        lines.append(f"- {ref} - {m:7s}: {diff.mean():+.3f}  95%CI=({lo:+.3f}, {hi:+.3f})")

    def paired_block(df: pd.DataFrame, title: str) -> None:
        if df.empty:
            lines.append(f"\n## {title}: empty\n")
            return
        p2 = df.pivot_table(index="sample_id", columns="method", values=score_col)
        lines.append(f"\n## {title} (paired n={len(p2)})\n")
        for m in p2.columns:
            x = _num(p2[m]).values
            lo, hi = bootstrap_ci(x, B=args.bootstrap)
            lines.append(f"- {m:7s} mean={x[~np.isnan(x)].mean():.3f}  95%CI=({lo:.3f}, {hi:.3f})")
        if ref in p2.columns:
            for m in p2.columns:
                if m == ref:
                    continue
                diff = _num(p2[ref] - p2[m]).dropna().values
                lo, hi = bootstrap_ci(diff, B=args.bootstrap)
                lines.append(f"- {ref} - {m:7s}: {diff.mean():+.3f}  95%CI=({lo:+.3f}, {hi:+.3f})")

    if "evidence_extractable" in rows.columns:
        paired_block(ok[ok["evidence_extractable"] == True], "paired: evidence_extractable=True")  # noqa: E712
    if "is_answerable" in rows.columns:
        paired_block(ok[ok["is_answerable"] == True], "paired: is_answerable=True")  # noqa: E712
    if "truncated" in rows.columns:
        ids_nt = set(ok[(ok["method"] == "direct") & (ok["truncated"] == False)]["sample_id"])  # noqa: E712
        ids_tr = set(ok[(ok["method"] == "direct") & (ok["truncated"] == True)]["sample_id"])   # noqa: E712
        paired_block(ok[ok["sample_id"].isin(ids_nt)], "paired: direct not truncated")
        paired_block(ok[ok["sample_id"].isin(ids_tr)], "paired: direct truncated")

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
