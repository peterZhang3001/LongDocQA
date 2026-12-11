#!/usr/bin/env python
"""Download the two datasets into data/raw/.

This script must run on a machine WITH network access (your laptop or a
ModelArts notebook).  The DSH sandbox has no outbound network, so it cannot be
executed here -- see docs/MODELARTS_RUNBOOK.md.

    python scripts/download_data.py --dataset all
    python scripts/download_data.py --dataset multifieldqa --mirror hfmirror
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

MMLONG_REPO = "https://github.com/mayubo2333/MMLongBench-Doc.git"
LONGBENCH_ZIP = {
    "hf": "https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip",
    "hfmirror": "https://hf-mirror.com/datasets/zai-org/LongBench/resolve/main/data.zip",
    "modelscope": "https://modelscope.cn/datasets/ZhipuAI/LongBench/resolve/master/data.zip",
}
UA = {"User-Agent": "Mozilla/5.0 LongDocQA/0.1"}


def log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None) -> None:
    log(" ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def download_mmlong(raw_dir: Path) -> Path:
    target = raw_dir / "MMLongBench-Doc"
    if target.exists():
        log(f"already present: {target}")
    else:
        run(["git", "clone", "--depth", "1", MMLONG_REPO, str(target)])
    commit = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    (raw_dir / "MMLONG_COMMIT.txt").write_text(commit + "\n", encoding="utf-8")
    log(f"pinned commit: {commit or 'UNKNOWN'}")

    samples = target / "data" / "samples.json"
    docs = target / "data" / "documents"
    if not samples.exists():
        log(f"WARNING: expected {samples}")
    n_pdf = len(list(docs.glob('*.pdf'))) if docs.exists() else 0
    log(f"samples.json: {samples.exists()}   pdfs: {n_pdf}")
    return target


def download_multifieldqa(raw_dir: Path, mirror: str) -> Path:
    out_dir = raw_dir / "LongBench"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "multifieldqa_en.jsonl"
    if jsonl.exists():
        log(f"already present: {jsonl}")
        return jsonl

    url = LONGBENCH_ZIP[mirror]
    zip_path = raw_dir / "longbench_data.zip"
    if not zip_path.exists():
        log(f"GET {url}")
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as f:
            shutil.copyfileobj(resp, f, length=1 << 20)
    log(f"zip size: {zip_path.stat().st_size / 1e6:.1f} MB")

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith("multifieldqa_en.jsonl")]
        if not names:
            raise RuntimeError("multifieldqa_en.jsonl not found inside data.zip")
        with zf.open(names[0]) as src, jsonl.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    log(f"extracted -> {jsonl}")
    return jsonl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["all", "mmlong", "multifieldqa"], default="all")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--mirror", choices=list(LONGBENCH_ZIP), default="hfmirror")
    args = ap.parse_args()

    raw_dir = Path(args.raw).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.dataset in ("all", "mmlong"):
            download_mmlong(raw_dir)
        if args.dataset in ("all", "multifieldqa"):
            download_multifieldqa(raw_dir, args.mirror)
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        log("If this is a network problem, retry with --mirror hfmirror, or "
            "download on your laptop and copy data/raw/ over.")
        return 1
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
