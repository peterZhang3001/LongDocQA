#!/usr/bin/env python
"""One-shot connectivity/cost sanity check for an API backbone config.

    $env:DEEPSEEK_API_KEY = "sk-..."   # PowerShell
    python scripts/check_api.py --config configs/api_deepseek.yaml

Sends one short prompt and prints the returned model id, finish reason, token
usage and latency.  The API key itself is never printed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.generator import APIError, build_generator  # noqa: E402
from src.prompts import build_prompt  # noqa: E402
from src.utils import load_config, load_dotenv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/api_deepseek.yaml")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()

    loaded_env = load_dotenv()
    if loaded_env:
        print(f"[check_api] .env loaded env vars: {', '.join(loaded_env)}")
    cfg = load_config(ROOT / args.config)
    prompt = args.prompt or build_prompt(
        "What is the capital of France?",
        "[Page 1]\nParis is the capital of France and its largest city.",
    )
    try:
        generator = build_generator(cfg)
    except Exception as exc:  # noqa: BLE001 - surface config/key/tokenizer issues
        print(f"[check_api] generator setup failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2

    print(json.dumps(generator.describe(), indent=2, ensure_ascii=False))
    t0 = time.perf_counter()
    try:
        result = generator.generate(prompt, max_new_tokens=args.max_new_tokens)
    except APIError as exc:
        print(f"[check_api] request failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 3
    print(json.dumps({
        "text": result.text,
        "finish_reason": result.finish_reason,
        "returned_model": result.returned_model,
        "request_id": result.request_id,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "generation_time": round(result.generation_time, 3),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "attempts": result.attempts,
        "reasoning_chars": result.reasoning_chars,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
