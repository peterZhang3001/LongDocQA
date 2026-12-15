"""Generation backends.

Two implementations with the same interface:
  * HFGenerator   - transformers + torch, works on CUDA, Ascend NPU and CPU
  * StubGenerator - deterministic, no torch; used by `--dry-run` to validate the
                    whole experiment loop before spending GPU hours

Device handling is explicit.  On an Ascend NPU (ModelArts `snt9b*`) the
`torch_npu` extension registers `torch.npu`; we then load the weights without
`device_map` and move the model to `npu:0`, because `device_map="auto"` does
not reliably place models on NPU across transformers/accelerate versions.
NVIDIA CUDA and plain CPU keep the original `device_map` path.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    generation_time: float = 0.0
    peak_memory_gb: float | None = None
    backend: str = "stub"


def ensure_torch_npu() -> None:
    """Make `torch.npu` available when running on an Ascend image."""
    try:
        import torch  # noqa: F401

        if hasattr(torch, "npu"):
            return
        import torch_npu  # noqa: F401
    except Exception:
        pass


def detect_device() -> str:
    """Return 'npu:0', 'cuda:0' or 'cpu' for this process.

    Ascend is checked first: ModelArts snt9b images expose `torch.npu`, and a
    machine with both backends is not expected in this project.
    """
    ensure_torch_npu()
    try:
        import torch
    except ImportError:
        return "cpu"
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu:0"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def _sync_if_needed() -> None:
    """Make timing meaningful on async accelerators."""
    try:
        import torch
    except ImportError:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return
        if hasattr(torch, "npu") and torch.npu.is_available():  # Ascend
            torch.npu.synchronize()
    except Exception:
        pass


def _reset_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.reset_peak_memory_stats()
    except Exception:
        pass


def _peak_memory_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
        if hasattr(torch, "npu") and torch.npu.is_available():
            return round(torch.npu.max_memory_allocated() / 1024 ** 3, 2)
    except Exception:
        pass
    return None


class BaseGenerator:
    model_name: str = "base"
    backend: str = "base"

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationResult:
        raise NotImplementedError

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def describe(self) -> dict[str, Any]:
        return {"model": self.model_name, "backend": self.backend}


class StubGenerator(BaseGenerator):
    """Deterministic stand-in used for plumbing tests.

    It always refuses and cites page 1, so downstream scoring code runs on a
    realistic-but-wrong prediction.  Every record produced in this mode is
    flagged `dry_run: true`.
    """

    def __init__(self, model_name: str = "stub"):
        self.model_name = model_name
        self.backend = "stub"

    def count_tokens(self, text: str) -> int:
        # ~1.3 tokens per whitespace word is a decent English approximation
        return int(len(text.split()) * 1.3)

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationResult:
        t0 = time.perf_counter()
        text = "Not answerable [Pages: 1]"
        return GenerationResult(
            text=text,
            input_tokens=self.count_tokens(prompt),
            output_tokens=self.count_tokens(text),
            generation_time=time.perf_counter() - t0,
            peak_memory_gb=None,
            backend="stub",
        )


class HFGenerator(BaseGenerator):
    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device_map: str | None = "auto",
        trust_remote_code: bool = False,
    ):
        self.model_name = model_name
        self.backend = "hf"
        self.dtype = dtype
        self.device_map = device_map or "auto"
        self.trust_remote_code = trust_remote_code
        self.device = "cpu"
        self._tok = None
        self._model = None

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> "HFGenerator":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = {
            "bfloat16": getattr(torch, "bfloat16", torch.float32),
            "float16": getattr(torch, "float16", torch.float32),
            "float32": torch.float32,
        }.get(self.dtype, torch.float32)

        self._tok = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=self.trust_remote_code)

        device = detect_device()
        self.device = device
        if device.startswith("npu"):
            # device_map="auto" is unreliable on Ascend; load on CPU then move.
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                trust_remote_code=self.trust_remote_code,
            )
            self._model = self._model.to(device)
            self.backend = "hf_npu"
        else:
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch_dtype,
                    device_map=self.device_map,
                    trust_remote_code=self.trust_remote_code,
                )
            except Exception as exc:  # no accelerate, or device_map unsupported
                print(f"[HFGenerator] device_map={self.device_map!r} failed ({exc}); "
                      f"loading then moving to {device}")
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch_dtype,
                    trust_remote_code=self.trust_remote_code,
                )
                self._model = self._model.to(device)
            self.backend = "hf_cuda" if device.startswith("cuda") else "hf"
        self._model.eval()
        return self

    def count_tokens(self, text: str) -> int:
        if self._tok is None:
            raise RuntimeError("call load() first")
        return len(self._tok(text, add_special_tokens=False)["input_ids"])

    # -- inference ---------------------------------------------------------
    def _apply_chat_template(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self._tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationResult:
        import torch

        rendered = self._apply_chat_template(prompt)
        inputs = self._tok(rendered, return_tensors="pt")
        model_device = next(self._model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[-1])

        _reset_peak()
        _sync_if_needed()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id,
            )
        _sync_if_needed()
        gen_time = time.perf_counter() - t0

        new_tokens = out[0][input_tokens:]
        text = self._tok.decode(new_tokens, skip_special_tokens=True)
        return GenerationResult(
            text=text.strip(),
            input_tokens=input_tokens,
            output_tokens=int(len(new_tokens)),
            generation_time=gen_time,
            peak_memory_gb=_peak_memory_gb(),
            backend=self.backend,
        )


def build_generator(cfg: dict, dry_run: bool = False) -> BaseGenerator:
    gen = cfg.get("generation", {}) or {}
    name = str(gen.get("model", "stub"))
    if dry_run or name in ("stub", "none"):
        return StubGenerator(name if name != "none" else "stub")
    from src.utils import resolve_model

    g = HFGenerator(
        model_name=resolve_model(name),
        dtype=str(gen.get("dtype", "bfloat16")),
        device_map=str(gen.get("device_map", "auto")),
        trust_remote_code=bool(gen.get("trust_remote_code", False)),
    )
    return g.load()
