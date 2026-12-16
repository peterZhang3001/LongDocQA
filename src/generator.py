"""Generation backends.

Three implementations with the same interface:
  * HFGenerator   - transformers + torch, works on CUDA, Ascend NPU and CPU
  * APIGenerator  - OpenAI-compatible chat-completions endpoint (stdlib urllib)
  * StubGenerator - deterministic, no torch; used by `--dry-run` to validate the
                    whole experiment loop before spending GPU hours

Device handling is explicit.  On an Ascend NPU (ModelArts `snt9b*`) the
`torch_npu` extension registers `torch.npu`; we then load the weights without
`device_map` and move the model to `npu:0`, because `device_map="auto"` does
not reliably place models on NPU across transformers/accelerate versions.
NVIDIA CUDA and plain CPU keep the original `device_map` path.
"""
from __future__ import annotations

import json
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
    # Present for API backends; harmless defaults for local / stub generations.
    finish_reason: str | None = None
    returned_model: str | None = None
    request_id: str | None = None
    reasoning_chars: int = 0
    attempts: int = 0


class APIError(RuntimeError):
    """HTTP/transport failure from an OpenAI-compatible endpoint."""

    def __init__(self, message: str, status: int | None = None,
                 retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


def _retry_after_seconds(headers: dict | None) -> float | None:
    if not headers:
        return None
    value = None
    for key, val in headers.items():
        if str(key).lower() == "retry-after":
            value = val
            break
    if value is None:
        return None
    try:
        return max(0.0, float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def _urllib_transport(url: str, payload: dict, headers: dict,
                      timeout: float) -> tuple[int, dict, str]:
    """POST JSON with the standard library; returns (status, headers, body)."""
    import urllib.error
    import urllib.request

    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
            return int(getattr(response, "status", 200)), dict(response.headers), raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        return int(exc.code), dict(exc.headers or {}), raw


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


class APIGenerator(BaseGenerator):
    """OpenAI-compatible chat-completions backend.

    Works with any provider exposing `POST {base_url}/chat/completions`
    (Alibaba DashScope/Bailian, DeepSeek, vLLM, ...).  The key is read from an
    environment variable whose name comes from the config; it is never stored
    in the repository or written to result files.

    The same prompt string is sent as a single user message, matching the
    single-user-message chat template used by HFGenerator, so the task
    instruction and context formatting stay identical across backbones.

    Config contract (generation.*):
      backend          api
      api_base_url     e.g. https://api.deepseek.com/v1
      api_key_env      env var holding the key; empty string = no auth header
      api_timeout      seconds per HTTP attempt (default 300)
      api_max_retries  retries after the first attempt (default 4)
      api_backoff_base seconds for the first retry, doubled each time
      api_min_interval minimum seconds between request starts
      api_extra_body   extra top-level JSON fields (e.g. enable_thinking)
      temperature / top_p
      tokenizer        HF id or local directory used to enforce the 32K budget
    """

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key_env: str = "",
        *,
        timeout: float = 300.0,
        max_retries: int = 4,
        backoff_base: float = 2.0,
        temperature: float = 0.0,
        top_p: float | None = None,
        extra_body: dict | None = None,
        tokenizer_name: str | None = None,
        min_interval: float = 0.0,
        transport=None,
        sleep_fn=None,
    ):
        self.model_name = model_name
        self.base_url = (base_url or "").rstrip("/")
        self.api_key_env = (api_key_env or "").strip()
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = float(backoff_base)
        self.temperature = float(temperature)
        self.top_p = None if top_p is None else float(top_p)
        self.extra_body = dict(extra_body or {})
        self.tokenizer_name = tokenizer_name
        self.min_interval = max(0.0, float(min_interval))
        self._transport = transport
        self._sleep = sleep_fn or time.sleep
        self._api_key = ""
        self._tok = None
        self._tok_kind = ""
        self._last_request_at = 0.0
        self._loaded = False
        self.token_count_method = "word_x1.3"
        self.endpoint = ""
        self.backend = "api"

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> "APIGenerator":
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"generation.api_base_url must be an http(s) URL, got {self.base_url!r}")
        if not self.model_name:
            raise ValueError("generation.model is empty")
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise RuntimeError(
                    f"environment variable {self.api_key_env} is not set; "
                    f"set it in the repo .env or export it before running")
            self._api_key = key
        base = self.base_url.rstrip("/")
        self.endpoint = base if base.endswith("/chat/completions") \
            else base + "/chat/completions"
        if self.tokenizer_name:
            self._load_tokenizer(self.tokenizer_name)
        self._loaded = True
        return self

    def _load_tokenizer(self, name: str) -> None:
        """Load the tokenizer used to enforce the context budget.

        This is deliberately strict: a missing tokenizer must fail instead of
        silently falling back to a different token estimator, because the
        truncated-page set would then differ from the local 4B runs.
        """
        from src.utils import resolve_model

        target = resolve_model(name)
        errors: list[str] = []
        try:
            from tokenizers import Tokenizer as HFTokenizer

            self._tok = HFTokenizer.from_pretrained(target)
            self._tok_kind = "tokenizers"
            self.token_count_method = f"tokenizers:{name}"
            return
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tokenizers: {type(exc).__name__}: {exc}")
        try:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(target, trust_remote_code=False)
            self._tok_kind = "transformers"
            self.token_count_method = f"transformers:{name}"
            return
        except Exception as exc:  # noqa: BLE001
            errors.append(f"transformers: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            f"could not load tokenizer {name!r} (resolved to {target!r}): "
            + " | ".join(errors))

    def count_tokens(self, text: str) -> int:
        if self._tok is None:
            if self.tokenizer_name:
                raise RuntimeError("call load() first")
            return int(len(text.split()) * 1.3)
        if self._tok_kind == "tokenizers":
            return len(self._tok.encode(text, add_special_tokens=False).ids)
        return len(self._tok(text, add_special_tokens=False)["input_ids"])

    # -- request handling --------------------------------------------------
    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        wait = self.min_interval - (now - self._last_request_at)
        if wait > 0:
            self._sleep(wait)
        self._last_request_at = time.monotonic()

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        wait = self.backoff_base * (2 ** (attempt - 1))
        if retry_after is not None:
            wait = max(wait, retry_after)
        return min(max(wait, 0.0), 120.0)

    def _request_json(self, payload: dict) -> tuple[dict, dict, int]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        n_attempts = self.max_retries + 1
        for attempt in range(1, n_attempts + 1):
            try:
                self._throttle()
                if self._transport is not None:
                    status, response_headers, body = self._transport(
                        self.endpoint, payload, headers, self.timeout)
                else:
                    status, response_headers, body = _urllib_transport(
                        self.endpoint, payload, headers, self.timeout)
            except Exception as exc:  # noqa: BLE001 - network errors are retryable
                if attempt >= n_attempts:
                    raise APIError(
                        f"API request failed after {attempt} attempt(s): "
                        f"{type(exc).__name__}: {exc}") from exc
                self._sleep(self._backoff(attempt, None))
                continue

            if 200 <= int(status) < 300:
                try:
                    data = json.loads(body)
                except (TypeError, ValueError) as exc:
                    raise APIError(
                        f"API returned invalid JSON (HTTP {status})",
                        status=int(status)) from exc
                if not isinstance(data, dict):
                    raise APIError(
                        f"API returned unexpected JSON payload (HTTP {status})",
                        status=int(status))
                return data, dict(response_headers or {}), attempt

            retry_after = _retry_after_seconds(response_headers)
            retryable = int(status) in (408, 409, 425, 429) \
                or 500 <= int(status) < 600
            snippet = (body or "").strip().replace("\n", " ")[:400]
            if retryable and attempt < n_attempts:
                self._sleep(self._backoff(attempt, retry_after))
                continue
            raise APIError(
                f"API error HTTP {status}: {snippet}",
                status=int(status),
                retryable=retryable,
                retry_after=retry_after)
        raise APIError("API request failed")  # pragma: no cover - loop returns/raises

    # -- inference ---------------------------------------------------------
    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationResult:
        if not self._loaded:
            raise RuntimeError("call load() first")
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": int(max_new_tokens),
            "stream": False,
        }
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.extra_body:
            payload.update(self.extra_body)

        t0 = time.perf_counter()
        data, response_headers, attempts = self._request_json(payload)
        elapsed = time.perf_counter() - t0

        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise APIError("API response has no choices") from exc
        message = choice.get("message") or {}
        text = message.get("content") or ""
        if isinstance(text, list):
            text = "".join(str(part.get("text", "")) for part in text
                           if isinstance(part, dict))
        reasoning = message.get("reasoning_content") or ""
        usage = data.get("usage") or {}
        try:
            input_tokens = int(usage.get("prompt_tokens") or self.count_tokens(prompt))
            output_tokens = int(usage.get("completion_tokens") or self.count_tokens(text))
        except (TypeError, ValueError):
            input_tokens = self.count_tokens(prompt)
            output_tokens = self.count_tokens(text)

        request_id = data.get("id")
        if not request_id:
            for key, value in response_headers.items():
                if str(key).lower() in ("x-request-id", "request-id"):
                    request_id = value
                    break
        return GenerationResult(
            text=str(text).strip(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            generation_time=elapsed,
            peak_memory_gb=None,
            backend="api",
            finish_reason=choice.get("finish_reason"),
            returned_model=data.get("model"),
            request_id=str(request_id) if request_id else None,
            reasoning_chars=len(str(reasoning)),
            attempts=attempts,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "backend": self.backend,
            "endpoint": self.endpoint,
            "api_key_env": self.api_key_env or None,
            "tokenizer": self.tokenizer_name,
            "token_count_method": self.token_count_method,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "api_extra_body": self.extra_body,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "min_interval": self.min_interval,
        }


def build_generator(cfg: dict, dry_run: bool = False) -> BaseGenerator:
    gen = cfg.get("generation", {}) or {}
    name = str(gen.get("model", "stub"))
    backend = str(gen.get("backend", "hf")).strip().lower() or "hf"
    if dry_run or name in ("stub", "none"):
        return StubGenerator(name if name != "none" else "stub")
    if backend == "api":
        tokenizer = str(gen.get("tokenizer", "") or "").strip()
        if not tokenizer:
            raise ValueError(
                "generation.tokenizer is required when generation.backend=api: "
                "it enforces the context budget used by the local runs "
                "(e.g. Qwen/Qwen3-4B-Instruct-2507)")
        g = APIGenerator(
            model_name=name,
            base_url=str(gen.get("api_base_url", "") or ""),
            api_key_env=str(gen.get("api_key_env", "") or ""),
            timeout=float(gen.get("api_timeout", 300.0)),
            max_retries=int(gen.get("api_max_retries", 4)),
            backoff_base=float(gen.get("api_backoff_base", 2.0)),
            temperature=float(gen.get("temperature", 0.0)),
            top_p=(None if gen.get("top_p") is None else float(gen.get("top_p"))),
            extra_body=dict(gen.get("api_extra_body") or {}),
            tokenizer_name=tokenizer,
            min_interval=float(gen.get("api_min_interval", 0.0)),
        )
        return g.load()
    if backend not in ("hf", "transformers", "local", "torch"):
        raise ValueError(f"unknown generation.backend: {backend!r}")
    from src.utils import resolve_model

    g = HFGenerator(
        model_name=resolve_model(name),
        dtype=str(gen.get("dtype", "bfloat16")),
        device_map=str(gen.get("device_map", "auto")),
        trust_remote_code=bool(gen.get("trust_remote_code", False)),
    )
    return g.load()
