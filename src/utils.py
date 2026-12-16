"""Small shared helpers: config loading, JSONL IO, seeding, timing."""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

__all__ = [
    "load_config",
    "load_dotenv",
    "load_sample_ids",
    "deep_merge",
    "read_jsonl",
    "write_jsonl",
    "append_jsonl",
    "seed_everything",
    "sha256_short",
    "Timer",
    "resolve_path",
    "resolve_model",
]


def load_dotenv(path: str | Path | None = None, override: bool = False) -> list[str]:
    """Load KEY=VALUE lines from a .env file into os.environ.

    Defaults to `<repo>/.env`; existing environment variables win unless
    `override=True`.  Returns the names (never the values) of the keys that were
    actually set, so callers can log provenance without leaking secrets.
    """
    env_path = Path(path) if path is not None else Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return []
    loaded: list[str] = []
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[len("export "):].strip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if not key or not key[0].isalpha() or not all(
                ch.isalnum() or ch == "_" for ch in key):
            continue
        if value[:1] in ("'", '"') and len(value) >= 2 and value[-1] == value[0]:
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if not value:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def load_sample_ids(path: str | Path) -> list[str]:
    """Load an ordered, duplicate-free list of sample IDs.

    Text files contain one sample ID per line (blank lines and ``#`` comments
    are ignored).  JSON files contain either a list of IDs or an object with a
    ``sample_ids`` list (the format used by data/splits/*longdoc*.json).
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("sample_ids")
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a list or an object with sample_ids")
        ids = [str(x).strip() for x in data]
    else:
        ids = [line.strip() for line in text.splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    if not ids:
        raise ValueError(f"{path}: no sample IDs")
    if any(not x for x in ids):
        raise ValueError(f"{path}: empty sample ID")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate sample IDs")
    return ids


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; values from `override` win."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, _seen: set[str] | None = None) -> dict[str, Any]:
    """Load a YAML config.

    Uses PyYAML when available; otherwise falls back to a small parser that
    understands the subset used by configs/*.yaml (nested maps, scalars,
    inline lists, comments).  The fallback exists so that `--dry-run` works on a
    machine without PyYAML; real runs should install PyYAML.

    A config may set `extends: default.yaml` (relative to its own directory) to
    inherit from another config; nested mappings are merged deeply.
    """
    path = Path(path)
    seen = set(_seen or ())
    resolved = str(path.resolve())
    if resolved in seen:
        raise ValueError(f"circular config extends involving {path}")
    seen.add(resolved)
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        raw = yaml.safe_load(text)
    except ImportError:
        raw = _parse_simple_yaml(text)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"config {path} must be a mapping")
    parent = raw.pop("extends", None)
    if parent:
        base_path = Path(str(parent))
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        raw = deep_merge(load_config(base_path, seen), raw)
    return raw


def _parse_scalar(s: str) -> Any:
    s = s.strip()
    if s in ("", "null", "~", "None"):
        return None
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_parse_scalar(x) for x in inner.split(",")] if inner else []
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        line = raw.split(" #")[0].rstrip()
        indent = len(line) - len(line.lstrip())
        content = line.strip()
        if content.startswith("- "):
            continue  # block lists are not used in our configs
        key, sep, val = content.partition(":")
        if not sep:
            continue
        key = key.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if val.strip() == "":
            node: dict[str, Any] = {}
            parent[key] = node
            stack.append((indent, node))
        else:
            parent[key] = _parse_scalar(val)
    return root


def resolve_path(p: str | Path, base: str | Path | None = None) -> Path:
    p = Path(os.path.expanduser(str(p)))
    if not p.is_absolute() and base is not None:
        p = Path(base) / p
    return p


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    # utf-8-sig tolerates a BOM if the file was edited on Windows / by PowerShell.
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_short(obj: Any, n: int = 8) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:n]


def resolve_model(name: str, models_root: Path | None = None) -> str:
    """Prefer a locally downloaded copy under models/<basename>.

    ModelArts instances usually cannot reach HuggingFace directly, so weights are
    fetched once with ModelScope into models/ and referenced by local path.
    """
    if not name or Path(name).exists():
        return name
    root = models_root or (Path(__file__).resolve().parent.parent / "models")
    cand = root / name.rstrip("/").split("/")[-1]
    # Require a real checkpoint marker: an interrupted download leaves an empty
    # directory and resolve_model would otherwise hand transformers a broken path.
    ready = cand.exists() and (cand / "config.json").exists()
    return str(cand) if ready else name


class Timer:
    """Context manager that records wall-clock seconds under `elapsed`."""

    def __init__(self) -> None:
        self.elapsed = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0
