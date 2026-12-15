#!/usr/bin/env bash
# One-shot Phase-2 bootstrap for a Huawei ModelArts notebook (Linux).
# Run from the project root:  bash scripts/bootstrap_modelarts.sh
#
# It never trains anything and never starts a paid service beyond the notebook
# instance you already opened.  Every step is idempotent.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY=${PYTHON:-python}
MIRROR=${PIP_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}
MODEL_ID=${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}
EMBED_ID=${EMBED_ID:-BAAI/bge-small-en-v1.5}
LOG_DIR=logs
mkdir -p "$LOG_DIR"

banner() { printf '\n=== %s ===\n' "$1"; }

banner "0. hardware / python"
$PY -V
( nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null \
  || npu-smi info 2>/dev/null \
  || echo "no GPU/NPU tool found (CPU only)" ) | head -8
free -g 2>/dev/null | head -2 || true
df -h . | tail -1 || true

banner "0b. disk space"
AVAIL_G=$(df -BG --output=avail . 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "$AVAIL_G" ] && [ "$AVAIL_G" -lt 12 ]; then
  echo "WARNING: only ${AVAIL_G} GB free in $(pwd). Qwen3-4B needs ~8 GB, plus bge and outputs."
  echo "Expand the EVS disk in the ModelArts console: Notebook details -> storage -> expand."
fi

banner "1. python environment"
$PY scripts/check_env.py --out "$LOG_DIR/env_check_modelarts.json" || true

banner "2. dependencies"
# On Ascend the image ships torch + torch_npu as a matched pair.  Installing the
# PyPI torch wheel would replace it and break NPU support, so drop that line.
IS_NPU=0
if command -v npu-smi >/dev/null 2>&1 || $PY -c "import torch_npu" >/dev/null 2>&1; then
  IS_NPU=1
fi
if [ "$IS_NPU" = "1" ]; then
  echo "Ascend detected: keep image torch/torch_npu, skip torch from requirements"
  grep -vE '^[[:space:]]*torch([<>=!]|$)' requirements.txt > "$LOG_DIR/requirements_no_torch.txt"
  REQ="$LOG_DIR/requirements_no_torch.txt"
else
  REQ=requirements.txt
fi
$PY -m pip install -q -r "$REQ" -i "$MIRROR" || {
  echo "pip install failed; if the image already has torch/transformers, continue anyway"
}
$PY - <<'EOF'
import importlib
for m in ("torch","transformers","sentence_transformers","fitz","yaml"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m:22s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  {m:22s} MISSING ({type(e).__name__})")
EOF

if [ "$IS_NPU" = "1" ]; then
  banner "2b. Ascend triton / torch_npu compatibility"
  # torch_npu 2.6.0 needs triton-ascend==3.2.0 (CANN 8.5.0). A plain PyPI
  # triton>=3.3 removes AttrsDescriptor and 'import torch' fails.
  if ! $PY -c "import torch, torch_npu" >/dev/null 2>&1; then
    TORCH_NPU_VER=$($PY - <<'EOF'
import importlib.metadata as md
for name in ("torch_npu", "torch-npu"):
    try:
        print(md.version(name)); break
    except Exception:
        pass
EOF
)
    echo "torch import failed; torch_npu=$TORCH_NPU_VER"
    case "$TORCH_NPU_VER" in
      2.6*)
        echo "installing triton-ascend==3.2.0 (matches torch_npu 2.6.0 / CANN 8.5)"
        $PY -m pip uninstall -y triton triton-ascend >/dev/null 2>&1 || true
        $PY -m pip install -q "triton-ascend==3.2.0" -i "$MIRROR" || true
        ;;
    esac
  fi
  $PY -c "import torch, torch_npu, triton; print('  torch', torch.__version__, '| torch_npu', torch_npu.__version__, '| triton', triton.__version__, '| npu', torch.npu.is_available())" || true
fi

banner "3. model download (hf-mirror first, ModelScope fallback)"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
if [ ! -f "models/Qwen3-4B-Instruct-2507/config.json" ]; then
  $PY - <<'EOF' || echo "hf-mirror failed; falling back to ModelScope"
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-4B-Instruct-2507", local_dir="models/Qwen3-4B-Instruct-2507"))
EOF
fi
if [ ! -f "models/Qwen3-4B-Instruct-2507/config.json" ]; then
  $PY -m pip install -q modelscope -i "$MIRROR" 2>/dev/null || true
  $PY - <<'EOF' || echo "modelscope failed too; download Qwen manually"
from modelscope import snapshot_download
print(snapshot_download("Qwen/Qwen3-4B-Instruct-2507", local_dir="models/Qwen3-4B-Instruct-2507"))
EOF
fi
if [ ! -f "models/bge-small-en-v1.5/config.json" ]; then
  $PY - <<'EOF' || echo "bge hf-mirror failed; trying ModelScope"
from huggingface_hub import snapshot_download
print(snapshot_download("BAAI/bge-small-en-v1.5", local_dir="models/bge-small-en-v1.5"))
EOF
fi
if [ ! -f "models/bge-small-en-v1.5/config.json" ]; then
  $PY -m pip install -q modelscope -i "$MIRROR" 2>/dev/null || true
  $PY - <<'EOF' || echo "embedding download failed (only needed for dense/hybrid)"
try:
    from modelscope import snapshot_download
    print(snapshot_download("BAAI/bge-small-en-v1.5", local_dir="models/bge-small-en-v1.5"))
except Exception as e:
    print("skip:", e)
EOF
fi

banner "3b. clean bytecode caches"
find src scripts tests -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
find src scripts tests -name "*.pyc" -delete 2>/dev/null || true

banner "4. dry run (no model, validates the whole loop)"
$PY scripts/run_experiment.py --config configs/smoke_test.yaml \
    --dataset mmlong --split dev --limit 5 --dry-run \
    --methods direct bm25 dense hybrid | tee "$LOG_DIR/dryrun.log"

banner "5. real smoke test (5 questions, direct only)"
$PY scripts/run_experiment.py --config configs/smoke_test.yaml \
    --dataset mmlong --split dev --limit 5 \
    --methods direct | tee "$LOG_DIR/smoke_direct.log"

banner "done"
echo "Send back: $LOG_DIR/env_check_modelarts.json, $LOG_DIR/dryrun.log, $LOG_DIR/smoke_direct.log"
echo "and the newest results/*/predictions.jsonl"
