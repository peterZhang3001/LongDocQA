# LongDocQA

《深度学习》课程大作业 —— 长文档问答：检索是否优于直接长上下文？

> 状态：本地 Qwen3-4B-Instruct-2507 已完成 32K pilot（100 题 × 4 方法）与
> 全量 dev（371 题 × 4 方法）；CEBR 与 API backbone 补充对比开发中；test 尚未跑。

## 这是什么

一个轻量、可复现的长文档问答实验框架，用于在 **MMLongBench-Doc（纯文本子集）** 与
**MultiFieldQA-en** 上比较：

| 方法 | 说明 |
|---|---|
| Direct Long Context | 全文输入（放不下时按固定策略截断，明确标注 Truncated） |
| BM25 RAG | 文档内分块 + Okapi BM25 检索 |
| Dense RAG | BGE-small-en-v1.5 向量检索 |
| Hybrid RAG | BM25 + Dense + RRF 融合 |
| CEBR（待实现） | 预算约束下的证据覆盖率路由（取代原 "EA-RAG" 命名，见 `docs/DECISIONS.md`） |

## 快速开始

```bash
# 1) 环境（本机默认 Python 3.14 太新，请显式用 3.11/3.12）
py -3.11 -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2) 自检（任何机器都能跑，不需要 GPU）
python scripts/check_env.py

# 3) 下载数据（需要外网；DSH 沙箱内无网络）
python scripts/download_data.py --dataset all --mirror hfmirror

# 4) 预处理：解析 PDF、筛纯文本子集、分块、划分 dev/test
python scripts/prepare_data.py --dataset mmlong
python scripts/prepare_data.py --dataset multifieldqa

# 5) 单元测试（纯 CPU，无需任何数据集）
python -m unittest discover -s tests -t .
```

## 阶段与算力边界

| 阶段 | 需要什么 | 在哪跑 |
|---|---|---|
| Phase 0 环境与骨架 | 无 | 任意 CPU |
| Phase 1 数据下载 + PDF 解析 + 分块 + BM25 索引 | 网络 + CPU | 本机 / ModelArts **CPU** notebook |
| Phase 2 最小推理闭环（加载模型、5 条样本） | **加速卡** | **ModelArts ← 第一次用** |
| Phase 3 基线预实验（每数据集 20 条） | 加速卡 | ModelArts |
| Phase 5/6 正式实验与消融 | 加速卡 | ModelArts |

详见 [`docs/MODELARTS_RUNBOOK.md`](docs/MODELARTS_RUNBOOK.md)。

## API backbone 补充对比（可选，不替换本地 4B 主实验）

为检验方法排序是否随模型规模保持，可用 OpenAI-compatible API 追加两个 backbone：
Qwen3.6-27B（DashScope）与 DeepSeek V4.1 Flash。它们与本地 4B 使用同一 prompt、
同一检索结果、同一 32K 预算、同一打分规则；上下文预算统一用 Qwen3 tokenizer 计量，
API 实际 `prompt_tokens` 另行记录。详见 `docs/DECISIONS.md` D-014。
这里的 "OpenAI-compatible" 只是 HTTP 接口格式（`/chat/completions`），**不接入 GPT/OpenAI 模型**。
注：Qwen3.6-27B 的 tokenizer 与 Qwen3-4B 不同，预算仍固定用 Qwen3-4B tokenizer 计量，
以保持各 backbone 看到相同的证据页与截断集合；Qwen3.6 的 API usage 另行记录。
DeepSeek 配置沿用兼容别名 `deepseek-chat`；2026-12-16 实测 API 返回
`deepseek-flash`，对应官方 2026-12-14 更新的 DeepSeek-V4.1-Flash-1214（官方文档现用
模型 ID 为 `deepseek-flash`）。每条结果同时记录 `returned_model`，报告必须写清日期。

```powershell
# 1) 设置 key（不要写进仓库）
$env:DASHSCOPE_API_KEY = "sk-..."
$env:DEEPSEEK_API_KEY  = "sk-..."
# 也可以复制 .env.example 为 .env 填入；脚本会自动读取（已设环境变量优先，.env 已忽略）

# 2) 连通性冒烟（1 次调用；不打印 key）
python scripts/check_api.py --config configs/api_qwen36.yaml
python scripts/check_api.py --config configs/api_deepseek.yaml

# 3) 小样本 pilot（先不跑全量）
python scripts/run_experiment.py --config configs/api_qwen36.yaml `
  --dataset mmlong --split dev --methods direct bm25 dense hybrid `
  --limit 100 --out-dir results_api_qwen36

# 4) 分析（每个 backbone 用独立目录）
python scripts/analyze_results.py --dir results_api_qwen36 `
  --dataset mmlong --out results_api_qwen36/analysis.md

# 5) 长文档子集（50 题；文件和选择规则见 data/splits/mmlong_dev_longdoc50.json）
python scripts/run_experiment.py --config configs/api_qwen36.yaml `
  --dataset mmlong --split dev --methods direct bm25 dense hybrid `
  --sample-file data/splits/mmlong_dev_longdoc50.json `
  --out-dir results_longdoc_api_qwen36

# 6) 三个 backbone 在同一 50 题上做配对分析（本地 4B 复用 results_dev 并过滤）
python scripts/analyze_backbones.py `
  --dirs results_dev results_longdoc_api_qwen36 results_longdoc_api_deepseek `
  --labels Qwen3-4B Qwen3.6-27B DeepSeek-V4.1-Flash `
  --sample-file data/splits/mmlong_dev_longdoc50.json `
  --dataset mmlong --bootstrap 5000 --out results_longdoc_analysis.md
```

模型 ID / 供应商可在 `configs/api_*.yaml` 中调整；Qwen 与 DeepSeek 的实际模型名、
日期和 `returned_model` 必须写进报告。API 模型仍是 text-only 管线，无法回答图表题。
长文档 50 题子集的完整结果与配对 bootstrap 见 `docs/LONGDOC_ANALYSIS.md`。

## FlashRAG 强基线（检索重排 / 迭代检索 / IRCoT）

`configs/strong.yaml` 在冻结的 default 配置上增加三条强基线，方法机制参考
RUC-NLPIR/FlashRAG，但与本项目共用 chunk、32K 预算、最终 prompt 和打分口径：

- `rerank`：hybrid top-20 → `BAAI/bge-reranker-base` cross-encoder → top-5；
- `iterretgen`：Iter-RetGen，问题/中间答案两轮检索后输出最终答案；
- `ircot`：IRCoT-style thought 检索，最终答案仍使用统一 answer/citation prompt。

```powershell
python scripts/run_experiment.py --config configs/strong.yaml `
  --dataset mmlong --split dev --limit 100 `
  --methods rerank iterretgen ircot --out-dir results_strong_pilot100

python scripts/analyze_results.py --dir results_pilot32k `
  --extra-dir results_strong_pilot100 --pair-reference hybrid `
  --dataset mmlong --out results_strong_pilot100/analysis.md
```

重排器权重需单独下载到 `models/bge-reranker-base`（不入仓）。强基线的调研、
可行性分类和结果见 `docs/FLASHRAG_STRONG_BASELINES.md`。

## 目录

```
configs/         YAML 配置（default / smoke_test / api_qwen36 / api_deepseek）
src/
  metrics.py     评测指标（LongBench F1、ANLS、证据页、拒答）
  chunking.py    页内分块（chunk 不跨页，保证证据页可追溯）
  retrievers/    bm25.py / dense.py / hybrid.py(RRF)
scripts/         check_env / download_data / prepare_data / ...
tests/           纯 CPU 单元测试（88 项）
docs/            REQUIREMENTS_TRACE / MODELARTS_RUNBOOK / DECISIONS / PROGRESS
```

## 复现约定

- 固定 `seed: 42`；`do_sample: false`；所有方法共享同一份分块、提示词与解码参数。
- 每条结果写入 JSONL，含 `run_id`、`sample_id`、`method`、token 数与耗时字段。
- 数据集版本以 `data/raw/MMLONG_COMMIT.txt` 中的 commit hash 为准。

## 数据集与许可

| 数据集 | 来源 | 许可 |
|---|---|---|
| MMLongBench-Doc | [GitHub](https://github.com/mayubo2333/MMLongBench-Doc) | 代码 Apache-2.0；**数据 CC BY-NC 4.0（仅限研究/教学）** |
| MultiFieldQA-en (LongBench) | [GitHub](https://github.com/THUDM/LongBench) | MIT |

本仓库不重新分发上述数据，只提供下载与预处理脚本。
