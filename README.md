# LongDocQA

《深度学习》课程大作业 —— 长文档问答：检索是否优于直接长上下文？

> 状态：**Phase 0/1 进行中**。数据管线与评测内核已就绪并通过单元测试；尚未运行任何模型推理。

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

## 目录

```
configs/         YAML 配置（default / smoke_test）
src/
  metrics.py     评测指标（LongBench F1、ANLS、证据页、拒答）
  chunking.py    页内分块（chunk 不跨页，保证证据页可追溯）
  retrievers/    bm25.py / dense.py / hybrid.py(RRF)
scripts/         check_env / download_data / prepare_data / ...
tests/           纯 CPU 单元测试（38 项）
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
