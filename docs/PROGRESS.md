# 进度记录（PROGRESS）

规则：每完成一个阶段追加一条。记录**时间 / 完成内容 / 修改文件 / 运行的命令 / 验证方式 / 未解决问题 / 下一步**。

---

## 2026-12-11 · Phase 0：环境盘点与项目骨架

**完成内容**
- 读取课程要求 PDF（11 页），提炼 13 条硬性要求 + 评分权重 → `docs/REQUIREMENTS_TRACE.md`。
- 完成方案审核（创新点、评测协议、dev 集规模、公平性、分工合规 5 个必修问题）→ 仓库外 `../方案审核报告.md`。
- 建立项目骨架并初始化 git。
- 实现并单测通过评测内核：metrics（LongBench F1 / ANLS / 证据页 / 拒答）、chunking（页内分块）、BM25、RRF。
- 编写 `check_env.py`、`download_data.py`、`prepare_data.py`。

**修改文件（新增）**
- `README.md`, `requirements.txt`, `.gitignore`
- `configs/default.yaml`, `configs/smoke_test.yaml`
- `src/metrics.py`, `src/chunking.py`, `src/utils.py`
- `src/retrievers/bm25.py`, `src/retrievers/hybrid.py`
- `scripts/check_env.py`, `scripts/download_data.py`, `scripts/prepare_data.py`
- `tests/test_metrics.py`, `tests/test_chunking_and_retrieval.py`
- `docs/REQUIREMENTS_TRACE.md`, `docs/MODELARTS_RUNBOOK.md`, `docs/DECISIONS.md`

**运行的命令**
```
python -m unittest discover -s tests -t .          # 38 tests, OK
python scripts/check_env.py                        # 见 logs/env_report.json
python scripts/prepare_data.py --dataset multifieldqa --raw .tmp/raw --processed .tmp/processed
```

**验证方式**
- 38 项单元测试全部通过（含 F1/ANLS/证据页/拒答混淆矩阵/RRF/BM25 排序/分块不跨页）。
- `check_env.py` 在本机真实执行并写出 JSON。
- 用合成的 3 条 MultiFieldQA 样本跑通 `prepare_data.py`，产物含 `questions.jsonl`、`chunks/`、`docs.jsonl`、`stats.json`、`splits/`。

**环境事实（重要）**
- DSH 沙箱**无外网**：github.com / huggingface.co / hf-mirror.com / modelscope.cn / pypi.org 全部不可达。
- 本机默认 Python **3.14.6**（ML 生态过新）；另有 3.11.9；无可用 GPU。
- 因此：数据下载与模型推理**必须在你的机器/ModelArts 上执行**。

**未解决 / 风险**
- MMLongBench-Doc 的 PDF 解析分支尚未真实运行（缺 PyMuPDF + 数据）。
- 纯文本子集真实规模待 `stats.json` 确认（预计约 305 题）。
- 截止日期未知，排期未固定。

**下一步**
1. 你在本机执行 `download_data.py` → `prepare_data.py --dataset mmlong`，回传 `stats.json`。
2. 用真实 tokenizer 校准 chunk_words（`docs/DECISIONS.md` D-004）。
3. 之后再进入 Phase 2，第一次使用 ModelArts。
