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

---

## 2026-12-11 · Phase 1：MMLongBench-Doc 真实解析完成

**输入**：`MMLongBench-Doc-main/`（GitHub zip，135 篇 PDF / 635 MB），PyMuPDF 2.2（Python 3.14 user site）。

**运行的命令**
```
python scripts/prepare_data.py --dataset mmlong \
  --raw "...\MMLongBench-Doc-main" --pdf-backend pymupdf --processed data/processed
python -m unittest discover -s tests -t .     # 46 tests OK
```

**产物**
- `data/processed/mmlong/questions.jsonl` 1082 行；`docs.jsonl` 135 行
- `data/processed/mmlong/chunks/*.jsonl` 135 个文件，共 12,968 个 chunk
- `data/processed/mmlong/stats.json`；`data/splits/mmlong_split.json`（doc-level，seed 42）

**真实统计（此前所有估计都要以此为准）**

| 指标 | 数值 |
|---|---|
| 题目 / 可答 / 不可答 | 1082 / 859 / 223 |
| 文档 | 135，平均 48.4 页 |
| 页码基准 | 0-based（投票 1562:39），`offset=0` 已确认 |
| 证据模态 text / layout / table / chart / figure / mixed | 135 / 32 / 143 / 107 / 187 / 245 |
| 证据页可提取（≥50 字符） | **598 / 854 = 70.0%** |
| 答案逐字出现在证据页 | 207 / 847 = 24.4%（诊断值，受改写/List/图表污染） |
| dev / test（doc-level, 30/70） | 371 / 711 |

**按模态的可提取率**：text 79.5% · table 86% · chart 72% · mixed 64% · figure 59% · layout 53%。

**验证方式**
- 46 项单元测试通过；页码投票与人工抽查一致（0-基）；
- 抽查失败案例确认三类原因：图片型页面（0 字符）、List 型答案、改写式答案；
- 修正了 3 个真实 bug：PDF 目录 GitHub/HF 布局差异、孤立代理字符导致写盘崩溃、`--raw` 重复拼接 `MMLongBench-Doc`。

**结论 / 决策变化**
- 采纳 D-011：保留全部可答题，用 `evidence_extractable` 分层，不再硬过滤。
- 采纳 D-012：PDF 解析必须 PyMuPDF。
- 原"305 题"估计作废：严格纯文本证据实为 **135 题 / 135 篇中的 60 篇**，但不再作为唯一实验集。

**未解决**
- MultiFieldQA-en 尚未下载完成（后台进行中）。
- chunk 的 token 数尚未用 BGE tokenizer 校准。

**下一步**
1. 完成 MultiFieldQA 预处理 → 两个数据集的 splits 齐备。
2. 用 BGE tokenizer 校准 `chunk_words`。
3. 进入 Phase 2：第一次使用 ModelArts（或在本地有卡时本地跑）。

## 2026-12-11 · Phase 1 收尾：MultiFieldQA-en

- 下载 LongBench data.zip（113.9 MB，hf-mirror），提取 `multifieldqa_en.jsonl`。
- 150 条样本，平均 4,538.6 词（≈6K token），答案中位 9 词。
- 划分 45 dev / 105 test（sample 级，seed 42）。
- 产物：`data/processed/multifieldqa/` 150 题 + 150 个 chunk 文件（4,762 chunk）。

**Phase 1 状态：完成。** 两个数据集均已生成 `questions.jsonl / docs.jsonl / chunks/ / stats.json / splits/`，
总计 1,232 题、17,730 个页内 chunk、20.4 MB，可复现命令已写入 README。

---

## 2026-12-11 · Phase 2 代码就绪（等待上云执行）

**新增代码**
- `src/prompts.py`：全方法共用提示词、`[Pages: ...]` 引用解析、拒答判定
- `src/generator.py`：`HFGenerator`（CUDA/NPU/CPU 通用，`device_map=auto`）+ `StubGenerator`（dry-run）
- `src/retrievers/dense.py`：BGE 向量检索，查询加官方 instruction，向量落盘缓存
- `src/methods/pipeline.py`：文档重建、页内预算裁剪、四种方法的上下文构造
- `scripts/run_experiment.py`：断点续跑、22 字段 JSONL、逐题计分、错误不静默
- `scripts/bootstrap_modelarts.sh`：环境自检 → 装依赖 → 下模型 → dry-run → 真实 smoke

**验证（本机，无 GPU）**
```
python -m unittest discover -s tests -t .      # 60 tests OK
python scripts/run_experiment.py --config configs/smoke_test.yaml \
  --dataset mmlong --split dev --limit 3 --dry-run \
  --methods direct bm25 dense hybrid             # 12/12 ok, 0 error
python scripts/run_experiment.py ... --dataset multifieldqa --limit 2 --dry-run  # 8/8 ok
```
续跑验证：重复执行同一命令 → `n_skipped=3`，不重复推理。

**修复的真实 bug**
- run_id 含 `:` 导致 Windows 目录非法 → 目录名单独 sanitize
- `class Timer:` 与 docstring 挤在同一行 → IndentationError
- dense 的 `search` 误用未定义属性 `_chunks` → 改为显式传入 chunks

**当前状态**：一切就绪，只差一张卡。下一步由你执行 `bootstrap_modelarts.sh` 并回传日志。

**未解决**
- chunk 的 token 数仍未用 BGE tokenizer 校准（等真实环境）。
- 路由/验证模块（CEBR）尚未实现，按计划等 baseline 真实失败案例出来再定。

---

## 2026-12-15 · Ascend NPU 适配（ModelArts snt9b）

- **硬件确认**：用户提供的规格全部是华为 Ascend 910B（snt9b1/b2/b3），不是 NVIDIA。
- **改动**：`generator.py` 显式识别 `torch.npu`、绕开 `device_map="auto"`；`utils.py` 加 NPU 随机种子；`check_env.py` 报告 NPU 型号/显存；`bootstrap_modelarts.sh` 在昇腾上跳过 torch 安装；notebook 第 2/5 格适配 NPU。
- **实测（本机 CPU）**：60 tests OK；`detect_device() == 'cpu'`；`check_env.py` 输出 `npu: none detected`；dry-run 1/1 ok。
- **未在真实 NPU 上验证**：显存数字、加载耗时、吞吐都要等 smoke 结果。`torch.npu` 调用均有 try/except 保护。
- **选卡建议**：1×snt9b1，¥18.682/h，¥300 ≈ 16 h；预估总花费 ¥183–264。

## 2026-12-15 · 实机信息回传：1×910B4 / 32 GB / PyTorch 2.6.0

- npu-smi 显示 HBM 32768 MB，空闲占用 2.9 GB，无残留进程。
- 显存足够：8K 上下文约需 9.1 GB，32K 约 12.5 GB。
- 修正：之前文档默认"64 GB 级"是错的，实际 32 GB；结论（单卡够用）不变。
- notebook 新增模型下载格；bootstrap 改为无条件安装 modelscope（原来只在 Qwen 缺失分支安装，若 Qwen 已有而 bge 缺失会静默失败）。

## 2026-12-15 · 根因确认：PyPI triton 与 torch_npu 2.6.0 不兼容

- 报错 `cannot import name 'AttrsDescriptor'` 来自 `triton` 3.5+，torch 2.6 需要 Triton Ascend 3.2.0（aarch64 wheel 在 PyPI 有）。
- modelscope 与此无关；之前的 `TORCH_LIBRARY triton` 是 torch 导入失败后的二次导入假象。
- 修复：卸载 `triton`，安装 `triton-ascend==3.2.0`。
- bootstrap 加 2b 自动修复；notebook 依赖格改为子进程探测。

## 2026-12-15 · 修复：dry-run 与真实运行共用 run_id

- 用户汇总表 latency=0、score=0，原因是 run_id 未包含 dry_run，真实运行被续跑逻辑全部跳过。
- 修复：config hash 增加 dry_run、max_new_tokens；notebook 汇总过滤 dry_run=False。
- 旧 results 均为 stub，需删除后重跑真实 smoke（尚未拿到真实推理结果）。

---

## 2026-12-15 · 首次 100 题 pilot（default 配置）与预算修正

- 8K 默认下 direct 对长文档截断 62%（truncation_ratio=0.62），确认 8K 对 direct 不公平。
- 统计全量文档长度：8K 完整覆盖 38.3% 题、32K 85%、64K 93%。
- 改成 `max_context_tokens: 32768`（D-013）；新增 CLI `--max-context/--max-new-tokens/--only` 便于探针。
- 修 `parse_output` 对空引用 `[Pages: ]` 的处理（拒答判定正确）。
- 发现 28 篇文档无可提取文本（253 题，全部不可提取）；属数据限制，报告时单列。
- notebook 第 8/9 节改为 32K pilot（输出 `results_pilot32k/`），新增 64K 长文档探针。
- 8K pilot 的逐题结果已留存（`results_pilot/`），后续作为上下文预算消融的一档。

## 2026-12-16 · 重启后 conda 环境重置：triton 报错复发

- 实例停止/重启后 pip 安装丢失，`triton-ascend` 回到 PyPI triton，`AttrsDescriptor` 再次出现。
- 模型/结果在 `~/work` 持久，未受影响。
- notebook 第 2 节增加自动修复格（缺依赖自动装 + AttrsDescriptor 自动换 triton-ascend）；
  以后每次重启先跑这一格，或执行 bootstrap。

## 2026-12-16 · dense/hybrid 报错（重启后缺 sentence_transformers）+ resume 修复

- 用户 32K pilot 中 dense/hybrid 全部 `status=error`、`input_tokens=0`；bm25/direct 正常。
- 推断为实例重启后 `sentence_transformers` 丢失；需跑第 2 节自动修复格。
- 修复 runner resume：只把 `status=ok` 当已完成；error 行删除后重试，避免重复记录。
- `read_jsonl` 改用 utf-8-sig，兼容 Windows/PowerShell 写入的 BOM。
- 新增单元测试（61 项）；本地模拟 error→retry 验证通过（2 行最终均 ok，无重复）。
- `scripts/run_experiment.py` 仍待真实 pilot 验证。

---

## 2026-12-16 · 32K pilot（100 题 × 4 方法）完成

400/400 `status=ok`，dense/hybrid 修复后 0 error。汇总：

| method | n | mean tokens | mean gen s | score | trunc_rate | evidence_hit | peak GB |
|---|---|---|---|---|---|---|---|
| bm25 | 100 | 949.1 | 1.985 | 0.272 | 0 | 0.128 | 7.80 |
| dense | 100 | 939.9 | 1.336 | 0.261 | 0 | 0.038 | 7.89 |
| direct | 100 | 9310.8 | 2.707 | 0.309 | 0 | 0.103 | 9.53 |
| hybrid | 100 | 968.9 | 1.842 | 0.273 | 0 | 0.051 | 7.89 |

观察：
- direct 分数略高（+0.037 vs bm25），但 token 约 **9.8 倍**、延迟约 1.4–2 倍；n=100 需配对 bootstrap 才能判断显著性。
- 前 100 题文档全部 ≤32K（trunc=0）；全量中 >32K 的题占约 15%，需要全量 dev 才能看到截断影响。
- `evidence_hit` 仅 0.038–0.128，`page_recall` 待看；需要检查模型是否按格式给出 `[Pages: ...]`。
- 32K 峰值显存 9.53 GB，32 GB 卡足够；64K 可做探针。
- 下一步：配对 bootstrap / 可提取子集 / 分模态（notebook 第 10 节），再跑全量 dev（371），最后 test（711）。

## 2026-12-16 · 64K 探针 OOM

- 64K + 175K token 文档：OOM（15.95 GiB allocated，需再 1.19 GiB，总 29.49 GiB）。
- 决定：固定 32K；15% 题目的文档被截断，分析时单列 "trunc=False 子集"。
- notebook 探针格标注已测，不再重复。

## 2026-12-16 · 新增 analyze_results.py

- 用户 dev（371×4）在终端跑完，需查看结果；新增单命令分析脚本（overall / strata / bootstrap）。
- 本地用 5 题假 dev 数据验证脚本通过（输出结构正确）。

## 2026-12-16 · 全量 dev（371 题 × 4 方法）完成

- 质量：bm25 0.295 / dense 0.298 / direct 0.296 / hybrid 0.303；各均值 95% CI ≈ (0.25, 0.34)；
  `direct - 各方法` 配对差 CI 全部跨 0（+0.001 / -0.001 / -0.007）→ **32K 下质量无显著差异**。
- 分模态（n 为四方法合计）：
  - text 0.33–0.39（dense 最好 0.390）
  - table 0.14–0.20（bm25 最好 0.196）
  - layout 0.19–0.31（direct 最好 0.306，n=36）
  - chart 0.083–0.086、figure 0.034–0.045、mixed 0.035–0.081（视觉证据，文本管线天花板很低）
  - unknown 0.86–0.92（多为不可答题，正确拒答得 1 分）
- 结论方向：直接长上下文与检索质量持平；成本优势需从 Overall 表确认（pilot 为 9.8× token）。
- 待补：Overall（tokens/gen_s/trunc_rate/cite_rate/peak_gb）、evidence_extractable 子集、trunc=False 子集、is_answerable 分项。
- 发现 analyze_results.py 的 merge 冲突（is_answerable 已存在于记录），已修并新增拒答率表。

---

## 2026-12-16 · 全量 dev 完整分析（已通过 ssh 从远端取回）

Overall（371 题/方法）：

| method | tokens | gen_s | score | trunc_rate | page_recall | all_hit | cite_rate | peak GB |
|---|---|---|---|---|---|---|---|---|
| direct | 15061 | 3.998 | 0.296 | 0.253 | 0.111 | 0.055 | 0.585 | 10.74 |
| bm25 | 1062 | 1.617 | 0.295 | 0 | 0.099 | 0.058 | 0.606 | 7.82 |
| dense | 1125 | 1.558 | 0.298 | 0 | 0.079 | 0.034 | 0.563 | 7.96 |
| hybrid | 1116 | 1.616 | 0.303 | 0 | 0.077 | 0.027 | 0.588 | 7.96 |

配对 bootstrap（n=371）：direct - bm25 +0.001 (-0.028,+0.030)；dense -0.001 (-0.035,+0.031)；
hybrid -0.007 (-0.038,+0.024)。extractable=True (n=207) 与 answerable=True (n=294)
的子集配对差同样全部跨 0。

截断是关键：
- direct 未截断 277/371（74.7%）：0.330；截断 94/371：0.197。
- 同一批截断题上：dense 0.301 > direct 0.197，CI 差 (-0.181, -0.032) 显著；
  bm25 0.260、hybrid 0.268。
- 未截断子集：direct 0.330 vs bm25 0.307、dense 0.297、hybrid 0.315（差值 CI 均含 0，
  vs dense 为 -0.002~+0.070，边缘）。

拒答/引用：
- is_answerable=True（294 题/方法）：score 0.138-0.141；拒答率 63.6%-69.7%。
- extractable & answerable（205 题）：拒答率 51.2%-59.0%，cite_rate 0.77-0.84。
- 过度拒答是主要失败模式；绝对分低主要来自这里 + 视觉题（text-only 管线）。

结论（RQ1）：32K 预算下三者质量无显著差异；RAG 用约 1/14 token、约 2.5× 更快；
当文档超过预算时 direct 显著退化，检索反而显著更好。

CEBR 机会（基于 dev 事后估计，需按预注册规则重跑验证）：
用“文档能否放进 32K”作为路由信号（同时是免费的、非金标信号）：
文档 ≤32K → direct，>32K → dense。用当前 dev 结果估算：
score ≈ (277*0.330 + 94*0.301)/371 ≈ 0.323，tokens ≈ 7.1k（direct 15.1k），
即分数 +0.027、token 约减半——可作为 CEBR 的硬基线/消融。

工程状态：
- 已建立 ssh 闭环（本机 ssh → ModelArts `/home/ma-user/work`），完成 zip 同步、远程运行分析、取回结果。
- 远端 `results_dev/analysis.md` 已生成（含新增的 subset 配对 bootstrap）。

## 2026-12-16 · 新增 API backbone 接入（未跑全量）

- 用户提出增加 Qwen-30B / DeepSeek 的 API 并列对比；评估结论：适合作为
  "backbone 泛化" 补充，**不替换本地 4B 主实验**（绝对分低主要来自视觉题 + 过度拒答，
  不是 direct 特有；dev 四方法质量无显著差异）。见 D-014。
- 新代码：
  - `src/generator.py` 新增 `APIGenerator`（OpenAI-compatible；stdlib urllib；
    temperature=0；重试/指数退避/Retry-After；记录 usage、returned model、request id；
    tokenizer 强校验，避免静默换 token 口径）；
  - `src/utils.py` 的 `load_config` 支持 `extends` 深合并；
  - 新增 `configs/api_qwen30b.yaml`、`configs/api_deepseek.yaml`、`scripts/check_api.py`；
  - `scripts/run_experiment.py` 记录 `generation_backend` / `finish_reason` /
    `returned_model` / `api_request_id` / `api_attempts` / `reasoning_chars`，
    meta 增加 `created_at`；API run hash 独立，HF 旧 hash 保持不变（582f2f85 已验证）。
- 测试：79 passed（新增 18 项 API/config/.env 测试）；API 配置 `--dry-run` 3 题 × 2 方法通过（stub）。
- 待办：等待用户提供 provider / 准确模型 ID / key；先 `check_api` 冒烟，再小样本 pilot；
  不跑全量/test。

## 2026-12-16 晚 · 千问 API 确认 Qwen3.6-27B；新实例

- 千问 API 模型改为 **Qwen3.6-27B**（API model id `qwen3.6-27b`，DashScope/Bailian），
  配置从 `api_qwen30b.yaml` 重命名为 `configs/api_qwen36.yaml`。
- 实测 tokenizer 不同：Qwen3.6-27B vocab 248,070 vs Qwen3-4B 151,669。为保持各 backbone
  证据页与截断集合一致，预算仍固定用 Qwen3-4B tokenizer 作为代理；Qwen3.6-27B 的
  实际 `prompt_tokens` 从 API `usage` 另行记录（D-014 已更新）。
- 新 ModelArts 实例 `notebook-10847378-24ed-4c84-b196-0c650530d6b2`；`/home/ma-user/work`
  持久盘保留模型、processed 数据、`results_dev`、`results_pilot32k`，按用户要求**不重跑 dev**。
- 新实例环境重置：`triton` 回退到 3.6.0 导致 `import torch` 失败，缺
  `sentence-transformers` / `PyMuPDF`；已在远端启动修复。
- 本地 `.env` 已填好两个 key（不打印）；下一步：同步代码和 `.env` 到新实例，
  `check_api` 冒烟后跑小样本 pilot（100 题 × 4 方法）。

## 2026-12-16 晚 · API 小样本 pilot（100 题 × 4 方法）

- 详细结果见 `docs/API_PILOT_ANALYSIS.md`。样本为 dev 前 100 题（14 篇文档，
  全部 ≤32K，`trunc_rate=0`），不是正式 dev/test。
- **DeepSeek**：4 方法 × 100 题 = **400/400 ok**。
  Overall score：direct 0.332、bm25 0.295、dense 0.263、hybrid 0.245。
- **Qwen3.6-27B**：direct 100/100、bm25 100/100 完成；dense 4/100、hybrid 0/100 时
  阿里云返回 HTTP 400 `Arrearage`（账户欠费），已立即停止 Qwen 进程；错误行保留，
  充值后同命令可续跑（runner 会删除 error 行并重试）。Overall score：
  direct 0.351、bm25 0.315。
- 同 100 题本地 4B pilot：direct 0.309、bm25 0.272、dense 0.261、hybrid 0.273。
- 配对 bootstrap：三 backbone 的 direct−bm25 CI 均跨 0；DeepSeek
  direct−dense +0.070（0.002, 0.141）、direct−hybrid +0.087（0.034, 0.149）显著；
  Qwen3.6/DeepSeek 的 direct 相对 4B 为 +0.042 / +0.024，CI 均跨 0。
- DeepSeek 在 `is_answerable=True` 题上 direct 拒答率 45.5%（4B 为 68.8%）。引用行为：
  总体 `cite_rate` 受“拒答是否附页码”影响；非拒答题的引用率 Qwen3.6 为 24/25、4B 为 26/26，
  都较高，不能把总体 cite_rate 差异当作格式遵从差异（DeepSeek 拒答附页码比例较高，
  后续单独分析）。这些先作为 pilot 观察，不作最终结论。
- 新实例通过 `KeyPair-6eda.pem` 可连（`KeyPair-7467.pem` 被拒）；旧 dev/pilot 结果和
  模型保留，未重跑 dev；已修复 triton 3.6、sentence-transformers/PyMuPDF 环境问题。
- 新增 `scripts/analyze_backbones.py`（可用 `--min-n` 过滤未完成 run）；79 tests 通过。
- **未跑全量 dev/test**；Qwen 充值后先续跑 dense/hybrid，再决定是否跑长文档子集。

## 2026-12-16 晚 · 新实例自动退出；本地已备份

- 旧 SSH 地址 `dev-modelarts.cn-southwest-2.huaweicloud.com:32424` 连接超时；
  无法从 SSH 确认是停止、重启还是释放（需在华为云控制台确认）。
- **本地未丢**：`.tmp/results_dev`（371×4）、`.tmp/results_pilot32k`（100×4）、
  `.tmp/results_api_deepseek`（100×4）、`.tmp/results_api_qwen36`（direct/bm25 完整、
  dense/hybrid 含欠费错误行）均有副本；代码与文档已提交到 git（最新提交），
  79 tests 通过。原始结果目录若需要长期保存，可另行复制进仓库/提交。
- 用本机 `.env` 复验 Qwen：**仍返回 HTTP 400 `Arrearage`**（复验时）；充值前无法续跑。
- 恢复路径：重启/新建实例 → 检查 `/home/ma-user/work`（EVS 若保留，模型、processed 数据、
  结果都在）→ 系统盘的 pip 包会重置，需要重跑 triton-ascend 3.2.0 +
  sentence-transformers/PyMuPDF 修复 → Qwen 充值后在同一 `results_api_qwen36` 目录续跑。

## 2026-12-16 晚 · 广州新实例；决定不切换主 4B

- 用户把实例从贵阳换到广州，并预计需要重新下载模型。旧贵阳地址超时；广州候选域名
  `dev-modelarts-cnsouth1.huaweicloud.com` 能解析，但 32424/22 端口都不通，仍需用户提供
  新实例详情页的 **SSH host + port**。本地仍只有 `KeyPair-6eda.pem` / `KeyPair-7467.pem`
  两个密钥（此前 6eda 可连、7467 被拒）。
- 评估是否借机把主模型换成 Qwen3.5-4B：Qwen3.6-4B 当前官方未发布；Qwen3.5-4B 是
  VLM、默认 thinking、tokenizer 248,320、config 标 transformers 4.57.0.dev0（当前环境
  4.53.1），且换主模型会使已完成 dev 全部失效。决定保持 Qwen3-4B-Instruct-2507，见 D-015。
- 拿到新地址后的操作：上传 `LongDocQA_phase2.zip` → 重新下载 Qwen3-4B + bge
  （优先 HF 镜像）→ 修 triton/sentence-transformers/PyMuPDF → 验证；不重跑 dev。
- Qwen API 账户仍欠费；DeepSeek pilot 已完成、Qwen direct/bm25 已完成，dense/hybrid 待充值后续跑。

## 2026-12-16 晚 · 贵阳实例恢复；Qwen 充值后续跑完成

- 用户最终没有切换广州新实例，继续用原贵阳实例；旧 SSH 地址重新可达（实例主机名仍是
  `notebook-10847378-24ed-4c84-b196-0c650530d6b2`，但主机密钥变化，需要新 known_hosts）。
  EVS 中的模型、processed 数据、结果和 `.env` 都在；系统盘重置后用
  `.tmp_fix_env.sh` 重装 triton-ascend 3.2.0 + sentence-transformers/PyMuPDF，验证
  `torch 2.6.0+cpu / transformers 4.53.1 / sentence_transformers 5.7.0` 可导入。
- Qwen 账户充值后 `check_api` 成功；在原 `results_api_qwen36` 目录续跑：direct/bm25
  跳过（各 100 条 ok），dense 重试 96 条错误、hybrid 重试 100 条错误，最终
  **3 backbone × 4 方法 × 100 题全部 ok、0 error**。
- 完整 pilot Overall score：
  - Qwen3-4B：direct .309 / bm25 .272 / dense .261 / hybrid .273
  - Qwen3.6-27B：direct .351 / bm25 .315 / dense .274 / hybrid .293
  - DeepSeek-chat：direct .332 / bm25 .295 / dense .263 / hybrid .245
- 配对 bootstrap：三 backbone 的 direct−bm25 CI 均跨 0；Qwen3.6 的 direct−dense
  +0.078（0.030, 0.132）、direct−hybrid +0.059（0.010, 0.115）显著；DeepSeek 的
  direct−dense +0.070（0.002, 0.141）、direct−hybrid +0.087（0.034, 0.149）显著；
  本地 4B 的 direct−RAG 均不显著。相对 4B 的 direct 提升 Qwen3.6 +0.042、DeepSeek
  +0.024，CI 均跨 0（Qwen 下界 -0.001，边缘）。
- 该 100 题全部 ≤32K、`trunc_rate=0`；长文档 direct 截断问题仍需另取约 50 题小样本。
- 更新了 `docs/API_PILOT_ANALYSIS.md`（完整版）、AI 使用记录案例 6；
  主模型仍 Qwen3-4B（D-015），未重跑 dev，未跑全量/test。

## 2026-12-16 深夜 · DeepSeek 版本核查与长文档 50 题子集

- 用户询问 DeepSeek 接的是不是 V4.1。核查：`check_api` 与 pilot 的 400 条记录
  `returned_model` 均为 `deepseek-flash`；官方 2026-12-14 更新日志说明当前
  `deepseek-flash` 是 **DeepSeek-V4.1-Flash-1214**，不是 V4.1 Pro。
  配置仍用兼容别名 `deepseek-chat`；记录版本见 D-017。
- 新增 `--sample-file`（精确 sample_id 子集；文本/JSON 均可；子集 hash 独立）并给
  `analyze_backbones.py` / `analyze_results.py` 增加同名字典过滤；补充 3 项单元测试，
  本地与远端均 **82 passed**。
- 先固定长文档选择规则（D-016）：从 `results_dev` 的 94 道 direct 截断题中，
  按 `doc_id × is_answerable` 分层、Hamilton 分配、`random.Random(42)` 抽取 50 题
  （43 answerable + 7 unanswerable，覆盖 11 篇文档），写入
  `data/splits/mmlong_dev_longdoc50.json`；之后才跑 API。
- 结果目录：`results_longdoc_api_qwen36`（run hash deadafcf）与
  `results_longdoc_api_deepseek`（run hash 1aa29cad），各 50×4 条；合计
  **400/400 ok、0 error**。4B 不做新推理，只从 `results_dev`（582f2f85）过滤。
- 长文档结果（score；direct 在该子集全部截断）：Qwen3-4B direct .191、
  Qwen3.6-27B direct .259、DeepSeek-V4.1-Flash direct .202；同一批题上 dense 分别为
  .371 / .393 / .387。direct−dense 的 95% CI 在三个 backbone 上都不跨 0；
  跨 backbone 的 direct 差值 CI 均跨 0。
- 已生成 `docs/LONGDOC_ANALYSIS.md`、远端 `results_longdoc_analysis.md`、
  `results_longdoc_4b_analysis.md`、两个 API 目录各自的 `analysis.md`；本地结果副本在
  `.tmp/results_longdoc_api_{qwen36,deepseek}/`。
- 未重跑 dev、未跑 test；主 backbone 仍为 Qwen3-4B；CEBR / 消融 / 失败案例继续。

## 2026-12-16 晚 · FlashRAG 强基线调研与 100 题 pilot

- 用户在贵阳实例克隆 RUC-NLPIR/FlashRAG（commit 8a5fe89，MIT）。核查：其
  `datasets/`、`indexes/`、`models/` 都为空；README 的 23 个 works（另有 Naive/
  Standard RAG）和 7 个 reasoning 方法不能直接套到本项目的单文档长 PDF + 4B 设置。
- 梳理其强基线类别（检索重排、迭代检索、分支集成、条件自适应、上下文压缩、
  自反思/训练型、RL 推理型），并按方法机制移植三条可行方法：
  `rerank`（hybrid top-20 + BGE cross-encoder）、`iterretgen`（2 轮）、
  `ircot`（IRCoT-style 2 轮 thought 检索 + 统一最终 prompt）。
- 新增 `configs/strong.yaml`、`src/retrievers/reranker.py`、`src/methods/active.py`；
  runner 支持多轮生成、`intermediate_steps`、强方法独立 hash；analyzer 支持
  `--extra-dir` 和 `--pair-reference`。新增 6 项测试，本地/远端 **88 passed**。
- 下载 `BAAI/bge-reranker-base` 到服务器 `models/`（2.1GB，不入仓）；3 题 smoke
  （`results_strong_smoke`、`results_strong_smoke_ircot`）和 reranker 排序 sanity 通过。
- 100 题 pilot（results_strong_pilot100）3 条新方法各 100 条、共 300/300 ok、0 error；
  与已有 `results_pilot32k` 合并后 score：
  direct .309 / bm25 .272 / dense .261 / hybrid .273 / rerank .304 /
  iterretgen .292 / ircot .294。
- 配对 bootstrap：强基线相对 hybrid 的点估计为正（rerank +.031、iterretgen +.020、
  ircot +.022），但 95% CI 均跨 0；相对 direct 也均不显著。Rerank 的检索耗时
  4.697s/题（含重排），ircot 生成 8.810s、token 2825.6；这是明确的成本。
- 结论：在“全部能放进 32K”的 100 题上，强 RAG 基线仍没有显著超过 hybrid/direct；
  100 题功效不足，不能外推到全量 dev。未跑全量 dev/test、未跑 longdoc50 强基线。
  方法分类与结果见 `docs/FLASHRAG_STRONG_BASELINES.md`（D-018）。


## 2026-12-18 · 广州实例恢复；DeepSeek-V4-Pro 主实验启动；文本平衡口径与 NarrativeQA

- 广州实例可 SSH（`KeyPair-7467.pem`，端口 31351，主机 `notebook-cedc4280-ee9f-...`）。盘点：
  代码为旧版、无 `.env`、Qwen3-4B 权重缺 2/3 分片、无 bge 模型、无 FlashRAG；数据 processed 完整。
  已上传最新代码（`LongDocQA_latest.zip`）与 `.env`；安装 sentence-transformers 6.3、
  `triton-ascend==3.2.0`（triton 3.6 与 torch 2.6 冲突）；下载 `BAAI/bge-small-en-v1.5`。
- 联网核实 DeepSeek-V4-Pro model id 为 `deepseek-v4-pro`（官方 2026-08-13 正式版），
  非思考模式用 `thinking: {"type": "disabled"}`。新建 `configs/api_v4pro.yaml`。
  `check_api` 返回 `returned_model=deepseek-v4-pro`、`reasoning_chars=0`。
- 3 题 × 4 方法 smoke 12/12 ok；全量 dev 371×4 启动后中途 DeepSeek 账户欠费，
  direct 371/371 ok、bm25 出现 260 条 HTTP 402 error；充值后余额 19.98 CNY 可调用，
  kill 旧进程并按 resume 重跑（自动删除 error 行重试），当前 bm25 371 条全部 ok、
  dense 进行中，随后 hybrid。结果目录 `results_v4pro_dev/`（hash `abf16cc1`）。
- 预注册 balanced text-centric 子集：`data/splits/mmlong_{dev,test}_textbalance.json`
  （dev 199 / test 330，含拒答题；纯可答 dev 123 另存）。
- 下载 LongBench `data.zip` 并提取 `narrativeqa.jsonl`（200 题，均长 18,395 词，最大 36,401）；
  `prepare_data.py` 新增 `narrativeqa`，处理得到 60 dev / 140 test（200 docs，chunks 已写入）；
  `run_experiment.py` 支持 `--dataset narrativeqa`；2 题 × 4 方法 dry-run 通过。
- 广州实例 clone `FlashRAG` 仓库到 `/home/ma-user/work/FlashRAG`（depth 1）。
- 本地 `pytest` 88 passed。未提交 git；未跑 test。
