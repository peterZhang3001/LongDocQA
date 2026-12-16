# AI 使用记录

课程要求（PDF P9）：**工具 + 使用模块 + 用途 + 验证方式**，至少 3 个关键案例，并说明**未采纳的建议及原因**。
规则：随做随记，不事后补写。

---

## 案例 1 · 2026-12-11 · 事实核查（搜索代理）

- **工具**：DeepSeek Harness 子代理（`data-check` / `method-check`，具备联网检索）
- **使用模块**：数据集与模型选型调研（`docs/REQUIREMENTS_TRACE.md` 数据许可与版本、`docs/DECISIONS.md` D-002/D-006）
- **用途**：核验 MMLongBench-Doc 的规模/字段/页面索引基准/官方评测协议/许可证；核验 Qwen3-4B-Instruct-2507 与 bge-small-en-v1.5 的规格；核验 Self-Route / Adaptive-RAG / CRAG / Self-RAG 的机制。
- **验证方式**：所有结论要求给出可点击来源（GitHub / arXiv / ACL Anthology / HF 模型卡）；对关键项（`evidence_pages` 是 0-based）**不信任单一来源**，改为在 `prepare_data.py` 中写运行时越界投票检测（D-008），由真实数据确认。
- **实际影响**：推翻了原方案的两处假设——(a) MMLongBench-Doc 数据是 **CC BY-NC 4.0**（原方案未写明）；(b) 官方评测**强制 GPT-4o 抽取**（原方案的"字符串匹配"会失真），据此改写评测协议。

## 案例 2 · 2026-12-11 · 代码实现（Claude / DeepSeek 代码代理）

- **工具**：DeepSeek Harness 主代理（文件读写 + 本地执行）
- **使用模块**：`src/metrics.py`、`src/chunking.py`、`src/retrievers/bm25.py`、`src/retrievers/hybrid.py`、`scripts/*.py`
- **用途**：按既定接口实现评测指标、页内分块、BM25 与 RRF；编写环境自检与数据管线脚本。
- **验证方式**：
  - 编写 38 项 `unittest`（含已知输入的 F1/ANLS 期望值、证据页召回、拒答混淆矩阵、RRF 融合顺序、BM25 排序单调性、分块不跨页）；
  - 用**合成数据**端到端跑通 `prepare_data.py --dataset multifieldqa`，检查产物文件与 `stats.json` 数值；
  - 不接受"看起来对"的代码：`chunk_pages` 的 overlap 参数校验就是首轮测试失败后补的。
- **未采用的部分**：AI 建议直接调用 `rank_bm25`，未采纳（见下）。

## 案例 3 · 2026-12-11 · 方案审核（主代理评审）

- **工具**：DeepSeek Harness 主代理
- **使用模块**：研究设计评审（`../方案审核报告.md`）
- **用途**：对照课程 PDF 审核原方案，识别创新性、评测协议、样本量与公平性风险。
- **验证方式**：每条结论要么能在 PDF 中找到原文，要么有联网核实来源；对"EA-RAG 缩写冲突"做了独立检索确认。
- **未采纳的建议及原因（原方案中被否决的 2 项）**：
  1. **继续使用 "EA-RAG" 命名** → 否决。理由：缩写已被 Evidence-Anchored RAG 占用；且三模块是已有工作并集，命名会放大创新性质疑。改为 CEBR（D-006）。
  2. **用"统一短答案 + 字符串匹配"评测 MMLongBench-Doc** → 否决。理由：官方是 ANLS-0.5 + 类型感知 + GPT-4o 抽取，通用 F1 会既改变量纲又改变语义，导致方法差异被格式噪声淹没。改为移植官方打分规则、仅替换抽取器（D-002）。

## 案例 4 · 2026-12-16 · 实验设计讨论 + API 后端实现

- **工具**：用户与外部 GPT 讨论（GPT 只作为建议来源，未作为实验模型）；DeepSeek Harness 主代理核查与实现。
- **使用模块**：`docs/DECISIONS.md` D-014、`src/generator.py`（`APIGenerator`）、`src/utils.py`（`load_config` 的 `extends`）、`configs/api_qwen36.yaml`、`configs/api_deepseek.yaml`、`scripts/check_api.py`。
- **用途**：外部 GPT 建议给"4B 正答率偏低"增加 API 的千问与 DeepSeek 作为并列对比。主代理先核查 dev 结果（四方法质量无显著差异；低分主因是图表题的 text-only 天花板与过度拒答），判断适合作为 **backbone 泛化补充**，不替换本地 4B 主实验，也不该先跑全量；随后实现通用的 OpenAI-compatible（HTTP 协议）后端与冒烟脚本，实际配置只指向 Qwen3.6-27B（DashScope）和 DeepSeek，**没有接入任何 GPT 模型**。
- **验证方式**：新增 18 项单元测试（mock 传输层覆盖 200/429/401/超时/坏 JSON/缺 usage/不泄露 key 等，另含 config `extends` 与 `.env` 读取），全量 79 项通过；用 API 配置 `--dry-run` 跑通 3 题 × 2 方法，确认 run_id/hash 与旧 dev hash `582f2f85` 不变。本案完成时真实 API 调用尚未进行；实际运行见案例 5。任何 API 数字必须来自 `check_api` + 小样本 pilot 后才允许写入报告。
- **未采纳的建议及原因**：
  1. **用 API 模型替换 4B 作为主结果** → 否决：改变项目资源设定与可复现性；且 API 仍是 text-only，解决不了图表题 ceiling（D-014）。
  2. **先跑全量再判断** → 否决：先 `check_api` 与 pilot 控成本/风险；本案完成时还没有 key，不能伪造 API 结果。

## 案例 5 · 2026-12-16 · API 小样本 pilot 与账户异常处理

- **工具**：DeepSeek Harness 主代理（本机 / 新 ModelArts 实例），阿里云百炼 Qwen3.6-27B API、DeepSeek API。
- **使用模块**：`configs/api_qwen36.yaml`、`configs/api_deepseek.yaml`、`scripts/run_experiment.py`、`scripts/analyze_backbones.py`；结果见 `docs/API_PILOT_ANALYSIS.md`。
- **用途**：按用户要求先跑小样本（dev 前 100 题、4 方法）：DeepSeek 已完成 400/400；Qwen 的 direct/bm25 各 100/100，dense 4/100、hybrid 0/100 时阿里云返回 HTTP 400 `Arrearage`（账户欠费），立即停止 Qwen 进程。
- **验证方式**：先做 `check_api` 1 次 × 2 模型、3 题 × 4 方法 pipeline smoke；检查 JSONL 的 status/usage/finish_reason；结果由 `analyze_backbones.py` 生成，并用 `--min-n 50` 排除 Qwen 未完成的 dense。看到 `Arrearage` 后没有把 error 行当结果，也没有继续重试烧额度；确认旧 `results_dev` 仍完整、未重跑 dev。Qwen 成功调用约 1.03M input tokens，DeepSeek 约 1.15M input tokens。
- **未采纳**：
  1. **因 Qwen 总体 cite_rate 低（direct 0.24 vs 4B 0.44）而改 prompt** → 否决：拆开看，Qwen 在非拒答题中引用 24/25、4B 为 26/26，总体差异主要来自拒答题是否附页码，不应据此改 prompt；这也说明 `cite_rate` 总体指标会混入拒答行为。
  2. **把 100 题 pilot 当最终结论** → 否决：这 100 题来自 14 篇 ≤32K 文档、`trunc_rate=0`，回答不了 direct 长文本截断问题，需另跑长文档子集；
  3. **欠费后继续调用或伪造结果** → 否决：等待用户充值，再续跑。

## 案例 6 · 2026-12-16 · API pilot 续跑与完成

- **工具**：DeepSeek Harness 主代理（贵阳 ModelArts 实例），DeepSeek API、阿里云百炼 Qwen3.6-27B API。
- **使用模块**：`scripts/run_experiment.py`、`scripts/analyze_backbones.py`、`configs/api_qwen36.yaml`；完整结果见 `docs/API_PILOT_ANALYSIS.md`。
- **用途**：用户充值后，在恢复可达的原贵阳实例上续跑 Qwen3.6-27B 的 dense/hybrid，完成 100 题 × 4 方法 × 3 backbone 的小样本对比。
- **验证方式**：续跑日志确认 direct/bm25 各跳过 100 条、dense 重试 96 条（4 条保留）、hybrid 重试 100 条；最终 400/400 ok、0 error。用 `analyze_backbones.py` 重算 Cross-backbone 表；确认主模型未更换、dev 未重跑。续跑前重装了 triton-ascend/ sentence-transformers/PyMuPDF 并验证导入。
- **未采纳**：未在 Qwen 余额未确认时扩大为长文档子集或 test；仅在原 pilot 上补齐缺失方法。长文档子集（11 篇 >32K 文档）留待下一步确认。

## 案例 7 · 2026-12-16 · DeepSeek 版本核查与长文档子集

- **工具**：DeepSeek Harness 主代理（贵阳实例 / 本机）；DeepSeek API、阿里云百炼 Qwen3.6-27B API；DeepSeek 官方 API 文档。
- **使用模块**：`scripts/run_experiment.py`（新增 `--sample-file`）、`scripts/analyze_backbones.py`、`scripts/analyze_results.py`、`data/splits/mmlong_dev_longdoc50.json`、`docs/LONGDOC_ANALYSIS.md`。
- **用途**：回答用户"DeepSeek 接的是 V4.1 吗"，并按用户要求先补长文档子集。
- **验证方式**：
  1. `check_api` 与 DeepSeek pilot 全部 400 条记录的 `returned_model` 均为 `deepseek-flash`；官方 2026-12-14 Change Log 写明 `deepseek-flash` 当前为 DeepSeek-V4.1-Flash-1214。
  2. 先按 D-016 固定 50 题（分层、seed 42，写文件）再跑 API，没有按 API 分数挑题。
  3. Qwen3.6 / DeepSeek 各 50×4 条，最终 200/200 与 200/200 ok、0 error；4B 直接复用 `results_dev` 过滤，不新造数字。
  4. 用 `analyze_backbones.py --sample-file ...` 复核 sample coverage 为 50、三个 backbone 交集 50；本地与远端 82 tests 通过。
- **未采纳的建议及原因**：
  1. **因为配置写 `deepseek-chat` 就认为不是 V4.1** → 否决：API 实际返回模型和官方日志都指向 V4.1-Flash-1214；沿用别名是为了与已完成的 pilot 配置一致，不重跑。
  2. **改成 `deepseek-v4-pro` 或重跑 DeepSeek pilot** → 否决：用户没有要求换 Pro；已完成的结果实际返回同一 `deepseek-flash`，重跑只会消耗额度，不改变模型。
  3. **把 50 题 longdoc 结果外推成全量 dev/test** → 否决：n=50、11 篇文档，只能作为长文档截断情境的证据。

## 案例 8 · 2026-12-16 · FlashRAG 强基线调研与移植

- **工具**：DeepSeek Harness 主代理；RUC-NLPIR/FlashRAG 仓库（commit `8a5fe89`）；Hugging Face 模型下载；本地 Qwen3-4B 与 server 上的 `bge-small-en-v1.5`。
- **使用模块**：`docs/FLASHRAG_STRONG_BASELINES.md`、`configs/strong.yaml`、`src/retrievers/reranker.py`、`src/methods/active.py`、`scripts/run_experiment.py`、`scripts/analyze_results.py`。
- **用途**：回答用户"FlashRAG 能否用于多种强基线"；先梳理其方法类别和可复现性，再移植三条与本项目最终 prompt/32K/打分可比的强基线。
- **验证方式**：
  1. 读仓库 README 的方法表、`baseline_details.md`、`run_exp.py` 和 pipeline 源码；确认 `datasets/`、`indexes/`、`models/` 只有 `.gitkeep`，其默认生成器/检索器与本项目不同。
  2. Rerank 使用 FlashRAG `CrossReranker` 的 query-passage cross-encoder 方式；先用合理/无关两段文本验证 BGE reranker 给出正确排序。
  3. 新方法有单元测试与 `--dry-run`；3 题实际 smoke（`results_strong_smoke`、`results_strong_smoke_ircot`）确认 4B 能运行；本地/远端测试 88 passed。
  4. 100 题 pilot 完成 `rerank`/`iterretgen`/`ircot` 各 100 条（300/300 ok、0 error），每条保留 `intermediate_steps`、总 token/总时延；用 `analyze_results.py --extra-dir ... --pair-reference hybrid` 做配对 bootstrap；结果按原样写入 `docs/FLASHRAG_STRONG_BASELINES.md`。
  5. 没有跑全量 dev/test，也没有用 test 调参。
- **未采纳的建议及原因**：
  1. **直接下载 FlashRAG 的 36 个数据集/Wikipedia 语料来跑它的论文表** → 否决：该克隆中没有这些数据；而且本项目要求单文档 MMLongBench 与已有固定划分/预算可比。
  2. **把 Self-RAG、Ret-Robust、RQRAG、Search-R1 等直接算成同一条 Qwen3-4B 基线** → 否决：这些方法依赖专用训练 checkpoint/RL 模型，名称相同但生成器不同会误导；需要单独实验与说明。
  3. **用 FlashRAG 原始 IRCoT 输出直接当最终答案** → 否决：原版 IRCoT 的答案藏在 thought 里，没有统一的 `[Pages: ...]`；本项目改为 thought 驱动检索、最终仍用统一 answer/citation prompt，保证可比。
  4. **因为 pilot 没有显著提升就删掉强基线或改测试集** → 否决：结果按原样保留，负结果和成本也要报告；是否扩展到全量 dev 待用户确认。

---

## 记录模板

```
## 案例 N · 日期 · 用途类别
- 工具：
- 使用模块：
- 用途：
- 验证方式：（必须写"我怎么确认它是对的"）
- 未采纳的建议及原因：
```
