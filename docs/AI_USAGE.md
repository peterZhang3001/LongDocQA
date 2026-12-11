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
