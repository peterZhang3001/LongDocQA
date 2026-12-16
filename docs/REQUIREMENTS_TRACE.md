# 要求追踪表（Requirements Traceability）

对照 `深度学习课程大作业要求v2.pdf`（张帆进，2026）。**每完成一项就更新状态**，避免最后才发现漏项。

状态：`done` 已交付 / `wip` 进行中 / `todo` 未开始

| ID | 课程要求 | 状态 | 证据文件 | 验收方式 |
|---|---|---|---|---|
| R1 | 选题走长文档方向，比较长上下文/分块检索/证据引用/拒答 | wip | `README.md`, `configs/default.yaml` | 4 方法 + CEBR 均已定义 |
| R2 | 公开合法数据 + 许可证说明 | done | `README.md` 数据表；`scripts/download_data.py` | CC BY-NC 4.0 / MIT 已注明 |
| R3 | ≥3 个可复现基线，说明模型版本与推理设置 | wip | `configs/default.yaml`（model/dtype/decoding）；`configs/strong.yaml`；`configs/api_*.yaml`；`docs/FLASHRAG_STRONG_BASELINES.md` | 4 基线（direct/bm25/dense/hybrid）+ 3 条强基线（rerank/iterretgen/ircot）；API backbone 作为补充对比 |
| R4 | ≥2 数据集；固定划分、提示词、预算 | done | `data/splits/*.json` | mmlong 371/711（doc 级）、mfqa 45/105，seed=42 |
| R5 | 预先定义指标：任务 + 成本 | done | `src/metrics.py`, `configs/default.yaml` | 88 项单元测试通过 |
| R6 | 消融：去掉检索/验证器/增强模块 | todo | `docs/EXPERIMENT_PLAN.md`（待写） | 需定义每个消融的**替换行为** |
| R7 | ≥3 个失败案例 + 失败类型与适用边界 | todo | `docs/FAILURE_CASES.md`（待写） | 人工分析，含 EA-RAG 失败案例 |
| R8 | 固定种子，保存配置/日志/依赖/原始结果 | wip | `src/utils.py`, `logs/env_report.json`, `data/splits/` | JSONL + config hash |
| R9 | 中文 LaTeX 论文结构（含贡献 2–3 点、≥10 篇相关工作、伪代码） | todo | `report/`（待建） | 按 PDF P8 逐节核对 |
| R10 | AI 使用记录 ≥3 案例（工具/模块/用途/验证/未采纳建议） | wip | `docs/AI_USAGE.md` | 每阶段追加，不事后补写 |
| R11 | 2 人分工可核验 + Git commit | wip | 本仓库 commit 历史 | 每次提交带 author |
| R12 | 提交物：代码/依赖/README/LaTeX+PDF/配置日志/PPT/AI 说明/分工/失败案例/复现命令 | wip | 见 `README.md` | 期末清单核对 |
| R13 | 免训练类也必须有实验设计 | wip | `docs/EXPERIMENT_PLAN.md` | 主实验/消融/分层/敏感性四组 |

## 关键风险登记

| 风险 | 影响 | 缓解 |
|---|---|---|
| DSH 沙箱无外网，无法下载数据/模型 | Phase 1 阻塞 | 数据管线脚本交由你在本机/ModelArts 执行 |
| 本机 Python 3.14 过新，torch 无 wheel | 本地无法跑推理 | 用 3.11/3.12 建 venv；推理只在 ModelArts |
| MMLongBench-Doc 纯文本子集仅约 305 题 | dev 集过小 | 文档级 5-fold CV；只保留 1 个可调阈值 |
| 官方评测依赖 GPT-4o | 无法直接复现官方分数 | 用 ANLS 家族 + 本地抽取器，并声明协议差异 |
| 4B 模型长上下文能力弱 | 结论混杂 | 单独报告"完整可容纳"子集；用 API 的 Qwen3.6-27B / DeepSeek 做 backbone 泛化补充（D-014） |
| 数据版本变动（1091 vs 1082 题） | 结果不可复现 | 固定 `MMLONG_COMMIT.txt` 中的 commit |
