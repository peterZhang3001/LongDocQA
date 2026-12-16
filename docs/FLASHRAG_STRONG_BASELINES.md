# FlashRAG 强基线调研与实现

**仓库**：https://github.com/RUC-NLPIR/FlashRAG ，服务器克隆 commit `8a5fe89`，MIT License。
**用途**：为本项目的 RAG 基线增加检索/推理侧的强基线；不改变主实验的本地
Qwen3-4B、chunk、32K 预算、最终 prompt 和打分口径。

## 仓库里实际有什么

克隆中的 `datasets/`、`indexes/`、`models/` 都只有 `.gitkeep`，**没有预处理的
MMLongBench 数据、Wikipedia 索引或已下载的 LLaMA/检索器权重**。因此不能把 FlashRAG
的论文表直接当成本项目基线；真正可复用的是：

- 23 个已实现 RAG works（README 表，另有 Naive Generation / Standard RAG 两行），
  其中含 7 个 reasoning-based 方法；
- 组件代码：CrossReranker / BiReranker、检索器、生成器、refiner、judger；
- 各方法的 prompt、迭代/分支/条件控制流程。

FlashRAG 的默认设置是 E5-base-v2 检索、Llama3-8B-instruct 生成、Wikipedia 语料，
与本项目的“单文档长 PDF + Qwen3-4B + 32K”不同。因此这里的强基线是**按其方法机制
移植**到 LongDocQA，而不是直接套用论文数字。

## 强基线种类梳理

| 类别 | FlashRAG 中的代表方法 | 关键资源需求 | 本项目可行性 |
|---|---|---|---|
| 检索/重排增强 | Standard RAG、AAR-Contriever、CrossReranker | 检索器/重排器权重 | **可行**：用 hybrid top-20 + BGE cross-encoder |
| 主动迭代检索 | Iter-RetGen、IRCoT、FLARE、Self-Ask、RQRAG | 生成循环；部分需 logprob 或训练模型 | **Iter-RetGen、IRCoT 可行**；FLARE 需 token logprob；RQRAG 需权重 |
| 分支/集成 | SuRe、REPLUG | 多次生成、候选打分或词表概率 | 机制可行但成本高，本轮未做 |
| 条件/自适应 | SKR、Adaptive-RAG | 训练好的分类器/编码器 | 缺官方/可用分类器，本轮未做；与本项目 CEBR 的预算路由不同 |
| 上下文压缩 | LongLLMLingua、RECOMP、Selective-Context | Llama2-7B、RECOMP 权重、GPT2 等压缩模型 | 缺压缩模型；且本项目 top-5 语境仅约 1.4K tokens，压缩优先级低 |
| 自反思/训练型 | Self-RAG、Ret-Robust、Spring | 专用 checkpoint / LoRA / virtual token | 缺权重，且需要与当前生成器不同的训练/解码接口 |
| RL 推理型 | Search-R1、R1-Searcher、O2-Searcher、AutoRefine、ReaRAG、CoRAG、SimpleDeepSearcher | 专用 RL 模型、工具调用/长推理 prompt | 当前不可直接复现；会改变任务协议 |

这里的“强基线”不是简单加一个检索器，而是相对 direct / bm25 / dense / hybrid 增加
一个更强的检索或推理组件。本轮先做三种能与我们现有生成器和评测口径对齐的方法。

## 本轮实现（两条检索线和一条推理线）

1. **Rerank（检索侧）**：hybrid 检索 top-20 → `BAAI/bge-reranker-base` cross-encoder
   重排 → top-5。实现参考 FlashRAG `flashrag/retriever/reranker.py` 的
   `CrossReranker`，但用本项目 `RetrieverKit` 包装；重排模型懒加载。
2. **Iter-RetGen（循环式）**：按 FlashRAG `IterativePipeline`：
   问题 → 初次检索/生成中间答案 → `问题 + 中间答案` 再检索 → 用原始问题、
   最终检索上下文生成最终答案。`rounds=2`，两轮都用同一完整答案 prompt。
3. **IRCoT-style（推理循环）**：按 FlashRAG `IRCOTPipeline`：
   初始检索 → 生成一句 thought → 用 thought 再检索（最多 2 次）→ 用原始问题和
   同一最终答案 prompt 输出答案。最终上下文用 RRF 合并多步检索结果。
   与原版 IRCoT 的差异：最终答案不直接取 thought 中的答案，而是用本项目统一的
   answer/citation prompt，这样页面引用和打分才与其它方法可比。

**公平性**：所有方法共用同一 chunk 集、`top_k=5`、`max_context_tokens=32768`、
`max_new_tokens=128`、贪心解码、同一最终 prompt、同一打分器。只有检索/中间步骤不同；
中间步骤的 token、轮数和请求元数据都写入每条预测记录（`intermediate_steps`），
IRCoT 的最终 prompt 和最终答案格式没有改动。Rerank 的检索时间包含重排器推理；
首个问题包含一次性的模型加载时间。

## 资源与运行记录

- 新增 `configs/strong.yaml`（继承 `default.yaml`），新增
  `src/retrievers/reranker.py`、`src/methods/active.py`；
- 下载 `BAAI/bge-reranker-base` 到 `/home/ma-user/work/models/bge-reranker-base`
  （约 2.1GB，含 safetensors + bin；不入仓）；
- 先跑 3 题 smoke（`results_strong_smoke`、`results_strong_smoke_ircot`），再跑
  dev 前 100 题 pilot（`results_strong_pilot100`）；**未跑全量 dev/test**。
  新增 6 项单元测试，本地/远端 **88 passed**；`--dry-run` 也覆盖了三条新方法。

## 100 题 pilot 结果

与已有 `results_pilot32k` 合并，同一批 dev 前 100 题、本地 Qwen3-4B；3 条新方法
各 100 条，0 error。run hash：`rerank=b2044647`、`iterretgen=de2dbdc8`、
`ircot=b56ef26e`。完整逐题结果和 `analysis.md` / `analysis_direct.md` 在远程
`results_strong_pilot100/`。

| method | score | tokens | gen_s | retrieval_s | refused |
|---|---:|---:|---:|---:|---:|
| direct | **0.309** | 9310.8 | 2.707 | 0.533 | 0.740 |
| bm25 | 0.272 | 949.1 | 1.985 | 0.010 | 0.770 |
| dense | 0.261 | 939.9 | 1.336 | 0.076 | 0.850 |
| hybrid | 0.273 | 968.9 | 1.842 | 0.029 | 0.830 |
| rerank | 0.304 | 960.5 | 1.328 | 4.697 | 0.760 |
| iterretgen | 0.292 | 1940.6 | 2.916 | 0.061 | 0.820 |
| ircot | 0.294 | 2825.6 | 8.810 | 0.092 | 0.800 |

配对 bootstrap（n=100；strong − hybrid，CI 为 95%）：

- rerank − hybrid：**+0.031**（−0.011 ~ +0.080）
- iterretgen − hybrid：**+0.020**（−0.000 ~ +0.046）
- ircot − hybrid：**+0.022**（−0.004 ~ +0.056）
- direct − hybrid：**+0.036**（−0.015 ~ +0.094）

相对 direct 的配对差（n=100）：

- direct − rerank：+0.005（−0.044 ~ +0.055）
- direct − iterretgen：+0.017（−0.031 ~ +0.068）
- direct − ircot：+0.014（−0.028 ~ +0.061）

## 观察

- **没有一条强基线在 100 题 pilot 上显著超过 hybrid，也没有显著超过 direct。**
  rerank 的点估计最接近直接长上下文（0.304 vs 0.309），但 CI 仍跨 0；
  iterretgen 与 ircot 的点估计约 0.292–0.294。100 题的功效不足，不能据此断言
  全量 dev 上没有差异。
- 在 `evidence_extractable=True` 子集（n=46）上，direct 0.215、rerank 0.204、
  ircot 0.183、iterretgen 0.179、bm25 0.179、hybrid 0.136、dense 0.134；
  direct−hybrid 的 CI 为 +0.009~+0.168（显著），strong 方法相对 hybrid 仍是
  正向但 CI 多跨 0。
- 这三条方法确实比 hybrid 贵：rerank 的 cross-encoder 推理使 retrieval_s 从
  0.029 升到 4.697；iterretgen 的 token 约 1.9K；ircot 约 2.8K、generation 8.8s。
  在没有显著质量收益的 100 题上，不能只看“更强方法”而忽略成本。
- 这与之前的结论一致：**当文档完整放进 32K 时，direct 仍然很强**；强 RAG 方法
  主要应在 direct 会被截断的长文档场景验证（`docs/LONGDOC_ANALYSIS.md`）。
  本次没有把强基线跑在 longdoc50 或全量 dev 上，不能外推。

## 未做/下一步

- 未做 Self-RAG、Ret-Robust、RQRAG、Search-R1 等：缺训练权重，直接换会造成
  “方法名字相同但模型不同”的不可比结果；若需要，应作为独立实验并明确写出 checkpoint。
- 未做 Adaptive-RAG：缺少稳定且可复现的分类器权重，且与本项目 CEBR 的
  32K 预算路由问题不同。
- 下一步可在用户明确同意后，把三条强基线扩展到全量 dev，再决定是否进 test；
  本次只证明实现可运行并给出小样本配对比较。
