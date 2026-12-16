# API backbone 小样本 pilot（2026-12-16）

**数据**：MMLongBench-Doc dev 前 100 题（14 篇文档；全部 ≤32K，trunc_rate=0）。
**结果目录**（新实例 `/home/ma-user/work/`）：`results_pilot32k`（本地 Qwen3-4B）、
`results_api_qwen36`（DashScope Qwen3.6-27B）、`results_api_deepseek`（DeepSeek chat）。
**设置**：4 方法；`max_context_tokens=32768`、`max_new_tokens=128`、`temperature=0`；
上下文预算用固定 Qwen3-4B tokenizer 代理（D-014）。
**未完成项**：Qwen3.6-27B 的 dense 只有 4/100 成功、hybrid 0/100；原因是阿里云百炼账户
欠费（HTTP 400 `Arrearage`），不是代码或模型错误。下表用 `--min-n 50` 去掉了
Qwen3.6-27B/dense（n=4）这组；Qwen 的 dense/hybrid 充值后可在原目录续跑。
**重要限制**：该 100 题只来自 14 篇文档且全部能放进 32K，**没有覆盖 >32K 的
direct 截断情境**；长文本子集需要另跑。本表是小样本，不是正式 dev/test 结果。

min-n=50; dropped groups: ['Qwen3.6-27B/dense (n=4)']

## Sample coverage

- Qwen3-4B: unique sample_ids per method = {'bm25': 100, 'dense': 100, 'direct': 100, 'hybrid': 100}
- Qwen3.6-27B: unique sample_ids per method = {'bm25': 100, 'direct': 100}
- DeepSeek-chat: unique sample_ids per method = {'bm25': 100, 'dense': 100, 'direct': 100, 'hybrid': 100}
- intersection of sample_ids across backbones: 100

## Overall by backbone and method

| backbone | method | n | tokens | gen_s | score | trunc_rate | refused | cite_rate | length_rate |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | direct | 100 | 9310.800 | 2.707 | 0.309 | 0.000 | 0.740 | 0.440 |  |
| Qwen3-4B | bm25 | 100 | 949.100 | 1.985 | 0.272 | 0.000 | 0.770 | 0.570 |  |
| Qwen3-4B | dense | 100 | 939.900 | 1.336 | 0.261 | 0.000 | 0.850 | 0.460 |  |
| Qwen3-4B | hybrid | 100 | 968.900 | 1.842 | 0.273 | 0.000 | 0.830 | 0.530 |  |
| Qwen3.6-27B | direct | 100 | 9314.200 | 3.447 | 0.351 | 0.000 | 0.750 | 0.240 | 0.000 |
| Qwen3.6-27B | bm25 | 100 | 962.100 | 3.908 | 0.315 | 0.000 | 0.820 | 0.180 | 0.000 |
| DeepSeek-chat | direct | 100 | 8810.800 | 0.616 | 0.332 | 0.000 | 0.510 | 0.640 | 0.000 |
| DeepSeek-chat | bm25 | 100 | 903.500 | 0.587 | 0.295 | 0.000 | 0.620 | 0.660 | 0.000 |
| DeepSeek-chat | dense | 100 | 887.400 | 0.912 | 0.263 | 0.000 | 0.640 | 0.630 | 0.000 |
| DeepSeek-chat | hybrid | 100 | 920.200 | 0.844 | 0.245 | 0.000 | 0.690 | 0.660 | 0.000 |

Note: `tokens` are model-specific API/HF usage counts; the 32K context budget itself is selected with the fixed Qwen3-4B tokenizer (D-014). `length_rate` is the share of API responses hitting max_new_tokens; it is blank for local HF runs which did not record finish_reason.

## Within-backbone paired bootstrap (direct - RAG)


### Qwen3-4B

- direct - bm25  : +0.036  95%CI=(-0.006, +0.084)  n=100
- direct - dense : +0.047  95%CI=(-0.007, +0.107)  n=100
- direct - hybrid: +0.036  95%CI=(-0.015, +0.094)  n=100

### Qwen3.6-27B

- direct - bm25  : +0.036  95%CI=(-0.014, +0.090)  n=100

### DeepSeek-chat

- direct - bm25  : +0.037  95%CI=(-0.012, +0.092)  n=100
- direct - dense : +0.070  95%CI=(+0.002, +0.141)  n=100
- direct - hybrid: +0.087  95%CI=(+0.034, +0.149)  n=100

## Cross-backbone paired bootstrap (backbone - Qwen3-4B)


### direct

- Qwen3.6-27B - Qwen3-4B: +0.042  95%CI=(-0.001, +0.092)  n=100
- DeepSeek-chat - Qwen3-4B: +0.024  95%CI=(-0.039, +0.090)  n=100

### bm25

- Qwen3.6-27B - Qwen3-4B: +0.043  95%CI=(-0.001, +0.093)  n=100
- DeepSeek-chat - Qwen3-4B: +0.023  95%CI=(-0.026, +0.077)  n=100

### dense

- DeepSeek-chat - Qwen3-4B: +0.001  95%CI=(-0.046, +0.052)  n=100

### hybrid

- DeepSeek-chat - Qwen3-4B: -0.027  95%CI=(-0.074, +0.018)  n=100

## 观察（仅就该 100 题）

- 三种 backbone 上 direct 都高于 bm25，但 direct−bm25 的 95% CI 均跨 0；
  DeepSeek 的 direct−dense（+0.070）和 direct−hybrid（+0.087）CI 不跨 0。
- DeepSeek 在 `is_answerable=True` 题的拒答率明显低于 4B（direct 45.5% vs 68.8%）；
  Qwen3.6 direct 为 67.5%，接近 4B。总体 `cite_rate` 会被拒答题是否附页码影响：
  Qwen3.6 direct 总体 0.24、4B 0.44，但在非拒答题中 Qwen 24/25、4B 26/26 都给出引用，
  不能把总体差异读成格式遵从差异。
- 相对 4B 的 direct 提升：Qwen3.6 +0.042（CI -0.001~+0.092）、DeepSeek +0.024
  （CI -0.039~+0.090）；n=100 且只有 14 篇文档，不能据此判定更强 backbone 带来显著提升。
- 由于本子集 trunc_rate=0，**不能**回答“更长 backbone 是否仍会在 direct 被 32K 截断时退化”。

## 下一步

1. 给 DashScope 账户充值；在原目录重跑同一命令即可续跑 Qwen dense/hybrid
   （runner 会删除 error 行并重试，已 ok 的记录跳过）。
2. 从 dev 的 94 道 direct 截断题（11 篇文档）取一个小样本（建议约 50 题）跑 API backbone，
   检验长文本下 direct 是否退化；DeepSeek 可先跑，Qwen 待充值。
3. 暂不跑全量 dev/test。
