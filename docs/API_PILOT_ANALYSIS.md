# API backbone 小样本 pilot（2026-12-16，已完成）

**数据**：MMLongBench-Doc dev 前 100 题（14 篇文档；全部 ≤32K，trunc_rate=0）。
**结果目录**（原贵阳实例 `/home/ma-user/work/`）：`results_pilot32k`（本地 Qwen3-4B）、
`results_api_qwen36`（DashScope Qwen3.6-27B）、`results_api_deepseek`（DeepSeek chat）。
**设置**：4 方法；`max_context_tokens=32768`、`max_new_tokens=128`、`temperature=0`；
上下文预算用固定 Qwen3-4B tokenizer 代理（D-014）。
**状态**：3 个 backbone × 4 方法 × 100 题全部完成；Qwen3.6-27B 在 2026-12-16 晚充值后
补跑 dense/hybrid（此前因 HTTP 400 `Arrearage` 中断，错误行已自动重试）。
**DeepSeek 版本**：配置使用兼容别名 `deepseek-chat`；400 条 API 记录的实际
`returned_model` 均为 `deepseek-flash`。按官方 2026-12-14 更新日志，当前
`deepseek-flash` 指向 **DeepSeek-V4.1-Flash-1214**；不是 V4.1 Pro
（Pro 的 API ID 为 `deepseek-v4-pro`）。本批运行日期为 2026-12-16。详见 D-017。
**重要限制**：这 100 题只来自 14 篇文档且全部能放进 32K，**没有覆盖 >32K 的
direct 截断情境**；已在 `docs/LONGDOC_ANALYSIS.md` 补跑 50 题长文档子集。
本表是小样本，不是正式 dev/test 结果。

## Sample coverage

- Qwen3-4B: unique sample_ids per method = {'bm25': 100, 'dense': 100, 'direct': 100, 'hybrid': 100}
- Qwen3.6-27B: unique sample_ids per method = {'bm25': 100, 'dense': 100, 'direct': 100, 'hybrid': 100}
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
| Qwen3.6-27B | dense | 100 | 953.000 | 4.124 | 0.274 | 0.000 | 0.860 | 0.150 | 0.000 |
| Qwen3.6-27B | hybrid | 100 | 982.300 | 5.929 | 0.293 | 0.000 | 0.840 | 0.170 | 0.000 |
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
- direct - dense : +0.078  95%CI=(+0.030, +0.132)  n=100
- direct - hybrid: +0.059  95%CI=(+0.010, +0.115)  n=100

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

- Qwen3.6-27B - Qwen3-4B: +0.012  95%CI=(-0.028, +0.056)  n=100
- DeepSeek-chat - Qwen3-4B: +0.001  95%CI=(-0.046, +0.052)  n=100

### hybrid

- Qwen3.6-27B - Qwen3-4B: +0.020  95%CI=(-0.019, +0.060)  n=100
- DeepSeek-chat - Qwen3-4B: -0.027  95%CI=(-0.074, +0.018)  n=100

## 观察（仅就该 100 题）

- 三个 backbone 上 direct 都是最高分；direct−bm25 的 95% CI 均跨 0。
- Qwen3.6-27B 的 direct−dense +0.078（CI 0.030~0.132）、direct−hybrid +0.059
  （CI 0.010~0.115）不跨 0；DeepSeek 的 direct−dense +0.070（0.002~0.141）、
  direct−hybrid +0.087（0.034~0.149）不跨 0；本地 4B 的 direct−RAG 差值均不显著。
- 相对 4B 的 direct：Qwen3.6 +0.042（CI -0.001~+0.092，边缘）、DeepSeek +0.024
  （CI 跨 0）；bm25 为 +0.043 / +0.023。n=100 且只有 14 篇文档，不能据此判定更强
  backbone 显著更好。
- 拒答率：4B direct 0.740、Qwen3.6 direct 0.750、DeepSeek direct 0.510；
  DeepSeek 在 `is_answerable=True` 上的 direct 拒答率 45.5%（4B 68.8%）。
- 引用：总体 `cite_rate` 受拒答题是否附页码影响；非拒答题中 Qwen3.6 direct 24/25、
  4B 26/26 都给出引用，不能把总体差异当作格式遵从差异。
- 三种 backbone 的 `trunc_rate` 都是 0，**不能**回答 direct 在长文档上被 32K 截断时
  是否退化；需要长文档子集。

## 下一步

1. 长文档 50 题子集已完成（见 `docs/LONGDOC_ANALYSIS.md`）：在该子集上 direct 均被截断，
   且显著低于 dense/hybrid；换 backbone 未能消除该差距。
2. 暂不跑全量 dev/test；CEBR 与其余实验另行推进。
