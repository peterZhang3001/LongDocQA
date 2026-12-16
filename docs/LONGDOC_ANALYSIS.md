# 长文档子集分析（2026-12-16，已完成）

## 目的

API pilot 的 100 题全部能放入 32K，回答不了"direct 在长文档被截断时是否退化"。
本子集从 MMLongBench-Doc **dev** 中 direct 上下文会被 32K 预算截断的题目里抽取 50 题，
在同一批题上比较 direct / bm25 / dense / hybrid，并检查该结论是否随 backbone 保持。
**不是全量 dev，也没有跑 test。**

## 子集与选择规则（预注册，见 D-016）

- 候选池：`results_dev`（Qwen3-4B，run hash 582f2f85）中 `truncated=true` 的 94 道 dev 题；
- 这些题来自 11 篇文档，且这些文档在 dev 中的全部题目都被截断；
- 分层：`doc_id × is_answerable`，Hamilton 最大余数法分配 50 个名额；
- 层内按 `sample_id` 排序后 `random.Random(42).shuffle`；
- 最终 50 题：**43 answerable + 7 unanswerable**，覆盖全部 11 篇文档；
- 文件：`data/splits/mmlong_dev_longdoc50.json`。对 Qwen3-4B 直接复用 `results_dev`
  并按 sample-file 过滤，不重跑；Qwen3.6-27B 与 DeepSeek 在相同 50 题上跑 4 方法。

运行设置与全量 dev 相同：`max_context_tokens=32768`、`max_new_tokens=128`、
`temperature=0`、固定 Qwen3-4B tokenizer 预算、同一 prompt / chunk / 打分。
Qwen3.6-27B 关闭 thinking；DeepSeek 的实际返回模型是 `deepseek-flash`，即
DeepSeek-V4.1-Flash-1214（见 D-017）。

## 结果

结果目录（原贵阳实例 `/home/ma-user/work/`）：

- `results_dev`：Qwen3-4B，run hash 582f2f85（全量 dev 的 50 题子集）；
- `results_longdoc_api_qwen36`：Qwen3.6-27B，run hash deadafcf（50×4，0 error）；
- `results_longdoc_api_deepseek`：DeepSeek-V4.1-Flash，run hash 1aa29cad（50×4，0 error）。

| backbone | method | n | tokens | gen_s | score | trunc_rate | refused | cite_rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | direct | 50 | 32637.4 | 7.736 | 0.191 | 1.000 | 0.760 | 0.860 |
| Qwen3-4B | bm25 | 50 | 1472.4 | 1.947 | 0.291 | 0.000 | 0.600 | 0.700 |
| Qwen3-4B | dense | 50 | 1657.7 | 1.668 | 0.371 | 0.000 | 0.640 | 0.620 |
| Qwen3-4B | hybrid | 50 | 1526.6 | 1.902 | 0.351 | 0.000 | 0.620 | 0.680 |
| Qwen3.6-27B | direct | 50 | 32690.5 | 11.466 | 0.259 | 1.000 | 0.760 | 0.240 |
| Qwen3.6-27B | bm25 | 50 | 1486.3 | 2.958 | 0.372 | 0.000 | 0.640 | 0.360 |
| Qwen3.6-27B | dense | 50 | 1670.9 | 1.780 | 0.393 | 0.000 | 0.620 | 0.380 |
| Qwen3.6-27B | hybrid | 50 | 1541.1 | 6.069 | 0.360 | 0.000 | 0.580 | 0.420 |
| DeepSeek-V4.1-Flash | direct | 50 | 30746.5 | 0.959 | 0.202 | 1.000 | 0.580 | 0.820 |
| DeepSeek-V4.1-Flash | bm25 | 50 | 1364.2 | 0.597 | 0.342 | 0.000 | 0.580 | 0.940 |
| DeepSeek-V4.1-Flash | dense | 50 | 1497.7 | 0.698 | 0.387 | 0.000 | 0.360 | 0.740 |
| DeepSeek-V4.1-Flash | hybrid | 50 | 1400.0 | 0.693 | 0.387 | 0.000 | 0.440 | 0.880 |

### 同一 backbone 内的配对 bootstrap（direct − RAG，n=50）

- Qwen3-4B：direct−bm25 −0.100（95%CI −0.208~+0.000，边缘/跨 0）；
  direct−dense −0.180（−0.300~−0.060，显著）；direct−hybrid −0.160（−0.280~−0.048，显著）。
- Qwen3.6-27B：direct−bm25 −0.113（−0.233~−0.001，显著）；
  direct−dense −0.134（−0.254~−0.020，显著）；direct−hybrid −0.101（−0.220~+0.016，跨 0）。
- DeepSeek-V4.1-Flash：direct−bm25 −0.140（−0.260~−0.031，显著）；
  direct−dense −0.184（−0.315~−0.064，显著）；direct−hybrid −0.185（−0.316~−0.062，显著）。

### 跨 backbone 的配对 bootstrap（backbone − Qwen3-4B，n=50）

- direct：Qwen3.6 +0.068（95%CI −0.024~+0.175）；DeepSeek +0.011（−0.069~+0.100）；
- bm25：Qwen3.6 +0.081（+0.020~+0.161，显著）；DeepSeek +0.052（−0.026~+0.140）；
- dense：Qwen3.6 +0.022（−0.049~+0.099）；DeepSeek +0.015（−0.071~+0.107）；
- hybrid：Qwen3.6 +0.009（−0.060~+0.080）；DeepSeek +0.036（−0.055~+0.134）。

## 解释

- 这 50 题上 direct 全部触发截断（trunc_rate=1.0），RAG 方法全部不截断（0.0）。
  direct 的分数为 0.191（4B）/ 0.259（Qwen3.6）/ 0.202（DeepSeek），均低于同一批题上的
  dense；4B 与 DeepSeek 的 dense/hybrid 优势尤其清楚（direct−dense/hybrid 的 CI 不跨 0）。
  这与 pilot 中"全部能容纳时 direct 最高"形成对照：pilot 没有截断情境，两个子集的题目也
  不同，因此不能把绝对分数直接相减当因果效应，但子集内部的配对比较是公平的。
- 把 backbone 从 4B 换成 Qwen3.6-27B 或 DeepSeek V4.1 Flash，在 direct 上的差值为
  +0.068 / +0.011，95% CI 都跨 0。**在长文档截断条件下，换更强 backbone 不能替代检索**。
  Qwen3.6 的 bm25 相对 4B 有 +0.081 的显著提升（CI 0.020~0.161），但这不是 direct 的结论。
- direct 的 token 成本约 31K–33K/题，RAG 约 1.4K–1.7K/题，差约 20 倍；direct 在本子集上
  不仅质量更低，成本也高得多。Qwen3.6 的生成延迟（direct 11.5s、hybrid 6.1s）明显高于
  DeepSeek（0.6–1.0s），但两者在该子集上的质量接近。
- 拒答：4B/Qwen3.6 的 direct 拒答率均为 0.760，DeepSeek 为 0.580；同一批题上 dense 的
  拒答率为 0.640 / 0.620 / 0.360（4B/Qwen/DeepSeek）。direct 的拒答仍高于 dense/hybrid，
  而 `is_answerable=True` 的题型上仍有明显过度拒答。拒答与质量是两件事，报告需要分开。
- `cite_rate` 为总体比例，受拒答题是否附带页码影响（例如 Qwen3.6 direct 的总体
  cite_rate 仅 0.240）；不能直接把它当作格式遵从率。
- 局限：n=50、11 篇文档；该子集按 4B 的截断标记和文档/答案性分层选出，不代表全部 dev；
  所有 backbone 都是 text-only，图表题上限未变；API 版本会随供应商更新，需保留运行日期与
  `returned_model`。

## 下一步

- CEBR 的预算路由/校准、消融和失败案例继续推进；全量 dev/test 仍等用户明确同意后再跑。
