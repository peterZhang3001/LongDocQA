# 技术决策记录（ADR）

格式：`ID | 决策 | 理由 | 被否决的替代方案 | 影响`

---

## D-001 自行实现 BM25，不依赖 rank_bm25

**决策**：`src/retrievers/bm25.py` 用标准库实现 Okapi BM25（k1=1.5, b=0.75）。

**理由**：`rank_bm25` 最新版为 0.2.2（2022-02），实质停更；我们只需要约 60 行代码；自实现可离线单测、分词规则显式可写进论文。

**否决**：直接用 `rank_bm25`（依赖腐烂风险，且分词不可控）。

**影响**：多 60 行维护成本；换来零外部依赖与可复现的分词定义。需在论文实现细节中说明分词与停用词表。

---

## D-002 评测协议：移植官方打分规则，替换答案抽取器

**决策**：
- MultiFieldQA-en 用 LongBench 官方 token-level F1（`normalize_answer` 后按空格切词，多参考答案取 max）。
- MMLongBench-Doc 用官方 `eval_score.py` 的类型感知规则（Str→ANLS τ=0.5；Int 精确；Float 容差；List 逐项），但**用确定性抽取器替代 GPT-4o 抽取**。

**理由**：官方三阶段协议强制依赖 `OPENAI_API_KEY`（GPT-4o 抽取），课程环境不可用；但直接改用"通用 F1"会既改变量纲又改变语义，导致所有方法被系统性低估、方法间差异被格式噪声淹没。

**否决**：
- 纯字符串 F1（失真严重）；
- 完全自创指标（无法与任何文献对照）；
- 用商业 API（违反预算约束）。

**影响**：得到的数字**不可**直接与官方排行榜比较，论文必须显式声明协议差异，并额外报告"格式合规率"与抽取失败率。

---

## D-003 分块不跨页

**决策**：chunk 严格限制在单页内（`page_start == page_end`）。

**理由**：MMLongBench-Doc 的证据标注是**页级**的。若 chunk 跨页，"检索到的页"与"实际包含答案的页"会产生歧义，从而虚高证据页召回。页内分块让 `chunk → page` 成为单射，指标可解释。

**否决**：固定窗口 + 页码区间记录（跨页 chunk 会让证据召回不可信）。

**影响**：稀疏页会产生很短的 chunk；已在 `stats.json` 中记录 chunk 长度分布。代价可接受。

---

## D-004 chunk 大小用 180 词近似 250 BGE token

**决策**：`chunk_words=180`、`overlap_words=30`，按空白分词计。

**理由**：BGE-small 上限 512 token；英文散文约 1.3–1.5 token/词，180 词 ≈ 250 token，留有充足余量。避免在 CPU 阶段引入 tokenizer 依赖。

**否决**：直接按 embedding token 切（需要 transformers + 模型，违背"CPU 侧零依赖"）。

**影响**：**必须**在 ModelArts 上用真实 tokenizer 校准一次并写回配置（见 RUNBOOK 步骤 3）；论文报告实测 token 分布而非词数。

---

## D-005 RRF 常数 c=60 固定不调

**决策**：Hybrid 的 `c=60` 写死，不做调参。

**理由**：c=60 是 RRF 原论文与 FlashRAG 等实现的默认值；在 dev 集只有约 90 题时调 c 纯属噪声拟合。

**否决**：把 c 放进网格搜索（增加自由度，收益不可证）。

**影响**：少一个需要报告的超参；若审稿追问，以"文献默认值"作答即可。

---

## D-006 弃用 "EA-RAG" 命名，改用 CEBR

**决策**：方法名改为 **CEBR**（Calibrated Evidence-Budget Routing，证据覆盖率校准 + 预算约束路由），不再使用 EA-RAG。

**理由**：
1. "EA-RAG" 缩写已被 Evidence-Anchored RAG 占用；
2. 原三模块（路由 + 动态 K + 验证）是 Self-Route / Adaptive-RAG / CRAG 的并集，直接命名会被质疑创新性；
3. CEBR 把贡献落在"**校准曲线 + 显式预算约束 + 与未校准版本的对照**"上，这是可证伪、可消融的具体机制。

**否决**：继续用 EA-RAG 但在文中声明"仅为内部代号"（答辩时仍需解释与已有工作的区别，且缩写冲突是硬伤）。

**影响**：论文标题与图表全部用 CEBR；相关工作必须正面比较 Self-Route。

---

## D-007 实验采用"原子输出 + 离线重组"

**决策**：对每个样本一次性生成原子输出（Direct、各 K 的检索上下文、检索分数），策略组合（动态 K、路由阈值扫描、消融、oracle 上界）全部在离线阶段从 JSONL 重组，不重复推理。

**理由**：
- 阈值扫描若每次都重跑，成本是 O(阈值数 × 样本数)；
- 重组后为 O(样本数)，且同一份原始 JSONL 能复算出所有表，可复现性更强；
- 使 oracle 路由上界分析变得零成本。

**否决**：每个策略组合独立跑一遍（贵 3–5 倍，且容易因配置漂移而不一致）。

**影响**：`run_experiment.py` 必须把"生成"与"选择"解耦；JSONL 需保存每个原子配置的完整输出与检索结果。

---

## D-008 证据页索引按 0-based 处理，并做运行时检测

**决策**：默认 `evidence_pages` 为 0-based；`prepare_data.py` 用"页号是否越界"投票自动检测，越界则整体平移。

**理由**：实测数据中出现 `"[0]"`，但官方 README 与代码均未明文声明；不同版本可能存在差异。

**否决**：硬编码 0-based（版本变动即静默错误）。

**影响**：`stats.json` 记录 `page_offset_applied` 与投票分布；若投票歧义会打印 WARNING，需要人工确认。

---

## D-009 本地只跑 CPU 路径，推理放 ModelArts

**决策**：项目代码只依赖 `transformers`，不引入 vLLM / FlashAttention；本机（Python 3.14，无 GPU）只做数据、指标、单测。

**理由**：本机 Python 3.14 对 torch 生态过新；DSH 沙箱无外网，无法安装依赖；推理代码保持后端无关，才可随时迁移到 CUDA 或 Ascend。

**否决**：绑定 vLLM（在 Ascend 上不可用，且增加部署风险）。

**影响**：推理速度不是最优，但足够（4B / batch=1）；换来可移植性。

---

## D-011 使用全部可答题，把"能否被文本管线看见"变成分层变量

**决策**：不再按证据模态硬过滤题目。保留全部 859 道可答题（+223 道不可答题），为每题打三个标签：
- `modality`：text / layout / table / chart / figure / mixed / unknown
- `evidence_extractable`：所有证据页的提取字符数是否 ≥ 50
- `answer_verbatim_on_page`：标准答案是否逐字出现在证据页上（仅作诊断，**不用于过滤**）

**理由**：
1. 硬过滤到 131 题会把统计功效压到不可用（dev 只剩 39 题）。
2. 视觉证据题在纯文本管线下必然失败，但这是**所有方法同等失败**，不会系统性地偏袒某一方；把它作为分层变量比删掉更有信息量。
3. `answer_verbatim_on_page` 的命中率只有 24.4%，但它同时被"答案改写""List 型答案""图表内数字"污染，不能当作解析质量的度量。改用页面字符数这一客观量，命中率提升到 70%。

**否决**：只保留严格纯文本 131 题（功效不足）；用答案命中率当过滤器（判据本身有噪声）。

**影响**：主表报全集（1082），headline 结论报 `evidence_extractable=True` 子集（598 道可答），并按 modality 分层；三者都要在论文中说明。

---

## D-012 PDF 解析必须用 PyMuPDF，pypdf 不可用

**决策**：`--pdf-backend` 默认 `pymupdf`，pypdf 仅作为无 PyMuPDF 时的降级选项。

**理由**：实测对比同一批 PDF：
- PyMuPDF：135 篇 / 6,500+ 页全部解析成功，平均 48.4 页/篇，结构化文本完整。
- pypdf：缺 `fontTools` 时大量字体编码告警；遇到 AES 加密 PDF 直接抛 `DependencyError`；整体空页率高得多。

**否决**：pypdf 作为主后端（会引入大量"假失败"，污染所有指标）。

**影响**：环境要求 PyMuPDF；`check_env.py` 会报告是否安装。

---

## D-010 论文主线以 RQ1 为主，CEBR 为增量

**决策**：主结果表第一张是"Direct vs 4 种 RAG 的质量-成本 Pareto"，先回答老师的问题"检索是否优于长上下文"；CEBR 放在其后作为增量贡献。

**理由**：课程原始题目就是 RQ1；若把 CEBR 放主线而它收益很小，整篇论文会失去支撑。RQ1 的结论无论如何都成立且有价值。

**否决**：以自适应方法为主线（高风险：负结果时无话可说）。

**影响**：即使 CEBR 只带来 1–2 个点提升，论文仍有完整叙事；oracle headroom 分析负责解释"为什么提升有限"。

---

## D-013 主实验上下文预算改为 32K，8K/16K 作为预算消融

**发现**：100 题 pilot 中，长文档 `fdac8...pdf`（约 2.1 万 token）在 8K 预算下
`truncation_ratio=0.6201`，即 62% 的正文被截掉；direct 在这类题上不是"长上下文"，
而是"截断后的前缀"。全量统计（按问题加权、词数×1.3 估算）：

| 预算 | 能完整放入的题目比例 |
|---|---|
| 8K | 38.3% |
| 16K | 66.8% |
| 24K | 81.5% |
| 32K | 84.7% |
| 64K | 93.1% |

**决策**：`configs/default.yaml` 的 `max_context_tokens` 设为 **32768**。
超过 32K 的文档仍按 `truncation: head` 截断，记录 `truncated` 与 `truncation_ratio` 并在论文中如实报告；
8K/16K 保留为上下文预算消融（同一套代码，用 `--max-context` 切换）。
64K 用 notebook 的可选探针测显存后再决定是否值得上（可覆盖 93% 的题，但 32GB 卡有风险）。

**附带修复**：`parse_output` 现在会剥掉空的 `[Pages: ]`，`Not answerable [Pages: ]` 正确判为拒答。

**数据限制**：28 篇文档文本提取为 0 token（共 253 题，且 `evidence_extractable` 全为 False），
纯文本方法无法作答；按 D-011 做全量 1082 / 可提取 598 两层报告。

---

## D-013 补充（2026-12-16）：64K 探针 OOM，确认主实验用 32K

`modelarts.bm.npu.arm.1snt9b1`（Ascend 910B4，32 GB HBM，可用 29.49 GiB）上，
用 64K 上下文跑 mmdetection 文档（约 17.5 万 token）：
`RuntimeError: NPU out of memory. Tried to allocate 1.19 GiB (15.95 GiB already
allocated; 20.21 GiB reserved; 352.73 MiB free)`，任何输出都没有生成。

结论：**`max_context_tokens` 固定 32768**（该预算下 100 题 pilot 峰值 9.53 GB）。
>32K 的文档（约 15% 的题）按 head 截断，记录 `truncated`/`truncation_ratio`；
分析时额外报告 "未截断子集" 的 direct 结果。64K 不再尝试，除非换更大显存卡。

---

## D-014（2026-12-16）：API 模型作为 backbone 泛化补充对比，不替换本地 4B 主实验

**背景**：全量 dev 的绝对分约 0.30，用户担心 "4B 正答率低、特别是 direct 长文本"。
核查现有 dev 结果后，需要区分两件事：

1. 在 32K 预算下，四个方法的全量 dev 质量**没有显著差异**：direct 0.296 / bm25 0.295 /
   dense 0.298 / hybrid 0.303，配对 bootstrap 差值 CI 全部跨 0；
2. 绝对分低的主因不是 direct，而是 (a) text-only 管线无法读取图表/图片中的证据
   （figure/chart/mixed 的分数约 0.03–0.09），以及 (b) 过度拒答
   （`is_answerable=True` 子集拒答率 63.6%–69.7%）。

因此，引入 API 模型**不能解决视觉题，但可以检验方法排序与截断结论是否随 backbone
规模保持**，同时提高可提取题上的绝对分。用户提出由外部 GPT 建议增加千问与
DeepSeek 作为并列对比；评估后采纳为**补充实验**。用户随后确认千问模型为
**Qwen3.6-27B**（API model id `qwen3.6-27b`，DashScope/Bailian）。

**决策**：新增两个 API backbone（暂定配置见 `configs/`）：

- Qwen3.6-27B，Alibaba DashScope/Bailian 兼容接口，
  `configs/api_qwen36.yaml`，环境变量 `DASHSCOPE_API_KEY`；
- DeepSeek chat（`deepseek-chat`），`configs/api_deepseek.yaml`，环境变量
  `DEEPSEEK_API_KEY`。

在同一 prompt、同一 32K 预算、同一检索与同一确定性打分下，跑 direct/bm25/dense/hybrid。
**主结果仍以本地 Qwen3-4B-Instruct-2507 为准**；API 结果作为 "backbone 规模/能力泛化"
补充，结果写入独立目录（如 `results_api_qwen36/`、`results_api_deepseek/`），
避免 `analyze_results.py` 按 method 选 run 时把不同 backbone 混在一起。

这里采用的是 **OpenAI-compatible HTTP 协议**（`/chat/completions`），仅作为调用
Qwen/DeepSeek 的传输格式；**不接入任何 GPT 模型**。

**公平性与可复现性约束**：

- 所有 backbone 共享 `src/prompts.py`、同一份 chunk、同一 32K 上下文预算与同一打分规则；
- Qwen3.6-27B 的 tokenizer 与 Qwen3-4B 不同（vocab 248k vs 152k）。为保持各
  backbone 看到**完全相同**的证据页与截断集合，上下文预算仍统一用 Qwen3-4B
  tokenizer 作为固定代理计量；DeepSeek / Qwen3.6-27B 的实际 `prompt_tokens`
  从 API `usage` 记录，并在论文中注明 "预算是 Qwen3-4B-token 口径"。
  这是为跨 backbone 公平性做的有意设计，而非精度误差；
- API 温度固定 0、非流式、单条 user message（与本地 HFGenerator 的单条消息模板对齐）；
  Qwen 在 `api_extra_body` 中关闭 thinking；
- key 只从环境变量读取，不进入 git；`.env*`、`*.key` 已加入 `.gitignore`；
- 每条记录新增 `generation_backend`、`finish_reason`、`returned_model`、`api_request_id`、
  `api_attempts`、`reasoning_chars`；meta 增加 `created_at` 与 endpoint/tokenizer 描述；
- `deepseek-chat` 是滚动 alias，结果里以 `returned_model` + 运行日期为准，报告需固定版本说明；
- API run 的 hash 包含 backend / base_url / tokenizer / temperature / top_p / extra_body；
  为保持已归档 dev 结果可复现，HF 路径的 hash 输入保持不变（仍为 `582f2f85`，已验证）。

**不跑全量**：先 `scripts/check_api.py` 做 1 次连通性调用，再跑小样本 pilot 看分数、成本与
延迟；确认后才决定是否跑全量 dev，test 仍按原计划延后。

**限制**：API 模型仍是 text-only 管线，不能读取图表/图片；预期只改善 text/table 等可提取题，
figure/chart 的天花板不变。API 服务版本漂移属于外部有效性限制，写入报告 "限制" 部分。

**未采纳**：

1. 用 API 模型替换本地 4B 作为主模型 —— 改动项目资源设定与可复现性，且不能解决视觉题；
2. 用 API 模型当裁判替代确定性指标 —— 会改变评测口径，与既有 dev 结果不可比；
3. 先跑全量再判断 —— 先小样本 smoke/pilot 控成本，且当前尚未拿到 key。

---

## D-015（2026-12-16）：不把本地主 backbone 换成 Qwen3.5-4B

**背景**：迁移到广州新实例需要重新下载模型；用户询问是否借机把本地
`Qwen/Qwen3-4B-Instruct-2507` 换成 Qwen3.5 或 Qwen3.6 的 4B。

**核查（2026-12-16）**：

- Qwen 官方发布列表显示：Qwen3.5 的 0.8B/2B/4B/9B 等小模型已发布（2026-03-02）；
  Qwen3.6 当前开源只有 27B 与 35B-A3B（2026-04-16/22），**没有 4B**；
  `Qwen/Qwen3.6-4B` 的 Hugging Face 页面为 404。
- `Qwen/Qwen3.5-4B` 确实存在，但它是**统一的视觉-语言模型**（配置
  `Qwen3_5ForConditionalGeneration`，含 vision encoder），默认 thinking；模型卡给出
  tokenizer 248,320、context 262K；`config.json` 标 `transformers_version: 4.57.0.dev0`。
  当前 ModelArts 环境是 `transformers 4.53.1`，本项目 `HFGenerator` 只用
  `AutoModelForCausalLM` + 单条 text prompt，不能直接换模型路径。
- 换成 Qwen3.5-4B 需要：升级 transformers、改模型加载（VLM/视觉塔）、改 chat template
  关闭 thinking、换 tokenizer 并重做 32K 预算口径。已完成的全量 dev（371×4）、
  pilot（100×4）以及与 API 对比的页选择/截断集合都会失效，需要重跑。
  而且本项目当前是 text-only 管线，不发送图片，视觉题 ceiling 不会因此提高。
- Qwen3.6-4B 不存在，无法作为"同代 4B"备选；若要 Qwen3.5-4B，只能作为新的
  独立 backbone，不能当 drop-in 替换。

**决策**：主 backbone 保持 `Qwen/Qwen3-4B-Instruct-2507`；广州新实例只重新下载
该模型与 `bge-small-en-v1.5`，不重跑已完成的 dev。若后续验证 Qwen3.5-4B，
作为**独立补充 backbone**：优先用 DashScope API（模型名以控制台为准，需账户充值）
跑小样本，或在主线完成后另做本地稳健性检查；不替换主结果、不覆盖已完成 dev。

**依据**：
- Qwen 官方模型列表：https://github.com/QwenLM/Qwen3.5
- Qwen3.5-4B 模型卡：https://huggingface.co/Qwen/Qwen3.5-4B
- Qwen3.5-4B 配置：https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json

---

## D-016（2026-12-16）：长文档子集固定为 dev longdoc50

**背景**：API pilot 的 100 题全部 ≤32K，无法检验 direct 在长文档上被 32K 截断时是否
退化。已有全量 dev（Qwen3-4B）中 94 题 direct 上下文被截断，来自 11 篇 >32K 文档，
且这些文档在 dev 中的全部题目都处于截断状态。

**选择规则（在任何 API 长文档结果生成前固定）**：

- 候选池：`results_dev`（run hash 582f2f85）中 `truncated=true` 的 94 道 dev 题；
- 分层：`doc_id × is_answerable`；每层按比例用 Hamilton 最大余数法分配 50 个名额；
- 层内：按 `sample_id` 排序后 `random.Random(42).shuffle`，取前 `alloc` 个；
- 结果：50 题，43 answerable + 7 unanswerable，覆盖全部 11 篇长文档；
- 文件：`data/splits/mmlong_dev_longdoc50.json`（含逐文档计数、分层计数和完整 sample_ids）。

**执行**：本地 Qwen3-4B 直接复用 `results_dev` 并按 sample-file 过滤，不重跑；
Qwen3.6-27B 与 DeepSeek 在相同 50 题、4 方法、同一 32K 预算下运行。保持全量 dev/test
不动。这是按截断结构做的分层子集，不按 API 分数挑选。结果见
`docs/LONGDOC_ANALYSIS.md`。

---

## D-017（2026-12-16）：DeepSeek 实际为 V4.1 Flash；记录版本但不回改已完成结果

**用户问题**：DeepSeek 接的是不是 V4.1。

**核查（2026-12-16）**：

- `check_api.py` 与 pilot/长文档记录中，API 实际返回的 `returned_model` 均为
  `deepseek-flash`；
- 官方 2026-12-14 更新日志说明 `deepseek-flash` 已更新为
  **DeepSeek-V4.1-Flash-1214**，调用方式与价格不变；
- 官方模型列表现有 ID 是 `deepseek-flash` 与 `deepseek-v4-pro`；V4.1 Pro 不是
  本项目的配置。`configs/api_deepseek.yaml` 使用的 `deepseek-chat` 是兼容别名，
  本轮仍被 API 接受并路由到 `deepseek-flash`。

**决策**：不改主 backbone；已完成的 pilot 与进行中的长文档结果不重跑。报告统一写
"DeepSeek-V4.1-Flash-1214（2026-12-16 调用；API 实际返回 `deepseek-flash`，配置使用
兼容别名 `deepseek-chat`）"，并在每条结果保留 `returned_model`。后续若再开新的
DeepSeek 实验，使用官方 ID `deepseek-flash` 并记录新 run hash。

**依据**：
- DeepSeek API Change Log（2026-12-14）：https://api-docs.deepseek.com/updates/
- DeepSeek Chat Completions API（模型 ID 为 `deepseek-flash` / `deepseek-v4-pro`）：
  https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/

---

## D-018（2026-12-16）：采用三条 FlashRAG 强基线，先跑 100 题 pilot

**背景**：用户在贵阳服务器克隆了 RUC-NLPIR/FlashRAG，询问能否用其中的资源做多种强基线。

**核查**：

- 克隆 commit 8a5fe89，MIT；`datasets/`、`indexes/`、`models/` 只有 `.gitkeep`，
  没有可用的 FlashRAG 预处理数据、索引或 LLaMA 权重；
- README 提供 23 个 RAG works（另有 Naive / Standard RAG）及 7 个 reasoning 方法，
  但默认生成器是 Llama3-8B、检索器是 E5-base、语料是 Wikipedia，不能直接套到
  本项目单文档长 PDF + Qwen3-4B + 32K 的设置；
- 训练型方法（Self-RAG、Ret-Robust、RQRAG、Search-R1 等）和自适应方法
  （Adaptive-RAG/SKR）需要额外 checkpoint/分类器；压缩方法需要 LLMLingua 等模型。

**决策**：不直接安装/运行整个 FlashRAG 的 benchmark，而是移植三种与本项目
final prompt / 32K 预算 / 打分兼容的强基线到现有 `RetrieverKit` 和 runner：

1. `rerank`：hybrid top-20 + `BAAI/bge-reranker-base` cross-encoder（参考 FlashRAG
   CrossReranker），top-5；
2. `iterretgen`：Iter-RetGen 两轮（问题 → 中间答案 → 问题+答案再检索），
   参考 FlashRAG IterativePipeline；
3. `ircot`：IRCoT-style 两轮 thought 检索（参考 FlashRAG IRCOTPipeline），但最终
   答案仍用本项目统一的 answer/citation prompt，避免引用格式不可比。

**范围与公平性**：只跑 dev 前 100 题 pilot，不跑全量 dev/test；与已有
`results_pilot32k` 合并分析，参考方法设为 `hybrid`。所有方法共用 chunk、32K 预算、
最终 prompt 和打分器；中间步骤单独记录。详见
`docs/FLASHRAG_STRONG_BASELINES.md`。

**pilot 结果**：rerank .304、iterretgen .292、ircot .294；相对 hybrid 的点估计均为正
（+.020~+.031），但 95% CI 均跨 0；相对 direct（.309）也均不显著。三条方法保留为
强基线候选，但暂不扩展到全量 dev/test；成本（rerank 检索 4.7s/题、ircot 生成 8.8s）
需要与收益一起报告。


---

## D-019 · 2026-12-18 · 主 backbone 切换为 DeepSeek-V4-Pro（API），4B 结果保留为缩放对照

**背景**：本地 Qwen3-4B 全量 dev 四个基础方法差异不显著（0.295–0.303），主要受过度拒答
（可答题拒答率 63–70%）与视觉题上限影响。用户决定改用更强的 API backbone 重跑主实验：
DeepSeek-V4-Pro（官方 API，model id `deepseek-v4-pro`，显式 `thinking: {"type": "disabled"}`
关闭思考，`temperature=0`）。

**决策**：新建 `configs/api_v4pro.yaml`（extends `api_deepseek.yaml`），预算口径、chunk、
prompt、拒答串和打分规则全部不变（预算仍用 Qwen3-4B tokenizer 代理）。旧 Qwen3-4B 全量
dev 结果（run hash `582f2f85`）不删除，作为 backbone 缩放/泛化对照；Qwen3.6-27B 与
DeepSeek-V4.1-Flash 的 pilot / longdoc50 结果同样保留。每条记录保留 `returned_model`、
`api_request_id`、运行日期（API 模型会随供应商更新，可复现性弱于本地权重，报告需声明）。

**执行**：广州 ModelArts 实例（私钥 `KeyPair-7467.pem`，端口 31351）作为运行节点；上传
最新代码与 `.env`，安装 sentence-transformers 6.3、`triton-ascend==3.2.0`（修复 torch 2.6
与 triton 3.6 冲突），下载 `BAAI/bge-small-en-v1.5` 到 `models/`。3 题 smoke 12/12 ok。
全量 dev 371×4 进行中（direct 371/371 ok；bm25 中途因账户欠费产生 402 error 行，充值后
按 resume 逻辑删除 error 行并重跑，当前全部 ok）。

## D-020 · 2026-12-18 · 主数据集改用预注册文本证据平衡口径；新增 LongBench NarrativeQA

**背景**：MMLongBench-Doc dev 371 题中 `subset=visual` 占 188 题（51%），其中
chart+figure 89 题；text-only 管线对这些题存在与方法无关的天花板，稀释方法差异。

**决策**：
1. MMLongBench-Doc 主分析口径预注册为 **balanced text-centric**：
   `modality in {text, table, layout}` 的可答题 + 全部不可答题（保留拒答维度）。
   dev **199 题**（122 可答 + 77 不可答，42 篇文档），test **330 题**（184 + 146，90 篇）；
   文件 `data/splits/mmlong_dev_textbalance.json`、`mmlong_test_textbalance.json`。
   另有纯可答版 dev 123 题（`mmlong_dev_textbalance_ansonly.json`）。全量 371/711 结果
   继续报告作附录，不按分数挑题。
2. 新增第二个纯文本长文档数据集 **LongBench NarrativeQA**（200 题，single-doc，平均
   18,395 词/题，最大 36,401 词，与 32K 预算形成真实截断压力）：`prepare_data.py`
   新增 `narrativeqa`，`run_experiment.py` 支持 `--dataset narrativeqa`（LongBench token-F1）。
   在本机/远端按 `seed=42, dev_ratio=0.3` 固定划分为 **60 dev / 140 test**；
   数据来自 LongBench `data.zip`（hf-mirror），raw 文件 `data/raw/LongBench/narrativeqa.jsonl`。
3. FlashRAG 仓库（`https://github.com/RUC-NLPIR/FlashRAG.git`）已在广州实例 clone 到
   `/home/ma-user/work/FlashRAG`（depth 1）；其 `datasets/indexes/models` 仍为空目录，
   仅作为方法参考与强基线代码来源。其 HF 数据集多为多文档开放域检索 QA，不用于主实验。
