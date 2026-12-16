# ModelArts 使用手册（什么时候用、怎么用、怎么不烧钱）

## 一句话答案

**只有在"需要让 Qwen3-4B 做一次前向"的时候才用 ModelArts。**
在此之前的所有工作——下载、PDF 解析、筛子集、分块、BM25 索引、指标计算、单元测试——全部在 CPU 上完成，不占加速卡、不产生费用。

具体分界线：

| 阶段 | 是否用 ModelArts | 说明 |
|---|---|---|
| Phase 0 环境/骨架/文档 | ❌ | 你现在这台机器就能做，已完成 |
| Phase 1 数据下载 + 解析 + 分块 + 划分 | ❌（可用 CPU notebook） | 只吃 CPU 和磁盘；下载本身只需要网络 |
| Phase 2 最小推理闭环（5 条） | ✅ **第一次** | 需要把 8 GB 权重加载进显存 |
| Phase 3 基线预实验（20 条 × 4） | ✅ | 需要真实延迟/显存数据 |
| Phase 5 正式实验 | ✅ | 唯一的大头，约 5–10 GPU 小时 |
| Phase 6 消融/敏感性 | ✅（可大幅离线复用） | 见 `docs/DECISIONS.md` D-007 |
| Phase 7 写作/画图/答辩 | ❌ | CPU + LaTeX |

## 现在到"第一次上云"之间还差什么

按顺序，全部是 CPU/网络任务：

1. **下载数据**（需要你的网络）：`python scripts/download_data.py --dataset all --mirror hfmirror`
   - MMLongBench-Doc 约 569 MB（135 个 PDF），LongBench data.zip 约 100 MB。
2. **预处理并确认子集规模**：`python scripts/prepare_data.py --dataset mmlong`
   - 产出 `data/processed/mmlong/stats.json`，重点看 `kept`、`kept_dev`、`answer_in_evidence_rate`、`page_offset_applied`。
   - **如果 `kept_dev < 80`，先不要调任何阈值**，改用 `--dev-ratio 0.4` 或文档级 5-fold CV。
3. **量一次真实 token 数**：用 BGE tokenizer 与 Qwen tokenizer 各测 20 条样本，校准 `chunk_words=180` 是否真的约 250 token。校准完写回 `configs/default.yaml`。
4. **冻结 smoke 配置**：`configs/smoke_test.yaml` 已就绪（5 条、K=3）。

只有 1–4 全部有真实输出后，才值得开第一个计费实例。

## 第一次登录 ModelArts 的 30 分钟清单

按顺序执行，每步都有明确的"通过标准"：

```bash
# 0) 环境自检（先跑这个，再 pip install 任何东西）
python scripts/check_env.py --out logs/env_check_modelarts.json

#    通过标准：
#      - python 3.10–3.12
#      - 至少 1 张卡，显存 >= 16 GB（24 GB 更稳）
#      - 该卡是 NVIDIA(CUDA) 还是 Ascend(NPU) 必须写清楚
#      - 磁盘剩余 >= 50 GB

# 1) 若为 CUDA
pip install -r requirements.txt

# 2) 若为 Ascend，先不要 pip install torch：
#    使用镜像自带的 torch_npu，然后单测一次
python -c "import torch, torch_npu; print(torch.__version__, torch.npu.is_available())"

# 3) 复制数据（不要在这里重新下载）
#    从 OBS 拉取 data/raw 与 data/processed，或直接 scp 上传

# 4) 冒烟：只验证"能加载、能生成、能写 JSONL"
python scripts/run_experiment.py --config configs/smoke_test.yaml --limit 5
```

**通过标准**：5 条样本产出 5 行 JSONL，含 `input_tokens / output_tokens / latency / peak_memory`，
且 `status` 全部为 `ok` 或明确的错误码（不是静默丢失）。

## 实例规格建议

| 项 | 最低 | 建议 | 理由 |
|---|---|---|---|
| 加速卡 | 1 × 16 GB | 1 × 24 GB | Qwen3-4B bf16 权重 8 GB；21K token 的 KV cache 约 2.9 GB；32K 时约 4.6 GB |
| CPU | 4 vCPU | 8 vCPU | PDF 解析与分词都在 CPU |
| 内存 | 16 GB | 32 GB | 同时载入模型 + 数据管线 |
| 磁盘 | 50 GB | 100 GB | 569 MB PDF + 8 GB 权重 + 输出 |
| 卡数 | **1 张足够** | 1 张 | batch=1，greedy；本任务不需要多卡 |

> 不要一上来就申请 A100/8 卡。按上面的核算，4B 模型在 16 GB 卡上就能跑完 21K 上下文的 Direct 基线。

## 时间预算（基于 400 条纯文本子集 + 150 条 MultiFieldQA）

| 环节 | 生成次数（约） | 用时 |
|---|---|---|
| 首次加载模型 + 冒烟 | 5 | 20–30 min（含下载权重） |
| 基线预实验（2 数据集 × 20 条 × 4 方法） | 160 | 30–60 min |
| 主实验（2 × 5 方法） | 2,750 | 3–5 h |
| 消融（4 组） | 1,600 | 1.5–2.5 h |
| 参数敏感性 | 0–500（多数离线复用） | 0–1 h |
| **合计** | — | **约 10–15 卡·小时** |

建议拆成 **3 个开机窗口**（冒烟 / 预实验+主实验 / 消融），每个窗口结束都把结果落盘再关机。

## 不烧钱的 6 条纪律

1. **不训练、不微调**：全流程冻结参数，没有 optimizer，没有 checkpoint。
2. **batch=1、greedy**：不做多卡并行、不做投机解码，延迟可测且稳定。
3. **先冒烟再放量**：任何新配置先跑 `--limit 5`，通过后再全量。
4. **断点续跑**：`run_id = method + config_hash`，中断后从 JSONL 续跑，不重跑已完成样本。
5. **结果写持久化盘**（OBS 或挂载盘），不要只留在容器 `/tmp`。
6. **跑完立刻停止实例**：ModelArts 的 notebook 实例按运行时长计费，不是按调用次数。关机前把 `results/`、`logs/`、`data/processed/` 同步到 OBS。

## 如果拿不到加速卡（降级路径）

按代价从低到高：

1. **CodeLab / 免费 GPU 笔记本**（Colab、Kaggle、矩池云豆子）：本项目只依赖 `transformers`，不依赖 vLLM/FlashAttention，可直接迁移。
2. **换更小模型做机制验证**：Qwen3-1.7B + 4K 上下文，先验证"路由/检索"的代码正确性与趋势，正式结果仍用 4B。
3. **纯 CPU 兜底**：只能完成数据、指标、BM25 与离线分析，不能产出生成结果——不可作为最终实验。

无论哪条，**论文里必须写明实际使用的硬件、精度和后端**，因为成本指标（延迟/显存）依赖它。

## 关机前 checklist

- [ ] `results/*.jsonl` 行数 = 预期样本数（无静默丢失）
- [ ] `logs/` 中有本次运行的 stdout
- [ ] 配置文件与 `run_id` 已写入 `results/*/meta.json`
- [ ] 结果已同步到 OBS / 本地
- [ ] 实例已停止（不是仅关闭网页）
- [ ] 在 `docs/PROGRESS.md` 记一行：时间、跑了什么、花了几小时、结论

---

# Phase 2 实操：从上传到拿到第一份真实日志

## 1. 打包（本机，已生成）

`LongDocQA_phase2.zip`（约 22 MB）包含：源码、配置、测试、**已处理好的两个数据集**（`data/processed`，20 MB）、`data/splits`。
**不含**：`data/raw`（635 MB PDF，云端用不到）、模型权重、缓存、历史结果。

## 2. 上传

ModelArts Notebook → OBS 桶 → 上传 zip → 在 Notebook Terminal 里：

```bash
cd /home/ma-user/work            # 或你的 notebook 工作目录
unzip -q LongDocQA_phase2.zip
cd LongDocQA
```

## 3. 一键引导（约 20–40 分钟，视网速）

```bash
bash scripts/bootstrap_modelarts.sh 2>&1 | tee logs/bootstrap.log
```

脚本按顺序做五件事，每步都可单独重跑：

| 步骤 | 动作 | 失败时怎么办 |
|---|---|---|
| 0 | 打印 Python / GPU(NPU) / 内存 / 磁盘 | 把输出发我，决定是否换镜像 |
| 1 | `check_env.py` 写 `logs/env_check_modelarts.json` | 不影响后续 |
| 2 | `pip install -r requirements.txt`（清华源） | 若镜像自带 torch/transformers，可忽略失败 |
| 3 | ModelScope 下载 Qwen3-4B 与 bge-small 到 `models/` | 失败则 HF 回退；也可手动 `MODEL_ID=...` |
| 4 | **dry-run**：stub 模型跑 4 方法 × 5 题 | 必须 0 error，否则是代码/数据问题 |
| 5 | **真实 smoke**：5 题 direct | 第一次真正加载模型，产出延迟/显存 |

## 4. 判断成功的标准

```bash
# 应看到 5 行，status 全为 ok，且 input_tokens > 0、generation_time > 0
wc -l results/mmlong_direct_*/predictions.jsonl
python -c "import json,glob; [print(json.loads(l)['status'], json.loads(l)['input_tokens'], json.loads(l)['generation_time']) for f in glob.glob('results/*/predictions.jsonl') for l in open(f)]"
```

关键数字要抄给我：
- `nvidia-smi` 里的**卡型号与显存**
- 5 题的 `input_tokens`（判断 8K 预算是否够）
- `generation_time` 与 `peak_device_memory`
- dry-run 与 smoke 的 `n_error`

## 5. 把什么发回来

```
logs/bootstrap.log
logs/env_check_modelarts.json
logs/dryrun.log
logs/smoke_direct.log
results/mmlong_direct_*/predictions.jsonl
```

我会据此：确认显存预算、决定 `max_context_tokens` 是 8K 还是 16K、估算正式实验总时长，然后给出 Phase 3 的 20 条预实验命令。

## 6. 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| `pip install` 报网络错误 | 镜像无外网 | 跳过；镜像一般自带 torch 2.x + transformers |
| ModelScope 下载卡住 | 未登录或限速 | `export MODELSCOPE_CACHE=./models` 后重试，或先在本地下好上传 OBS |
| `torch.npu` 相关报错 | 昇腾镜像需专用 torch | 用镜像自带版本，勿覆盖安装；`import torch_npu` 由镜像保证 |
| 显存不足 | 4B bf16 约 8 GB + 21K KV 约 2.9 GB | 降到 `max_context_tokens: 8192`，或换 24 GB 卡 |
| dry-run 有 error | 数据/路径问题 | 把 `logs/dryrun.log` 发我，不需要动卡 |

## 0. 更喜欢点着跑？用 notebook

`notebooks/LongDocQA_Phase2.ipynb` 是同一套流程的可视化版本，ModelArts 自带 JupyterLab 直接打开即可。

| 格 | 内容 | 不用 GPU 能跑吗 |
|---|---|---|
| 1 | 定位项目 + 看硬件 | ✅ |
| 2 | 依赖检查 | ✅ |
| 3 | 数据自检（1082 题） | ✅ |
| 4 | dry-run（4 方法 × 5 题） | ✅ |
| 5 | 加载 Qwen3-4B | ❌ 需要卡 |
| 6 | 解剖一道题（全文 vs 检索） | ❌ |
| 7 | 4 方法 × 5 题 + 表格 | ❌ |

**建议顺序**：先在不计费的 CPU 实例上把 1–4 格跑通，再开卡跑 5–7 格。

---

# Ascend NPU 适配与选卡（2026-12-15）

## 1. 代码已做的适配

| 文件 | 改动 |
|---|---|
| `src/generator.py` | 新增 `ensure_torch_npu()` / `detect_device()`；检测到 `torch.npu` 时**不用 `device_map="auto"`**，而是 CPU 加载后 `.to("npu:0")`；显存峰值改用 `torch.npu.max_memory_allocated()`；`backend` 记为 `hf_npu` |
| `src/utils.py` | `seed_everything` 增加 `torch.npu.manual_seed_all` |
| `scripts/check_env.py` | 报告新增 `npus`（型号/显存）、`ascend_rt_visible_devices`、`torch_npu` 包 |
| `scripts/bootstrap_modelarts.sh` | 识别到昇腾后**自动剔除 requirements 里的 torch 行**，保留镜像自带的 torch + torch_npu |
| `notebooks/LongDocQA_Phase2.ipynb` | 第 2 格增加 NPU 探测，第 5 格显示 NPU 显存 |

## 2. 为什么不用 `device_map="auto"`

`accelerate` 对 NPU 的自动放置依赖版本组合，在 ModelArts 镜像上不保证生效。显式 `torch.npu` 检测 + `.to("npu:0")` 只依赖 torch_npu，确定性强；4B 模型单卡完全放得下，不需要分片。

## 3. 选卡结论：`modelarts.bm.npu.arm.1snt9b1`（1 × Ascend 910B，¥18.682/小时）

- 单卡即可放下 Qwen3-4B（bf16 ≈ 8 GB）+ 21K 上下文 KV，不需要多卡。
- 本项目逐题串行推理，多卡不会降低单题成本，只会按小时线性加价。
- ¥300 代金券 ≈ **16.0 小时**。
- 2 卡只用来并行不同方法时可以省一半墙钟时间，但总花费不变；本预算下没有收益，反而增加同步复杂度。

## 4. 300 元预算分配（按 1×snt9b1）

| 阶段 | 调用量 | 估算时长 | 费用 |
|---|---|---|---|
| 冒烟（env + 加载 + 5 题） | 20 次 | 0.5–1 h | ¥10–19 |
| 4 基线 × 1082 题（MMLong） | 4,328 | 4.8–7.2 h | ¥90–135 |
| 4 基线 × 150 题（MultiFieldQA） | 600 | 0.4–0.7 h | ¥8–13 |
| CEBR 测试集（711） | 711 | 0.8–1.2 h | ¥15–22 |
| 消融（300 题子集 × 4 变体） | 1,200 | 1.3–2.0 h | ¥25–37 |
| 加载/嵌入/重跑缓冲 | — | 2–3 h | ¥37–56 |
| **合计** | **≈6,839** | **9.8–14.1 h** | **¥183–264** |

估算基于每调用 4–6 s；**以 smoke 实测 `generation_time` 为准**再决定是否砍规模。

## 5. 上机前 30 秒自检

```bash
python -c "import torch, torch_npu; print(torch.__version__, torch.npu.is_available(), torch.npu.device_count())"
npu-smi info
```

必须看到 `True`。若 `torch_npu` 不存在，先换一个带 CANN 的 PyTorch 镜像，不要 `pip install torch`。

## 6. 止损规则

- smoke 平均 `generation_time` > 6 s → 正式主实验只跑 test split（711 题），或把 direct 上下文降到 8K。
- 任何一步报错先停实例，别带着错烧卡时。
- 跑完立刻停止 Notebook 实例；数据在 OBS/EVS 不会丢。

---

# 实机环境记录（2026-12-15，用户 ModelArts）

```
NPU: 1 x Ascend 910B4, HBM 32768 MB (32 GB), 空闲时系统占用 ~2.9 GB
镜像: PyTorch-2.6.0 (conda env), npu-smi 25.5.1, CANN 随镜像
未发现运行中的 NPU 进程
```

## 显存预算（Qwen3-4B, bf16, 36 层 / 8 KV heads / head_dim 128）

每 token KV ≈ 2 × 36 × 8 × 128 × 2 B ≈ 144 KB：

| 上下文 | KV | 模型 | 合计 |
|---|---|---|---|
| 8K | 1.1 GB | 8 GB | ~9.1 GB |
| 16K | 2.3 GB | 8 GB | ~10.3 GB |
| 32K | 4.5 GB | 8 GB | ~12.5 GB |
| 64K | 9.0 GB | 8 GB | ~17 GB |

32 GB 卡上，**8K 起步，可安全探到 32K，64K 需实测**。正式实验仍先用 8K（`configs/default.yaml`），
因为 direct 与 RAG 必须共用同一个上下文预算才公平。

## 注意

- `npu-smi` 里的 `NPU 5` 是宿主机物理编号；容器内一般映射为 `npu:0`，以
  `torch.npu.device_count()` 为准。
- 镜像已是 PyTorch 2.6.0，不需要重新装 torch；bootstrap 会自动跳过 requirements 里的 torch 行。
- notebook 新增 4.5 格：models/ 为空时用 ModelScope 下载两个模型（Qwen3-4B、bge-small）。

---

## 排错：`PermissionError: [Errno 13] Permission denied` 读 `data/processed/...`

文件存在但当前用户没有读权限（或父目录缺少 `x` 位）。在 Notebook 里新建一格执行：

```bash
!id
!ls -ld . data data/processed data/processed/mmlong
!ls -l data/processed/mmlong/questions.jsonl
```

- 如果 owner 是 `root`（比如用 `sudo unzip` 解压过）：
  ```bash
  sudo chown -R ma-user:ma-user /home/ma-user/work/LongDocQA
  chmod -R u+rwX /home/ma-user/work/LongDocQA
  ```
- 如果 owner 是当前用户但权限是 `----------`：
  ```bash
  chmod -R u+rwX .
  ```
- 没有 sudo 时，重新用当前用户解压到新目录：
  ```bash
  cd ~/work
  mkdir -p LongDocQA_clean && cd LongDocQA_clean
  unzip -q ../LongDocQA_phase2.zip
  chmod -R u+rwX .
  ```
  然后从新目录打开 notebook，重启内核。

新版 `LongDocQA_phase2.zip` 已用 Unix 权限（文件 0644 / 目录 0755）打包，正常 `unzip` 不会再出现该问题。

---

## 排错：`Only a single TORCH_LIBRARY ... namespace triton`（modelscope 导入时）

**现象**：`from modelscope import snapshot_download` 触发 `RuntimeError: Only a single
TORCH_LIBRARY can be used to register the namespace triton`。

**原因**：这是 Jupyter 内核状态问题，不是模型或数据问题——同一内核里 `torch` 曾被
导入过一次（哪怕那次失败被 try/except 吞掉），再次导入时 C++ 的 `TORCH_LIBRARY`
不能重复注册。命令行新进程里通常可以正常 `import torch`。

**处理**：
1. 在 Terminal 里验证（新进程）：
   ```bash
   python -c "import torch, torch_npu; print(torch.__version__, torch.npu.is_available(), torch.npu.device_count())"
   ```
   应输出 `2.6.0 True 1`。
2. 若通过：Notebook 菜单 **Kernel → Restart Kernel**，从第 2 格重新跑。
3. 不要在 Notebook 内核里 `!pip install`；要在 Terminal 里装完再重启内核。

**已做的代码调整**：
- Notebook 第 2 格改用 `importlib.util.find_spec` 检查包，**不再 import torch**，避免一次失败的导入污染内核。
- 第 4.5 格改为优先用 `huggingface_hub` + `HF_ENDPOINT=https://hf-mirror.com` 下载（不 import torch），失败才回退 ModelScope。
- `src/utils.py:resolve_model` 在本地模型目录存在 `config.json` 时才使用该目录，避免使用中断下载留下的空目录。

---

# VS Code Remote-SSH 连接 ModelArts

官方文档：<https://support.huaweicloud.com/intl/en-us/devtool-modelarts/devtool-modelarts_0021.html>

SSH 地址在 **Notebook 实例详情页 →「基本信息」页签 → 访问配置 / SSH 远程开发**，格式为：

```
ssh -o StrictHostKeyChecking=no -i {密钥文件名} ma-user@{域名} -p {端口}
```

例如 `ssh -o StrictHostKeyChecking=no -i KeyPair-1234-test.pem ma-user@authoring-ssh-modelarts-*****.huawei.com -p 31092`。

**如果详情页没有 SSH 地址**：先停止实例，再进详情页「基本信息 → 访问配置」开启远程 SSH、
选择密钥对并确定（只能在 Stopped 状态修改；开启后不能关闭），然后启动实例。
如果从未创建过密钥对，在开启时新建并立即下载 `.pem`（只下载一次）。

## 1. 本地准备私钥

官方要求 Windows 上私钥放在 **`C:\Users\<用户名>\`**（本项目即 `C:\Users\18600\`），不要放子目录。
用 CMD 先 `cd C:\Users\18600`，再用显示的 `{密钥文件名}` 拼命令：

```powershell
cd C:\Users\18600
ssh -o StrictHostKeyChecking=no -i modelarts.pem ma-user@<域名> -p <端口>
```

（提示 `Are you sure you want to continue connecting` 时输入 `yes`。若 Windows 报
UNPROTECTED PRIVATE KEY FILE，执行
`icacls modelarts.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"`。）

（提示 `Are you sure you want to continue connecting` 时输入 `yes`。）

## 2. VS Code

装扩展 **Remote - SSH**（ms-vscode-remote.remote-ssh）。在 `C:\Users\18600\.ssh\config` 加：

```sshconfig
Host modelarts
    HostName <host>
    Port <port>
    User ma-user
    IdentityFile C:/Users/18600/modelarts.pem
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

`F1` → `Remote-SSH: Connect to Host...` → `modelarts`。连上后打开文件夹 **`/home/ma-user/work`**
（zip 没有外层目录，`src/`、`data/` 直接在 work 下）。

**受限网络提示**：若 VS Code Server 下载失败，设置 `"remote.SSH.localServerDownload": "always"`，
让它在本机下载后上传。

## 3. 选择 Python 解释器

`Ctrl+Shift+P` → `Python: Select Interpreter` → 输入完整路径
`/home/ma-user/anaconda3/envs/PyTorch-2.6.0/bin/python`。
在 VS Code 集成终端里验证：

```bash
cd /home/ma-user/work
python -c "import torch, torch_npu; print(torch.__version__, torch.npu.is_available(), torch.npu.device_count())"
```

新终端是全新进程，不会再出现 Jupyter 内核的 `TORCH_LIBRARY` 重复注册问题。

## 4. 更新代码、装依赖、下模型

把新 zip 传上去：

```powershell
scp -i "$env:USERPROFILE\.ssh\modelarts.pem" -P <port> `
  "D:\课程\大三上\深度学习\深度学习期末\LongDocQA_phase2.zip" `
  ma-user@<host>:/home/ma-user/work/
```

VS Code 终端内：

```bash
cd /home/ma-user/work
unzip -oq LongDocQA_phase2.zip
chmod -R u+rwX .
bash scripts/bootstrap_modelarts.sh 2>&1 | tee logs/bootstrap.log
```

bootstrap 会自动：跳过 torch 安装 → hf-mirror 下 Qwen3-4B 与 bge-small → dry-run → 5 题真实 smoke。

---

## 排错：`ImportError: cannot import name 'AttrsDescriptor'`（torch 2.6 + Ascend）

**现象**：`python -c "import torch, torch_npu"` 失败，栈里出现 `triton` 和
`torch_npu/__init__.py`，提示 `AttrsDescriptor` 无法导入。

**原因**：`torch 2.6.0 + torch_npu 2.6.0` 配套的是 **Triton Ascend 3.2.0**（CANN 8.5.0）；
而环境里的 `triton` 是 PyPI 3.5+，已经移除了 `AttrsDescriptor`。
这与 modelscope、项目代码无关。

**修复**（aarch64 有现成 wheel，不用编译）：

```bash
python -m pip uninstall -y triton triton-ascend
python -m pip install "triton-ascend==3.2.0" -i https://pypi.tuna.tsinghua.edu.cn/simple
python -c "import torch, torch_npu, triton; print(torch.__version__, torch.npu.is_available(), torch.npu.device_count(), triton.__version__)"
```

期望输出：`2.6.0 True 1 3.2.0`。

**说明**：
- `triton-ascend` 的导入模块名就是 `triton`，会替换掉 PyPI 的 `triton`，所以必须先卸载再装。
- 兼容矩阵（Triton Ascend / PyTorch / torch_npu / CANN）：
  <https://triton-ascend.readthedocs.io/en/latest/_sources/release_note.md>
- 不要 `pip install torch`，也不要升级 `torch_npu`。
- `bootstrap_modelarts.sh` 的 2b 步已自动检测并修复（仅当 torch 导入失败且 torch_npu 为 2.6.x）。
- Notebook 第 2 格现在在**子进程**里验证 torch/torch_npu/triton，不会污染当前内核。

---

## 排错：`ModuleNotFoundError: No module named 'cryptography.hazmat'`（modelscope）

- **触发**：`pip install -q modelscope` 后 `from modelscope import snapshot_download`。
- **原因**：modelscope 1.4x 的 `modelscope_hub` 依赖完整 `cryptography`，镜像里的安装不完整。
- **处理**：模型下载本来就不需要 modelscope。新版 notebook / bootstrap 已优先用
  `huggingface_hub` + `HF_ENDPOINT=https://hf-mirror.com`。
- 若必须用 modelscope 作 fallback，先修 cryptography：
  ```bash
  python -m pip install -U --force-reinstall cryptography -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
- 不要在老 notebook 单元格里运行 `pip install modelscope`；用新包里的 4.5 格或 bootstrap。

---

## 排错：`EOFError: marshal data too short`（导入 src 模块时）

- **原因**：`__pycache__/*.pyc` 损坏（通常是传输中断、磁盘写满或旧字节码残留），与源码无关。
- **处理**：清掉所有字节码后重跑：
  ```bash
  cd /home/ma-user/work
  find . -name "__pycache__" -type d -prune -exec rm -rf {} +
  find . -name "*.pyc" -delete
  python scripts/run_experiment.py --config configs/smoke_test.yaml \
      --dataset mmlong --split dev --limit 5 --dry-run --methods direct bm25 dense hybrid
  ```
- `bootstrap_modelarts.sh` 的 3b 步已自动清缓存。
- 若同时伴随下载失败，先 `df -h .` 看磁盘是否已满（Qwen 约 8 GB）。

---

## 排错：`OSError: [Errno 28] No space left on device`（写 results/models）

**原因**：Notebook 的 EVS 盘（挂在 `/home/ma-user/work`）容量不足。创建时若选了最小 5 GB，
Qwen3-4B 的 8 GB 权重都放不下；下载中断的残留还会顺带造成 `.pyc` 损坏、bge 下载失败。

**确认**：
```bash
df -h /home/ma-user/work
du -sh /home/ma-user/work/* 2>/dev/null | sort -h
```

**扩容（不停机，运行中可做）**：
ModelArts 控制台 → Notebook → 实例详情 → 存储 / EVS 容量 → **扩容**，单次最大 +100 GB。
本项目建议扩到 **20–30 GB**（模型 8 GB + bge 0.13 GB + 数据/结果/缓存）。
参考：<https://support.huaweicloud.com/usermanual-standard-modelarts/modelarts_30_0040.html>
注意 EVS 按容量计费，扩容后容量持续生效（不会自动缩回），按需选择大小。

**扩容后**（旧下载可能是截断的，直接清掉重下）：
```bash
cd /home/ma-user/work
rm -rf models/Qwen3-4B-Instruct-2507 models/bge-small-en-v1.5 ~/.cache/huggingface
find . -name "__pycache__" -type d -prune -exec rm -rf {} +
export HF_ENDPOINT=https://hf-mirror.com
python - <<'EOF'
from huggingface_hub import snapshot_download
for mid, local in [
    ("Qwen/Qwen3-4B-Instruct-2507", "models/Qwen3-4B-Instruct-2507"),
    ("BAAI/bge-small-en-v1.5", "models/bge-small-en-v1.5"),
]:
    print("downloading", mid, flush=True)
    snapshot_download(repo_id=mid, local_dir=local)
    print("ok", local, flush=True)
EOF
ls -lh models/Qwen3-4B-Instruct-2507/config.json models/bge-small-en-v1.5/config.json
df -h /home/ma-user/work
```
`bootstrap_modelarts.sh` 的 0b 步会在剩余空间 < 12 GB 时给出告警。

---

## 修复：汇总表 latency=0 / score=0（dry-run 记录被当成真实结果）

- **现象**：4 方法 × 5 题汇总表 `mean_latency=0.0`、`mean_score=0.0`、`errors=0`。
- **原因**：`run_id` 的 config hash 没有包含 `dry_run`，之前 `--dry-run` 的 5 条 stub 记录写进了
  同一目录；之后真实运行按 resume 逻辑全部跳过，表格读到的仍是 stub 数据。
- **修复**（`scripts/run_experiment.py`）：config hash 加入 `dry_run` 与 `max_new_tokens`，
  dry-run 与真实运行从此使用不同目录；notebook 第 7 格只汇总 `dry_run=False` 的记录。
- **处理**：旧 `results/` 里只有 stub 记录，删除后重跑真实 smoke：
  ```bash
  rm -rf results
  python scripts/run_experiment.py --config configs/smoke_test.yaml \
      --dataset mmlong --split dev --limit 5 \
      --methods direct bm25 dense hybrid
  ```
- 真实运行的 `generation_time` 应为 0.x–数秒；若仍为 0，检查命令是否带了 `--dry-run`。

---

## 2026-12-15 · 32K 预算与探针命令

pilot 100 题（8K）后确认 direct 截断严重；默认改为 32K。重跑 pilot：

```bash
python scripts/run_experiment.py --config configs/default.yaml \
    --dataset mmlong --split dev --limit 100 \
    --methods direct bm25 dense hybrid --out-dir results_pilot32k
```

上下文预算消融（同一批题，只改预算）：

```bash
python scripts/run_experiment.py --config configs/default.yaml \
    --dataset mmlong --split dev --limit 100 \
    --methods direct --max-context 8192 --out-dir results_budget8k
python scripts/run_experiment.py --config configs/default.yaml \
    --dataset mmlong --split dev --limit 100 \
    --methods direct --max-context 16384 --out-dir results_budget16k
```

64K 显存探针（1 题、最长文档 mmdetection 175K token，只跑 direct）：

```bash
python scripts/run_experiment.py --config configs/default.yaml \
    --dataset mmlong --split dev --only mmdetection-readthedocs-io-en-v2.18.0.pdf \
    --limit 1 --methods direct --max-context 65536 --out-dir results_probe64k
```

期望：`input_tokens` ≈ 65536+、`peak_device_memory` ≈ 17–20 GB、`status=ok`；OOM 就保持 32K。

**注意**：`--only` 是子串匹配 sample_id/doc_id；`--max-context` 会写入 config hash，
所以同一目录下 8K/16K/32K 的结果是不同 run_id，不会互相 resume。

---

## 注意：实例重启后 conda 环境会回到镜像默认值

- **持久**：`/home/ma-user/work`（EVS，模型、数据、结果、仓库都在这里）
- **不持久**：`~/anaconda3`（pip 装过的东西）、`~/.cache` 等。实例停止再启动后，
  `sentence-transformers`、`PyMuPDF`、`triton-ascend==3.2.0` 等会丢失，报错
  `AttrsDescriptor` 的 triton 问题会再次出现。

处理方式（任选其一）：

1. Notebook 第 2 节的两格现在会自动修复：缺包就 `pip install -r requirements.txt`
   （自动跳过 torch 行），torch 导入失败且是 `AttrsDescriptor` 就安装 `triton-ascend==3.2.0`。
   **重启实例后先跑这两格。**
2. 或在终端跑 `bash scripts/bootstrap_modelarts.sh`（幂等：会重装依赖、检查 triton、跳过已下载模型）。

提醒：如果当前内核已经 import 过 torch 且失败了，修完要 **Kernel → Restart Kernel** 再重试加载模型。

---

## 排错：dense/hybrid 全是 `status=error`、`input_tokens=0`、`predicted_answer=None`

**原因**：`dense` / `hybrid` 依赖 `sentence_transformers`（以及 bge 权重）。实例重启后
conda 环境回退，`sentence_transformers` 丢失，而 `bm25`/`direct` 不需要它，所以只有这两个方法报错。
错误信息存在每条记录的 `error` 字段里（表格默认不显示）：

```bash
python - <<'EOF'
import glob, json
for f in glob.glob('results_pilot32k/mmlong_*/predictions.jsonl'):
    for line in open(f, encoding='utf-8'):
        r = json.loads(line)
        if r['status'] != 'ok':
            print(r['method'], r['sample_id'][-25:], r['error'])
            break
EOF
```

**修复**：跑 notebook 第 2 节的自动修复格，或手动：

```bash
python -c "import sentence_transformers, fitz; print('ok')"
python -m pip install -q "sentence-transformers>=3.0,<6" accelerate PyMuPDF -i https://pypi.tuna.tsinghua.edu.cn/simple
ls -lh models/bge-small-en-v1.5/config.json
```

**注意**：旧版 runner 的 resume 把 `status=error` 也当成已完成，直接重跑不会重试。
已修（2026-12-16）：只跳过 `status=ok` 的记录，并把文件里的 error 行删除后重跑，保证每个 sample 只有一条。
所以直接重跑同样的命令即可，不需要删 results。

---

## 看结果：`scripts/analyze_results.py`

```bash
cd /home/ma-user/work
python scripts/analyze_results.py --dir results_dev
python scripts/analyze_results.py --dir results_dev --out results_dev/analysis.md
```

输出：
- 每个方法选最大 `n_ok` 的 run（避免同一目录多次运行混在一起）
- Overall：n / ok / errors / tokens / gen_s / retrieval_s / score / trunc_rate / page_recall / all_hit / cite_rate / peak_gb
- `evidence_extractable=True` 子集
- `trunc=False` 子集（direct 真正看到全文）
- 按 modality、按 is_answerable 的分项
- 配对 bootstrap：各方法均值 95% CI 与 `direct - method` 差值 95% CI

Notebook 第 9/10 节也能看，只需把第 9 节的 `PILOT_DIR` 改成 `'results_dev'` 再运行。

---

## 补充：API backbone（Qwen3.6-27B / DeepSeek）— 可在本机跑，不需要 NPU

API 推理只依赖互联网 + tokenizer，不必占用 ModelArts 实例（本机可用
`C:\Python314\python.exe`，`PYTHONPATH=libs;.` 时已有 `tokenizers`/`yaml`/`numpy`/`pandas`；
或直接在已配置好的 ModelArts 终端跑）。上下文预算统一用 Qwen3-4B tokenizer 计量，
所以 `tokenizer: Qwen/Qwen3-4B-Instruct-2507` 会优先走 `models/` 下已有目录，
本地则首次从 HF 下载 tokenizer 文件（约 12 MB，可用 `HF_ENDPOINT=https://hf-mirror.com`）。
注意 Qwen3.6-27B 自身的 tokenizer 与 Qwen3-4B 不同；固定用 4B tokenizer 只是
为了保持各 backbone 证据页/截断集合一致，API 实际 `prompt_tokens` 会另行记录。

```bash
# 1) key 只放环境变量，不写进仓库/.env 提交
export DASHSCOPE_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."
# 或复制 .env.example 为 .env 填入（脚本自动读取；已有环境变量优先；.env 已 gitignore）

# 2) 1 次调用验证连通性（不打印 key；输出 returned_model / usage / 延迟）
python scripts/check_api.py --config configs/api_qwen36.yaml
python scripts/check_api.py --config configs/api_deepseek.yaml

# 3) 小样本 pilot（先 100 题；每个 backbone 独立目录）
python scripts/run_experiment.py --config configs/api_qwen36.yaml \
    --dataset mmlong --split dev --limit 100 \
    --methods direct bm25 dense hybrid --out-dir results_api_qwen36
python scripts/analyze_results.py --dir results_api_qwen36 \
    --dataset mmlong --out results_api_qwen36/analysis.md

# 4) 长文档子集（50 题；预注册规则见 data/splits/mmlong_dev_longdoc50.json）
python scripts/run_experiment.py --config configs/api_qwen36.yaml \
    --dataset mmlong --split dev \
    --methods direct bm25 dense hybrid \
    --sample-file data/splits/mmlong_dev_longdoc50.json \
    --out-dir results_longdoc_api_qwen36

# 5) 同一 50 题上做三 backbone 配对分析（4B 复用 results_dev 并过滤）
python scripts/analyze_backbones.py \
    --dirs results_dev results_longdoc_api_qwen36 results_longdoc_api_deepseek \
    --labels Qwen3-4B Qwen3.6-27B DeepSeek-V4.1-Flash \
    --sample-file data/splits/mmlong_dev_longdoc50.json \
    --dataset mmlong --bootstrap 5000 --out results_longdoc_analysis.md
```

说明：
- 配置继承 `default.yaml`（`extends`），除 generation 的 backend/endpoint/model/tokenizer 外，
  检索、分块、prompt、32K 预算、打分全部与本地 4B 一致；
- 配置沿用兼容别名 `deepseek-chat`；2026-12-16 实测 `returned_model=deepseek-flash`，
  按官方 2026-12-14 更新日志对应 DeepSeek-V4.1-Flash-1214（官方现用模型 ID 为
  `deepseek-flash`）。每条记录的 `returned_model`、`api_request_id` 与 meta 的
  `created_at` 用于报告固定版本，不要把别名当成永久不变的模型版本（D-017）；
- API 结果**不要**与本地 `results_dev/` 混在一个目录里，否则 `analyze_results.py` 的
  "按 method 选最大 n_ok" 会把不同 backbone 的 run 混选；
- API 仍是 text-only，图表/图片题不会因此变好；报告里按 modality / evidence_extractable
  分层，并说明视觉题限制；
- 截至 2026-12-16：100 题 pilot 的三 backbone × 4 方法已完成；长文档 50 题子集
  （Qwen3.6-27B / DeepSeek；50×4×2 = 400 条，0 error）也已完成，结果见
  `docs/LONGDOC_ANALYSIS.md`。

---

## 补充：FlashRAG 强基线（Rerank / Iter-RetGen / IRCoT-style）

克隆的 FlashRAG（https://github.com/RUC-NLPIR/FlashRAG）只有方法代码；其
`datasets/`、`indexes/`、`models/` 为空。本项目的移植方式、方法分类和不可行项见
`docs/FLASHRAG_STRONG_BASELINES.md`。

```bash
cd /home/ma-user/work

# 下载重排器（只需一次；约 2.1GB，不入仓）
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "BAAI/bge-reranker-base",
    local_dir="/home/ma-user/work/models/bge-reranker-base",
    ignore_patterns=["*.msgpack", "*.h5", "*.onnx", "*.ot", "*.tflite"],
)
PY

# 3 题 smoke，然后跑 dev 前 100 题
python scripts/run_experiment.py --config configs/strong.yaml \
  --dataset mmlong --split dev --limit 3 \
  --methods rerank iterretgen ircot --out-dir results_strong_smoke
python scripts/run_experiment.py --config configs/strong.yaml \
  --dataset mmlong --split dev --limit 100 \
  --methods rerank iterretgen ircot --out-dir results_strong_pilot100

# 与已有四个基线合并做配对分析（参考方法设为 hybrid）
python scripts/analyze_results.py --dir results_pilot32k \
  --extra-dir results_strong_pilot100 --pair-reference hybrid \
  --dataset mmlong --out results_strong_pilot100/analysis.md
```

`configs/strong.yaml` 继承 `default.yaml`；Rerank 的 cross-encoder 在 CPU 上推理，
首题包含模型加载时间。Rerank 使用 hybrid top-20；Iter-RetGen 与 IRCoT 最多 2 轮。
