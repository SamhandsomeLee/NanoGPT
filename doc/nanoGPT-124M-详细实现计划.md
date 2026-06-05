# 124M 详细实现计划（学习导向 · 配套 A100 全流程）

> **配套主文档**：[nanoGPT-124M-全流程执行方案 A100.md](./nanoGPT-124M-全流程执行方案%20A100.md)（架构、预算、平台约束）
>
> **本文档定位**：把主文档的「阶段 0–9」拆成**可逐条勾选**的实现任务。每条任务包含：学习目标、产出文件、实现要点、验证方法、门禁条件。
>
> **学习原则（必须遵守）**
> 1. **`src/model.py` 核心逻辑自己写**；数据/训练 loop 可借鉴 nanoGPT，但须能解释每一行在算什么。
> 2. **先小组件、再拼装、再对照**：每加一个模块就跑独立验证脚本，禁止「一次写完再 debug」。
> 3. **对照而非复制**：nanochat `gpt.py` / nanoGPT `model.py` 只作数值锚点；A100 上 attention 用 SDPA，不用 FA3。
> 4. **门禁**：未通过当前阶段「出口判据」，不得开 GPU 长任务或进入下一阶段。

---

## 0. 仓库目录约定（开写代码前一次性建好）

```
nanoGPT_124M/
├── doc/                          # 方案与本文档
├── src/
│   ├── config.py                 # GPTConfig dataclass
│   ├── model.py                  # 手写：RoPE / GQA / Block / GPT（学习核心）
│   ├── train_pretrain.py         # 预训练 loop
│   ├── train_sft.py              # SFT loop（loss mask）
│   ├── sample.py                 # 推理 + 采样
│   └── infer_engine.py           # KV cache + 逐 token decode（阶段 9）
├── scripts/
│   ├── verify_rms_norm.py
│   ├── verify_rope.py
│   ├── verify_gqa.py
│   ├── verify_model.py           # 参数量 + 前反向 + 可选 nanochat 数值 diff
│   ├── overfit_one_batch.py      # 阶段 2 冒烟
│   ├── prepare_data.py           # FineWeb-Edu → .bin
│   ├── profile_train.py          # 阶段 4：100–200 step 测吞吐
│   ├── eval_hellaswag.py
│   ├── ckpt_push.sh              # checkpoint 外推（OSS/HF/scp 三选一，你定一种）
│   └── ckpt_pull_test.py         # 假 ckpt 往返验证
├── data/                         # 实例上：也可 symlink 到 /dev/shm
│   ├── train.bin
│   └── val.bin
├── ckpt/                         # 本地 checkpoint（须外推）
├── logs/                         # 本地 csv / wandb offline
└── requirements.txt              # 版本 pin（torch cu121 等）
```

- [x] 创建上述目录与空文件占位（或 `touch`），`git init` 可选
- [ ] `requirements.txt` 写入：`torch`, `tiktoken`, `datasets`, `numpy`, `tqdm`, `wandb`, `huggingface_hub`
- [ ] 在 README 或 `doc/` 记录：矩池云 SSH 命令、OSS/HF 外推方式（控制台为准）

---

## 1. 全局进度与门禁总表

| 阶段 | 名称 | 预计 GPU 时间 | 出口判据（门禁） |
|------|------|---------------|------------------|
| 0 | 环境 + 外推链路 | 0（可无卡） | `sm_80` + bf16 matmul OK；假 ckpt 外推往返成功 |
| 1 | 手写 model + 组件验证 | 0–0.5h | 5 个 verify 脚本全绿；参数量 ≈114M（GQA+tied 实际值；非 MHA 的 120–130M） |
| 2 | 单 batch overfit | 0.5h | 固定 batch loss → &lt;0.1（几百步内） |
| 3 | 数据 `.bin` | CPU 为主 | train≈2.5B tokens；decode 可读；外部备份一份 |
| 4 | Profiling | ~1h A100 | 填完实测表；GPU-Util ≥80%；定 micro_batch/grad_accum |
| 5 | 预训练 2.5B | ~5h A100 | val loss ≈3.0 量级；ckpt 每 250 step 且已外推 |
| 6 | Base 评测 | ~1h | HellaSwag 29–31%；续写不崩 |
| 7 | SFT | ~1–2h | 对话格式回答（非纯续写）；loss mask 单测通过 |
| 8 | GRPO（可选） | ~2h | 跑通 reward→update 循环即可，不追分 |
| 9 | 推理 + harness | ~1h | KV cache 与训练 attention 一致；最小 tool loop 跑通 |

**阶段依赖（不可跳步）**：

```
0 → 1 → 2 → 3 → 0.ckpt外推再确认 → 4 → 5 → 6 → 7 → [8] → 9
         ↑__________________|
              2 失败回 1
```

---

## 阶段 0：环境准备 + Checkpoint 外推验证

**学习目标**：确认 A100 算力栈可用；理解「无持久网盘」下训练可恢复的前提。

### 0.1 Conda 与 PyTorch

- [ ] `conda create -n gpt python=3.10 -y && conda activate gpt`
- [ ] `pip install torch --index-url https://download.pytorch.org/whl/cu121`
- [ ] `pip install -r requirements.txt`
- [ ] `export HF_ENDPOINT=https://hf-mirror.com` 写入 `~/.bashrc` 或项目 `scripts/env.sh`

**验证命令**：

```bash
nvidia-smi
python -c "
import torch
assert torch.cuda.is_available()
cap = torch.cuda.get_device_capability()
assert cap[0] >= 8, cap
x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
y = x @ x
print('OK', torch.cuda.get_device_name(), cap, y.dtype)
"
```

**门禁**：输出含 `A100`、`(8, 0)`、`torch.bfloat16`。

### 0.2 存储布局与习惯

- [ ] 代码放 `/` 系统盘项目目录；**不要**假设重启后还在——重要产物外推
- [ ] 文档记录：`/dev/shm` 仅作训练时数据缓存；checkpoint 目录 `/ckpt` 或项目 `ckpt/`
- [ ] 确认矩池云「关机停计费」操作方式；调试代码用无卡/关机，避免挂着 A100 写 TODO

### 0.3 Checkpoint 外推全链路（开训前必做）

**学习目标**：长训中断或关机后，能从外部拉回 `step` 续训。

- [ ] 选定一种外推方式并写入 `scripts/ckpt_push.sh`：
  - **A** `ossutil cp -r ckpt/ oss://...`
  - **B** `huggingface-cli upload ...`
  - **C** `scp -r ckpt/ user@local:...`
- [ ] 写 `scripts/ckpt_pull_test.py`：保存随机初始化的 124M 假模型（或 2 层小模型）→ push → 删本地 → pull → `load_state_dict` 权重 max diff &lt; 1e-6
- [ ] 写 `src/train_pretrain.py` 里的 `save_checkpoint()` / `load_checkpoint()` 接口（阶段 5 会用，此处先 stub 也可）

**门禁**：假 ckpt 往返成功；你知道「最新 ckpt 文件名规则」（如 `ckpt_step_{step}.pt`）。

### 0.4 克隆参考仓库（只读对照）

- [ ] `git clone https://github.com/karpathy/nanochat` → 本地路径记入 `doc/notes.md`
- [ ] `git clone https://github.com/karpathy/nanoGPT` → 同上
- [ ] 在 `doc/notes.md` 记录：nanochat `gpt.py` 中 RoPE / GQA / QK-norm 大致行号（方便阶段 1 对照）

**阶段 0 出口**：0.1 + 0.3 全绿。

---

## 阶段 1：手写 `model.py`（学习核心，按顺序实现）

**学习目标**：能从张量形状推导每一层；理解 RoPE、GQA、QK-norm、SwiGLU、tied embedding 各自解决什么问题。

> **实现顺序强制**：`config` → `rms_norm` → `rope` → `SwiGLU` → `Attention` → `Block` → `GPT`。每步先通过对应 `scripts/verify_*.py` 再写下一步。

### 1.1 `src/config.py`

- [ ] 定义 `@dataclass GPTConfig`，字段与主文档 §1 一致（`vocab_size=50304` 等）
- [ ] 加 `def estimate_params(self) -> int`：粗算 embedding + 12×(attn+MLP) + lm_head tied 不重复计数
- [ ] 加 `def validate(self)`：`n_embd % n_head == 0`，`n_head % n_kv_head == 0`

**验证**：`python -c "from src.config import GPTConfig; c=GPTConfig(); c.validate(); print(c)"`

### 1.2 `rms_norm`（无 learnable 参数版）

**你要理解**：RMSNorm 用 RMS 缩放，比 LayerNorm 少均值中心化；pre-norm 把 norm 放在子层**之前**稳定激活。

- [ ] 在 `model.py` 实现 `def rms_norm(x, eps=1e-6) -> Tensor`，沿最后一维
- [ ] 形状：输入 `(B, T, C)` → 输出同形状

**`scripts/verify_rms_norm.py` 要点**：

- [ ] 与 `F.rms_norm(x, (C,), eps=eps)` 对比，`max_abs_diff < 1e-5`（bf16 可放宽到 1e-3）
- [ ] 随机输入每行（最后一维）L2 范数约在 1 附近（缩放后）

**门禁**：verify 脚本 exit 0。

### 1.3 RoPE：`build_rope_cache` + `apply_rope`

**你要理解**：旋转编码把相对位置信息放进 q·k 点积；`theta` 控制波长；cache 只需按 `seq_len` 算一次。

- [ ] `build_rope_cache(seq_len, head_dim, theta, device)` → `(cos, sin)`，shape 能 broadcast 到 `(B, n_head, T, head_dim)`
- [ ] 选定 **half-split** 或 **interleave** 一种，与 nanochat 一致（在 `doc/notes.md` 写明你的选择）
- [ ] `apply_rope(x, cos, sin)` 只对 q、k 使用（v 不旋转）

**`scripts/verify_rope.py` 要点**：

- [ ] **相对性测试**：构造两组 query/key，位置差相同 → 点积应近似相等（容差 1e-4）
- [ ] **不同距离测试**：位置差不同 → 点积应明显不同
- [ ] 与 nanochat 同 shape 随机张量对比 `apply_rope` 输出（若已 clone，可选 `torch.allclose`）

**门禁**：相对性测试通过；若与 nanochat diff 失败，先修 RoPE 再往下。

### 1.4 `SwiGLU` MLP

**你要理解**：`silu(gate) * up` 再 `down`，参数量与 GELU-MLP 不同；`mlp_hidden=2048` 是为对齐 FLOPs。

- [ ] `class SwiGLU(nn.Module)`：`gate/up/down` 三个 `Linear`，`bias=False`
- [ ] forward：`(B,T,C) -> (B,T,C)`

**验证**（可写在 `verify_model.py` 或单独脚本）：

- [ ] 随机输入 forward 不 NaN；输出 shape 正确
- [ ] 参数量：`3 * n_embd * mlp_hidden + mlp_hidden * n_embd` 每层

### 1.5 `CausalSelfAttention`（GQA + QK-norm + SDPA）

**你要理解**：
- GQA：k/v head 少，repeat 到 q head 数，省 KV 显存（推理更重要，训练也一致）
- QK-norm：对 q、k 做 RMSNorm，抑制 logits 爆炸
- SDPA：`is_causal=True` 代替手写 mask

**实现 checklist（按 forward 顺序写注释并对照）**：

- [ ] `q_proj`: `(B,T,C) -> (B,T,n_head*head_dim)` → view `(B, n_head, T, head_dim)`
- [ ] `k_proj` / `v_proj`: → `(B, n_kv_head, T, head_dim)`
- [ ] `apply_rope` 到 q、k
- [ ] `q = rms_norm(q)`, `k = rms_norm(k)`（沿 head_dim 维）
- [ ] GQA expand：`repeat_interleave` 或 `expand` 使 k,v 为 `(B, n_head, T, head_dim)`
- [ ] `F.scaled_dot_product_attention(q, k, v, is_causal=True)` → `(B, n_head, T, head_dim)`
- [ ] merge heads → `o_proj`
- [ ] `kv_cache` 参数先保留 `None` 分支或 `NotImplemented`（阶段 9 再实现）

**`scripts/verify_gqa.py` 要点**：

- [ ] 临时设 `n_kv_head = n_head`（12），应与「标准 MHA」同构（可与 SDPA 手写参考对比）
- [ ] `n_kv_head=4` 时输出 shape 仍为 `(B,T,C)`，无 NaN

**门禁**：GQA 退化 MHA 测试通过。

### 1.6 `Block`（pre-norm 残差）

- [ ] `x = x + attn(rms_norm(x))`
- [ ] `x = x + mlp(rms_norm(x))`
- [ ] RoPE 的 `cos,sin` 由外部传入（所有层共享 cache）

### 1.7 `GPT` 顶层 + tied embedding

**你要理解**：tied 即 `lm_head.weight` 与 `wte.weight` 共享；loss 为 next-token CE。

- [ ] `nn.Embedding(vocab_size, n_embd)`
- [ ] `lm_head = nn.Linear(n_embd, vocab_size, bias=False)` 并与 embedding tie weights
- [ ] `N × Block` + final `rms_norm`
- [ ] `forward(idx, targets=None)`：
  - 训练：`targets` 给定，返回 `loss`（flatten CE）
  - 推理：`targets is None`，返回 `logits (B,T,vocab)`
- [ ] 在 `__init__` 调用 `_init_weights`：Linear/Embedding 用较小 std（如 0.02），与 nanoGPT 类似

**`scripts/verify_model.py` 要点**：

- [ ] `sum(p.numel() for p in model.parameters())` ≈ **114M**（GQA 4 kv-head + tied embedding 实际值；文档早期写的 120–130M 是 MHA 估值，不适用）
- [ ] 随机 `idx (2,128)`，`loss.backward()` 后每个参数 `grad is not None`
- [ ] bf16 前向在 A100 或 CPU 上无 NaN
- [ ] （可选）同配置 nanochat 子模块权重拷贝后，单步 loss 对齐（误差 &lt; 1e-2 即够学习用）

**阶段 1 出口**：`verify_rms_norm` / `verify_rope` / `verify_gqa` / `verify_model` 全部通过。

---

## 阶段 2：冒烟测试（单 batch overfit）

**学习目标**：用最小代价验证「loss 图、backward、optimizer」整条训练链正确。

### 2.1 `scripts/overfit_one_batch.py`

- [ ] 不读真实 `.bin`：用随机 `idx (4, 1024)` 或从 tiny 文本手 encode 一个 batch
- [ ] **固定 seed**；关闭 dropout（模型里若有）；**同一 batch** 循环
- [ ] AdamW `lr=1e-3`（冒烟可略高）；bf16 autocast；**先** `use_compile=False`
- [ ] 每 10 step 打印 loss；跑 300–500 step

**判据**：

- [ ] loss 从 ~`log(50304)≈10.8` 降到 **&lt; 0.1**（通常 200–400 step 内）
- [ ] 无 NaN/Inf；grad norm 有限

**失败回退路径**（按顺序查）：

1. [ ] 关 compile，降 lr → 1e-4
2. [ ] 回阶段 1：RoPE 方向 / causal / QK-norm 是否落在 q,k
3. [ ] 检查 CE：`logits[...,:-1]` 对 `targets[...,1:]`（label shift 别错）

**阶段 2 出口**：overfit 判据满足。

---

## 阶段 3：数据准备（FineWeb-Edu → `.bin`）

**学习目标**：理解 mmap 式预训练数据格式；文档边界用 EOT 分隔。

### 3.1 `scripts/prepare_data.py`

- [ ] 流式读 `HuggingFaceFW/fineweb-edu` 子集（如 `sample-10BT` 约 25% → 2.5B tokens）
- [ ] `tiktoken.get_encoding("gpt2")`；文档间 append `eot` token id
- [ ] 写入 `data/train.bin`、`data/val.bin`，dtype **`np.uint16`**
- [ ] val 约占 0.5%（最后切分或 reservoir 均可，须可复现 seed）

### 3.2 数据验证

- [ ] 统计 token 数：`train` ≈ 2.5e9（允许 ±5%）
- [ ] 随机 offset 取 256 token → `decode` 肉眼可读
- [ ] 文件大小约 `2 * token_count` bytes

### 3.3 持久化与 A100 缓存

- [ ] **外推一份** `train.bin`/`val.bin` 到 OSS/本地（实例会丢）
- [ ] 开训前：`cp data/*.bin /dev/shm/`；`train_pretrain.py` 通过 env `DATA_DIR=/dev/shm` 读取

**阶段 3 出口**：验证通过 + 外部备份存在。

---

## 阶段 4：Profiling（喂饱 A100）

**学习目标**：会算 MFU、会看 GPU-Util；用实测反推 5h 预算是否靠谱。

### 4.1 `scripts/profile_train.py`

- [ ] 读 `/dev/shm` 的 `.bin`；真实 `DataLoader`（`num_workers=4` 起，可调）
- [ ] 跑 **150–200 step**；记录每 step  wall time
- [ ] 初值：`micro_batch=32`, `grad_accum=16`, `seq_len=1024`, bf16, `compile=False` 先测再开 compile

### 4.2 实测记录表（填完再开阶段 5）

| 指标 | 实测值 | 你的动作 |
|------|--------|----------|
| tokens/sec | | `micro_batch * seq_len * grad_accum / step_time` |
| 峰值显存 (GB) | | 若 &lt;25G，可试 `micro_batch=48/64` |
| GPU-Util % | | &lt;80% → shm / num_workers / 加大 batch |
| MFU % | | `6*N*tokens_per_sec / 312e12`（N=124e6） |
| 预计 2.5B 耗时 | | `2.5e9 / tokens_per_sec / 3600` h |
| 预计成本 | | 耗时 × 2.80 元/h |

**决策**：

- [ ] 定稿 `micro_batch` + `grad_accum`，保证 **~0.5M tokens/step**
- [ ] 若 GPU-Util 低：先优化 IO，再考虑加 batch
- [ ] 通过后再设 `use_compile=True` 复测 50 step，确认加速且无损

**阶段 4 出口**：GPU-Util ≥80%；实测表写入 `logs/profile_YYYYMMDD.txt`。

---

## 阶段 5：正式预训练（2.5B tokens）

**学习目标**：完整 pretrain loop；checkpoint/resume；日志与外推习惯。

### 5.1 `src/train_pretrain.py` 必备模块

- [ ] **数据**：mmap `np.memmap` 读 `uint16`，随机起点切片 `(B,T)`（nanoGPT 同款）
- [ ] **优化器**：AdamW，`betas=(0.9,0.95)`，`weight_decay=0.1` 仅 2D 权重（`ndim>=2` 的 Parameter）
- [ ] **LR**：warmup 150 + cosine，`peak_lr=6e-4`，`min_lr=6e-5`，`total_steps=5000`
- [ ] **循环**：grad_accum → `clip_grad_norm_(1.0)` → `step` → `scheduler.step`
- [ ] **日志**：每 step 记 loss/lr；每 50 step 记 tokens/sec；wandb 或 `logs/train.csv`
- [ ] **eval**：每 250 step，`val.bin` 上估 loss（固定 20 batch 即可）
- [ ] **ckpt**：每 250 step 存 `model/optimizer/scheduler/step/config`
- [ ] **resume**：启动时自动找最新 `ckpt_step_*.pt`
- [ ] **外推**：后台 `ckpt_push.sh` 每 10 min 同步（阶段 0 已验证）

### 5.2 训练过程自检

- [ ] step 0：打印一次参数量、有效 batch tokens
- [ ] step 100：train loss 应明显下降（相对 step 0）
- [ ] step 500：val loss 应低于初始 val
- [ ] 中途故意 kill 一次，测 resume 从 step 250/500 续上且 loss 连续

### 5.3 健康判据

- [ ] 5000 step 完成；**val loss ~3.0 附近**（FineWeb-Edu，精确值随数据浮动）
- [ ] 无 NaN；最终 ckpt 已外推到 OSS/HF/本地

**阶段 5 出口**：最终 base ckpt 可加载 + 外推副本存在。

---

## 阶段 6：Base Model 评测

**学习目标**：区分「loss 收敛」与「下游略好于随机」；会写最简单 HellaSwag likelihood。

### 6.1 Loss 曲线

- [ ] 从 wandb/csv 画 train/val loss；检查无反常尖刺
- [ ] 过拟合迹象：train≪val 且 val 回升 → 记录即可（124M 数据大，一般不明显）

### 6.2 `scripts/eval_hellaswag.py`

- [ ] 读 HellaSwag validation；每条 4 个 ending
- [ ] 对每个 ending 算 **平均 token NLL**（或总长归一化）；取 loss 最低者为预测
- [ ] 准确率目标：**29–31%**（随机 25%）

### 6.3 定性续写 `src/sample.py`

- [ ] prompt 3–5 个（英文短句）；`temperature=0.8`, `top_k=50`
- [ ] 人工看：是否重复、是否乱码、是否语法基本通顺

**阶段 6 出口**：HellaSwag ≥29% 或你接受复现误差并记录原因；续写可读。

---

## 阶段 7：SFT（对话 + Loss Masking）

**学习目标**：理解 SFT 与 pretrain 的唯一本质差别——**只在 assistant token 上算 loss**。

### 7.1 数据 `scripts/prepare_sft.py`（或合入 train_sft）

- [ ] 下载 `HuggingFaceTB/smoltalk` 子集（先 50k–100k 条够学习）
- [ ] 模板：`<|user|>\n{q}\n<|assistant|>\n{a}<|endoftext|>`
- [ ] 存为 `jsonl` 或 tokenized `sft_train.bin`（可 uint32 存 `(tokens, loss_mask)`）

### 7.2 Loss mask 单测（必须先于训练）

- [ ] 构造一条已知字符串，手标 assistant 区间
- [ ] 断言：`mask[i]==1` 的 token 恰好覆盖 assistant 正文；user 区 mask 全 0
- [ ] forward 只在 `mask==1` 位置累计 CE（实现方式：`loss = (ce * mask).sum() / mask.sum()`）

### 7.3 `src/train_sft.py`

- [ ] 从阶段 5 **base ckpt** 加载（不重新初始化 embedding）
- [ ] `lr=3e-5`（可在 1e-5–5e-5 试）；2–3 epoch；batch 小即可
- [ ] 每 epoch 用 3 个固定 prompt 生成，肉眼看对话格式

**阶段 7 出口**：模型对「What is 2+2?」类问题以 assistant 口吻答，而非续写 user 文本。

---

## 阶段 8（可选）：GRPO on GSM8K

**学习目标**：体验 RL 后训练工程链，不追指标。

- [ ] 读 nanochat / 论文 GRPO 流程图，在 `doc/notes.md` 画你的版本数据流
- [ ] `src/train_rl.py` 最小实现：
  - [ ] sample 一组 completion
  - [ ] rule reward：答案是否匹配（`\boxed{}` 或末行数字）
  - [ ] group 内 advantage 归一化
  - [ ] policy gradient 一步更新
- [ ] 跑 100–200 step 无 crash 即算过

**阶段 8 出口**：日志里有 reward 均值与一次参数更新；可跳过。

---

## 阶段 9：推理引擎 + Harness

**学习目标**：训练 forward 与推理 KV cache 数学一致；理解 Agent 工具循环与上下文拼接。

### 9.1 KV Cache（`src/infer_engine.py`）

- [ ] `kv_cache` 结构：每层存 `(k,v)` shape `(B, n_kv_head, T_cache, head_dim)`
- [ ] **prefill**：整段 prompt 一次 forward，写入 cache
- [ ] **decode**：每步只进 1 token；q 只算最后一位置；k,v append 到 cache
- [ ] 对照测试：prefill+decode 生成 logits 与「全长 forward 取最后一位」差 &lt; 1e-4

### 9.2 采样

- [ ] `temperature`、`top_k`、`top_p` 在 `sample.py` 实现
- [ ] 与阶段 6 续写共用一套逻辑

### 9.3 最小 Tool Harness

- [ ] 定义协议：模型输出 `<tool name="calc">expr</tool>` → 解析 → `eval` 安全子集 → `<result>...</result>` 拼回 context
- [ ] 实现 3 轮循环上限；记录解析失败样例到 `logs/tool_failures.txt`
- [ ] 对比你在 deepseek-tui 的 DSML：在 `doc/notes.md` 写一段「同构点」笔记（学习交付）

**阶段 9 出口**：KV 对照测试通过；工具循环至少成功 1 次 calculator 调用。

---

## 2. 参考对照索引（阶段 1 期间随手记）

实现每个组件前，先在 nanochat `gpt.py` 找到对应函数，再在本文档勾选。

| 你的实现 | nanochat 参考 | nanoGPT 参考 | 注意事项 |
|----------|---------------|--------------|----------|
| RMSNorm | `RMSNorm` | — | 无参数版先实现 |
| RoPE | `precompute_freqs` 一类 | — | half-split 与 cache 一致 |
| GQA | `CausalSelfAttention` | — | repeat kv heads |
| QK-norm | q/k norm | — | 在 RoPE 之后 |
| SwiGLU | `MLP` | — | silu gate |
| Tied emb | `wte` / `lm_head` | `wte.weight` 共享 | 参数量才能进 120–130M |
| 训练 loop | — | `train.py` | 借鉴但重写注释 |
| `.bin` 数据 | — | `data/openwebtext/prepare.py` | uint16 memmap |
| HellaSwag | — | `eval.ipynb` 思路 | 4 选一 likelihood |

---

## 3. 建议时间盒（学习节奏，非硬性）

| 周次 | 任务 | 说明 |
|------|------|------|
| 第 1 天 | 0 + 1.1–1.3 | 环境 + RMS + RoPE verify |
| 第 2 天 | 1.4–1.7 | Attention/Block/GPT + verify_model |
| 第 3 天 | 2 + 3 | overfit + 数据（可无卡下 data） |
| 第 4 天 | 0.3 复核 + 4 + 5 开跑 | 外推 + profile + 预训练启动 |
| 第 5 天 | 5 收尾 + 6 | 评测 |
| 第 6 天 | 7 + 9 | SFT + 推理/harness；8 可选 |

---

## 4. 与主文档的 checklist 对齐

主文档 §2 阶段总览 — 完成本文档对应节后，可在主文档打勾：

- [ ] 阶段 0 ← 本文 §阶段 0
- [ ] 阶段 1 ← 本文 §阶段 1
- [ ] 阶段 2 ← 本文 §阶段 2
- [ ] 阶段 3 ← 本文 §阶段 3
- [ ] 阶段 4 ← 本文 §阶段 4
- [ ] 阶段 5 ← 本文 §阶段 5
- [ ] 阶段 6 ← 本文 §阶段 6
- [ ] 阶段 7 ← 本文 §阶段 7
- [ ] 阶段 8 ← 本文 §阶段 8（可选）
- [ ] 阶段 9 ← 本文 §阶段 9

---

## 5. 当前推荐下一步

1. [ ] 完成 **阶段 0.1 + 0.3**（环境 + ckpt 外推）
2. [ ] 建仓库目录，写 `src/config.py` + `rms_norm` + `scripts/verify_rms_norm.py`
3. [ ] 通过后继续 **1.3 RoPE**（最容易写错，单独花半天值得）

实现中某一步卡住时，带上：**verify 脚本输出**、**tensor shape 打印**、**你已对照的 nanochat 行号**，便于精确定位。
