# 124M 现代 Decoder-Only 模型：预训练 + 后训练全流程执行方案

> **目标**：在矩池云单卡 A100-PCIE-40G 上，用 PyTorch 从头搭建并训练一个约 124M 参数的现代 decoder-only 模型，打通「预训练 → 后训练 → 推理/harness」全流程，为 LLM/Agent 工程建立第一性原理认知。
>
> **本方案的核心约束（已确定的最终硬件）**
> - 参数量：约 124M（GPT-2 small 量级，**tied embedding**，对齐公开 baseline 便于对照）
> - 硬件：**矩池云 A100-PCIE-40G**（Ampere sm_80，40GB HBM2，单卡，CUDA 12.8 / 驱动 570，约 2.80 元/h）
> - 精度：**BF16**（A100 原生支持，无需 FP16+GradScaler）；注意力用 **SDPA / FA2**（FA3 是 Hopper 专属，A100 不需要）
> - 预算：≤ 1000 元（在 2.80 元/h 的 A100 上等于"几乎无限"，全流程预计仅花几十元）
> - 数据：FineWeb-Edu，约 2.5B tokens（Chinchilla 最优 ≈ 20 × 124M）
> - 路线：核心 `model.py` 自己手写，nanochat/nanoGPT 作「参考答案」做数值验证
>
> **⚠️ 平台特性（矩池云 A100 的关键约束）**：A100 实例**不支持个人持久网盘**。checkpoint（124M 约 1.5GB）必须走"**本地盘高速读写 + 定期外推到对象存储/HF Hub/本地电脑**"的方案，详见第 8、13 节。开训前必须先验证外推链路。
>
> **实现拆解**：逐步任务、验证脚本、门禁条件见 [nanoGPT-124M-详细实现计划.md](./nanoGPT-124M-详细实现计划.md)。

---

## 0. 关键数字与必须先验证的假设

| 项 | 取值 | 说明 / 不确定性 |
|---|---|---|
| 充分训练 tokens | 2.5B | Chinchilla 20×params。学习目的可在 1.5–3B 间浮动 |
| 预训练耗时 | ≈ 5–6 h（单卡 A100-40G） | **假设 MFU≈35%；A100 BF16 算力约 A10 的 2.5×，实际以 profiling 为准** |
| 预训练成本 | ≈ 15–17 元 | A100 @ 2.80 元/h；小任务可能受数据 IO 拖累，见阶段 4 |
| 后训练 + 试错预算 | ≈ 950+ 元 | 预算极宽裕，可反复重训 + 完整后训练 + 消融实验 |
| optimizer steps | ≈ 5000 | = 2.5B tokens ÷ 0.5M tokens/step |
| checkpoint 体积 | ≈ 1.5 GB（fp32 model+optim） | 小，便于外推到对象存储/HF/本地，对抗 A100 无持久网盘 |

> ⚠️ **所有耗时/成本是估算。正式开训前必须做 profiling（阶段 4）实测 `tokens/sec`，反推真实 MFU 再下单长任务。**

---

## 1. 模型架构规格

复现一个**现代 decoder-only baseline**（非纯 GPT-2，也非完整 nanochat），组件清单：

| 组件 | 选择 | 替代的旧设计 |
|---|---|---|
| 位置编码 | RoPE (θ=10000) | learned absolute PE |
| 归一化 | RMSNorm，pre-norm | LayerNorm，post-norm |
| 注意力 | Causal + **GQA**（12 query / 4 kv head）+ SDPA | MHA + 手写 softmax |
| QK 稳定化 | QK-norm（对 q,k 做 RMSNorm） | 无 |
| 激活 | SwiGLU | GELU |
| Embedding | **tied**（输入输出共享） | — |
| 注意力后端 | `F.scaled_dot_product_attention`（A100 自动走 FA2 后端） | FlashAttention-3（Hopper 专属，A100 不需要） |

**配置（约 124M params）**

```python
@dataclass
class GPTConfig:
    vocab_size: int = 50304     # tiktoken gpt2 实际 50257，pad 到 64 的倍数加速
    n_layer:    int = 12
    n_head:     int = 12        # query heads
    n_kv_head:  int = 4         # GQA：kv head 数 < query head 数
    n_embd:     int = 768       # head_dim = 768/12 = 64
    block_size: int = 1024      # 训练序列长度
    mlp_hidden: int = 2048      # SwiGLU 近似 (8/3)*n_embd，保持 FLOPs 与标准 MLP 相当
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
```

> **为什么 tied embedding 而非 nanochat 的 untied**：untied 会多出约 38M 参数（vocab×n_embd），把模型推到 ~162M，破坏「124M、可对照 GPT-2」的设定。学习阶段保持可对照优先。

---

## 2. 阶段总览（带 checklist）

> 各阶段的**子任务、产出文件、验证命令、出口门禁**见 [详细实现计划](./nanoGPT-124M-详细实现计划.md)。

- [ ] **阶段 0** 环境准备（矩池云 A100 + 依赖）
- [ ] **阶段 1** 手写 `model.py` 并做组件级数值验证
- [ ] **阶段 2** 冒烟测试：单 batch overfit 到 ~0
- [ ] **阶段 3** 数据准备：FineWeb-Edu → tokenized `.bin`
- [ ] **阶段 4** Profiling：实测吞吐，核算真实成本
- [ ] **阶段 5** 正式预训练：124M × 2.5B tokens
- [ ] **阶段 6** Base model 评测（loss / HellaSwag）
- [ ] **阶段 7** 后训练 SFT（对话能力）
- [ ] **阶段 8**（可选）RL：GRPO on GSM8K
- [ ] **阶段 9** 推理引擎 + harness 衔接

---

## 3. 阶段 0：环境准备

**实例**：矩池云 A100-PCIE-40G（约 2.80 元/h，按量计费，**关机即停止计费**）。CUDA 12.8 / 驱动 570，已预置 `(myconda)` 环境。

> **省钱习惯**：写代码、调试这类不吃 GPU 的活，用矩池云"无卡模式 / 关机保留"（若支持）下载数据、写代码；真正跑训练再上 A100。关机要彻底关，不是只断 SSH。

**环境**（建议建干净的专用 conda 环境，避免与预装包冲突）：
```bash
conda create -n gpt python=3.10 -y && conda activate gpt
pip install --upgrade pip
# 驱动 570 / CUDA 12.8 向下兼容 cu121 wheel，最稳：
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install tiktoken datasets numpy tqdm wandb huggingface_hub
# flash-attn 可选（A100 用 FA2；SDPA 已足够，可先不装）
```

**国内网络提醒**：矩池云在国内直连顺畅，无需科学上网。但 HuggingFace 仍建议挂镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com   # 或改用 ModelScope 下载 FineWeb-Edu / SmolTalk
```

**存储布局（针对 A100 无持久网盘，重要）**：
- `/`（系统盘 200G）：放代码、conda 环境
- `/dev/shm`（45G 内存盘，**最快**）：开训前把 `.bin` 数据集（约 5GB）整个拷进来，数据加载零延迟，消除 A100 的 dataloader 瓶颈。**重启即清空，只当临时高速缓存**
- checkpoint：写本地盘，定期外推（OSS / HF Hub / scp 到本地），见第 8、13 节

**验证环境**：
```bash
nvidia-smi   # 应看到 A100-PCIE-40GB, 40960MiB
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
# 期望：True  A100-PCIE-40GB  (8, 0)
# (8,0)=sm_80 → BF16 / FA2 / torch.compile 全部可用
```

---

## 4. 阶段 1：手写 `model.py` + 组件验证

这是**学习重点**。以下是骨架，**关键逻辑留 TODO 由你实现**，每个组件实现后对照 nanochat 的 `gpt.py` 做数值验证。

```python
import torch, torch.nn as nn, torch.nn.functional as F

def rms_norm(x, eps=1e-6):
    # TODO: 自己实现，不用 nn.LayerNorm。无 learnable 参数版本：
    # return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    ...

def build_rope_cache(seq_len, head_dim, theta=10000.0, device=None):
    # TODO: 返回 cos, sin，shape 便于广播到 (B, n_head, T, head_dim)
    ...

def apply_rope(x, cos, sin):
    # TODO: 对 q 或 k 应用旋转。注意 half-split 还是 interleave 要和 cache 一致
    ...

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.n_kv_head = cfg.n_head, cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # GQA：q 投影到 n_head，k/v 投影到 n_kv_head
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, cos, sin, kv_cache=None):
        # 1) 投影 q,k,v 并 reshape 到 (B, n_head/n_kv_head, T, head_dim)
        # 2) 对 q,k 应用 RoPE
        # 3) QK-norm：q, k = rms_norm(q), rms_norm(k)   ← 稳定训练，防 loss NaN
        # 4) GQA：把 k,v 沿 head 维 repeat n_head//n_kv_head 次
        # 5) F.scaled_dot_product_attention(q, k, v, is_causal=True)  ← A100 上自动走 FA2 后端
        # 6) o_proj 输出
        # TODO
        ...

class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.mlp_hidden
        self.gate = nn.Linear(cfg.n_embd, h, bias=False)
        self.up   = nn.Linear(cfg.n_embd, h, bias=False)
        self.down = nn.Linear(h, cfg.n_embd, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def forward(self, x, cos, sin):
        # pre-norm 残差：x = x + attn(rms_norm(x)); x = x + mlp(rms_norm(x))
        # TODO
        ...

class GPT(nn.Module):
    # token embedding(tied with lm_head) + N×Block + final rms_norm + lm_head
    # forward 返回 loss(训练) 或 logits(推理)
    # TODO
    ...
```

**组件级验证清单**（每项独立写小脚本测试）：
- [ ] `rms_norm`：输出每行 L2 范数稳定，与 `F.rms_norm` 数值一致
- [ ] RoPE：旋转后相对位置点积只依赖距离差（构造两组同距离的 q,k 验证）
- [ ] GQA：kv head=n_head 时退化为标准 MHA，结果与 baseline 一致
- [ ] 整体前向：参数量 `sum(p.numel())` ≈ **114M**（GQA 4 kv-head + tied embedding 的实际规模；120–130M 是 MHA 估值，不适用本架构）
- [ ] 反向：`loss.backward()` 后所有参数 `grad` 非 None、无 NaN

---

## 5. 阶段 2：冒烟测试（overfit 单 batch）

**目的**：用最便宜的方式证明 pipeline 无 bug。**这一步可在本地 CPU 或矩池云无卡/短租模式下做，几乎不计费。**

- 取一个固定的小 batch（如 4×1024 tokens），关闭 dropout / 数据 shuffle
- 反复在这**同一个 batch** 上训练
- **判据**：loss 应在几百步内降到接近 0（模型记住了这个 batch）
- 若 loss 不降 / 发散 → 回到阶段 1 查 RoPE 方向、mask、lr、QK-norm

> 这是检验「实现正确性」最高性价比的手段。没通过不要进入真实训练。

---

## 6. 阶段 3：数据准备

**数据集**：FineWeb-Edu，取约 2.5B tokens 子集（如 `sample-10BT` 的前 1/4）。

**Tokenizer**：直接用 `tiktoken` 的 GPT-2 BPE（50257 词表），**不自己训** —— tokenizer 不是本次学习重点，复用成熟实现。

**预处理为 `.bin`（nanoGPT 风格，简单高效）**：
```python
# 流程：流式读取 FineWeb-Edu → tiktoken 编码 → np.uint16 → 写入 train.bin / val.bin
# 关键点：
#   - 文档间用 eot token (<|endoftext|>) 分隔
#   - uint16 足够（vocab < 65536）
#   - 留出 ~0.5% 作为 val.bin 用于监控
```
- [ ] 产出 `train.bin`（≈ 2.5B tokens ≈ 5GB）、`val.bin`
- [ ] 验证：随机抽 token 用 tiktoken decode 回文本，肉眼检查可读
- [ ] **开训前把 `.bin` 拷到 `/dev/shm`**（45G 内存盘）：`cp *.bin /dev/shm/`，dataloader 从这里读，A100 不会被磁盘 IO 拖累
- [ ] 源 `.bin` 另存一份到外部（OSS / 本地），因为 `/dev/shm` 和系统盘在 A100 上都可能不持久

> **中文问题**：本阶段先纯英文跑通，与公开 baseline 可对照。中文留到阶段 7（SFT）再视情况引入。

---

## 7. 阶段 4：Profiling（开训前必做）

A100 算力强，124M 模型小，**最大风险不是算力而是数据 IO 把 GPU 喂不饱**。先跑 100–200 步实测：

| 指标 | 实测值 | 用途 |
|---|---|---|
| `tokens/sec` |  | 反推总耗时 = 2.5e9 / tokens_per_sec |
| GPU 显存占用 |  | 40G 很宽松；有余量大幅加大 micro_batch |
| GPU-Util（看 `nvidia-smi`） |  | **若长期 <80%，说明 dataloader 是瓶颈** |
| MFU |  | = 实际 FLOPs / A100 理论峰值(BF16 ≈312 TFLOPS) |

**核算公式**：
- 训练总 FLOPs ≈ `6 × 124e6 × 2.5e9 ≈ 1.86e18`
- 总耗时(秒) ≈ `1.86e18 / (有效 TFLOPS × 1e12)`；MFU 35% → 有效 ≈ 110 TFLOPS → ≈ 17000 s ≈ **5 h**
- 成本 ≈ 耗时 × 2.80 元/h ≈ **15 元**

**决策点（A100 上重点是喂饱 GPU，不是省钱）**：
- GPU-Util 偏低 → 数据放 `/dev/shm`、加 `num_workers` 预取、增大 micro_batch
- 显存充裕（必然）→ micro_batch 从 12 拉到 32–64，减少 grad_accum，吞吐更高
- 预算极宽裕，**不必为省钱砍 tokens**；若想体验更大模型，余量足够支持 350M

---

## 8. 阶段 5：正式预训练

**训练超参（GPT-2 124M 经典配置，A100-40G）**：

```python
# Optimizer
optimizer   = AdamW
betas       = (0.9, 0.95)
weight_decay = 0.1          # 只对 2D 权重(矩阵)施加，不对 norm/embedding
eps         = 1e-8

# Learning rate schedule：linear warmup + cosine decay
peak_lr     = 6e-4
min_lr      = 6e-5
warmup_steps = 150
total_steps  = 5000

# Batch（有效 batch ≈ 0.5M tokens/step）
micro_batch = 32            # ← A100-40G 显存宽松，可比 A10 大很多；以 profiling 为准
seq_len     = 1024
grad_accum  = 16            # micro_batch=32 时：32×1024×16 ≈ 0.52M tokens/step
grad_clip   = 1.0

# 精度与加速
dtype       = torch.bfloat16   # A100 原生支持 bf16，无需 GradScaler
use_compile = True             # A100(sm_80) 支持 torch.compile，首次编译慢属正常
```

**训练 loop 要点**：
- [ ] 每 step：grad_accum 个 micro-batch 累积 → clip → optimizer.step → scheduler.step
- [ ] 每 250 step：在 val.bin 上算 val loss + **存 checkpoint 到本地盘**
- [ ] 用 wandb 或本地 log 记录 train/val loss、lr、tokens/sec、GPU-Util
- [ ] checkpoint 含：model / optimizer / scheduler / step / config（resume 必需）

**健康判据（参考 nanoGPT 124M）**：
- val loss 应稳定下降，最终落在约 **3.0 附近**（FineWeb-Edu，2.5B tokens 量级；具体值依数据而定）
- loss 突然变 NaN → 检查 QK-norm 是否启用、lr 是否过大、grad_clip 是否生效

**⚠️ Checkpoint 外推（A100 无持久网盘，必做）**：
```bash
# A100 实例不持久保存，checkpoint 必须外推，否则关机即丢。
# 训练脚本每 250 step 存到本地 /ckpt/，另起一个循环把新 ckpt 推到外部：
while true; do
  ossutil cp -r /ckpt/ oss://your-bucket/gpt-ckpt/ --update    # 或 huggingface-cli upload / scp 到本地
  sleep 600
done
# 开训前先存一个假 checkpoint，跑通"推上去→拉回来→load 成功"全链路再正式训练
```
> 124M 的 checkpoint 仅约 1.5GB，外推几分钟完成。**这一步没验证过，不要开始长训练**——这是动态实例最容易翻车的地方。

---

## 9. 阶段 6：Base Model 评测

124M 很小，**MMLU 等知识类基本是随机水平，不必看**。关注：

- **train/val loss 曲线**：是否平滑收敛、有无过拟合
- **HellaSwag**（nanoGPT 标准对照项）：124M 充分训练约 **29–31%**（随机 25%）。达到说明 base 合格
- **定性续写**：给几个 prompt 看生成是否连贯（非重复、语法通顺）

工具：可用 `lm-eval-harness` 跑 HellaSwag；或自己写 likelihood 比较（HellaSwag 是 4 选 1，取 loss 最低选项）。

> **这一步通过 = 你已经独立完成一次完整预训练**，核心目标（掌握 pretrain 流程）已达成。后续是后训练增量。

---

## 10. 阶段 7：后训练 SFT（对话能力）

**目的**：把「续写文本的 base」变成「能回答问题的 chat 模型」，打通后训练栈。

**数据**：`HuggingFaceTB/smoltalk`（对话 SFT 数据）或更小子集。如需中文，在此引入中文指令数据。

**Chat 模板**（定义对话结构，base 阶段未见过）：
```
<|user|>\n{问题}\n<|assistant|>\n{回答}<|endoftext|>
```

**关键技术点**：
- [ ] **Loss masking**：只在 assistant 回答部分计算 loss，user/prompt 部分 mask 掉。这是 SFT 与 pretrain 最本质的区别，务必正确实现
- [ ] lr 远小于 pretrain：`1e-5 ~ 5e-5`，训练 2–3 epochs
- [ ] 从阶段 5 的 base checkpoint 初始化，不要从头
- [ ] 成本很低（数据量小），可多试几组超参

**验证**：给模型问一个简单问题，看它是否按对话格式回答（而非续写）。124M 能力有限，能「像在对话」即达标。

---

## 11. 阶段 8（可选）：RL — GRPO on GSM8K

> **进阶/可选**。124M 在 GSM8K 上数学能力很弱，这一步主要是**体验 RL 后训练的工程流程**，不追求指标。Karpathy 也说明 nanochat 的 RL 支持尚处早期。

- 方法：GRPO（group relative policy optimization），在 GSM8K 上以答案正确与否为 reward
- 价值：理解 reward 计算、采样、优势归一化、策略更新的循环
- 若预算紧张，**可跳过**，不影响「打通后训练」的主目标（SFT 已是后训练核心）

---

## 12. 阶段 9：推理引擎 + Harness 衔接

这一步直接对接你的 **Agent / harness 工程目标**：

- [ ] **KV cache 推理**：实现 prefill + 逐 token decode，对照训练时的 attention 验证一致性
- [ ] **采样**：temperature / top-k / top-p
- [ ] **最小工具调用循环**：定义一个工具协议（如 `<tool>...</tool>`），模型输出工具调用 → 解析 → 执行（如简单计算器/Python）→ 把结果回填上下文 → 继续生成

> 这是从「模型」到「Agent harness」的桥。即便 124M 模型本身能力弱，**这套 harness 机制与你在 deepseek-tui 里处理 DSML 工具层是同构的** —— 你会从底层理解工具调用协议、上下文拼接、解析失败模式这些问题的来源。

---

## 13. 成本与 Checkpoint 策略汇总

| 阶段 | 估算成本 | 备注 |
|---|---|---|
| 0–2 环境/手写/冒烟 | ~5 元 | 用关机/无卡模式写代码，几乎不计费 |
| 3 数据准备 | ~5 元 | 下载+tokenize，CPU 为主 |
| 4 profiling | ~3 元 | 1h A100 |
| 5 预训练 | ~15 元 | A100 @ 2.80 元/h × ~5h |
| 6 评测 | ~3 元 | |
| 7 SFT | ~5 元 | 数据小 |
| 8 RL（可选） | ~15 元 | 可跳过 |
| 9 harness | ~3 元 | 推理为主 |
| **合计** | **~50 元（不含重跑）** | 1000 元预算下可重训近 20 轮，余量极充裕 |

**A100 上的省钱/避坑铁律**：
1. **关机即停计费**——调试/写代码用无卡或关机模式，跑训练才上卡，用完彻底关机
2. **checkpoint 必须外推**（OSS/HF/本地）——A100 无持久网盘，关机即丢，这是头号风险
3. 任何长任务前先 profiling，重点确认 GPU-Util 没被数据 IO 拖低
4. 数据放 `/dev/shm` 喂饱 A100

---

## 14. 风险与排错速查

| 症状 | 可能原因 | 处理 |
|---|---|---|
| HF 下载失败 | 国内网络 | `export HF_ENDPOINT=https://hf-mirror.com` 或 ModelScope |
| CUDA OOM | micro_batch 过大 | 降 micro_batch、升 grad_accum（有效 batch 不变） |
| loss = NaN | lr 过大 / 未启用 QK-norm / grad_clip 失效 | 降 lr、确认 QK-norm、检查 clip |
| loss 不降（overfit 测试） | RoPE 方向错 / mask 错 | 回阶段 1 逐组件验证 |
| 关机后数据/进度全丢 | A100 实例无持久存储 | checkpoint 外推 OSS/HF/本地；数据源留外部 |
| 关机后重连失败 | 矩池云端口/主机名变化 | 回控制台取最新 `ssh -p ...`，更新 SSH config |
| torch.compile 报错 | 编译器/算子不兼容 | 调试期 `use_compile=False`，跑通再开 |
| GPU-Util 低、吞吐差 | dataloader 瓶颈（A100 太快喂不饱） | 数据放 `/dev/shm`、加 num_workers、增大 micro_batch |

---

## 15. 参考实现对照（非直接运行）

- **nanochat** (`karpathy/nanochat`)：`gpt.py`（约 291 行）是现代架构的权威参考。你手写每个组件后对照它验证。它默认 FA3，A100 上把 attention 用 SDPA（自动走 FA2 后端）即可。
- **nanoGPT** (`karpathy/nanoGPT`)：经典 GPT-2 124M 预训练参考，训练 loop、数据 `.bin` 处理、HellaSwag 评测可直接借鉴。
- **定位**：把它们当「答案」做数值对照，核心 `model.py` 自己写，工程脚手架（数据/分布式/优化器）可借用。这样既满足从第一性原理搭建，又有正确性锚点。

---

## 执行顺序速记

```
0 环境 → 1 手写model → 2 冒烟overfit → 3 数据 → 4 profiling(核算成本)
  → 5 预训练(2.5B) → 6 评测(HellaSwag~30%) → 7 SFT(对话) → [8 RL可选] → 9 harness
```

**当前状态**：A100 已连上（CUDA 12.8 / 驱动 570 / 40G 全空闲）。**下一步**：完成阶段 0（建 conda 环境 + 装 torch + 验证 sm_80）后进入阶段 1，把 `model.py` 写起来（RoPE / GQA / QK-norm / RMSNorm），写完发我做 review，或卡在某个组件时贴出来定位。

架构选型与流程我有把握；所有耗时/成本是估算（A100 BF16≈312 TFLOPS、MFU 假设 35%），以阶段 4 profiling 实测为准。矩池云的无卡模式是否支持、数据盘/对象存储的具体路径，以你控制台为准——开训前务必先验证 checkpoint 外推链路。
