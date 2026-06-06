# 124M 模型后训练方案：指令遵循 + 工具调用

> **执行拆解**：逐步任务、产出文件、验证命令、门禁条件见 [posttraining-124M-执行方案.md](./posttraining-124M-执行方案.md)。

> **前提（已确定）**
> - Base model：约 124M 参数、英文、预训练已完成（FineWeb-Edu，GPT-2 tiktoken，`vocab_size=50304`）
> - 架构：RoPE + RMSNorm + GQA(12q/4kv) + QK-norm + SwiGLU + tied embedding + SDPA
> - 硬件：矩池云 A100-PCIE-40G（BF16，约 2.80 元/h，**无持久网盘**，checkpoint 需外推）
> - 目标：让模型（1）能用对话格式回应、（2）遵守基本指令、（3）按统一格式调用工具
>
> **现实定位（决定一切预期）**：124M 太小。后训练后它能学到工具调用与对话的**格式（形）**，但**判断力弱**——复杂指令会失败、工具参数常填错。成功标准定为「对话连贯 + 指令格式正确 + tool_call 合法」，**不是准确率**。模型能力的瓶颈在规模，但 harness 机制（解析/执行/回填）不依赖模型多聪明——这正是本方案要建立的底层认知。

---

## 0. 后训练全景

```
预训练 base
   │
   ├─ 阶段 A: Chat Template + Special Token 设计（先定契约，全程一致）
   ├─ 阶段 B: 数据准备（对话 + 工具调用，混合）
   ├─ 阶段 C: 数据预处理（tokenize + loss mask + packing）
   ├─ 阶段 D: SFT 训练（核心）
   ├─ 阶段 E: 评估（格式合法率为主）
   ├─ 阶段 F: Harness 工具调用闭环（对接 Agent 认知）
   └─ 阶段 G:（可选）DPO 偏好对齐
```

**核心原则**：先把**对话 SFT** 单独跑通、确认 loss mask 与格式正确，**再加入工具调用数据**。一次性混进来，出问题分不清是对话还是工具的锅。

---

## 1. 阶段 A：Chat Template 与 Special Token（最先定，是全局契约）

因为模型是你从头训的，格式**自己定**，选最易解析的。SFT 数据格式与 harness 解析格式**必须逐字节一致**——这是工具调用最容易翻车的地方。

### Special Token 分配（利用 vocab 预留 slot）

GPT-2 实际词表 0–50256（其中 50256 = `<|endoftext|>`），你 padding 到 50304，**id 50257–50303 共 47 个空 slot 可用**。把角色/工具标记映射到这些 id，得到干净的单 token 边界，且不改 `vocab_size`、不破坏 tied embedding：

| token | id | 用途 |
|---|---|---|
| `<|system|>` | 50257 | system 段开始 |
| `<|user|>` | 50258 | user 段开始 |
| `<|assistant|>` | 50259 | assistant 段开始 |
| `<|tool_call|>` | 50260 | 模型发起工具调用（模型生成） |
| `<|tool_result|>` | 50261 | 工具返回结果（环境注入，**非模型生成**） |
| `<|eot|>` | 50262 | 单个 turn 结束 |

> tiktoken 的 gpt2 encoding **不认识**这些 special token。预处理时用 `enc.encode_ordinary(text)` 编码自然语言，再**手动拼接**上面的 id（不要走 encode）。推理生成时同理，靠检测这些 id 来切分。

### 模板格式（示例）

```
<|system|>You are a helpful assistant. Available tools:
calculator(expression: str) -> number<|eot|>
<|user|>What is 23 * 47?<|eot|>
<|assistant|><|tool_call|>{"name": "calculator", "arguments": {"expression": "23*47"}}<|eot|>
<|tool_result|>1081<|eot|>
<|assistant|>23 times 47 is 1081.<|eot|>
```

要点：
- 工具声明放 system 段（自然语言 + 简单签名，124M 读不了复杂 JSON schema）
- `<|tool_call|>` 后跟**单行 JSON**（`name` + `arguments`），越简单越好
- `<|tool_result|>` 段是**环境注入**的，训练时必须 mask（见阶段 C）

---

## 2. 阶段 B：数据准备

两类数据混合，缺一类模型就只会一种。

### 对话 / 指令数据
- **首选**：`HuggingFaceTB/smoltalk` 的 `smol-magpie-ultra` 子集，或更小的 `smol-smoltalk`（小模型精简版）
- 取子集即可，**别用全量 1M**：124M 消化不了那么多样化数据。建议 **~50k 条对话样本**

### 工具调用数据
- SmolTalk 内含 APIGen-Function-Calling（80k）；或独立用 `Salesforce/xlam-function-calling-60k`
- 取 **~20k 条**。注意这些是原始格式，**必须转换成你阶段 A 定的模板**（统一 special token + 单行 JSON）

### 混合比例
- **对话 70–80% + 工具 20–30%**。纯工具数据 → 只会调工具不会聊天；反之亦然
- 工具调用的 JSON 语言无关，原始数据是英文正好（与你的英文 base 一致）

### 数据量与时间
| 配置 | 样本 | epochs | 估计耗时(A100) | 成本 |
|---|---|---|---|---|
| 推荐起步 | 50k 对话 + 20k 工具 | 3 | ~30–60 min | ~2–4 元 |
| 最小跑通 | 10k + 5k | 2 | ~10–20 min | ~1 元 |

> 时间是估算（取决于 packing 效率与平均长度），以实测 `tokens/sec` 为准。SFT 在你的预算里是小事，重点是正确性。

---

## 3. 阶段 C：数据预处理（最关键的正确性环节）

把每个样本转成 `(input_ids, labels)`，其中 **labels 用 -100 标记不算 loss 的位置**（`F.cross_entropy(ignore_index=-100)`）。

### Loss masking 规则（务必正确）

**只在 assistant 真正生成的内容上算 loss**：
- ✅ 算 loss：`<|assistant|>` 之后到 `<|eot|>` 的内容（包括它输出的 `<|tool_call|>{...}`）
- ❌ mask 掉：`<|system|>`、`<|user|>` 段
- ❌ **mask 掉 `<|tool_result|>` 段** —— 这是环境喂进去的、不是模型生成的。不 mask 会让模型去学「预测工具返回值」，那是错的，工具结果应由真实执行提供

### 预处理代码骨架（关键处留 TODO）

```python
import numpy as np, json
IGNORE = -100
SPECIAL = {  # 阶段 A 的分配
    "system": 50257, "user": 50258, "assistant": 50259,
    "tool_call": 50260, "tool_result": 50261, "eot": 50262,
}

def build_example(conversation, enc):
    """conversation: [{"role": "...", "content": "..."}, ...]
    返回 (input_ids, labels)，labels 中非 assistant 内容置 IGNORE。
    """
    ids, labels = [], []
    for turn in conversation:
        role = turn["role"]
        role_tok = SPECIAL[role] if role in SPECIAL else SPECIAL["user"]
        content_ids = enc.encode_ordinary(turn["content"])

        # 角色标记本身不算 loss
        ids.append(role_tok);           labels.append(IGNORE)
        ids.extend(content_ids)
        if role == "assistant":
            labels.extend(content_ids)           # ← assistant 内容算 loss
        else:
            labels.extend([IGNORE] * len(content_ids))  # user/system/tool_result mask
        ids.append(SPECIAL["eot"])
        # eot 是否算 loss：assistant turn 的 eot 应算（教模型学会停），其余 mask
        labels.append(content_ids and role == "assistant" and SPECIAL["eot"] or IGNORE)
        # TODO: 上一行逻辑写清楚——assistant turn 的 eot label=eot_id，否则 IGNORE
    return ids, labels

# TODO:
#  1) tool_call turn 的 content 是 "<|tool_call|>" + json.dumps(call) —— 注意 tool_call 标记也要算 loss(模型要学会发起调用)
#  2) tool_result turn 整段 mask
#  3) 验证：抽几条，把 labels != IGNORE 的位置 decode 出来，肉眼确认只剩 assistant 内容
```

### Packing
把多条短对话打包进一个 `block_size=1024` 序列（用 `<|eot|>` 自然分隔），比逐条 padding 到 1024 高效得多（SmolTalk 多数对话短，不 packing 会浪费 2–3 倍算力在 padding 上）。

### 预处理验收
- [ ] 抽 5 条样本，decode `labels != -100` 的位置，确认**只剩 assistant 生成内容**（含其 tool_call，不含 tool_result）
- [ ] 确认 special token id 正确插入、没被 tiktoken 当普通文本编码
- [ ] 存成 `.bin` 或 packed tensor，拷到 `/dev/shm`

---

## 4. 阶段 D：SFT 训练

### 超参（相对预训练的关键变化）

```python
# 从 base checkpoint 初始化（不是从头！）
init_from = "pretrain_ckpt.pt"

optimizer    = AdamW
betas        = (0.9, 0.95)
weight_decay = 0.0          # SFT 常用 0 或很小，避免破坏 base 知识

# lr 远小于预训练的 6e-4
peak_lr      = 2e-5         # 1e-5 ~ 3e-5 区间
min_lr       = 2e-6
warmup_steps = 50           # SFT 数据少，warmup 短
schedule     = cosine

epochs       = 3            # 124M 易过拟合，别超 3
micro_batch  = 32           # A100-40G 宽松，以 profiling 为准
seq_len      = 1024
grad_clip    = 1.0
dtype        = torch.bfloat16
use_compile  = True
```

### 训练 loop 要点
- [ ] loss 用 `F.cross_entropy(logits, labels, ignore_index=-100)` —— **labels 已含 mask**
- [ ] 每 N step 在留出的 val 对话上算 val loss；存 checkpoint 到本地 + **外推到 OSS/HF/本地**（A100 无持久盘）
- [ ] log：train/val loss、lr
- [ ] **先只跑对话数据**，确认 loss 正常下降、生成像对话后，再加入工具数据重跑

### 健康判据
- train loss 平滑下降；val loss 不应在 1–2 epoch 后明显回升（回升=过拟合，减 epoch 或加数据）
- 生成时模型会**按模板输出**（在 user 后接 `<|assistant|>` 内容并以 `<|eot|>` 收尾），而不是续写

---

## 5. 阶段 E：评估（看格式，不看准确率）

124M 准确率本就不高，纠结无意义。自动化检查这些：

- **对话格式合法率**：生成是否正确以 `<|eot|>` 收尾、不串角色
- **tool_call 合法率**：`<|tool_call|>` 后是否合法 JSON、`name` 是否在声明的工具列表、`arguments` 键是否匹配签名
- **指令遵循（定性）**：给简单指令（"用一句话回答"、"列三点"），看是否大致照做
- **触发判断（定性）**：该用工具时是否会发起 `<|tool_call|>` 这个动作（比参数填对更重要）

```python
def check_tool_call(text, tools_schema):
    # 提取 <|tool_call|> 与 <|eot|> 之间内容，json.loads，校验 name/arguments
    # 返回 (is_valid_json, name_in_list, args_keys_match)
    # TODO
    ...
```

> 不要用 MMLU 等知识类基准——124M 基本是随机水平。

---

## 6. 阶段 F：Harness 工具调用闭环（对接你的 Agent 认知）

这是后训练的落点，也是与你 deepseek-tui DSML 工具层**同构**的部分。即使模型弱，闭环机制完全能跑通。

### 生成 + 工具循环

```python
def chat_with_tools(model, enc, tools, user_msg, max_turns=5):
    ctx = build_prompt(system_with_tools(tools), user_msg)  # 拼到 <|assistant|>
    for _ in range(max_turns):
        out = model.generate(ctx, stop_at=SPECIAL["eot"])    # KV cache 生成到 eot
        if contains(out, SPECIAL["tool_call"]):
            call = parse_tool_call(out)        # 提取并 json.loads
            if call is None:                   # ← 解析失败兜底（模型常输出非法 JSON）
                result = "ERROR: malformed tool call"
            else:
                result = execute(tools, call)  # 真实执行，如 calculator
            ctx += render_tool_result(result)  # 注入 <|tool_result|>...<|eot|><|assistant|>
            continue                           # 带着结果继续生成
        return out                             # 无工具调用 = 最终回答

# 关键工程点（真实 harness 的难点都在这）：
#  - parse_tool_call 必须容错：JSON 截断/多余文本/键缺失都要兜底，不能 crash
#  - execute 要校验工具名与参数，非法时返回错误信息让模型自我纠正
#  - max_turns 防止无限调用循环
#  - tool_result 注入后要 mask（仅推理时无所谓，但与训练格式保持一致）
```

### 起步工具集（简单、可验证）
- `calculator(expression)`：用 `ast.literal_eval` 或受限 eval 算数学
- `get_time()`：返回当前时间
- 1–2 个就够跑通闭环，重点是机制不是工具数量

### 这一步的学习价值
模型弱**反而是好事**：你会被迫处理大量「输出格式不对」的边界情况（非法 JSON、调错工具、参数缺失），而这正是真实 harness 最花功夫的地方——解析失败怎么兜底、怎么让模型自我纠正、上下文怎么管理。

---

## 7. 阶段 G（可选）：DPO 偏好对齐

> **进阶/可选**。124M 上 DPO/RLHF 收益有限，主要是体验偏好对齐的工程流程，不追求效果。

- 方法：DPO（比 PPO/GRPO 简单，无需 reward model 与采样循环）
- 数据：对同一 prompt 准备 (chosen, rejected) 对
- 价值：理解「用偏好对而非标签做对齐」的损失形式
- 预算紧或目标已达成，**可跳过**——SFT 已是指令遵循 + 工具调用的核心

---

## 8. 成本与时间汇总

| 阶段 | 估计成本 | 备注 |
|---|---|---|
| A 模板设计 | 0 | 纯设计，写代码 |
| B 数据准备 | ~2 元 | 下载 + 转换格式，CPU 为主 |
| C 预处理 | ~1 元 | tokenize + mask + pack |
| D SFT（对话→+工具，两轮） | ~5 元 | 两次小训练 |
| E 评估 | ~2 元 | 生成 + 自动检查 |
| F harness | ~2 元 | 推理为主 |
| G DPO（可选） | ~5 元 | 可跳过 |
| **合计** | **~12–17 元** | 1000 元预算下可反复试错 |

---

## 9. 风险与排错

| 症状 | 可能原因 | 处理 |
|---|---|---|
| 模型续写而非对话 | 没学会模板 / loss mask 错 | 查 special token 是否正确插入、assistant 段是否真的算 loss |
| 模型"预测"工具返回值 | tool_result 段没 mask | 阶段 C 把 tool_result 整段置 -100 |
| tool_call 全是非法 JSON | 训练数据格式不一致 / 工具数据太少 | 统一模板、加大工具数据比例、harness 加兜底 |
| val loss 快速回升 | 过拟合（数据少 epoch 多） | 减 epochs、加数据、降 lr |
| 生成不停 / 不输出 eot | assistant 的 eot 没算 loss | 确认 assistant turn 的 eot label 是 eot_id 而非 -100 |
| 模型丢失 base 能力 | lr 太大 / wd 太大 | lr 降到 1e-5、wd 设 0 |
| harness crash | parse_tool_call 没容错 | JSON 解析失败返回兜底错误，不抛异常 |

---

## 10. 验收标准（达到即「打通后训练」）

- [ ] **对话**：给一个普通问题，模型用 `<|assistant|>...<|eot|>` 格式连贯回应（不续写、不串角色）
- [ ] **指令遵循**：简单指令（"一句话回答"、"列三点"）大致照做
- [ ] **工具调用格式**：该用工具时发起 `<|tool_call|>`，JSON 合法、工具名/参数键正确的比例可量化（不要求高准确）
- [ ] **harness 闭环**：完整跑通「生成 → 解析 → 执行 → 回填 → 继续 → 最终回答」，且对非法输出有兜底
- [ ] 全程 checkpoint 已外推、可复现

> 达成这些 = 你已独立完成 SFT + 工具调用后训练 + harness 闭环。模型能力弱不影响目标——你建立的是**从预训练到 Agent harness 的完整底层认知**。

---

## 执行顺序速记

```
A 定模板/token → B 数据(对话+工具) → C 预处理(loss mask 是关键)
  → D-1 只训对话(验证) → D-2 加工具重训 → E 评估(格式) → F harness 闭环 → [G DPO 可选]
```

**下一步**：按 [执行方案](./posttraining-124M-执行方案.md) 从 **PT-A** 开始——实现 `src/chat_template.py` 的 `build_example`，跑 `verify_sft_mask` 门禁后再进入数据下载。

说明：special token 分配、模板格式、loss mask 逻辑是基于你的 vocab/架构给的工程方案，非唯一解，可按你 harness 的解析逻辑调整，但**训练格式与解析格式必须完全一致**。数据集子集名（smol-magpie-ultra / xlam）已在前轮核实；时间/成本是估算，以实测为准。
