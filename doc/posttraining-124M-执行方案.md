# 124M 后训练执行方案：指令遵循 + 工具调用

> **设计依据**：[posttraining-plan-124M.md](./posttraining-plan-124M.md)（方案、模板、loss mask 规则、验收标准）
>
> **前提（已完成）**
> - 预训练 base 已跑通并通过验证（HellaSwag / 续写 / val loss）
> - 代码栈：`src/model.py`、`src/train_pretrain.py`、`src/sample.py`、`src/ckpt.py` 可用
> - 硬件：矩池云 A100-PCIE-40G，BF16，`scripts/env.sh` 已配置 HF 镜像与 checkpoint 外推
>
> **本执行方案目标**：把「续写 base」变成「对话 + 工具调用格式 + harness 闭环」，建立从 SFT 到 Agent harness 的完整工程认知。124M 不追准确率，追**格式正确 + 机制跑通**。

---

## 0. 执行总览

### 0.1 阶段与依赖

```
预训练 base ckpt（已有）
   │
   ├─ PT-A  Chat Template + Special Token     ← 全局契约，最先定
   ├─ PT-B  数据下载与格式转换
   ├─ PT-C  预处理（tokenize + loss mask + pack）  ← 正确性核心
   ├─ PT-D1 SFT 仅对话（验证 mask / 模板）
   ├─ PT-D2 SFT 对话 + 工具（混合重训）
   ├─ PT-E  格式评估（自动化）
   ├─ PT-F  Harness 工具闭环
   └─ PT-G  DPO（可选，可跳过）
```

**铁律**：PT-D1 对话单独跑通、肉眼确认生成像对话后，再混入工具数据做 PT-D2。一次性混训，出问题无法定位是对话还是工具。

### 0.2 待实现文件（对照现状）

| 文件 | 状态 | 阶段 |
|------|------|------|
| `src/chat_template.py` | **新建** | PT-A |
| `scripts/prepare_sft_data.py` | **新建** | PT-B |
| `scripts/prepare_sft_bin.py` | **新建** | PT-C |
| `scripts/verify_sft_mask.py` | **新建** | PT-C 门禁 |
| `src/sft_data.py` | **新建** | PT-C / PT-D |
| `src/train_sft.py` | 占位 → **实现** | PT-D |
| `scripts/run_sft_chat.sh` | **新建** | PT-D1 |
| `scripts/run_sft_full.sh` | **新建** | PT-D2 |
| `scripts/eval_sft_format.py` | **新建** | PT-E |
| `src/infer_engine.py` | 占位 → **实现** | PT-F |
| `src/harness.py` | **新建** | PT-F |
| `src/sample.py` | 已有 → **扩展** chat / stop-at-eot | PT-D / PT-F |

### 0.3 数据与 checkpoint 目录

```
data/
  sft/
    raw/
      chat_50k.jsonl          # PT-B 对话原始（统一 conversation 格式）
      tools_20k.jsonl         # PT-B 工具原始（已转模板）
    chat_only/
      train.bin               # PT-C D-1：仅对话
      val.bin
    full/
      train.bin               # PT-C D-2：对话+工具混合
      val.bin
ckpt/
  pretrain/                   # 预训练最终 ckpt（init_from 来源，勿覆盖）
  sft_chat/                   # PT-D1 产出
  sft_full/                   # PT-D2 产出
logs/
  sft_chat.csv
  sft_full.csv
  eval_format.json
  tool_failures.txt           # PT-F 解析失败样例
```

开训前将 `data/sft/*/train.bin` 拷到 `/dev/shm`（与预训练相同）：

```bash
source scripts/env.sh
cp data/sft/chat_only/*.bin /dev/shm/
export DATA_DIR=/dev/shm   # SFT dataloader 读此路径
```

---

## PT-A：Chat Template 与 Special Token

**目标**：固化全局契约；训练格式、预处理、推理、harness **逐字节一致**。

### A.1 Special Token 分配

GPT-2 tiktoken 词表 0–50256（`50256 = <|endoftext|>`），`vocab_size=50304` 预留 **50257–50303**。后训练占用前 6 个 slot：

| 名称 | id | 常量名建议 |
|------|-----|-----------|
| `<|system|>` | 50257 | `TOK_SYSTEM` |
| `<|user|>` | 50258 | `TOK_USER` |
| `<|assistant|>` | 50259 | `TOK_ASSISTANT` |
| `<|tool_call|>` | 50260 | `TOK_TOOL_CALL` |
| `<|tool_result|>` | 50261 | `TOK_TOOL_RESULT` |
| `<|eot|>` | 50262 | `TOK_EOT` |

> tiktoken **不认识**上述字符串。正文用 `enc.encode_ordinary(text)`，special id **手动 append**，禁止 `enc.encode()` 整段吞入。

### A.2 实现 `src/chat_template.py`

- [ ] 导出 `SPECIAL: dict[str, int]` 与 `IGNORE_LABEL = -100`
- [ ] `build_example(conversation, enc) -> tuple[list[int], list[int]]`
  - `conversation`: `[{"role": "system"|"user"|"assistant"|"tool_result", "content": str}, ...]`
  - assistant 的 tool_call turn：`content` 可为纯 JSON，函数内前置 `TOK_TOOL_CALL`；**tool_call token 与 JSON 正文均算 loss**
  - `tool_result` turn：整段（含 role token、正文、eot）**全部 mask**
  - assistant turn 的 `TOK_EOT`：**label = TOK_EOT**（教模型停）；其余 turn 的 eot mask
- [ ] `render_conversation(ids) -> str`：debug 用，special token 显示为 `<|...|>` 而非 decode 乱码
- [ ] `build_prompt(system: str, turns: list) -> list[int]`：推理时拼上下文（含已有 tool_result 注入）
- [ ] `decode_assistant_labels(ids, labels, enc) -> str`：只 decode `labels != IGNORE` 的 token，供验收

### A.3 模板示例（写入模块 docstring 与单测）

```
<|system|>You are a helpful assistant. Available tools:
calculator(expression: str) -> number<|eot|>
<|user|>What is 23 * 47?<|eot|>
<|assistant|><|tool_call|>{"name": "calculator", "arguments": {"expression": "23*47"}}<|eot|>
<|tool_result|>1081<|eot|>
<|assistant|>23 times 47 is 1081.<|eot|>
```

### A.4 出口门禁

- [ ] `python -c "from src.chat_template import SPECIAL; assert len(SPECIAL)==6"`
- [ ] 手构造 1 条含 tool_call + tool_result 的 conversation，`build_example` 返回的 `labels` 中非 `-100` 位置 **仅** 覆盖两段 assistant 正文 + 其 eot + tool_call 段

---

## PT-B：数据准备

**目标**：拿到对话与工具两类数据，统一为 `conversation` JSONL，**尚未 tokenize**。

### B.1 环境

```bash
source scripts/env.sh
pip install datasets   # 若预训练环境已有可跳过
```

### B.2 对话数据（~50k）

| 项 | 取值 |
|---|---|
| 数据集 | `HuggingFaceTB/smoltalk` |
| 子集 | `smol-magpie-ultra` 或 `smol-smoltalk`（更小） |
| 目标条数 | **50,000**（全量 1M 对 124M 过多） |
| 划分 | 95% train / 5% val，seed=42 |

- [ ] 实现 `scripts/prepare_sft_data.py --task chat --max-samples 50000`
- [ ] 将原始 messages 转为统一字段：`{"conversation": [{"role": "...", "content": "..."}, ...]}`
- [ ] 无 tool 的纯对话：只含 system（可合成默认 system）、user、assistant
- [ ] 输出 `data/sft/raw/chat_50k.jsonl` + `chat_val.jsonl`

**最小跑通**：`--max-samples 10000` 先下 10k 验证流水线。

### B.3 工具调用数据（~20k）

| 项 | 取值 |
|---|---|
| 来源 A | SmolTalk 内 `APIGen-Function-Calling` 子集 |
| 来源 B | `Salesforce/xlam-function-calling-60k` |
| 目标条数 | **20,000** |
| 格式要求 | 必须转成 PT-A 模板：system 含工具签名、assistant 输出 `<|tool_call|>{单行 JSON}`、环境填 `<|tool_result|>` |

- [ ] 同一脚本 `--task tools --max-samples 20000`
- [ ] 工具声明写入 system：**自然语言 + 简单签名**（124M 读不了复杂 JSON schema）
- [ ] `tool_call` JSON 字段固定：`{"name": str, "arguments": dict}`，**单行、无换行**
- [ ] 输出 `data/sft/raw/tools_20k.jsonl` + `tools_val.jsonl`

### B.4 混合策略（PT-C 阶段执行，此处先备料）

| 配置 | 对话 | 工具 | 用途 |
|------|------|------|------|
| D-1 chat_only | 50k | 0 | 验证对话与 mask |
| D-2 full | 50k | 20k（打乱后按 **75% : 25%** 与对话交织） | 最终 SFT |
| 最小跑通 | 10k | 5k | 快速试错 |

### B.5 出口门禁

- [ ] `wc -l data/sft/raw/*.jsonl` 条数符合预期（±1%）
- [ ] 随机 `head -n 3` 目视：无原始 HF 格式残留；tool 样本含 tool_call + tool_result 交替
- [ ] 每条 `conversation` 末 turn 为 `assistant` 或逻辑完整（tool 链以 assistant 最终回答结束）

---

## PT-C：预处理（tokenize + loss mask + packing）

**目标**：产出 `uint16` 的 `.bin`（或 `(tokens, labels)` 双文件），供 SFT dataloader 读取；**这是后训练最容易翻车的环节**。

### C.1 Loss mask 规则（再次强调）

| 区域 | labels |
|------|--------|
| `<|system|>`、`<|user|>` 整段 | `-100` |
| `<|tool_result|>` 整段 | `-100` |
| `<|assistant|>` 后正文（含 `<|tool_call|>{json}`） | token id |
| assistant turn 的 `<|eot|>` | `50262` |
| 其他 turn 的 `<|eot|>` | `-100` |

### C.2 实现 `scripts/prepare_sft_bin.py`

```bash
# D-1：仅对话
python scripts/prepare_sft_bin.py \
  --input data/sft/raw/chat_50k.jsonl \
  --val-input data/sft/raw/chat_val.jsonl \
  --output-dir data/sft/chat_only \
  --pack --block-size 1024

# D-2：混合（脚本内按 75/25 采样或传入两个 input）
python scripts/prepare_sft_bin.py \
  --chat-input data/sft/raw/chat_50k.jsonl \
  --tools-input data/sft/raw/tools_20k.jsonl \
  --output-dir data/sft/full \
  --mix-ratio 0.75 \
  --pack --block-size 1024
```

- [ ] 逐条 `build_example` → 得到 `input_ids`, `labels`
- [ ] **Packing**：多条短对话拼入 `block_size=1024`，样本间以 `TOK_EOT` 自然分隔；截断时丢弃超长单条（>1024）或切分（优先丢弃并 log 计数）
- [ ] 存储格式（二选一，实现时定一种并写进 README 注释）：
  - **方案 1（推荐）**：`train.tokens.bin` + `train.labels.bin`，均为 `uint16`（labels 中 `-100` 存为 `65535` 或单独 `int32`）
  - **方案 2**：交错存储 `uint32` 高 16 位 token、低 16 位 label（需文档化）
- [ ] val 集同样处理，条数固定便于复现 eval

### C.3 实现 `src/sft_data.py`

- [ ] `SFTBinLoader`：类似 `BinLoader`，但返回 `(x, y)` 其中 `y` 已含 `-100` mask（或运行时还原）
- [ ] 与 `train_sft.py` 对接：`model(x, y)` 时 `cross_entropy(..., ignore_index=-100)`

### C.4 扩展 `src/model.py`（若尚未支持）

当前 `forward` 的 `F.cross_entropy` 无 `ignore_index`。SFT 必须：

```python
F.cross_entropy(..., ignore_index=-100)
```

- [ ] 修改 `GPT.forward` 传入 `ignore_index=-100`（预训练不受影响，labels 无 -100）

### C.5 门禁脚本 `scripts/verify_sft_mask.py`

```bash
python scripts/verify_sft_mask.py --data-dir data/sft/chat_only --n-samples 5
python scripts/verify_sft_mask.py --data-dir data/sft/full --n-samples 5
```

- [ ] 随机抽 N 条，打印 `decode_assistant_labels` 结果
- [ ] 自动断言：输出中**不出现** `user`/`system` 正文、**不出现** `tool_result` 正文
- [ ] 自动断言：special token id 落在 50257–50262，未被 encode 成多 token 文本
- [ ] full 集额外断言：至少 1 条样本的 assistant 区含 `tool_call` 字样或 `TOK_TOOL_CALL` 解码

### C.6 出口门禁

- [ ] `verify_sft_mask.py` 两个 data-dir 均 **0 error**
- [ ] 人工抽查 2 条 full 集 decode 输出，粘贴到 `logs/sft_mask_review.txt` 备查
- [ ] `.bin` 拷入 `/dev/shm` 后，`SFTBinLoader` 能稳定 `get_batch`

---

## PT-D1：SFT 训练（仅对话）

**目标**：确认 loss 下降、生成呈对话格式；**不混入工具数据**。

### D1.1 从 base 初始化

```bash
# 将预训练最终 ckpt 存到独立目录，避免被 SFT 覆盖
cp ckpt/ckpt_step_5000.pt ckpt/pretrain/ckpt_final.pt   # 步数以实际为准
```

- [ ] `train_sft.py --init-from ckpt/pretrain/ckpt_final.pt`
- [ ] 只加载 `model` 权重；**optimizer 重新初始化**（不恢复 pretrain optimizer）

### D1.2 超参（默认）

| 参数 | 值 |
|------|-----|
| `peak_lr` | `2e-5` |
| `min_lr` | `2e-6` |
| `warmup_steps` | `50` |
| `weight_decay` | `0.0` |
| `betas` | `(0.9, 0.95)` |
| `micro_batch` | `32` |
| `seq_len` | `1024` |
| `grad_clip` | `1.0` |
| `epochs` | `3` |
| `dtype` | `bf16` |
| `use_compile` | `True` |

- [ ] `scripts/run_sft_chat.sh` 封装上述参数，`--ckpt-dir ckpt/sft_chat`
- [ ] `eval_every`：每 epoch 或每 200 step 在 `val.bin` 上算 masked CE
- [ ] 日志：`logs/sft_chat.csv`（复用 `TrainLogger` 模式）

### D1.3 训练中人工 spot-check

每 epoch 结束用固定 prompt 生成（暂可用 `sample.py` 续写模式 + 手动拼 template）：

| prompt 类型 | 期望 |
|-------------|------|
| `What is 2+2?` | 以 assistant 口吻回答，`<|eot|>` 收尾 |
| `Say hello in one sentence.` | 一句话，非长篇续写 |
| 续写诱导（无 user 包装） | 仍应倾向对话格式而非纯续写 user 文本 |

### D1.4 出口门禁

- [ ] train loss 平滑下降；val loss 无 epoch 2 后剧烈回升（回升 → 减 epoch 或降 lr）
- [ ] 3 个 spot-check prompt **肉眼**像对话（不要求答案正确）
- [ ] `ckpt/sft_chat/` 最新 ckpt 已 `scripts/ckpt_push.sh` 外推

---

## PT-D2：SFT 训练（对话 + 工具）

**目标**：在 D1 验证过的栈上，用 `data/sft/full` 混合数据重训（**从 base 重新初始化，不从 D1 ckpt 续训**，避免分布漂移混淆；若 D1 已很好可实验性从 D1 init，但默认从 base）。

### D2.1 执行

```bash
bash scripts/run_sft_full.sh
# 等价于 train_sft.py --data-dir data/sft/full --init-from ckpt/pretrain/ckpt_final.pt --ckpt-dir ckpt/sft_full
```

- [ ] 超参与 D1 相同；`epochs=3` 不超过（124M 易过拟合）
- [ ] 日志：`logs/sft_full.csv`

### D2.2 spot-check（含工具）

| 场景 | 期望 |
|------|------|
| `What is 23 * 47?`（system 声明 calculator） | 出现 `<|tool_call|>` + JSON（参数可能对错） |
| 纯闲聊 | 不调工具，直接 assistant 回答 |
| `List three colors.` | 列三点，格式正确 |

### D2.3 出口门禁

- [ ] 同上 loss 健康
- [ ] 至少 1/3 工具型 prompt 能产出可解析的 JSON（`json.loads` 不报错）
- [ ] ckpt 外推至 `ckpt/sft_full/`

---

## PT-E：格式评估

**目标**：量化「格式合法率」，不跑 MMLU（124M 无意义）。

### E.1 实现 `scripts/eval_sft_format.py`

```bash
python scripts/eval_sft_format.py \
  --ckpt ckpt/sft_full/ckpt_step_*.pt \
  --n-prompts 100 \
  --out logs/eval_format.json
```

检查项：

- [ ] **eot_rate**：生成以 `TOK_EOT` 结束的比例
- [ ] **role_leak_rate**：生成中出现 `TOK_USER` / `TOK_SYSTEM` 的比例（应 ≈ 0）
- [ ] **tool_call_json_valid_rate**：`<|tool_call|>` 后 `json.loads` 成功率
- [ ] **tool_name_in_schema_rate**：`name` 在 system 声明列表中
- [ ] **args_keys_match_rate**：`arguments` 的 key 与签名一致（宽松匹配）

内置 prompt 集：

- [ ] `data/sft/eval_prompts.jsonl`：50 对话 + 50 需工具（固定 seed 可复现）

### E.2 出口门禁

- [ ] `eot_rate >= 0.8`（124M 宽松线）
- [ ] `role_leak_rate <= 0.05`
- [ ] `tool_call_json_valid_rate` 可量化即可（不设高线，记录基线）
- [ ] 结果写入 `logs/eval_format.json` 并外推备份

---

## PT-F：Harness 工具调用闭环

**目标**：跑通「生成 → 解析 → 执行 → 回填 → 继续 → 最终回答」；解析失败不 crash。

### F.1 实现 `src/infer_engine.py`

- [ ] KV cache：每层 `(k, v)` shape `(B, n_kv_head, T_cache, head_dim)`
- [ ] prefill：整段 prompt 一次 forward
- [ ] decode：每步 1 token；支持 `stop_token_id=TOK_EOT`
- [ ] 对照测试：`scripts/verify_infer_kv.py`（或合入现有 verify）— prefill+decode 与全长 forward 末位 logits 差 `< 1e-4`

### F.2 实现 `src/harness.py`

核心 API：

```python
chat_with_tools(model, enc, tools, user_msg, max_turns=5) -> str
```

- [ ] `parse_tool_call(text) -> dict | None`：**容错**（截断 JSON、多余文本、缺键 → `None`）
- [ ] `execute(tools, call) -> str`：校验 name/args；非法返回 `ERROR: ...` 字符串
- [ ] `render_tool_result(result) -> list[int]`：注入 `<|tool_result|>{result}<|eot|><|assistant|>`
- [ ] 循环直到无 tool_call 或达到 `max_turns`
- [ ] 失败样例追加到 `logs/tool_failures.txt`

### F.3 起步工具集

| 工具 | 实现 |
|------|------|
| `calculator(expression: str)` | `ast` 安全求值或受限 eval |
| `get_time()` | `datetime.now().isoformat()` |

### F.4 扩展 `src/sample.py`

- [ ] `--chat` 模式：读入 user 消息，自动套 template
- [ ] `--harness` 模式：调用 `chat_with_tools`
- [ ] 默认 `stop_at_eot=True`

### F.5 手动验收命令

```bash
python -m src.sample --ckpt ckpt/sft_full/ckpt_step_*.pt --harness \
  --system-tools calculator,get_time \
  --prompt "What is 23 * 47?"
```

### F.6 出口门禁

- [ ] KV 对照测试通过
- [ ] 闭环至少 **1 次**成功：calculator 调通并给出最终自然语言回答
- [ ] 故意喂畸形 JSON 时 harness 返回错误信息、**不抛未捕获异常**
- [ ] 对比笔记（可选）：在 `doc/notes.md` 记录与 deepseek-tui DSML 的「同构点」

---

## PT-G：DPO 偏好对齐（可选）

> 124M 收益有限；预算紧或 PT-F 已达成则**跳过**。

- [ ] 读 DPO 损失形式；准备 (prompt, chosen, rejected) 三元组
- [ ] `src/train_dpo.py` 最小实现
- [ ] 100–200 step 无 crash 即过

---

## 成本与时间估算

| 阶段 | GPU 时间 | 估算成本 | 备注 |
|------|----------|----------|------|
| PT-A | 0 | 0 | 纯代码 |
| PT-B | 0–30 min CPU | ~2 元 | 下载 + 转换 |
| PT-C | 0–20 min CPU | ~1 元 | tokenize + pack |
| PT-D1 | 15–30 min | ~1–2 元 | 仅对话 |
| PT-D2 | 30–60 min | ~2–4 元 | 混合 |
| PT-E | 10–20 min | ~1 元 | 生成+检查 |
| PT-F | 10–30 min | ~1–2 元 | 推理为主 |
| PT-G | 1–2 h | ~5 元 | 可选 |
| **合计** | | **~12–17 元** | 与方案文档一致；以实测 `tokens/sec` 为准 |

---

## Checkpoint 与外推

与预训练相同，A100 **无持久网盘**：

```bash
source scripts/env.sh
# 训练前拉 base（若本地无）
bash scripts/ckpt_pull.sh

# 训练中另开 tmux 定期推
bash scripts/tmux_ckpt_sync.sh   # 或手动 bash scripts/ckpt_push.sh

# SFT 专用远程路径（建议与 pretrain 分子目录）
export CKPT_REMOTE="oss://nanogpt/gpt-124m-ckpt/sft/"
```

- [ ] 开训前确认 `scripts/ckpt_pull_test.py` 对 SFT 远程路径仍通
- [ ] `ckpt/pretrain/`、`ckpt/sft_chat/`、`ckpt/sft_full/` 三套目录分开，避免覆盖

---

## 风险与排错速查

| 症状 | 可能原因 | 处理 |
|------|----------|------|
| 模型续写而非对话 | 模板未学 / mask 错 | 查 PT-C `verify_sft_mask`；assistant 段是否真算 loss |
| 模型「预测」工具返回值 | `tool_result` 未 mask | PT-C 整段置 `-100` |
| tool_call 全非法 JSON | 训练格式不一致 / 工具数据少 | 统一 PT-A 模板；加大工具比例；harness 兜底 |
| val loss epoch 2 后回升 | 过拟合 | `epochs=2`、加数据、lr→`1e-5` |
| 生成不停 / 无 eot | assistant 的 eot 未算 loss | eot label 应为 `50262` 非 `-100` |
| base 能力崩 | lr 过大 / wd 过大 | lr≤`2e-5`，`wd=0` |
| harness crash | `parse_tool_call` 无容错 | 捕获异常 → 返回 `ERROR: malformed tool call` |
| OOM | micro_batch 过大 | `micro_batch=16`，grad_accum 补偿 |

---

## 总验收 Checklist（打通后训练）

- [ ] **PT-A**：`chat_template.py` 单测 + 手构造样本 mask 正确
- [ ] **PT-B**：`chat_50k.jsonl` + `tools_20k.jsonl` 就位
- [ ] **PT-C**：`verify_sft_mask.py` 零错误；人工抽查 2 条
- [ ] **PT-D1**：对话 SFT loss 健康；3 个 prompt 肉眼像对话
- [ ] **PT-D2**：混合 SFT；工具 prompt 能产出可解析 JSON
- [ ] **PT-E**：`eval_format.json` 基线已记录
- [ ] **PT-F**：harness 闭环 ≥1 次成功；畸形输出不 crash
- [ ] 全程 checkpoint 已外推，命令可复现

---

## 建议执行顺序（单会话速记）

```
1. 写 src/chat_template.py + 单测
2. 写 scripts/prepare_sft_data.py，下 10k+5k 最小集
3. 写 scripts/prepare_sft_bin.py + verify_sft_mask.py → 门禁通过
4. 实现 src/sft_data.py + src/train_sft.py + run_sft_chat.sh → D1
5. 肉眼 OK → full bin + run_sft_full.sh → D2
6. eval_sft_format.py → harness.py + infer_engine.py → sample --harness
7. [可选] DPO
```

**当前下一步**：从 **PT-A** `src/chat_template.py` 的 `build_example` 开始，完成后运行 `verify_sft_mask` 门禁再进入 PT-B。

---

## 文档索引

| 文档 | 用途 |
|------|------|
| [posttraining-plan-124M.md](./posttraining-plan-124M.md) | 方案与设计 rationale |
| **本文档** | 可执行步骤、文件、命令、门禁 |
| [nanoGPT-124M-全流程执行方案 A100.md](./nanoGPT-124M-全流程执行方案%20A100.md) | 预训练阶段（已完成） |
| [nanoGPT-124M-详细实现计划.md](./nanoGPT-124M-详细实现计划.md) | 阶段 7/9 原始任务拆解 |
