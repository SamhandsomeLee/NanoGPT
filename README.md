# nanoGPT-124M

在矩池云 A100 上从零手写约 124M 参数的 modern decoder-only 模型（预训练 → SFT → 推理/harness）。

## 当前进度

| 阶段 | 状态 | 产出 |
|------|------|------|
| 预训练 | ✅ | `ckpt/pretrain/ckpt_final.pt`（来自 step 5000） |
| PT-D1 chat-only SFT | ✅ | `ckpt/sft_chat/ckpt_step_381.pt` |
| PT-D2 full SFT（对话+工具） | ✅ | `ckpt/sft_full/ckpt_step_345.pt` |
| PT-F harness 闭环 | ✅ | `src/harness.py` + `scripts/chat.py --allow-tool-call` |

124M 定位：**格式正确 > 内容准确**。工具调用能跑通闭环，但「何时该调工具 / 参数填对」判断力弱，属预期。

## 文档

- [全流程执行方案（A100）](doc/nanoGPT-124M-全流程执行方案%20A100.md)
- [详细实现计划](doc/nanoGPT-124M-详细实现计划.md)
- [后训练方案（124M）](doc/posttraining-plan-124M.md)
- [后训练执行方案 PT-A～G](doc/posttraining-124M-执行方案.md)

## 目录

```
src/       # 模型、训练、对话模板、harness
scripts/   # 验证、数据、训练、对话、评测脚本
data/      # train.bin / SFT bins（不提交 git，见 data_push.sh）
ckpt/      # checkpoint（不提交 git，外推到 OSS）
logs/
doc/
```

## 环境（A100）

```bash
conda create -n gpt python=3.10 -y && conda activate gpt
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
source scripts/env.sh   # HF 镜像、OSS 路径等
```

## Checkpoint 外推 / 恢复（OSS）

权重不提交 git，统一备份到 OSS（默认 `oss://nanogpt/gpt-124m-ckpt/`）：

```bash
source scripts/env.sh

# 推送本地 ckpt/ 全量到 OSS
bash scripts/ckpt_push.sh

# 换机后从 OSS 拉回
bash scripts/ckpt_pull.sh
```

当前 OSS 目录结构：

```
ckpt/
├── ckpt_step_5000.pt          # 预训练末步（可选保留）
├── pretrain/ckpt_final.pt     # SFT 初始化基座
├── sft_chat/ckpt_step_*.pt    # PT-D1 chat-only
└── sft_full/ckpt_step_*.pt    # PT-D2 对话+工具
```

SFT 训练数据（bins）另存：`oss://nanogpt/gpt-124m-data/sft/`（`scripts/data_push.sh` / `data_pull.sh`）。

## 对话与工具调用

**普通多轮对话**（推荐 `sft_chat`）：

```bash
python scripts/chat.py
python scripts/chat.py --ckpt ckpt/sft_chat/ckpt_step_381.pt
python scripts/chat.py --once "你好"
```

**工具 harness 模式**（`sft_full`，含解析→执行→回填闭环）：

```bash
python scripts/chat.py --allow-tool-call --ckpt ckpt/sft_full/ckpt_step_345.pt
python scripts/chat.py --allow-tool-call --once "What is 23 * 47?"
python scripts/chat.py --allow-tool-call --verify   # 对话+工具格式冒烟
```

REPL 命令：`/reset` 清空历史，`/quit` 退出。闲聊请用普通模式；`--allow-tool-call` 会注入工具 system prompt，小模型容易过度触发工具。

## SFT 训练（tmux 友好）

```bash
# PT-D1：仅对话
bash scripts/run_sft_chat.sh      # 或 tmux: bash scripts/tmux_sft_chat.sh

# PT-D2：对话 + 工具（75:25）
bash scripts/run_sft_full.sh      # 或 tmux: bash scripts/tmux_sft_full.sh
```

数据需先准备：`scripts/download_sft_data.py` → `prepare_sft_data.py` → `prepare_sft_bin.py`。

## 评测

```bash
python scripts/eval_sft_chat.py --ckpt ckpt/sft_chat/ckpt_step_381.pt
python scripts/eval_sft_full.py --ckpt ckpt/sft_full/ckpt_step_345.pt
```

## 运行验证（项目根目录）

```bash
python scripts/verify_rms_norm.py
python scripts/verify_chat_template.py
python scripts/verify_sft_mask.py --data-dir data/sft/chat_only
```

## 平台备注

矩池云 A100 无持久网盘：`ckpt/` 与 `data/` 须用 `ckpt_push.sh` / `data_push.sh` 外推备份。SSH / OSS 凭证见 `doc/notes.md`（本地自建，不提交）。
