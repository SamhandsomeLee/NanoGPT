# nanoGPT-124M

在矩池云 A100 上从零手写约 124M 参数的 modern decoder-only 模型（预训练 → SFT → 推理/harness）。

## 文档

- [全流程执行方案（A100）](doc/nanoGPT-124M-全流程执行方案%20A100.md)
- [详细实现计划](doc/nanoGPT-124M-详细实现计划.md)

## 目录

```
src/       # 模型与训练（model.py 为学习核心，须手写）
scripts/   # 验证、数据、评测脚本
data/      # train.bin / val.bin（不提交 git）
ckpt/      # checkpoint（须外推到 OSS/HF/本地）
logs/
doc/
```

## 环境（A100）

```bash
conda create -n gpt python=3.10 -y && conda activate gpt
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
source scripts/env.sh   # HF 镜像等
```

## 运行验证（项目根目录）

```bash
python scripts/verify_rms_norm.py
```

## 平台备注

矩池云 A100 无持久网盘：checkpoint 与 `data/*.bin` 需外推备份。SSH / OSS 路径见 `doc/notes.md`（本地自建，不提交）。
