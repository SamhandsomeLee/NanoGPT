"""
124M decoder-only model — implement core logic here (stage 1).

Order: rms_norm → RoPE → SwiGLU → CausalSelfAttention → Block → GPT
See doc/nanoGPT-124M-详细实现计划.md
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import GPTConfig


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # TODO: implement (stage 1.2)
    raise NotImplementedError("rms_norm")


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: implement (stage 1.3)
    raise NotImplementedError("build_rope_cache")


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # TODO: implement (stage 1.3)
    raise NotImplementedError("apply_rope")


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # TODO: GQA + QK-norm + SDPA (stage 1.5)
        raise NotImplementedError("CausalSelfAttention.forward")


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        h = cfg.mlp_hidden
        self.gate = nn.Linear(cfg.n_embd, h, bias=False)
        self.up = nn.Linear(cfg.n_embd, h, bias=False)
        self.down = nn.Linear(h, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(cfg)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # TODO: pre-norm residuals (stage 1.6)
        raise NotImplementedError("Block.forward")


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # TODO: wte, blocks, final norm, tied lm_head (stage 1.7)
        raise NotImplementedError("GPT.__init__")

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("GPT.forward")
