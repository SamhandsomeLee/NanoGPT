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
    """Root Mean Square LayerNorm without learnable scale/bias (pre-norm building block)."""
    # x: (..., C); normalize over last dim C.
    # Compute in fp32 to keep the variance statistic stable under bf16 autocast.
    dtype = x.dtype
    x_fp32 = x.float()
    rms = x_fp32.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return (x_fp32 * rms).to(dtype)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cos/sin for RoPE (half-split layout).
    Returns cos, sin with shape (1, 1, seq_len, head_dim // 2) for broadcasting on (B, n_head, T, head_dim).
    """
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE half-split")
    dev = device if device is not None else torch.device("cpu")
    # frequencies for pairs (i, i + head_dim/2)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(seq_len, device=dev, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Rotate q/k with RoPE. x: (B, n_head, T, head_dim); cos/sin broadcast on T and head_dim/2.
    half-split: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    # promote cos/sin to x dtype (e.g. bf16) for matmul
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1)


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
        if kv_cache is not None:
            raise NotImplementedError("kv_cache inference — stage 9")

        B, T, C = x.shape
        cos_t = cos[:, :, :T, :]
        sin_t = sin[:, :, :T, :]

        # (B, T, C) -> (B, n_head|n_kv_head, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos_t, sin_t)
        k = apply_rope(k, cos_t, sin_t)
        q = rms_norm(q)
        k = rms_norm(k)

        n_rep = self.n_head // self.n_kv_head
        if n_rep > 1:
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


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
        x = x + self.attn(rms_norm(x), cos, sin)
        x = x + self.mlp(rms_norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        head_dim = cfg.n_embd // cfg.n_head
        cos, sin = build_rope_cache(cfg.block_size, head_dim, theta=cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")

        x = self.wte(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = rms_norm(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits

        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )
