#!/usr/bin/env python3
"""Stage 1.5: GQA with n_kv_head==n_head degrades to MHA."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "_path.py"))

import torch
import torch.nn.functional as F

from src.config import GPTConfig
from src.model import CausalSelfAttention, apply_rope, build_rope_cache, rms_norm


def reference_attention(
    attn: CausalSelfAttention,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Inline forward matching CausalSelfAttention (for MHA / GQA checks)."""
    B, T, C = x.shape
    cos_t = cos[:, :, :T, :]
    sin_t = sin[:, :, :T, :]

    q = attn.q_proj(x).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)

    q = rms_norm(apply_rope(q, cos_t, sin_t))
    k = rms_norm(apply_rope(k, cos_t, sin_t))

    n_rep = attn.n_head // attn.n_kv_head
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return attn.o_proj(y)


def main() -> None:
    torch.manual_seed(0)

    # n_kv_head == n_head: should match reference (MHA / no repeat)
    cfg_mha = GPTConfig(n_head=4, n_kv_head=4, n_embd=64, block_size=32)
    cfg_mha.validate()
    attn_mha = CausalSelfAttention(cfg_mha)
    head_dim = cfg_mha.n_embd // cfg_mha.n_head
    cos, sin = build_rope_cache(cfg_mha.block_size, head_dim, theta=cfg_mha.rope_theta)

    x = torch.randn(2, 16, 64)
    out = attn_mha(x, cos, sin)
    ref = reference_attention(attn_mha, x, cos, sin)
    diff = (out - ref).abs().max().item()
    print(f"MHA (n_kv_head=n_head): max_abs_diff={diff:.6e}")
    assert diff < 1e-5, "GQA MHA degrade mismatch"
    assert out.shape == x.shape

    # GQA: n_kv_head=4, n_head=12
    cfg_gqa = GPTConfig()
    cfg_gqa.validate()
    attn_gqa = CausalSelfAttention(cfg_gqa)
    head_dim = cfg_gqa.n_embd // cfg_gqa.n_head
    cos, sin = build_rope_cache(64, head_dim, theta=cfg_gqa.rope_theta)

    x = torch.randn(2, 32, cfg_gqa.n_embd)
    out = attn_gqa(x, cos, sin)
    ref = reference_attention(attn_gqa, x, cos, sin)
    diff = (out - ref).abs().max().item()
    print(f"GQA (n_kv_head=4): shape={tuple(out.shape)} max_abs_diff={diff:.6e}")
    assert out.shape == (2, 32, cfg_gqa.n_embd)
    assert not torch.isnan(out).any(), "GQA output contains NaN"
    assert diff < 1e-5, "GQA forward mismatch vs reference"

    print("OK: verify_gqa")


if __name__ == "__main__":
    main()
