"""GPT-124M configuration (~124M params, tied embedding)."""
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 4
    n_embd: int = 768
    block_size: int = 1024
    mlp_hidden: int = 2048
    rope_theta: float = 10000.0
    tie_embeddings: bool = True

    def validate(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

    def estimate_params(self) -> int:
        """Rough param count for sanity checks (tied lm_head not double-counted)."""
        self.validate()
        head_dim = self.n_embd // self.n_head
        # embedding + tied lm_head counted once
        emb = self.vocab_size * self.n_embd
        per_layer = (
            4 * self.n_embd * self.n_head * head_dim  # q,k,v,o (GQA: k,v smaller; rough upper)
            + 3 * self.n_embd * self.mlp_hidden  # SwiGLU gate, up, down
        )
        # tighter GQA estimate
        attn = (
            self.n_embd * self.n_head * head_dim
            + 2 * self.n_embd * self.n_kv_head * head_dim
            + self.n_embd * self.n_embd
        )
        mlp = 3 * self.n_embd * self.mlp_hidden
        per_layer = attn + mlp
        return emb + self.n_layer * per_layer
