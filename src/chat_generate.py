"""Chat generation helpers for SFT models (PT-A template)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import tiktoken

from src.chat_template import (
    TOK_ASSISTANT,
    TOK_EOT,
    TOK_SYSTEM,
    TOK_TOOL_CALL,
    TOK_TOOL_RESULT,
    TOK_USER,
    _token_to_piece,
    build_prompt,
)

from src.model import GPT

# Role/header tokens must not appear inside assistant body at decode time.
_FORBIDDEN_GEN_IDS = frozenset(
    {TOK_SYSTEM, TOK_USER, TOK_ASSISTANT, TOK_TOOL_CALL, TOK_TOOL_RESULT}
)

ConversationTurn = dict[str, str]


def _apply_repetition_penalty(
    logits: torch.Tensor,
    generated: list[int],
    *,
    penalty: float = 1.15,
    window: int = 64,
) -> torch.Tensor:
    if penalty <= 1.0 or not generated:
        return logits
    recent = generated[-window:]
    for token_id in set(recent):
        if logits[0, token_id] > 0:
            logits[0, token_id] /= penalty
        else:
            logits[0, token_id] *= penalty
    return logits


@torch.no_grad()
def generate_until_eot(
    model: GPT,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    allow_tool_call: bool = False,
) -> list[int]:
    """Sample assistant continuation until ``TOK_EOT`` or max length."""
    device = next(model.parameters()).device
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    forbidden = set(_FORBIDDEN_GEN_IDS)
    if allow_tool_call:
        forbidden.discard(TOK_TOOL_CALL)

    for _ in range(max_new_tokens):
        cond = idx if idx.size(1) <= model.cfg.block_size else idx[:, -model.cfg.block_size :]
        logits = model(cond)[:, -1, :]
        for token_id in forbidden:
            logits[0, token_id] = float("-inf")

        if temperature <= 0.0:
            next_id = int(torch.argmax(logits, dim=-1).item())
        else:
            logits = logits / temperature
            logits = _apply_repetition_penalty(
                logits, generated, penalty=repetition_penalty
            )
            if top_k > 0:
                k = min(top_k, logits.size(-1))
                thresh = torch.topk(logits, k).values[..., -1, None]
                logits = logits.masked_fill(logits < thresh, float("-inf"))
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = probs.cumsum(dim=-1)
                remove = cumprobs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        generated.append(next_id)
        idx = torch.cat((idx, torch.tensor([[next_id]], device=device)), dim=1)
        if next_id == TOK_EOT:
            break

    return generated


def generated_ids_to_text(gen_ids: list[int], enc: tiktoken.Encoding) -> str:
    """Convert generated token ids to display/storage text (drops trailing eot)."""
    parts: list[str] = []
    for token_id in gen_ids:
        if token_id == TOK_EOT:
            continue
        parts.append(_token_to_piece(token_id, enc))
    return "".join(parts).strip()


def reply_assistant(
    model: GPT,
    enc: tiktoken.Encoding,
    *,
    system: str,
    history: list[ConversationTurn],
    max_new_tokens: int = 128,
    temperature: float = 0.3,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    allow_tool_call: bool = False,
) -> tuple[str, list[ConversationTurn]]:
    """Generate one assistant turn and return (reply_text, updated_history)."""
    prompt_ids = build_prompt(system, history, enc, append_assistant=True)
    gen_ids = generate_until_eot(
        model,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        allow_tool_call=allow_tool_call,
    )
    reply = generated_ids_to_text(gen_ids, enc)
    updated = list(history)
    updated.append({"role": "assistant", "content": reply})
    return reply, updated


def trim_history_for_context(
    system: str,
    history: list[ConversationTurn],
    enc: tiktoken.Encoding,
    *,
    max_tokens: int,
    reserve: int = 256,
) -> list[ConversationTurn]:
    """Drop oldest user/assistant pairs if prompt would exceed context."""
    budget = max_tokens - reserve
    while history:
        n = len(build_prompt(system, history, enc, append_assistant=True))
        if n <= budget:
            break
        if len(history) >= 2:
            history = history[2:]
        else:
            history = []
            break
    return history
