"""Chat template + special tokens for SFT / harness (PT-A global contract).

Template example::

    <|system|>You are a helpful assistant. Available tools:
    calculator(expression: str) -> number<|eot|>
    <|user|>What is 23 * 47?<|eot|>
    <|assistant|><|tool_call|>{"name": "calculator", "arguments": {"expression": "23*47"}}<|eot|>
    <|tool_result|>1081<|eot|>
    <|assistant|>23 times 47 is 1081.<|eot|>

tiktoken gpt2 does not know these tokens — encode body text with ``encode_ordinary``,
then append special ids manually.
"""
from __future__ import annotations

from typing import Any

import tiktoken

IGNORE_LABEL = -100

TOK_SYSTEM = 50257
TOK_USER = 50258
TOK_ASSISTANT = 50259
TOK_TOOL_CALL = 50260
TOK_TOOL_RESULT = 50261
TOK_EOT = 50262

SPECIAL: dict[str, int] = {
    "system": TOK_SYSTEM,
    "user": TOK_USER,
    "assistant": TOK_ASSISTANT,
    "tool_call": TOK_TOOL_CALL,
    "tool_result": TOK_TOOL_RESULT,
    "eot": TOK_EOT,
}

_ID_TO_NAME: dict[int, str] = {v: f"<|{k}|>" for k, v in SPECIAL.items()}

_ROLE_TOKENS: dict[str, int] = {
    "system": TOK_SYSTEM,
    "user": TOK_USER,
    "assistant": TOK_ASSISTANT,
    "tool_result": TOK_TOOL_RESULT,
}

ConversationTurn = dict[str, Any]


def _role_token(role: str) -> int:
    if role not in _ROLE_TOKENS:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(_ROLE_TOKENS)}")
    return _ROLE_TOKENS[role]


def _encode_turn(turn: ConversationTurn, enc: tiktoken.Encoding) -> tuple[list[int], list[int]]:
    """Encode one turn to (input_ids, labels) with assistant-only loss."""
    role = turn["role"]
    content = turn.get("content", "")
    tool_call = bool(turn.get("tool_call", False))

    ids: list[int] = []
    labels: list[int] = []

    role_tok = _role_token(role)
    ids.append(role_tok)
    labels.append(IGNORE_LABEL)

    if role == "assistant" and tool_call:
        ids.append(TOK_TOOL_CALL)
        labels.append(TOK_TOOL_CALL)

    content_ids = enc.encode_ordinary(content) if content else []
    ids.extend(content_ids)
    if role == "assistant":
        labels.extend(content_ids)
    else:
        labels.extend([IGNORE_LABEL] * len(content_ids))

    ids.append(TOK_EOT)
    if role == "assistant":
        labels.append(TOK_EOT)
    else:
        labels.append(IGNORE_LABEL)

    return ids, labels


def build_example(
    conversation: list[ConversationTurn],
    enc: tiktoken.Encoding,
) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) for one conversation.

    Loss is computed only on assistant-generated tokens (including ``<|tool_call|>``,
    JSON body, and ``<|eot|>``). System, user, and tool_result turns are masked.
    """
    ids: list[int] = []
    labels: list[int] = []
    for turn in conversation:
        t_ids, t_labels = _encode_turn(turn, enc)
        ids.extend(t_ids)
        labels.extend(t_labels)
    return ids, labels


def build_prompt(
    system: str,
    turns: list[ConversationTurn],
    enc: tiktoken.Encoding,
    *,
    append_assistant: bool = True,
) -> list[int]:
    """Build token context for inference; optionally end at ``<|assistant|>`` for decode."""
    conversation: list[ConversationTurn] = [{"role": "system", "content": system}]
    conversation.extend(turns)
    ids, _ = build_example(conversation, enc)
    if append_assistant:
        ids.append(TOK_ASSISTANT)
    return ids


def _token_to_piece(token_id: int, enc: tiktoken.Encoding) -> str:
    if token_id in _ID_TO_NAME:
        return _ID_TO_NAME[token_id]
    return enc.decode([token_id])


def render_conversation(ids: list[int], enc: tiktoken.Encoding) -> str:
    """Render token ids for debugging; special tokens shown as ``<|...|>``."""
    return "".join(_token_to_piece(t, enc) for t in ids)


def decode_assistant_labels(
    ids: list[int],
    labels: list[int],
    enc: tiktoken.Encoding,
) -> str:
    """Decode only positions where ``labels != IGNORE_LABEL`` (SFT mask review)."""
    if len(ids) != len(labels):
        raise ValueError(f"ids/labels length mismatch: {len(ids)} vs {len(labels)}")
    parts: list[str] = []
    for token_id, label in zip(ids, labels):
        if label == IGNORE_LABEL:
            continue
        parts.append(_token_to_piece(token_id, enc))
    return "".join(parts)


def example_calculator_conversation() -> list[ConversationTurn]:
    """Canonical PT-A example from the post-training plan."""
    return [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Available tools:\n"
                "calculator(expression: str) -> number"
            ),
        },
        {"role": "user", "content": "What is 23 * 47?"},
        {
            "role": "assistant",
            "tool_call": True,
            "content": '{"name": "calculator", "arguments": {"expression": "23*47"}}',
        },
        {"role": "tool_result", "content": "1081"},
        {"role": "assistant", "content": "23 times 47 is 1081."},
    ]
