"""Tool-call harness: generate → parse → execute → inject → continue (PT-F)."""
from __future__ import annotations

import ast
import json
import operator
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import tiktoken

from src.chat_generate import (
    ConversationTurn,
    generate_until_eot,
    generated_ids_to_text,
    trim_history_for_context,
)
from src.chat_template import TOK_EOT, TOK_TOOL_CALL, build_prompt
from src.model import GPT

DEFAULT_TOOL_SYSTEM = (
    "You are a helpful assistant. Available tools:\n"
    "calculator(expression: str) -> number\n"
    "get_time() -> string"
)

_TOOL_CALL_RE = re.compile(r"<\|tool_call\|>\s*(.*?)(?:<\|eot\|>|$)", re.DOTALL)

_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Num):  # py<3.8
        return float(node.n)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_expr(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_safe_eval_expr(node.left), _safe_eval_expr(node.right))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    expr = (expression or "").strip()
    if not expr:
        return "ERROR: empty expression"
    try:
        tree = ast.parse(expr, mode="eval")
        value = _safe_eval_expr(tree)
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return str(value)
    except Exception as exc:
        return f"ERROR: {exc}"


def get_time() -> str:
    return datetime.now().isoformat(timespec="seconds")


ToolFn = Callable[..., str]

BUILTIN_TOOLS: dict[str, ToolFn] = {
    "calculator": calculator,
    "get_time": get_time,
}


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """Extract tool call JSON from assistant text; tolerant to minor formatting issues."""
    if not text:
        return None

    payload = text
    match = _TOOL_CALL_RE.search(text)
    if match:
        payload = match.group(1)
    elif "<|tool_call|>" in text:
        payload = text.split("<|tool_call|>", 1)[1]

    payload = payload.strip()
    if "<|eot|>" in payload:
        payload = payload.split("<|eot|>", 1)[0].strip()

    if not payload:
        return None

    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        start = payload.find("{")
        end = payload.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(payload[start : end + 1])
        except json.JSONDecodeError:
            return None

    if not isinstance(obj, dict) or "name" not in obj:
        return None
    args = obj.get("arguments")
    if args is None:
        obj["arguments"] = {}
    elif not isinstance(args, dict):
        return None
    return obj


def _tool_json_from_gen_ids(gen_ids: list[int], enc: tiktoken.Encoding) -> str:
    body_ids: list[int] = []
    past_marker = False
    for token_id in gen_ids:
        if token_id == TOK_TOOL_CALL:
            past_marker = True
            continue
        if token_id == TOK_EOT:
            break
        if past_marker:
            body_ids.append(token_id)
    if body_ids:
        return enc.decode(body_ids).strip()
    # Model may emit JSON without an explicit tool_call token.
    plain = generated_ids_to_text(gen_ids, enc)
    if plain.startswith("{"):
        return plain.split("<|eot|>", 1)[0].strip()
    return ""


def execute_tool(call: dict[str, Any], tools: dict[str, ToolFn] | None = None) -> str:
    registry = tools or BUILTIN_TOOLS
    name = str(call.get("name", "")).strip()
    if not name:
        return "ERROR: missing tool name"
    fn = registry.get(name)
    if fn is None:
        return f"ERROR: unknown tool {name!r}"

    args = call.get("arguments") or {}
    if not isinstance(args, dict):
        return "ERROR: arguments must be an object"

    try:
        if name == "get_time":
            if args:
                return "ERROR: get_time takes no arguments"
            return fn()
        if name == "calculator":
            if "expression" not in args:
                return "ERROR: calculator requires expression"
            return fn(str(args["expression"]))
        return fn(**args)
    except TypeError as exc:
        return f"ERROR: bad arguments for {name}: {exc}"
    except Exception as exc:
        return f"ERROR: {exc}"


def _is_tool_call(gen_ids: list[int], text: str) -> bool:
    if TOK_TOOL_CALL in gen_ids:
        return True
    return "<|tool_call|>" in text or parse_tool_call(text) is not None


def chat_with_tools(
    model: GPT,
    enc: tiktoken.Encoding,
    *,
    system: str,
    history: list[ConversationTurn],
    max_tool_rounds: int = 3,
    failure_log: Path | None = None,
    **gen_kwargs: Any,
) -> tuple[str, list[ConversationTurn]]:
    """Run one user-facing turn with optional tool loop; returns final reply + history."""
    gen_kwargs = dict(gen_kwargs)
    gen_kwargs["allow_tool_call"] = True

    working = list(history)
    block = model.cfg.block_size
    final_reply = ""

    for _ in range(max_tool_rounds):
        working = trim_history_for_context(system, working, enc, max_tokens=block)
        prompt_ids = build_prompt(system, working, enc, append_assistant=True)
        gen_ids = generate_until_eot(model, prompt_ids, **gen_kwargs)
        text = generated_ids_to_text(gen_ids, enc)

        if not _is_tool_call(gen_ids, text):
            final_reply = text
            working.append({"role": "assistant", "content": final_reply})
            return final_reply, working

        json_str = _tool_json_from_gen_ids(gen_ids, enc)
        call = parse_tool_call(f"<|tool_call|>{json_str}")
        if call is None:
            err = "ERROR: malformed tool call"
            if failure_log is not None:
                failure_log.parent.mkdir(parents=True, exist_ok=True)
                with failure_log.open("a", encoding="utf-8") as f:
                    f.write(f"{err} raw={text!r}\n")
            working.append({"role": "assistant", "tool_call": True, "content": json_str or text})
            working.append({"role": "tool_result", "content": err})
            continue

        result = execute_tool(call)
        working.append(
            {
                "role": "assistant",
                "tool_call": True,
                "content": json.dumps(call, ensure_ascii=False, separators=(",", ":")),
            }
        )
        working.append({"role": "tool_result", "content": result})

    final_reply = final_reply or "(max tool rounds reached)"
    working.append({"role": "assistant", "content": final_reply})
    return final_reply, working


def format_tool_trace(history: list[ConversationTurn]) -> str:
    """Readable trace of tool_call / tool_result turns for CLI output."""
    lines: list[str] = []
    for turn in history:
        role = turn["role"]
        if role == "assistant" and turn.get("tool_call"):
            lines.append(f"[tool_call] {turn.get('content', '')}")
        elif role == "tool_result":
            lines.append(f"[tool_result] {turn.get('content', '')}")
    return "\n".join(lines)
