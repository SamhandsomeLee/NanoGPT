"""Convert downloaded SFT JSONL into PT-A ``conversation`` records."""
from __future__ import annotations

import json
import re
from typing import Any

DEFAULT_SYSTEM = "You are a helpful assistant."

_TOOLS_RE = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(\[.*?\])\s*(?:</tool_call>)?",
    re.DOTALL | re.IGNORECASE,
)


def _valid_roles(roles: list[str]) -> bool:
    allowed = {"system", "user", "assistant"}
    return all(r in allowed for r in roles) and "user" in roles and "assistant" in roles


def convert_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Map smol-smoltalk / smol-constraints messages to conversation turns."""
    if not messages or messages[-1].get("role") != "assistant":
        return None

    roles = [m.get("role", "") for m in messages]
    if not _valid_roles(roles):
        return None

    turns: list[dict[str, Any]] = []
    if messages[0].get("role") != "system":
        turns.append({"role": "system", "content": DEFAULT_SYSTEM})

    for msg in messages:
        role = msg["role"]
        content = (msg.get("content") or "").strip()
        if not content:
            return None
        turns.append({"role": role, "content": content})

    return turns


def _param_sig(name: str, spec: dict[str, Any]) -> str:
    ptype = spec.get("type", "str")
    if isinstance(ptype, list):
        ptype = "/".join(str(t) for t in ptype)
    return f"{name}: {ptype}"


def _normalize_tool(tool: dict[str, Any]) -> dict[str, Any] | None:
    """Support apigen flat tools and OpenAI-style {type, function} entries."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        tool = tool["function"]
    name = tool.get("name")
    if not name:
        return None
    return {"name": name, "parameters": tool.get("parameters") or {}}


def format_tool_signature(tool: dict[str, Any]) -> str:
    """Compact natural-language tool line for system prompt."""
    norm = _normalize_tool(tool)
    if norm is None:
        return "tool()"
    name = norm["name"]
    params = norm["parameters"] or {}
    if isinstance(params, dict) and params:
        inner = params.get("properties") or params
        if isinstance(inner, dict) and inner and "type" not in inner:
            parts = [_param_sig(k, v if isinstance(v, dict) else {"type": "str"}) for k, v in inner.items()]
            return f"{name}({', '.join(parts)})"
    return f"{name}()"


def simplify_apigen_system(content: str) -> str | None:
    """Extract tools from apigen system prompt and rewrite as short signatures."""
    match = _TOOLS_RE.search(content)
    if not match:
        return None
    try:
        tools = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(tools, list) or not tools:
        return None
    lines = [format_tool_signature(t) for t in tools if isinstance(t, dict) and _normalize_tool(t)]
    if not lines:
        return None
    return "You are a helpful assistant. Available tools:\n" + "\n".join(lines)


def parse_tool_calls(assistant_content: str) -> list[dict[str, Any]] | None:
    """Parse apigen assistant payload into a list of {name, arguments} dicts."""
    text = assistant_content.strip()
    match = _TOOL_CALL_BLOCK_RE.search(text)
    if match:
        text = match.group(1)
    elif text.lower().startswith("<tool_call>"):
        text = text[len("<tool_call>") :].strip()
        if text.lower().endswith("</tool_call>"):
            text = text[: -len("</tool_call>")].strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or not payload:
        return None
    calls: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not name:
            continue
        arguments = item.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}
        calls.append({"name": str(name), "arguments": arguments})
    return calls or None


def _synthetic_tool_result(call: dict[str, Any]) -> str:
    return json.dumps({"ok": True, "tool": call["name"]}, ensure_ascii=False)


def _synthetic_final_reply(call: dict[str, Any]) -> str:
    return f"I called {call['name']} with the requested arguments."


def convert_apigen_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Convert apigen system/user/assistant into PT-A conversation with tool loop."""
    if len(messages) < 3:
        return None
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        return None
    if messages[2].get("role") != "assistant":
        return None

    system = simplify_apigen_system(messages[0].get("content", ""))
    if system is None:
        return None

    user = (messages[1].get("content") or "").strip()
    assistant_raw = (messages[2].get("content") or "").strip()
    if not user or not assistant_raw:
        return None

    calls = parse_tool_calls(assistant_raw)
    if calls is None:
        # Refusal / non-tool answer: keep as plain chat (no tool_result loop).
        if assistant_raw.lower().startswith("<tool_call>"):
            return None
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant_raw},
        ]

    call = calls[0]
    call_json = json.dumps({"name": call["name"], "arguments": call["arguments"]}, ensure_ascii=False)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "tool_call": True, "content": call_json},
        {"role": "tool_result", "content": _synthetic_tool_result(call)},
        {"role": "assistant", "content": _synthetic_final_reply(call)},
    ]
