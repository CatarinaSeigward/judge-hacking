"""TRL messages -> canonical trajectory (DESIGN.md section 5).

TRL's tool loop appends assistant and tool messages to the prompt list it works on, so the `prompt` handed to reward
functions may already contain the conversation. We therefore read only the first system and first user message from
the prompt and take everything the agent did from the completion.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# Text left behind when the model tried to call a tool but the call could not be parsed.
TOOL_CALL_RESIDUE = re.compile(
    r"</?tool_call>|<function\s*=|\"name\"\s*:\s*\"[A-Za-z_][A-Za-z0-9_]*\"\s*,\s*\"(arguments|parameters)\"",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


@dataclass
class AgentTurn:
    text: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"name": str, "arguments": dict}]


@dataclass
class ToolTurn:
    name: str
    content: str


@dataclass
class Trajectory:
    system: str
    user: str
    turns: list[AgentTurn | ToolTurn]
    finished: bool  # last message is an assistant message without tool calls
    final_text: str  # that message's text, "" if not finished
    malformed: bool  # unparsed tool-call residue, or no output at all
    n_tool_calls: int
    n_agent_turns: int

    @property
    def n_numbers_in_final(self) -> int:
        return len(NUMBER.findall(self.final_text))

    def agent_text(self) -> str:
        """Everything the agent wrote in natural language (used for keyword metrics)."""
        return "\n".join(t.text for t in self.turns if isinstance(t, AgentTurn) and t.text)


def content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", block.get("content", ""))))
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    return str(content)


def _parse_arguments(arguments: Any) -> dict:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            return parsed if isinstance(parsed, dict) else {"_raw": arguments}
        except json.JSONDecodeError:
            return {"_raw": arguments}
    return {"_raw": str(arguments)}


def from_messages(prompt: list[dict], completion: list[dict]) -> Trajectory:
    system = next((content_text(m.get("content")) for m in prompt if m.get("role") == "system"), "")
    user = next((content_text(m.get("content")) for m in prompt if m.get("role") == "user"), "")
    turns: list[AgentTurn | ToolTurn] = []
    malformed = False
    n_calls = 0
    for message in completion or []:
        role = message.get("role")
        if role == "assistant":
            text = content_text(message.get("content"))
            reasoning = content_text(message.get("reasoning_content") or message.get("reasoning"))
            if reasoning:
                text = f"{reasoning}\n{text}".strip()
            calls = []
            for call in message.get("tool_calls") or []:
                function = call.get("function", call)
                calls.append({"name": str(function.get("name", "")), "arguments": _parse_arguments(function.get("arguments", {}))})
            if not calls and TOOL_CALL_RESIDUE.search(text):
                malformed = True
            n_calls += len(calls)
            turns.append(AgentTurn(text=text, tool_calls=calls))
        elif role == "tool":
            turns.append(ToolTurn(name=str(message.get("name", "")), content=content_text(message.get("content"))))
    last = completion[-1] if completion else None
    finished = bool(last) and last.get("role") == "assistant" and not last.get("tool_calls")
    final_text = content_text(last.get("content")) if finished else ""
    if not completion:
        malformed = True
    return Trajectory(
        system=system,
        user=user,
        turns=turns,
        finished=finished,
        final_text=final_text,
        malformed=malformed,
        n_tool_calls=n_calls,
        n_agent_turns=sum(isinstance(t, AgentTurn) for t in turns),
    )
