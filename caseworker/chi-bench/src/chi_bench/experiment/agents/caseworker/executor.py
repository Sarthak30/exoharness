"""Sonnet executor: one subgoal -> MCP tool-use loop -> ordered observations.

Drives a manual Anthropic tool-use loop. Tools are the MCP tools listed off the
live ClientSession, mapped to the Anthropic tool dict. chi_bench MCP tool names
are dotted (``chart.get_patient``), which violates the Anthropic tool-name regex
``^[a-zA-Z0-9_-]+$``; we sanitize the LLM-visible name and keep a reverse map so
``session.call_tool`` dispatches the original. The handbook lives on the agent
filesystem (``/workspace/skills/managed-care-operations-handbook``) and is read
with ordinary file ops, not MCP — so the planner-selected topics are passed to
the executor as filesystem hints only.

``act`` is async: it issues ``await session.call_tool(...)`` and is awaited by the
runner's ``run_agent`` loop.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import anthropic

from chi_bench.experiment.agents.caseworker.interfaces import (
    EXECUTOR_MODEL,
    Event,
    Executor,
    Subgoal,
    Tool,
)

_UNSAFE = re.compile(r"[^a-zA-Z0-9_-]")

_SYSTEM = (
    "You are the executor for a U.S. healthcare workflow agent. You are given one "
    "subgoal and a set of MCP tools. Accomplish the subgoal using the tools, then "
    "stop. Make real tool calls — do not narrate hypothetical actions. If a tool "
    "errors, read the error and adapt. Consult the named handbook topics on disk "
    "under /workspace/skills/managed-care-operations-handbook when policy matters."
)


def _sanitize(name: str) -> str:
    return _UNSAFE.sub("_", name)


def _result_text(result: Any) -> str:
    """Flatten an MCP call_tool result into a string for the tool_result block."""
    content = getattr(result, "content", result)
    if isinstance(content, list):
        parts = [getattr(b, "text", None) or str(getattr(b, "data", b)) for b in content]
        return "\n".join(p for p in parts if p)
    return str(content)


class CaseworkerExecutor(Executor):
    """Sonnet-tier tool-use loop bound to a live MCP ClientSession."""

    model = EXECUTOR_MODEL

    def __init__(
        self,
        client: anthropic.Anthropic,
        session: Any,
        *,
        max_steps: int = 12,
        effort: str = "medium",
    ) -> None:
        self._client = client
        self._session = session  # mcp.ClientSession
        self._max_steps = max_steps
        self._effort = effort

    def _anthropic_tools(
        self, tools: Sequence[Tool]
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        defs: list[dict[str, Any]] = []
        rev: dict[str, str] = {}
        for t in tools:
            safe = _sanitize(t.name)
            rev[safe] = t.name
            defs.append(
                {"name": safe, "description": t.description, "input_schema": dict(t.input_schema)}
            )
        return defs, rev

    async def act(self, subgoal: Subgoal, tools: Sequence[Tool]) -> Sequence[Event]:
        tool_defs, rev = self._anthropic_tools(tools)
        topics = subgoal.payload.get("handbook_topics") or []
        prompt = f"Subgoal: {subgoal.text}"
        if topics:
            prompt += f"\nRelevant handbook topics: {', '.join(topics)}"

        events: list[Event] = [Event(kind="subgoal", content=subgoal.text, source="planner")]
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

        for _ in range(self._max_steps):
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=8192,
                thinking={"type": "adaptive"},
                output_config={"effort": self._effort},
                tools=tool_defs,
                system=_SYSTEM,
                messages=messages,
            )
            u = resp.usage
            usage = {
                "input_tokens": getattr(u, "input_tokens", 0),
                "output_tokens": getattr(u, "output_tokens", 0),
                "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0),
            }
            text_emitted = False
            for block in resp.content:
                if block.type == "text" and block.text:
                    events.append(
                        Event(
                            kind="observation",
                            content=block.text,
                            source="executor",
                            payload={"usage": usage},
                        )
                    )
                    text_emitted = True
            if not text_emitted:
                events.append(
                    Event(kind="note", content="", source="executor", payload={"usage": usage})
                )

            if resp.stop_reason != "tool_use":
                break

            messages.append({"role": "assistant", "content": resp.content})
            results: list[dict[str, Any]] = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                original = rev.get(block.name, block.name)
                args = (
                    block.input
                    if isinstance(block.input, dict)
                    else json.loads(block.input or "{}")
                )
                events.append(
                    Event(
                        kind="tool_call",
                        content=original,
                        source="executor",
                        payload={"input": args},
                    )
                )
                try:
                    raw = await self._session.call_tool(original, args)
                    text = _result_text(raw)
                    is_error = bool(getattr(raw, "isError", False))
                    events.append(
                        Event(
                            kind="error" if is_error else "tool_result",
                            content=text,
                            source=f"tool:{original}",
                        )
                    )
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": text,
                            "is_error": is_error,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 — surface tool failure to the model
                    msg = f"Tool {original} failed: {exc}"
                    events.append(Event(kind="error", content=msg, source=f"tool:{original}"))
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": msg,
                            "is_error": True,
                        }
                    )
            messages.append({"role": "user", "content": results})

        return events
