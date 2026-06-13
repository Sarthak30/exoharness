"""actava runner — executed inside the Harbor container (Anthropic-only).

Usage::

    python -m chi_bench.experiment.agents.caseworker_runner \
        --instruction-file /tmp/instruction.md \
        --mcp-url http://chi-bench-server:8000/mcp

Connects to the chi_bench MCP server over streamable-HTTP, then drives the
actava loop: Planner (Opus) sets a subgoal, Executor (Sonnet) issues MCP tool
calls, MemoryManager ingests the resulting events and renders the next working
set. Repeats until the planner marks the task done or ``--max-turns`` is hit.

Artifacts written to ``$CASEWORKER_LOGS_DIR`` (default ``/logs/agent``):

- ``run_result.json`` — tokens, cost, turns, final output, model, error
- ``run_output.txt``   — final assistant-visible summary
- ``trace.jsonl``      — one JSON record per event, in order
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import anthropic

from chi_bench.experiment.agents.caseworker.executor import CaseworkerExecutor
from chi_bench.experiment.agents.caseworker.interfaces import (
    EXECUTOR_MODEL,
    PLANNER_MODEL,
    Event,
    MemoryManager,
    Tool,
)
from chi_bench.experiment.agents.caseworker.memory import FrontierMemoryManager, LSTMMemoryManager
from chi_bench.experiment.agents.caseworker.planner import CaseworkerPlanner

logger = logging.getLogger("caseworker_runner")

DEFAULT_LOGS_DIR = Path("/logs/agent")

# Anthropic $/1M token prices for the pinned models (input, output).
_PRICING: dict[str, tuple[float, float]] = {
    PLANNER_MODEL: (5.0, 25.0),
    EXECUTOR_MODEL: (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


def _client() -> anthropic.Anthropic:
    # ANTHROPIC_API_KEY is forwarded by the harness; never set ANTHROPIC_BASE_URL here.
    return anthropic.Anthropic()


def _build_memory(client: anthropic.Anthropic) -> MemoryManager:
    """Pick the memory backend based on CASEWORKER_MEMORY_MODE (frontier|lstm)."""
    mode = os.environ.get("CASEWORKER_MEMORY_MODE", "frontier").lower()
    if mode == "lstm":
        logger.info("actava: using LSTMMemoryManager")
        return LSTMMemoryManager(client=client)
    return FrontierMemoryManager(client)


async def _list_tools(session: Any) -> list[Tool]:
    listed = await session.list_tools()
    return [
        Tool(name=t.name, description=t.description or "", input_schema=t.inputSchema or {})
        for t in listed.tools
    ]


def _dump_trace(trace_path: Path, events: list[Event]) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(
                json.dumps(
                    {
                        "kind": ev.kind,
                        "source": ev.source,
                        "content": ev.content,
                        "payload": dict(ev.payload),
                        "ts": ev.ts,
                    },
                    ensure_ascii=False,
                    default=str,
                )
            )
            fh.write("\n")


def write_result(logs_dir: Path, result: dict[str, Any]) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "run_result.json").write_text(json.dumps(result, indent=2))


async def run_agent(instruction: str, mcp_url: str, logs_dir: Path = DEFAULT_LOGS_DIR) -> None:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    max_turns = int(os.environ.get("CASEWORKER_MAX_TURNS", "20"))
    planner_effort = os.environ.get("CASEWORKER_PLANNER_EFFORT", "high")
    executor_effort = os.environ.get("CASEWORKER_EXECUTOR_EFFORT", "medium")
    playbook = os.environ.get("CASEWORKER_PLAYBOOK", "")
    # Pre-load handbook content from disk so the planner does not waste turns
    # asking the executor to read a file (MCP tools have no file-read).
    hb_path = Path("/workspace/skills/managed-care-operations-handbook/SKILL.md")
    if hb_path.exists():
        try:
            hb_text = hb_path.read_text()[:8000]
            playbook = (playbook + "\n\n# Handbook (SKILL.md)\n" + hb_text).strip()
        except OSError:
            pass
    # Tell planner the handbook is already in its context; do not ask to read it.
    playbook = (
        "The managed-care-operations-handbook is already provided below. "
        "Do not emit subgoals to read it from disk.\n\n" + playbook
    )

    client = _client()
    planner = CaseworkerPlanner(client, playbook=playbook, effort=planner_effort)
    memory: MemoryManager = _build_memory(client)

    events: list[Event] = [Event(kind="note", content=instruction, source="system")]
    error: str | None = None
    final_output: str | None = None
    turns = 0

    print(f"actava: planner={PLANNER_MODEL} executor={EXECUTOR_MODEL} max_turns={max_turns}")
    print(f"MCP server: {mcp_url}")
    print("---")

    try:
        async with streamablehttp_client(mcp_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await _list_tools(session)
                print(f"Listed {len(tools)} MCP tools")
                executor = CaseworkerExecutor(client, session, effort=executor_effort)

                for turn in range(max_turns):
                    turns = turn + 1
                    state = memory.working_set(instruction)
                    subgoal = planner.plan(state, instruction)
                    pu = subgoal.payload.get("usage") if subgoal.payload else None
                    if pu:
                        events.append(
                            Event(kind="note", content="planner", source="planner", payload={"usage": pu})
                        )
                    print(f"[turn {turns}] subgoal: {subgoal.text or '(done)'}")
                    if subgoal.done:
                        final_output = subgoal.payload.get("rationale") or subgoal.text or "done"
                        break
                    step_events = await executor.act(subgoal, tools)
                    events.extend(step_events)
                    for ev in step_events:
                        memory.ingest(ev)
                    final_output = next(
                        (e.content for e in reversed(step_events) if e.kind == "observation"),
                        final_output,
                    )
                else:
                    print("actava: hit max_turns before planner signalled done")
    except Exception as exc:  # noqa: BLE001 — capture, write artifacts, exit non-zero
        error = f"{type(exc).__name__}: {exc}"
        print(f"actava error: {error}", file=sys.stderr)

    in_tok, out_tok = _token_totals(events)
    cost = _cost(in_tok, out_tok)
    write_result(
        logs_dir,
        {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": 0,
            "cost_usd": cost,
            "turns": turns,
            "final_output": final_output,
            "model": f"{PLANNER_MODEL}+{EXECUTOR_MODEL}",
            "error": error,
            "memory_state": dict(memory.state()),
        },
    )
    if final_output:
        (logs_dir / "run_output.txt").write_text(final_output)
    _dump_trace(logs_dir / "trace.jsonl", events)

    if error:
        sys.exit(1)


def _token_totals(events: list[Event]) -> tuple[int, int]:
    # The pinned components don't surface per-call usage to the loop; totals
    # are populated from event payloads when present, else left at zero.
    in_tok = out_tok = 0
    for ev in events:
        usage = ev.payload.get("usage") if ev.payload else None
        if isinstance(usage, dict):
            in_tok += int(usage.get("input_tokens", 0) or 0)
            out_tok += int(usage.get("output_tokens", 0) or 0)
    return in_tok, out_tok


def _cost(in_tok: int, out_tok: int) -> float | None:
    if not in_tok and not out_tok:
        return None
    pi, po = _PRICING[PLANNER_MODEL]
    return (in_tok / 1_000_000) * pi + (out_tok / 1_000_000) * po


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="actava runner")
    parser.add_argument("--instruction-file", required=True)
    parser.add_argument("--mcp-url", required=True)
    parser.add_argument(
        "--logs-dir",
        default=os.environ.get("CASEWORKER_LOGS_DIR", str(DEFAULT_LOGS_DIR)),
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    instruction = Path(args.instruction_file).read_text()
    asyncio.run(run_agent(instruction, args.mcp_url, logs_dir=Path(args.logs_dir)))


if __name__ == "__main__":
    main()
