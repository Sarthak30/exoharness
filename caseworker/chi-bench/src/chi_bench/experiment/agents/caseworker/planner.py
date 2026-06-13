"""Opus planner: instruction + working set -> next subgoal + relevant handbook topics.

Reads the memory working set and the task instruction, decides the next subgoal
for the executor, and surfaces which managed-care-operations-handbook topics the
executor should consult. An injected domain playbook string is prepended to the
system prompt so the planner is steerable per domain without code changes.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic

from chi_bench.experiment.agents.caseworker.interfaces import (
    PLANNER_MODEL,
    Planner,
    Subgoal,
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean"},
        "subgoal": {"type": "string"},
        "handbook_topics": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["done", "subgoal", "handbook_topics", "rationale"],
    "additionalProperties": False,
}

_SYSTEM = (
    "You are the planner for a long-horizon U.S. healthcare workflow agent. "
    "Each turn you receive the task instruction and the current memory working "
    "set (a rendered view of the table-backed state the executor has gathered). "
    "Emit exactly one next subgoal for a tool-using executor to attempt, plus the "
    "handbook topics that subgoal depends on. Subgoals must be concrete and "
    "single-step-shaped (one observable advance), never the whole task. Set "
    "done=true only when the working set shows the task is fully complete; when "
    "done, leave subgoal empty. "
    "If the previous subgoal failed (empty/error observation) DO NOT repeat it — "
    "switch tool (list_/search → get/load by id; or move on to the next workflow "
    "stage with the data already known). MD review workflow: locate case → load "
    "review data → write MD decision (review.create_md_review with signed_off=true) "
    "→ if denial run p2p (open + complete) → record final determination → send letter. "
    "Always finalize: signed_off=true, send letter, set terminal status."
)


class CaseworkerPlanner(Planner):
    """Opus-tier planner producing one subgoal per turn."""

    model = PLANNER_MODEL

    def __init__(
        self,
        client: anthropic.Anthropic,
        playbook: str = "",
        *,
        effort: str = "high",
    ) -> None:
        self._client = client
        self._playbook = playbook.strip()
        self._effort = effort

    def plan(self, state: str, instruction: str) -> Subgoal:
        system = (
            _SYSTEM if not self._playbook else f"{_SYSTEM}\n\n# Domain playbook\n{self._playbook}"
        )
        user = (
            f"# Task instruction\n{instruction}\n\n"
            f"# Current working set\n{state or '(empty — nothing gathered yet)'}"
        )
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=4096,
            thinking={"type": "adaptive"},
            output_config={
                "effort": self._effort,
                "format": {"type": "json_schema", "schema": _SCHEMA},
            },
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        data = json.loads(text)
        u = resp.usage
        return Subgoal(
            text=data.get("subgoal", ""),
            done=bool(data.get("done", False)),
            payload={
                "handbook_topics": data.get("handbook_topics", []),
                "rationale": data.get("rationale", ""),
                "usage": {
                    "input_tokens": getattr(u, "input_tokens", 0),
                    "output_tokens": getattr(u, "output_tokens", 0),
                    "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0),
                },
            },
        )
