"""Nebius Nemotron teacher for offline MemoryDelta labeling.

Runs on Mac in its own venv. NEVER imported by the eval container — the
container is Anthropic-only. Loads NEBIUS_* from chi-bench/.env.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from chi_bench.experiment.agents.caseworker.memory.delta import MemoryDelta
from chi_bench.experiment.agents.caseworker.memory.table_store import MEMORY_TABLES

DEFAULT_BASE_URL = "https://api.tokenfactory.us-central1.nebius.com/v1/"
DEFAULT_MODEL = "nvidia/nemotron-3-super-120b-a12b"
ENV_PATH = Path(__file__).resolve().parents[1] / "chi-bench" / ".env"


class _ChatCompletions(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _Chat(Protocol):
    completions: _ChatCompletions


class _OpenAICompatibleClient(Protocol):
    chat: _Chat


class NemotronTeacher:
    """OpenAI-compatible teacher client emitting validated MemoryDelta labels."""

    def __init__(
        self,
        *,
        client: _OpenAICompatibleClient | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        load_dotenv(ENV_PATH)
        self.model = (
            model or os.environ.get("NEBIUS_TEACHER_MODEL") or DEFAULT_MODEL
        )
        if client is not None:
            self.client = client
            return

        from openai import OpenAI

        resolved_key = api_key or os.environ.get("NEBIUS_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                f"NEBIUS_API_KEY not found (looked in env and {ENV_PATH})"
            )
        self.client = OpenAI(
            base_url=base_url
            or os.environ.get("NEBIUS_BASE_URL")
            or DEFAULT_BASE_URL,
            api_key=resolved_key,
        )

    def label_delta(
        self, snapshot: dict[str, Any], event: dict[str, Any]
    ) -> MemoryDelta:
        """Ask the teacher for a schema-valid memory delta for ``event``."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"memory_snapshot": snapshot, "new_event": event},
                        sort_keys=True,
                        default=str,
                    ),
                },
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict)
            )
        if not isinstance(content, str):
            raise ValueError("Nemotron teacher returned non-text content")
        return MemoryDelta.from_dict(json.loads(self._extract_json(content)))

    def label_trial(self, events: list[dict[str, Any]]) -> list[MemoryDelta]:
        """One call -> list[MemoryDelta] for whole trial. ~15x faster than per-event."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self._batch_system_prompt()},
                {"role": "user", "content": json.dumps({"events": events}, sort_keys=True, default=str)},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str):
            raise ValueError("Nemotron teacher returned non-text content")
        data = json.loads(self._extract_json(content))
        raw = data.get("deltas") if isinstance(data, dict) else data
        if not isinstance(raw, list):
            raise ValueError("Expected list under 'deltas' key")
        return [MemoryDelta.from_dict(d) for d in raw]

    @staticmethod
    def _batch_system_prompt() -> str:
        table_names = ", ".join(MEMORY_TABLES)
        return (
            "Batch-label CHI Bench memory transitions. Input: JSON {events:[...]}. "
            "Output JSON {deltas:[...]} - exactly one MemoryDelta per event in order. "
            "MemoryDelta has updates(dict_per_table), salience(0-1), recall_keys(list[str]), "
            f"contradiction_flags(list[str]). Allowed tables: {table_names}. Row: "
            "id,value(<=1000),confidence(0-1),tags(list),stale(bool). Concise."
        )

    @staticmethod
    def _system_prompt() -> str:
        table_names = ", ".join(MEMORY_TABLES)
        return (
            "You label CHI Bench agent memory transitions. Return only JSON matching "
            "the MemoryDelta schema: updates, salience, recall_keys, contradiction_flags. "
            f"Allowed update table names: {table_names}. Each row has id, value (<=1000 "
            "chars), confidence (0-1), tags (list[str]), stale (bool). Use concise rows; "
            "preserve policy-relevant facts, missing evidence, handoffs, tool state, "
            "risks, and next actions."
        )

    @staticmethod
    def _extract_json(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        return stripped
