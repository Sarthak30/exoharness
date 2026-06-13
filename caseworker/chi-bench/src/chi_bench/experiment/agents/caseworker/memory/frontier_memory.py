"""Frontier-model MemoryManager baseline.

A cheap Claude model (``claude-haiku-4-5``) maintains the 8 typed memory tables
from the event stream by emitting a ``MemoryDelta`` per flush.
``working_set`` renders the salience-ranked tables as the planner's context
block. This is the baseline the LSTM controller will later replace behind the
identical ``MemoryManager`` contract — keep this signature surface stable.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import anthropic

from chi_bench.experiment.agents.caseworker.interfaces import Event, MemoryManager, MemoryOp
from chi_bench.experiment.agents.caseworker.memory.delta import MemoryDelta, apply_delta
from chi_bench.experiment.agents.caseworker.memory.table_store import (
    MEMORY_TABLES,
    DictTableStore,
    MemoryRow,
    row_id,
)

MEMORY_MODEL = "claude-haiku-4-5"

_SYSTEM = (
    "You maintain compact working memory for a healthcare-workflow agent across "
    "8 typed tables: case_facts, policy_requirements, evidence_collected, "
    "evidence_missing, tool_state, role_handoffs, open_risks, next_actions. "
    "Given the current tables and a batch of new events, emit a MemoryDelta: "
    "per-table row inserts/updates and global salience+recall_keys. Each row has "
    "value (<=1000 chars), confidence (0-1), tags (list[str]), stale (bool). "
    "Keep tables small: merge duplicates, mark superseded rows stale=true. "
    'Return ONLY JSON: {"updates":{"<table>":[{"value":"...","confidence":0.8,'
    '"tags":["..."],"stale":false}, ...]}, "salience":0.0-1.0, "recall_keys":[...], '
    '"contradiction_flags":[...]}.'
)

_DELTA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "updates": {
            "type": "object",
            "additionalProperties": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "value": {"type": "string"},
                        "confidence": {"type": "number"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "stale": {"type": "boolean"},
                    },
                    "required": ["value"],
                },
            },
        },
        "salience": {"type": "number"},
        "recall_keys": {"type": "array", "items": {"type": "string"}},
        "contradiction_flags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["updates"],
}


class FrontierMemoryManager(MemoryManager):
    """Haiku-maintained 8-table memory with salience-ranked working-set rendering."""

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        store: DictTableStore | None = None,
        max_rows_per_table: int = 8,
        flush_every: int = 4,
    ) -> None:
        self._client = client or anthropic.Anthropic()
        self._store = store or DictTableStore()
        self._max_rows = max_rows_per_table  # TODO(eviction): enforce per-table top-k
        self._flush_every = flush_every
        self._pending: list[Event] = []
        self._ops: list[MemoryOp] = []
        self._deltas: list[MemoryDelta] = []
        self._ingested = 0

    # -- MemoryManager contract -------------------------------------------
    def ingest(self, event: Event) -> None:
        self._ingested += 1
        self._pending.append(event)
        if len(self._pending) >= self._flush_every:
            self._flush()

    def working_set(self, query: str) -> str:
        self._flush(query=query)
        snapshot = self._store.snapshot()
        lines: list[str] = []
        for table in MEMORY_TABLES:
            rows = [r for r in snapshot.get(table, []) if not r.stale]
            if not rows:
                continue
            rows.sort(key=lambda r: (r.confidence, r.ts), reverse=True)
            rows = rows[: self._max_rows]
            lines.append(f"## {table}")
            for r in rows:
                tag_blob = f" [{','.join(r.tags)}]" if r.tags else ""
                lines.append(f"- ({r.confidence:.2f}){tag_blob} {r.value}")
        if not lines:
            return "(memory empty)"
        return "WORKING MEMORY (salience-ranked, 8 tables):\n" + "\n".join(lines)

    @property
    def ops(self) -> Sequence[MemoryOp]:
        return tuple(self._ops)

    def state(self) -> Mapping[str, Any]:
        return {
            "model": MEMORY_MODEL,
            "ingested": self._ingested,
            "pending": len(self._pending),
            "ops": len(self._ops),
            "deltas": len(self._deltas),
            "tables": dict(self._store.tables()),
        }

    # -- internals --------------------------------------------------------
    def _flush(self, query: str = "") -> None:
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        try:
            delta = self._decide(batch, query)
        except Exception as exc:  # never let memory maintenance kill the loop
            self._ops.append(MemoryOp(kind="noop", reason=f"memory_error: {exc}"))
            self._fallback(batch)
            return
        self._apply(delta)

    def _decide(self, batch: Sequence[Event], query: str) -> MemoryDelta:
        snapshot = self._store.snapshot()
        tables_dump = {
            t: [
                {"id": r.id, "value": r.value, "confidence": r.confidence, "tags": r.tags}
                for r in rows
            ]
            for t, rows in snapshot.items()
        }
        events = [{"kind": e.kind, "content": e.content, "source": e.source} for e in batch]
        user = json.dumps({"query": query, "tables": tables_dump, "events": events}, default=str)
        resp = self._client.messages.create(
            model=MEMORY_MODEL,
            max_tokens=2048,
            system=_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": _DELTA_SCHEMA}},
            messages=[{"role": "user", "content": user}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        raw = json.loads(text)
        return self._delta_from_raw(raw)

    @staticmethod
    def _delta_from_raw(raw: dict[str, Any]) -> MemoryDelta:
        """Inflate the Haiku JSON into a MemoryDelta, assigning content-hash ids."""
        updates: dict[str, list[MemoryRow]] = {}
        for table, rows in (raw.get("updates") or {}).items():
            if table not in MEMORY_TABLES:
                continue
            built: list[MemoryRow] = []
            for r in rows:
                value = str(r.get("value", "")).strip()
                if not value:
                    continue
                rid = r.get("id") or row_id(table, value)
                built.append(
                    MemoryRow(
                        id=rid,
                        value=value,
                        confidence=float(r.get("confidence", 0.5)),
                        tags=list(r.get("tags", []) or []),
                        stale=bool(r.get("stale", False)),
                    )
                )
            if built:
                updates[table] = built
        return MemoryDelta(
            updates=updates,
            salience=float(raw.get("salience", 0.0)),
            recall_keys=list(raw.get("recall_keys", []) or []),
            contradiction_flags=list(raw.get("contradiction_flags", []) or []),
        )

    def _apply(self, delta: MemoryDelta) -> None:
        self._deltas.append(delta)
        snapshot = self._store.snapshot()
        merged = apply_delta(snapshot, delta)
        for table, rows in delta.updates.items():
            existing_ids = {r.id for r in snapshot.get(table, [])}
            for row in rows:
                self._store.upsert(table, row)
                kind = "update" if row.id in existing_ids else "insert"
                if row.stale:
                    self._store.evict(table, row.id)
                    self._ops.append(MemoryOp(kind="evict", table=table, row_id=row.id))
                else:
                    self._ops.append(MemoryOp(kind=kind, table=table, row_id=row.id))
        # silence the unused-merge name (kept for future eviction wiring)
        del merged

    def _fallback(self, batch: Sequence[Event]) -> None:
        """Drop events into case_facts verbatim if the maintenance call failed."""
        for e in batch:
            value = e.content[:1000]
            if not value:
                continue
            rid = row_id("case_facts", value)
            self._store.upsert(
                "case_facts",
                MemoryRow(id=rid, value=value, confidence=0.5, tags=[e.kind]),
            )
            self._ops.append(
                MemoryOp(kind="insert", table="case_facts", row_id=rid, reason="fallback")
            )
