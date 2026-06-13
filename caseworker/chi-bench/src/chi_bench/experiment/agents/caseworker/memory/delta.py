"""MemoryDelta: canonical training target for the distill pipeline.

A delta is the per-event mutation produced by a memory controller (heuristic,
Haiku, teacher, or trained student). Apply via ``apply_delta`` against a
snapshot dict; dedup happens through ``MemoryRow.id``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from chi_bench.experiment.agents.caseworker.memory.table_store import (
    MEMORY_TABLES,
    MemoryRow,
    MemoryTable,
)


@dataclass(slots=True)
class MemoryDelta:
    """Per-event update emitted by a memory controller."""

    updates: dict[MemoryTable, list[MemoryRow]] = field(default_factory=dict)
    salience: float = 0.0
    recall_keys: list[str] = field(default_factory=list)
    contradiction_flags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.salience = max(0.0, min(1.0, float(self.salience)))
        # Drop unknown table names rather than crash the loop.
        self.updates = {t: rows for t, rows in self.updates.items() if t in MEMORY_TABLES}

    def to_dict(self) -> dict[str, Any]:
        return {
            "updates": {t: [asdict(r) for r in rows] for t, rows in self.updates.items()},
            "salience": self.salience,
            "recall_keys": list(self.recall_keys),
            "contradiction_flags": list(self.contradiction_flags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryDelta:
        updates: dict[MemoryTable, list[MemoryRow]] = {}
        for table, rows in (data.get("updates") or {}).items():
            if table not in MEMORY_TABLES:
                continue
            updates[table] = [
                MemoryRow(
                    id=str(r.get("id", "")),
                    value=str(r.get("value", "")),
                    confidence=float(r.get("confidence", 1.0)),
                    tags=list(r.get("tags", []) or []),
                    stale=bool(r.get("stale", False)),
                )
                for r in rows
                if r.get("id")
            ]
        return cls(
            updates=updates,
            salience=float(data.get("salience", 0.0)),
            recall_keys=list(data.get("recall_keys", []) or []),
            contradiction_flags=list(data.get("contradiction_flags", []) or []),
        )


def apply_delta(
    snapshot: dict[MemoryTable, list[MemoryRow]], delta: MemoryDelta
) -> dict[MemoryTable, list[MemoryRow]]:
    """Fold ``delta`` into ``snapshot``; rows are merged by ``id`` (last-wins)."""
    out: dict[MemoryTable, list[MemoryRow]] = {
        t: list(snapshot.get(t, [])) for t in MEMORY_TABLES
    }
    for table, rows in delta.updates.items():
        by_id = {r.id: r for r in out.get(table, [])}
        for row in rows:
            by_id[row.id] = row
        out[table] = list(by_id.values())
    return out
