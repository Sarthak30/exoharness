"""Typed table row store for actava memory.

Adopts the sibling chi-bench schema: 8 named tables, ``MemoryRow`` rows with
``value`` capped at 1000 chars, content-hash row ids for dedup. Keeps the
``TableStore`` contract so ``MemoryManager`` implementations stay swappable.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from chi_bench.experiment.agents.caseworker.interfaces import TableStore

MemoryTable = Literal[
    "case_facts",
    "policy_requirements",
    "evidence_collected",
    "evidence_missing",
    "tool_state",
    "role_handoffs",
    "open_risks",
    "next_actions",
]

MEMORY_TABLES: tuple[MemoryTable, ...] = (
    "case_facts",
    "policy_requirements",
    "evidence_collected",
    "evidence_missing",
    "tool_state",
    "role_handoffs",
    "open_risks",
    "next_actions",
)

_VALUE_MAX = 1000


@dataclass(slots=True)
class MemoryRow:
    """Normalized table row. ``value`` is truncated to 1000 chars on init."""

    id: str
    value: str
    confidence: float = 1.0
    tags: list[str] = field(default_factory=list)
    stale: bool = False
    ts: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if len(self.value) > _VALUE_MAX:
            self.value = self.value[:_VALUE_MAX]
        self.confidence = max(0.0, min(1.0, float(self.confidence)))


def row_id(table: str, value: str) -> str:
    """Stable content-hash id used for cross-row dedup within a table."""
    digest = hashlib.sha256(f"{table}:{value}".encode()).hexdigest()[:16]
    return f"{table}:{digest}"


class DictTableStore(TableStore):
    """Dict-backed TableStore. Pre-creates the 8 canonical memory tables."""

    # TODO(eviction): plug per-table top-k eviction here (LRU / salience-rank).

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, MemoryRow]] = {t: {} for t in MEMORY_TABLES}

    def create_table(self, table: str, columns: Mapping[str, type]) -> None:
        self._rows.setdefault(table, {})

    def insert(self, table: str, row_id: str, row: Mapping[str, Any]) -> None:
        if table not in self._rows:
            raise KeyError(f"no such table {table!r}")
        self._rows[table][row_id] = self._coerce(row_id, row)

    def update(self, table: str, row_id: str, patch: Mapping[str, Any]) -> None:
        bucket = self._rows.get(table)
        if bucket is None or row_id not in bucket:
            raise KeyError(f"{table}: no such row {row_id!r}")
        current = asdict(bucket[row_id])
        current.update(patch)
        current["id"] = row_id
        bucket[row_id] = self._coerce(row_id, current)

    def upsert(self, table: str, row: MemoryRow) -> None:
        """Convenience write path used by delta application; dedups on row.id."""
        if table not in self._rows:
            raise KeyError(f"no such table {table!r}")
        self._rows[table][row.id] = row

    def evict(self, table: str, row_id: str) -> None:
        bucket = self._rows.get(table)
        if bucket is not None:
            bucket.pop(row_id, None)

    def select(
        self, table: str, where: Mapping[str, Any] | None = None, limit: int | None = None
    ) -> Sequence[Mapping[str, Any]]:
        bucket = self._rows.get(table)
        if not bucket:
            return []
        out: list[dict[str, Any]] = []
        for rid, row in bucket.items():
            d = asdict(row)
            if where and any(d.get(k) != v for k, v in where.items()):
                continue
            out.append({"_id": rid, **d})
            if limit is not None and len(out) >= limit:
                break
        return out

    def rows(self, table: str) -> list[MemoryRow]:
        return list(self._rows.get(table, {}).values())

    def snapshot(self) -> dict[str, list[MemoryRow]]:
        return {t: list(rows.values()) for t, rows in self._rows.items()}

    def tables(self) -> Mapping[str, int]:
        return {name: len(rows) for name, rows in self._rows.items()}

    @staticmethod
    def _coerce(rid: str, row: Mapping[str, Any]) -> MemoryRow:
        return MemoryRow(
            id=rid,
            value=str(row.get("value", "")),
            confidence=float(row.get("confidence", 1.0)),
            tags=list(row.get("tags", []) or []),
            stale=bool(row.get("stale", False)),
            ts=float(row.get("ts", time.time())),
        )
