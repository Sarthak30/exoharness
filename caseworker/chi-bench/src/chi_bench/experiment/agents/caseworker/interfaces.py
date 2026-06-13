"""Shared contract every actava component codes against.

Planner (Opus) decomposes the instruction into subgoals; Executor (Sonnet)
acts on a subgoal via MCP tools; the MemoryManager (swappable) ingests the
resulting events and produces the working set the planner sees next turn. A
TableStore is the typed backing row store a MemoryManager may use; a Retriever
is the optional semantic-recall side channel.

Models are pinned per role: planner ``claude-opus-4-8``, executor
``claude-sonnet-4-6``. The eval container is Anthropic-only — all LLM calls go
through the ``anthropic`` SDK; never call any other provider in container code.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

PLANNER_MODEL = "claude-opus-4-8"
EXECUTOR_MODEL = "claude-sonnet-4-6"

EventKind = Literal["observation", "tool_call", "tool_result", "subgoal", "note", "error"]
MemoryOpKind = Literal["insert", "update", "evict", "noop"]


@dataclass(slots=True)
class Event:
    """One thing that happened, in order — the unit the memory layer ingests."""

    kind: EventKind
    content: str
    source: str = "executor"  # planner | executor | tool:<name> | system
    payload: Mapping[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


@dataclass(slots=True)
class MemoryOp:
    """A mutation a MemoryManager applied while ingesting — its audit trail."""

    kind: MemoryOpKind
    table: str | None = None
    row_id: str | None = None
    reason: str = ""


@dataclass(slots=True)
class Subgoal:
    """A single planner-emitted step for the executor to attempt."""

    text: str
    done: bool = False  # planner-set: True when the overall task is complete
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Tool:
    """An MCP tool descriptor as the executor sees it (Anthropic tool shape)."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(slots=True)
class Document:
    """A retrieved snippet with its relevance score and provenance."""

    id: str
    text: str
    score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


class TableStore(ABC):
    """Typed row store a MemoryManager may build its working set on top of.

    Rows are flat string-keyed dicts addressed by ``(table, row_id)``. Schemas
    are declared up front so an implementation can validate inserts/updates.
    """

    @abstractmethod
    def create_table(self, table: str, columns: Mapping[str, type]) -> None: ...

    @abstractmethod
    def insert(self, table: str, row_id: str, row: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def update(self, table: str, row_id: str, patch: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def evict(self, table: str, row_id: str) -> None: ...

    @abstractmethod
    def select(
        self, table: str, where: Mapping[str, Any] | None = None, limit: int | None = None
    ) -> Sequence[Mapping[str, Any]]: ...


class Retriever(ABC):
    """Optional semantic-recall side channel over ingested content."""

    @abstractmethod
    def index(self, doc: Document) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, k: int = 8) -> Sequence[Document]: ...


class MemoryManager(ABC):
    """Swappable controller deciding what the planner remembers.

    The benchmark axis: alternative implementations (table-backed, summarizing,
    retrieval-augmented, naive-append) are dropped in here behind one contract.
    """

    @abstractmethod
    def ingest(self, event: Event) -> None:
        """Fold one event into memory; record any mutations via ``ops``."""

    @abstractmethod
    def working_set(self, query: str) -> str:
        """Return the rendered context block the planner reads this turn."""

    @property
    @abstractmethod
    def ops(self) -> Sequence[MemoryOp]:
        """Mutations applied so far — for trajectory/audit emission."""

    @abstractmethod
    def state(self) -> Mapping[str, Any]:
        """Serializable snapshot of internal state (sizes, counters, tables)."""


class Planner(ABC):
    """Opus-tier decomposition: state + instruction -> next subgoal."""

    model: str = PLANNER_MODEL

    @abstractmethod
    def plan(self, state: str, instruction: str) -> Subgoal:
        """Pick the next subgoal given the memory working set and the task."""


class Executor(ABC):
    """Sonnet-tier action: subgoal + tools -> observations (one act = one turn)."""

    model: str = EXECUTOR_MODEL

    @abstractmethod
    def act(self, subgoal: Subgoal, tools: Sequence[Tool]) -> Sequence[Event]:
        """Run the subgoal against the MCP tools; return ordered events."""
