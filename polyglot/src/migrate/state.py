"""Pydantic state models + the LangGraph TypedDict state."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


class UnitStatus(str, Enum):
    PENDING = "pending"        # deps not yet done
    READY = "ready"            # deps satisfied, can be picked
    IN_PROGRESS = "in_progress"
    VERIFIED = "verified"      # migrated + passed gate
    BLOCKED = "blocked"        # failed escalation -> human queue


Lane = Literal["nemotron", "claude"]


class Unit(BaseModel):
    """An atomic migration unit (function/class/module cluster), ordered by dep topology."""

    id: str
    qualname: str                       # e.g. "pkg.mod.func"
    source_files: list[str] = []        # relative paths in source repo
    target_path: str = ""               # planned target file
    deps: list[str] = []                # ids of units this depends on
    status: UnitStatus = UnitStatus.PENDING
    attempts: int = 0
    infra_retries: int = 0
    lane_history: list[Lane] = []
    cost_usd: float = 0.0
    last_error: str = ""


class DecisionRule(BaseModel):
    """A canonical cross-cutting mapping, human-approved, applied everywhere."""

    key: str                            # e.g. "datetime-lib"
    source_pattern: str
    target_idiom: str
    rationale: str = ""
    approved: bool = False


class LedgerEvent(BaseModel):
    unit_id: str
    event: str                          # routed|migrated|verify_pass|verify_fail|escalated|committed
    lane: Lane | None = None
    detail: str = ""
    cost_usd: float = 0.0


class VerifyResult(BaseModel):
    ok: bool
    build_ok: bool = False
    vectors_ok: bool = False
    lint_ok: bool = False
    diagnostics_ok: bool = False
    report: str = ""


class LaneResult(BaseModel):
    ok: bool
    diff: str = ""
    files_written: list[str] = []
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    raw: str = ""


def _merge_units(left: dict, right: dict) -> dict:
    """LangGraph reducer: right-biased shallow merge of the units map."""
    out = dict(left or {})
    out.update(right or {})
    return out


class MigrationState(TypedDict, total=False):
    run_id: str
    source_repo: str
    target_repo: str
    source_lang: str
    target_lang: str
    vectors_source: str                 # "benchmark-tests" | "captured"

    units: Annotated[dict[str, dict], _merge_units]  # id -> Unit.model_dump()
    order: list[str]                    # topological unit ids
    current_unit: str | None

    decisions: list[dict]               # DecisionRule.model_dump()
    ledger: Annotated[list[dict], lambda a, b: (a or []) + (b or [])]
    human_queue: list[str]              # blocked unit ids

    total_cost_usd: float
    breaker_tripped: bool
    awaiting_human: str | None          # reason if paused for human

    # scratch for the in-flight unit
    last_lane_result: dict[str, Any]
    last_verify: dict[str, Any]
    current_vectors: dict[str, Any]
    recent_outcomes: list[bool]
