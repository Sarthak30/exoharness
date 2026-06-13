"""actava meta-loop: an Opus critic that turns verifier output into durable,
per-domain planner guidance.

After a trial, :func:`run_meta_loop` reads the verifier's ``scorecard.json`` +
``verdicts.json`` from a trial log dir, asks an Opus critic
(``claude-opus-4-8``) to diagnose the failures, and folds the result into three
persistent, file-based artifacts under ``playbooks/`` (one JSON per domain):

* ``playbook`` -- ranked, deduped failure lessons the planner injects.
* ``retrieval_priors`` -- query/tool hints weighted by how often they helped.
* ``table_schema_hints`` -- per-table column expectations the memory layer uses.

Everything is idempotent and file-based: a trial keyed by its scorecard is
ingested at most once, lessons dedupe on a stable key, and concurrent writers
are serialized with a lockfile. :func:`load_playbook` renders a domain's
playbook as a plain string for the planner.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CRITIC_MODEL = "claude-opus-4-8"
PLAYBOOK_DIR = Path(__file__).resolve().parent / "playbooks"
DOMAINS = ("provider", "payer", "care_management")
_MAX_LESSONS = 24
_MAX_PRIORS = 32
_LOCK_STALE_S = 60.0


@dataclass(slots=True)
class TrialSignal:
    """Parsed verifier output for one trial -- the critic's raw material."""

    trial_id: str
    domain: str
    contract: str
    binary_reward: float
    failed_checks: list[str]
    failed_rubrics: list[dict[str, Any]]  # {rubric_id, explanation}
    fingerprint: str  # stable hash -> idempotency key


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _domain_of(contract: str, scorecard: dict[str, Any]) -> str:
    if contract.startswith("cm_"):
        return "care_management"
    actor = str(scorecard.get("task_actor") or scorecard.get("task_kind") or "").lower()
    if "payer" in actor or "um" in actor:
        return "payer"
    return "provider"


def parse_trial(trial_dir: str | Path) -> TrialSignal | None:
    """Read ``verifier/{scorecard,verdicts}.json``; return None if absent."""
    vdir = Path(trial_dir) / "verifier"
    scorecard_path, verdicts_path = vdir / "scorecard.json", vdir / "verdicts.json"
    if not scorecard_path.is_file():
        return None
    scorecard = json.loads(scorecard_path.read_text())
    verdicts: dict[str, Any] = (
        json.loads(verdicts_path.read_text()) if verdicts_path.is_file() else {}
    )
    contract = str(scorecard.get("verifier_contract") or "unknown")
    # Failed rubrics can come from three real shapes: the judge-workspace
    # verdicts.json (nested under "rubric_verdicts"), the rejudge verdicts.json
    # (flat {rid: {pass, ...}}), or — in the primary trial flow, which writes no
    # verdicts.json — scorecard["rubric_items"] (list of {rubric_id, pass, ...}).
    rubric_map: dict[str, Any] = verdicts.get("rubric_verdicts") or verdicts
    failed_rubrics = [
        {"rubric_id": rid, "explanation": str(v.get("explanation", ""))}
        for rid, v in rubric_map.items()
        if isinstance(v, dict) and v.get("pass") is False
    ]
    failed_rubrics += [
        {"rubric_id": str(r.get("rubric_id", "")), "explanation": str(r.get("explanation", ""))}
        for r in scorecard.get("rubric_items") or []
        if isinstance(r, dict) and r.get("pass") is False
    ]
    failed_checks = list(scorecard.get("failed_checks") or [])
    payload = json.dumps(
        {"c": failed_checks, "r": sorted(r["rubric_id"] for r in failed_rubrics)},
        sort_keys=True,
    )
    return TrialSignal(
        trial_id=Path(trial_dir).name,
        domain=_domain_of(contract, scorecard),
        contract=contract,
        binary_reward=float(scorecard.get("binary_reward", 0.0)),
        failed_checks=failed_checks,
        failed_rubrics=failed_rubrics,
        fingerprint=hashlib.sha256(payload.encode()).hexdigest()[:16],
    )


# --------------------------------------------------------------------------- #
# Opus critic
# --------------------------------------------------------------------------- #
_CRITIC_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "lessons": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "title": {"type": "string"},
                    "guidance": {"type": "string"},
                    "trigger": {"type": "string"},
                },
                "required": ["title", "guidance", "trigger"],
            },
        },
        "retrieval_priors": {"type": "array", "items": {"type": "string"}},
        "table_schema_hints": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "table": {"type": "string"},
                    "columns": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["table", "columns"],
            },
        },
    },
    "required": ["lessons", "retrieval_priors", "table_schema_hints"],
}

_CRITIC_SYSTEM = (
    "You are a failure analyst for a healthcare-workflow agent. Given a trial's "
    "failed verifier checks and rubric explanations, extract durable, "
    "domain-general lessons that would have prevented the failure. Each lesson "
    "is a concrete planner instruction with a trigger describing when it "
    "applies. Propose retrieval priors (search queries / tool names worth "
    "front-loading) and table-schema hints (table -> columns the agent must "
    "populate). Be specific to the evidence; do not invent failures."
)


def _critic_analyze(sig: TrialSignal, api_key: str | None) -> dict[str, Any]:
    """Run the Opus critic; return the empty shape on any failure."""
    empty: dict[str, Any] = {"lessons": [], "retrieval_priors": [], "table_schema_hints": []}
    if not sig.failed_checks and not sig.failed_rubrics:
        return empty
    try:
        import anthropic
    except ImportError:
        return empty
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    prompt = (
        f"Domain: {sig.domain}\nVerifier contract: {sig.contract}\n"
        f"Binary reward: {sig.binary_reward}\n"
        f"Failed deterministic checks:\n{json.dumps(sig.failed_checks, indent=2)}\n"
        f"Failed rubric verdicts:\n{json.dumps(sig.failed_rubrics, indent=2)}\n"
    )
    try:
        resp = client.messages.create(
            model=CRITIC_MODEL,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            output_config={
                "effort": "high",
                "format": {"type": "json_schema", "schema": _CRITIC_SCHEMA},
            },
            system=_CRITIC_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception:
        return empty
    if resp.stop_reason == "refusal":
        return empty
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return empty


# --------------------------------------------------------------------------- #
# Persistence (idempotent, lock-guarded)
# --------------------------------------------------------------------------- #
def _domain_path(domain: str) -> Path:
    return PLAYBOOK_DIR / f"{domain}.json"


def _load_state(domain: str) -> dict[str, Any]:
    path = _domain_path(domain)
    if path.is_file():
        with contextlib.suppress(json.JSONDecodeError, ValueError):
            return json.loads(path.read_text())
    return {
        "domain": domain,
        "ingested": [],  # fingerprints already folded in (idempotency)
        "lessons": {},  # key -> {title, guidance, trigger, hits}
        "retrieval_priors": {},  # query -> hits
        "table_schema_hints": {},  # table -> {columns: [...]}
    }


@contextlib.contextmanager
def _lock(domain: str):
    PLAYBOOK_DIR.mkdir(parents=True, exist_ok=True)
    lockfile = PLAYBOOK_DIR / f".{domain}.lock"
    while True:
        try:
            fd = os.open(str(lockfile), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - lockfile.stat().st_mtime > _LOCK_STALE_S:
                with contextlib.suppress(FileNotFoundError):
                    lockfile.unlink()
                continue
            time.sleep(0.05)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            lockfile.unlink()


def _lesson_key(lesson: dict[str, Any]) -> str:
    return hashlib.sha256(
        f"{lesson.get('title', '')}|{lesson.get('trigger', '')}".lower().encode()
    ).hexdigest()[:16]


def _merge(state: dict[str, Any], analysis: dict[str, Any]) -> None:
    lessons: dict[str, Any] = state["lessons"]
    for lesson in analysis.get("lessons", []):
        key = _lesson_key(lesson)
        if key in lessons:
            lessons[key]["hits"] += 1
        else:
            lessons[key] = {**lesson, "hits": 1}
    priors: dict[str, int] = state["retrieval_priors"]
    for q in analysis.get("retrieval_priors", []):
        priors[q] = priors.get(q, 0) + 1
    hints: dict[str, Any] = state["table_schema_hints"]
    for hint in analysis.get("table_schema_hints", []):
        table = hint.get("table")
        if not table:
            continue
        cols = set(hints.get(table, {}).get("columns", [])) | set(hint.get("columns", []))
        hints[table] = {"columns": sorted(cols)}


def _prune(state: dict[str, Any]) -> None:
    state["lessons"] = dict(
        sorted(state["lessons"].items(), key=lambda kv: kv[1]["hits"], reverse=True)[:_MAX_LESSONS]
    )
    state["retrieval_priors"] = dict(
        sorted(state["retrieval_priors"].items(), key=lambda kv: kv[1], reverse=True)[:_MAX_PRIORS]
    )


def run_meta_loop(trial_dir: str | Path, *, api_key: str | None = None) -> dict[str, Any]:
    """Parse a trial, critique its failures, and update the domain playbook.

    Idempotent: a trial whose failure fingerprint was already ingested is a
    no-op. Passing-trial / missing-verifier dirs are no-ops too. Returns the
    updated domain state (or an empty status dict when skipped).
    """
    sig = parse_trial(trial_dir)
    if sig is None:
        return {"skipped": "no_verifier_output"}
    if sig.binary_reward >= 1.0 or (not sig.failed_checks and not sig.failed_rubrics):
        return {"skipped": "trial_passed", "domain": sig.domain}
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    with _lock(sig.domain):
        state = _load_state(sig.domain)
        if sig.fingerprint in state["ingested"]:
            return {"skipped": "already_ingested", "domain": sig.domain}
        analysis = _critic_analyze(sig, api_key)
        _merge(state, analysis)
        state["ingested"].append(sig.fingerprint)
        _prune(state)
        _domain_path(sig.domain).write_text(json.dumps(state, indent=2))
    return state


# --------------------------------------------------------------------------- #
# Planner-facing API
# --------------------------------------------------------------------------- #
def load_playbook(domain: str) -> str:
    """Render the domain's accumulated guidance as a planner-injectable block."""
    state = _load_state(domain)
    lessons = sorted(state["lessons"].values(), key=lambda x: x["hits"], reverse=True)
    if not lessons and not state["retrieval_priors"] and not state["table_schema_hints"]:
        return ""
    out = [f"# Learned playbook ({domain})"]
    if lessons:
        out.append("\n## Failure-avoidance lessons")
        out += [f"- WHEN {ls['trigger']}: {ls['guidance']} (seen {ls['hits']}x)" for ls in lessons]
    priors = sorted(state["retrieval_priors"].items(), key=lambda kv: kv[1], reverse=True)
    if priors:
        out.append("\n## Retrieval priors (front-load these)")
        out += [f"- {q}" for q, _ in priors]
    if state["table_schema_hints"]:
        out.append("\n## Table-schema hints")
        out += [f"- {t}: {', '.join(h['columns'])}" for t, h in state["table_schema_hints"].items()]
    return "\n".join(out)
