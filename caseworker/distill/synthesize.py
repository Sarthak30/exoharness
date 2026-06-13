"""Synthetic trace + MemoryDelta generator (hackathon stand-in for real traces).

Produces 50 deterministic trials of 10-30 events each under distill/synth_traces/
and matching delta sequences under distill/synth_deltas/. The schema mirrors what
gen_teacher_data.py would emit, so train_lstm.py can ingest both interchangeably.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRACES_DIR = ROOT / "synth_traces"
DELTAS_DIR = ROOT / "synth_deltas"

MEMORY_TABLES = (
    "case_facts",
    "policy_requirements",
    "evidence_collected",
    "evidence_missing",
    "tool_state",
    "role_handoffs",
    "open_risks",
    "next_actions",
)

EVENT_KINDS = ("observation", "tool_call", "tool_result", "subgoal", "note", "error")

# Domain-flavored phrase bank: healthcare PA / UM workflow vocabulary.
PATIENTS = ["pt_alpha", "pt_bravo", "pt_charlie", "pt_delta", "pt_echo"]
DIAGS = ["E11.9 type 2 diabetes", "M17.11 osteoarthritis", "C50.911 breast neoplasm",
         "J45.40 moderate asthma", "I10 essential hypertension"]
DRUGS = ["semaglutide 1mg weekly", "adalimumab 40mg biweekly", "pembrolizumab 200mg q3w",
         "tirzepatide 2.5mg weekly", "etanercept 50mg weekly"]
POLICY_REQS = ["HbA1c >= 7.0 documented within 90d", "BMI >= 30 documented",
               "failed metformin trial >= 3mo", "prior biologic step therapy",
               "imaging confirmed within 6mo"]
TOOLS = ["chart_search", "coverage_lookup", "fax_send", "p2p_request",
         "auth_submit", "policy_fetch"]
HANDOFFS = ["nurse -> physician review", "intake -> UM", "UM -> medical director",
            "agent -> patient simulator", "physician -> peer-to-peer"]
RISKS = ["denial risk: missing labs", "appeal deadline 7d", "step-therapy gap",
         "PHI exposure on fax cover", "duplicate auth pending"]
ACTIONS = ["request HbA1c from chart", "submit prior auth packet",
           "schedule peer-to-peer", "collect failed therapy notes",
           "escalate to medical director"]


def _h(s: str, n: int = 12) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def _row(table: str, value: str, conf: float, tags: list[str]) -> dict:
    return {
        "id": f"{table}:{_h(table + ':' + value)}",
        "value": value[:1000],
        "confidence": round(max(0.0, min(1.0, conf)), 3),
        "tags": tags,
        "stale": False,
    }


def _make_trial(seed: int) -> tuple[list[dict], list[dict], float]:
    rng = random.Random(seed)
    n_events = rng.randint(10, 30)
    patient = rng.choice(PATIENTS)
    diag = rng.choice(DIAGS)
    drug = rng.choice(DRUGS)
    reqs = rng.sample(POLICY_REQS, k=rng.randint(2, 4))
    events: list[dict] = []
    deltas: list[dict] = []
    ts = 1_700_000_000 + seed * 1000

    plan = [
        ("note", "system", f"task: prior auth for {patient}: {drug} treating {diag}"),
        ("subgoal", "planner", f"verify coverage for {drug}"),
        ("tool_call", "executor", f"coverage_lookup(drug={drug.split()[0]})"),
        ("tool_result", "tool:coverage_lookup", f"requirements: {'; '.join(reqs)}"),
    ]
    for kind, source, content in plan:
        events.append({"kind": kind, "source": source, "content": content, "ts": ts})
        ts += 1

    for _ in range(n_events - len(plan)):
        roll = rng.random()
        if roll < 0.25:
            tool = rng.choice(TOOLS)
            content = f"{tool}(patient={patient})"
            kind, source = "tool_call", "executor"
        elif roll < 0.45:
            req = rng.choice(reqs)
            content = f"chart shows: {req} -- present"
            kind, source = "tool_result", f"tool:{rng.choice(TOOLS)}"
        elif roll < 0.6:
            content = f"missing: {rng.choice(reqs)}"
            kind, source = "observation", "executor"
        elif roll < 0.75:
            content = rng.choice(HANDOFFS)
            kind, source = "note", "planner"
        elif roll < 0.9:
            content = f"next: {rng.choice(ACTIONS)}"
            kind, source = "subgoal", "planner"
        else:
            content = f"warn: {rng.choice(RISKS)}"
            kind, source = "error", "system"
        events.append({"kind": kind, "source": source, "content": content, "ts": ts})
        ts += 1

    snap: dict[str, list[dict]] = {t: [] for t in MEMORY_TABLES}
    for ev in events:
        delta = _label_event(ev, snap, patient, drug, diag, reqs, rng)
        deltas.append(delta)
        for tname, rows in delta.get("updates", {}).items():
            by_id = {r["id"]: r for r in snap.get(tname, [])}
            for r in rows:
                by_id[r["id"]] = r
            snap[tname] = list(by_id.values())

    reward = round(rng.uniform(0.2, 1.0), 3)
    return events, deltas, reward


def _label_event(
    ev: dict,
    snap: dict[str, list[dict]],
    patient: str,
    drug: str,
    diag: str,
    reqs: list[str],
    rng: random.Random,
) -> dict:
    """Heuristic mapping event -> MemoryDelta. Deterministic given the rng."""
    kind, content = ev["kind"], ev["content"]
    updates: dict[str, list[dict]] = {}
    salience = 0.3
    recall_keys: list[str] = []
    flags: list[str] = []

    low = content.lower()
    if "task:" in low or "prior auth" in low:
        updates["case_facts"] = [
            _row("case_facts", f"patient={patient} drug={drug} dx={diag}", 0.95, ["pa", "case"])
        ]
        salience = 0.9
        recall_keys += [patient, drug.split()[0]]
    elif "requirements:" in low or "policy" in low:
        rows = [_row("policy_requirements", r, 0.85, ["policy"]) for r in reqs]
        updates["policy_requirements"] = rows
        salience = 0.8
        recall_keys += ["policy", "requirements"]
    elif low.startswith("chart shows") or "present" in low:
        updates["evidence_collected"] = [
            _row("evidence_collected", content, 0.8, ["chart", "evidence"])
        ]
        salience = 0.7
        recall_keys += ["evidence"]
    elif low.startswith("missing"):
        updates["evidence_missing"] = [
            _row("evidence_missing", content, 0.7, ["gap"])
        ]
        updates["open_risks"] = [
            _row("open_risks", f"may deny due to {content}", 0.6, ["denial"])
        ]
        salience = 0.85
        recall_keys += ["missing", "denial"]
    elif kind == "tool_call":
        updates["tool_state"] = [
            _row("tool_state", f"called {content}", 0.6, ["tool"])
        ]
        salience = 0.5
    elif "->" in content and kind == "note":
        updates["role_handoffs"] = [
            _row("role_handoffs", content, 0.7, ["handoff"])
        ]
        salience = 0.6
        recall_keys += ["handoff"]
    elif low.startswith("next:"):
        updates["next_actions"] = [
            _row("next_actions", content[6:].strip(), 0.75, ["plan"])
        ]
        salience = 0.7
    elif kind == "error" or "warn:" in low:
        updates["open_risks"] = [
            _row("open_risks", content, 0.7, ["risk"])
        ]
        salience = 0.8
        flags.append("risk_flag")
        recall_keys += ["risk"]
    else:
        salience = 0.2

    if rng.random() < 0.05:
        flags.append("low_confidence")
    return {
        "updates": updates,
        "salience": round(salience, 3),
        "recall_keys": sorted(set(recall_keys)),
        "contradiction_flags": flags,
    }


def write_split(n_trials: int = 50) -> tuple[Path, Path]:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    DELTAS_DIR.mkdir(parents=True, exist_ok=True)
    traces_path = TRACES_DIR / "synth.jsonl"
    deltas_path = DELTAS_DIR / "synth.jsonl"
    with traces_path.open("w") as tf, deltas_path.open("w") as df:
        for i in range(n_trials):
            events, deltas, reward = _make_trial(seed=1000 + i)
            task_id = f"synth-{i:04d}"
            tf.write(json.dumps({"task_id": task_id, "reward": reward, "events": events}) + "\n")
            df.write(
                json.dumps({"task_id": task_id, "reward": reward, "deltas": deltas}) + "\n"
            )
    return traces_path, deltas_path


def main() -> None:
    traces, deltas = write_split()
    n = sum(1 for _ in traces.open())
    print(f"wrote {n} synthetic trials -> {traces} + {deltas}")


if __name__ == "__main__":
    main()
