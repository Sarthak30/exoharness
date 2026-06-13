"""Offline A/B: LSTM controller vs heuristic table memory on synthetic held-out.

Metrics:
- table_acc:   target rows recovered into the right table
- rows_kept:   working-set size after compression (lower = better)
- salience_top1_match: predicted-top-1 table = target-top-1 salience table
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "distill"))
sys.path.insert(0, str(ROOT / "chi-bench" / "src"))

from dataset import MemoryDeltaDataset, _event_text  # noqa: E402
from train_lstm import LSTMMemoryController  # noqa: E402

from chi_bench.experiment.agents.caseworker.memory import MEMORY_TABLES  # noqa: E402

KW = {
    "case_facts": ["patient", "case", "diagnosis", "history", "age", "bmi"],
    "policy_requirements": ["criteria", "policy", "guideline", "require"],
    "evidence_collected": ["evidence", "test", "result", "report", "lab"],
    "evidence_missing": ["missing", "gap", "needed", "not found", "absent"],
    "tool_state": ["tool", "call", "queued", "pending"],
    "role_handoffs": ["handoff", "transfer", "escalate", "review"],
    "open_risks": ["risk", "concern", "warning", "flag"],
    "next_actions": ["action", "todo", "next", "submit"],
}


def heuristic_surf(events: list[dict]) -> dict[str, list[str]]:
    out = {t: [] for t in MEMORY_TABLES}
    for ev in events:
        text = (ev.get("content") or "").lower()
        for table, terms in KW.items():
            if any(t in text for t in terms):
                out[table].append(text[:80])
                break
        else:
            out["case_facts"].append(text[:80])
    return out


def lstm_surf(model, ds_item, events: list[dict]) -> dict[str, list[tuple[str, float]]]:
    seq = ds_item["events"].unsqueeze(0)
    with torch.no_grad():
        out = model(seq)
    keep = out["keep_per_table"][0]
    sal = out["salience_per_table"][0]
    surfaced = {t: [] for t in MEMORY_TABLES}
    # Route each event to its TOP-1 salience table (mirrors heuristic 1-per-event).
    top_tables = sal.argmax(dim=-1).tolist()
    for i, ev in enumerate(events[: keep.shape[0]]):
        text = (ev.get("content") or "")[:80].lower()
        ti = top_tables[i]
        surfaced[MEMORY_TABLES[ti]].append((text, float(sal[i, ti].item())))
    return surfaced, sal


def main() -> int:
    import os
    traces = ROOT / "distill" / os.environ.get("AB_TRACES", "synth_traces/synth.jsonl")
    deltas_p = ROOT / "distill" / os.environ.get("AB_DELTAS", "synth_deltas/synth.jsonl")
    weights = ROOT / "distill" / "weights" / "lstm_controller.pt"
    if not weights.exists():
        print("ERROR missing weights; run train_lstm.py --smoke first")
        return 1

    ds = MemoryDeltaDataset(traces, deltas_p)
    n = len(ds)
    split = int(n * 0.8)
    held = list(range(split, n))
    print(f"total={n} train={split} held={len(held)}")

    state = torch.load(weights, map_location="cpu", weights_only=False)
    cfg = state.get("config", {}) if isinstance(state, dict) else {}
    model = LSTMMemoryController(
        hidden=cfg.get("hidden", 512),
        n_layers=cfg.get("n_layers", 2),
        n_slots=cfg.get("n_slots", 64),
        slot_dim=cfg.get("slot_dim", 128),
    )
    model.load_state_dict(state["model"] if "model" in state else state, strict=False)
    model.eval()

    lstm_acc, heur_acc = [], []
    lstm_kept, heur_kept = [], []
    sal_match = []

    for i in held:
        item = ds[i]
        row = ds.rows[i]
        events = row["events"]
        deltas = row["deltas"]

        target_per_table: dict[str, list[str]] = {t: [] for t in MEMORY_TABLES}
        per_delta_top_table = []
        for d in deltas:
            updates = d.get("updates", {})
            for t, rows in updates.items():
                if t in target_per_table:
                    for r in rows:
                        target_per_table[t].append((r.get("value") or "")[:30].lower())
            sal_v = d.get("salience", 0.5)
            if isinstance(sal_v, list):
                per_delta_top_table.append(int(np.argmax(sal_v)) if sal_v else 0)
            else:
                per_delta_top_table.append(0)

        lstm_s, sal_pred = lstm_surf(model, item, events)
        heur_s = heuristic_surf(events)

        def hit(surf, get_text=lambda x: x if isinstance(x, str) else x[0]):
            h = total = 0
            for t, refs in target_per_table.items():
                for ref in refs:
                    if not ref:
                        continue
                    total += 1
                    if any(ref[:20] in get_text(s).lower() for s in surf[t]):
                        h += 1
            return h / max(total, 1)

        lstm_acc.append(hit(lstm_s))
        heur_acc.append(hit(heur_s))
        lstm_kept.append(sum(len(v) for v in lstm_s.values()))
        heur_kept.append(sum(len(v) for v in heur_s.values()))

        if per_delta_top_table and sal_pred.numel() > 0:
            pred_top = sal_pred.mean(dim=0).argmax().item()
            sal_match.append(1.0 if pred_top == per_delta_top_table[0] else 0.0)

    def m(x):
        return sum(x) / max(len(x), 1)

    report = {
        "n_held": len(held),
        "lstm": {
            "table_acc": round(m(lstm_acc), 4),
            "rows_kept_avg": round(m(lstm_kept), 2),
        },
        "heuristic_baseline": {
            "table_acc": round(m(heur_acc), 4),
            "rows_kept_avg": round(m(heur_kept), 2),
        },
        "delta_table_acc": round(m(lstm_acc) - m(heur_acc), 4),
        "compression_ratio": round(m(heur_kept) / max(m(lstm_kept), 0.01), 2),
        "salience_top1_match": round(m(sal_match), 4) if sal_match else None,
        "winner": "LSTM" if m(lstm_acc) >= m(heur_acc) else "HEURISTIC",
    }
    out_path = ROOT / "eval" / "lstm_ab_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
