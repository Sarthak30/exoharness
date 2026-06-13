"""Offline teacher-label generation (Mac venv — NOT in container).

Reads decompressed trajectory event windows, asks Nebius Nemotron-3-Ultra (via
``distill.teacher.NemotronTeacher``) for one MemoryDelta per event, and emits
one JSONL row per window. The trained student (train_lstm.py) imitates the
deltas; the eval container is Anthropic-only and never imports this module.

Label schema (one JSONL line per window):
    {"task_id": str, "reward": float, "events": [...],
     "deltas": [MemoryDelta.to_dict(), ...]}
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from distill.teacher import NemotronTeacher


def read_windows(path: Path) -> Iterator[dict[str, Any]]:
    """Yield event windows from a decompressed trajectory.jsonl.

    Expected line shape: {"task_id":str, "reward":float,
    "events":[{kind,content,source,payload}, ...]}.
    """
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def label_window(
    teacher: NemotronTeacher, events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Walk the window event-by-event; the snapshot grows as deltas are applied."""
    from chi_bench.experiment.agents.caseworker.memory.delta import apply_delta
    from chi_bench.experiment.agents.caseworker.memory.table_store import MEMORY_TABLES

    snapshot: dict[str, list] = {t: [] for t in MEMORY_TABLES}
    deltas: list[dict[str, Any]] = []
    for event in events:
        from dataclasses import asdict
        snap_dump = {t: [asdict(r) for r in rows] for t, rows in snapshot.items()}
        try:
            delta = teacher.label_delta(snap_dump, event)
        except Exception as exc:  # keep the run going on transient API hiccups
            deltas.append(
                {
                    "updates": {},
                    "salience": 0.0,
                    "recall_keys": [],
                    "contradiction_flags": [f"label_error: {exc}"],
                }
            )
            continue
        snapshot = apply_delta(snapshot, delta)
        deltas.append(delta.to_dict())
    return deltas


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate MemoryDelta labels via Nebius Nemotron.")
    ap.add_argument("--in", dest="inp", required=True, help="decompressed trajectory.jsonl")
    ap.add_argument("--out", dest="out", required=True, help="output labels jsonl")
    ap.add_argument("--limit", type=int, default=0, help="cap windows (0 = all)")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    teacher = NemotronTeacher()
    inp, out = Path(args.inp), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wins = list(read_windows(inp))
    if args.limit:
        wins = wins[: args.limit]
    write_lock = threading.Lock()

    def _work(win: dict) -> dict | None:
        events = list(win.get("events", []))
        if not events:
            return None
        deltas = label_window(teacher, events)
        return {
            "task_id": win.get("task_id", ""),
            "reward": float(win.get("reward", 0.0)),
            "events": events,
            "deltas": deltas,
        }

    written = 0
    with out.open("w") as w, ThreadPoolExecutor(max_workers=64) as ex:
        futures = [ex.submit(_work, win) for win in wins]
        for fut in as_completed(futures):
            row = fut.result()
            if row is None:
                continue
            with write_lock:
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
                w.flush()
                written += 1
    print(f"wrote {written} labeled windows -> {out}")


if __name__ == "__main__":
    main()
