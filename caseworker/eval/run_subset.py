"""Per-step gate: run a fixed task subset per domain and diff vs a baseline.

Discovers up to ``--per-domain`` task dirs under ``<data-root>/*/tasks/``; if
none are present, falls back to ``--tasks`` (repeatable). Runs one
``cb experiment run`` per task, parses each trial's
``verifier/scorecard.json`` (binary ``reward`` >= 1.0 == pass, plus
``fractional_reward``), and prints a comparison table against a saved
baseline json. Exit code is non-zero on any regression so the caller can
accept/reject the change.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

CHI_BENCH_DIR = Path(__file__).resolve().parents[1] / "chi-bench"  # where `uv run cb` resolves
DEFAULT_DATA_ROOT = CHI_BENCH_DIR / "data"
DEFAULT_PER_DOMAIN = 4  # fixed 3-5 subset per domain
EPS = 1e-6  # fractional-reward regression tolerance


@dataclass
class TaskResult:
    task: str
    binary: bool
    fractional: float


def discover_tasks(data_root: Path, per_domain: int) -> list[Path]:
    """Sorted, deterministic subset: first ``per_domain`` task dirs per domain."""
    out: list[Path] = []
    for domain in sorted(p for p in data_root.glob("*/tasks") if p.is_dir()):
        tasks = sorted(t for t in domain.iterdir() if t.is_dir())
        out.extend(tasks[:per_domain])
    return out


def find_scorecard(trial_dir: Path) -> Path | None:
    """Newest ``verifier/scorecard.json`` under a Harbor trials dir."""
    cards = sorted(trial_dir.glob("**/verifier/scorecard.json"), key=lambda p: p.stat().st_mtime)
    return cards[-1] if cards else None


def parse_scorecard(path: Path) -> tuple[bool, float]:
    data = json.loads(path.read_text())
    reward = float(data.get("reward", 0.0))
    fractional = float(data.get("fractional_reward", reward))
    return reward >= 1.0, fractional


def run_task(task: Path, trials_dir: Path, agent: str, model: str) -> TaskResult:
    # Paths must be absolute: `cb` runs with cwd=CHI_BENCH_DIR (see run_task subprocess).
    trials_dir = trials_dir.resolve()
    trials_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv",
        "run",
        "cb",
        "experiment",
        "run",
        "--dataset",
        str(task.resolve()),
        "--agent",
        agent,
        "--model",
        model,
        "--trials-dir",
        str(trials_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=CHI_BENCH_DIR)
    if proc.returncode != 0:
        sys.stderr.write(f"[{task.name}] cb exited {proc.returncode}\n{proc.stderr}\n")
    card = find_scorecard(trials_dir)
    if card is None:
        return TaskResult(task=task.name, binary=False, fractional=0.0)
    binary, fractional = parse_scorecard(card)
    return TaskResult(task=task.name, binary=binary, fractional=fractional)


def load_baseline(path: Path | None) -> dict[str, TaskResult]:
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {name: TaskResult(**r) for name, r in raw.items()}


def write_results(path: Path, results: list[TaskResult]) -> None:
    path.write_text(json.dumps({r.task: asdict(r) for r in results}, indent=2))


def print_table(results: list[TaskResult], baseline: dict[str, TaskResult]) -> bool:
    """Print task | binary | fractional vs baseline; return True if regressed."""
    regressed = False
    print(f"{'task':40} {'binary':>16} {'fractional':>22}")
    for r in results:
        b = baseline.get(r.task)
        bcur = "PASS" if r.binary else "FAIL"
        if b is None:
            bcell, fcell = bcur, f"{r.fractional:.3f}"
        else:
            bprev = "PASS" if b.binary else "FAIL"
            bcell = f"{bprev}->{bcur}"
            fcell = f"{b.fractional:.3f}->{r.fractional:.3f}"
            if (b.binary and not r.binary) or r.fractional + EPS < b.fractional:
                regressed = True
                bcell += " !"
        print(f"{r.task:40} {bcell:>16} {fcell:>22}")
    passed = sum(1 for r in results if r.binary)
    mean_frac = sum(r.fractional for r in results) / len(results) if results else 0.0
    print(f"\n{passed}/{len(results)} binary pass | mean fractional {mean_frac:.3f}")
    return regressed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--per-domain", type=int, default=DEFAULT_PER_DOMAIN)
    ap.add_argument("--tasks", action="append", default=[], help="Task dir (repeatable fallback).")
    ap.add_argument("--agent", default="actava")
    ap.add_argument("--model", default="claude-opus-4-8")
    ap.add_argument("--trials-root", type=Path, default=Path("eval/_trials"))
    ap.add_argument("--baseline", type=Path, help="Baseline results json to diff against.")
    ap.add_argument("--out", type=Path, help="Write current results json (e.g. as next baseline).")
    args = ap.parse_args()

    tasks = discover_tasks(args.data_root, args.per_domain) or [Path(t) for t in args.tasks]
    if not tasks:
        sys.stderr.write("No tasks discovered and no --tasks provided.\n")
        return 2

    results = [run_task(t, args.trials_root / t.name, args.agent, args.model) for t in tasks]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_results(args.out, results)

    regressed = print_table(results, load_baseline(args.baseline))
    if regressed:
        sys.stderr.write("\nREGRESSION vs baseline — change REJECTED.\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
