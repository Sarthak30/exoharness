# eval — per-step acceptance gate

`run_subset.py` runs a fixed 3-5 task subset per domain through the `actava` agent and diffs binary + fractional reward against a saved baseline; non-zero exit = regression (reject the change).

## Usage

```bash
# Establish a baseline (run once on known-good tree)
uv run python eval/run_subset.py --out eval/baseline.json

# Per-step gate: run subset and compare against the baseline (exit 1 on regression)
uv run python eval/run_subset.py --baseline eval/baseline.json

# Explicit task list when data/*/tasks/ is absent
uv run python eval/run_subset.py --tasks <task-dir> --tasks <task-dir> --baseline eval/baseline.json
```

Defaults: `--agent actava --model claude-opus-4-8 --per-domain 4`, discovering tasks under `chi-bench/data/*/tasks/`.
