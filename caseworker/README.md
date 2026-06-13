# caseworker

A long-horizon **clinical prior-authorization / utilization-management agent**,
evaluated on [χ-bench](https://github.com/actava-ai/chi-bench) (Actava AI's
healthcare workflow benchmark). caseworker is the healthcare half of
[exoharness](../README.md): it demonstrates the thesis that **memory, verification,
and control belong outside the model** — here, the deepest version of the idea, where
**memory is a learnable, distilled module.**

> "caseworker" is our agent. It is **not affiliated with Actava AI**, who publish the
> benchmark. The `chi-bench/` subtree is a modified copy of their Apache-2.0 repo
> (see [../NOTICE](../NOTICE)); the gated dataset is **not** included.

Result up front: caseworker reached **#3 on the χ-bench PA/UM leaderboard at 33.3%
pass@1** (3 full passes of 9), above GPT-5.5 and Opus 4.7, using the **same base
models** as every other entry — on a benchmark where the best agent in the world
scores ~28%.

---

## Architecture

A three-role loop with a swappable memory layer. The eval container is
**Anthropic-only**; the open teacher model is used strictly offline for training.

```
instruction ─▶ Planner (Opus 4.8) ──subgoal──▶ Executor (Sonnet 4.6) ──tool calls──▶ MCP tools
                   ▲                                      │
                   │  working set (next turn)             │ events
                   └────────── MemoryManager (swappable) ◀┘
                                   │
                   after each trial: Meta-loop (Opus critic) ─▶ per-domain playbooks
```

- **Planner — Claude Opus 4.8.** Reads the memory working set + the task and emits the
  single next subgoal, plus which handbook topics matter. A per-domain **playbook**
  string is injected into its system prompt, so it is steerable without code changes.
  It is **anti-loop and finalize-aware**: explicitly forbidden from repeating failed
  subgoals and required to reach the grader-observable terminal actions. *This
  discipline was the single biggest score driver in our runs.*
- **Executor — Claude Sonnet 4.6.** Acts on one subgoal through MCP tools.
- **MemoryManager (swappable)** — ingests the executor's event stream and maintains
  the working memory the planner sees next turn (see below).
- **Meta-loop** — an Opus critic reads the grader's `scorecard.json` / `verdicts.json`
  after a trial, diagnoses failures, and folds them into durable per-domain playbooks
  (ranked lessons, retrieval priors, table-schema hints). Idempotent and file-based.
  *Scaffolded; not yet steering live runs across trials.*

Pinned models live in `chi-bench/src/chi_bench/experiment/agents/caseworker/interfaces.py`.
The agent is registered as `caseworker` in `.../agents/registry.py`; the in-container
entrypoint is `.../agents/caseworker_runner.py`.

## Memory: explicit, typed, and swappable

Instead of a growing transcript, working memory is **8 typed tables**:

`case_facts` · `policy_requirements` · `evidence_collected` · `evidence_missing` ·
`tool_state` · `role_handoffs` · `open_risks` · `next_actions`

Each event yields a **`MemoryDelta`** — which tables to update, a salience (0–1),
recall keys, and contradiction flags; rows carry confidence and a `stale` flag. One
`MemoryManager` contract (`.../caseworker/interfaces.py`) has **three implementations**
so the contribution of memory is measurable:

1. **Heuristic** (`memory/` keyword routing) — the cheap floor.
2. **Frontier** (`memory/frontier_memory.py`, Claude Haiku 4.5) — a small model writes
   the `MemoryDelta` per flush. The strong baseline.
3. **LSTM-DNC controller** (`memory/lstm_memory.py`) — a learned drop-in replacement
   that degrades gracefully back to the frontier baseline if weights/torch are absent.

Backend is chosen at runtime via `CASEWORKER_MEMORY_MODE` (`frontier` | `lstm`).

## The LSTM-DNC memory controller + distillation

Deciding what to remember/recall at each step is a sequence problem over a stream of
events — a natural fit for a recurrent net, and O(1) per event instead of re-reading
the whole transcript. The controller (`distill/train_lstm.py`):

- 384-d sentence embedding per event → **LSTM** (hidden 512–1024, 2–3 layers) + a
  **differentiable external memory matrix** (content + usage addressing, write gating,
  usage decay).
- **Four heads/step:** per-table salience (8), per-table keep/evict (8), recall-vocab
  logits, pointer/copy attention over the event window.
- **Distilled** from a 120B **Nemotron** teacher (`distill/teacher.py`, Nebius Token
  Factory) that emits a schema-valid `MemoryDelta` per event; the student imitates it
  (imitation loss + a reward-weighted nudge). Flywheel: trace → teacher labels → train
  student → student runs inline, cheaply.

**Offline:** student imitates the teacher at **96–100%** on held-out data and beats
the heuristic baseline **~2×** on table accuracy (`eval/lstm_ab_report.json`).

Pipeline lives in `distill/` (`synthesize.py`, `gen_teacher_data.py`, `teacher.py`,
`dataset.py`, `train_lstm.py`); the offline A/B is in `eval/`.

## Results

χ-bench prior-auth / UM, pass@1 (full task correct):

| Rank | Agent | PA/UM pass@1 |
|---|---|---|
| 1 | Claude Opus 4.6 | 41.3 |
| 2 | Claude Sonnet 4.6 | 34.7 |
| **3** | **caseworker (ours)** | **33.3** |
| 4 | GPT-5.5 | 32.0 |
| 5 | Gemini 3 Flash | 18.7 |
| 6 | Claude Opus 4.7 | 17.3 |

- **3 full 1.0 passes**; fractional reward **0.85–0.91** across PA/UM.
- **Same base models** as the rest of the board. The lift is from externalized memory
  + the anti-loop, finalize-aware planner — not a bigger model, and (importantly) not
  the LSTM.

## What is novel vs not

**Novel:** the typed-table + `MemoryDelta` working memory; the DNC-style LSTM memory
controller; sequence-level Nemotron→LSTM distillation of a memory policy; the
anti-loop, finalize-aware planner discipline.

**Not novel (and we don't claim it):** Opus-planner / Sonnet-executor is a standard
pattern; the frontier-memory baseline is a sensible reference, not an invention; the
manual MCP tool-use loop is conventional.

## Honest limitations

- **The LSTM does not yet beat the frontier (Haiku) memory baseline on the live
  benchmark.** It was distilled on short synthetic events; real events are 50-KB
  policy documents (distribution shift), and it has no abstain action, so under
  novelty it commits and can corrupt the working set. Fix = retrain on real traces +
  confidence-gated fallback. This is **compute/data-bound, not idea-bound**; offline
  the mechanism is proven.
- **The meta-loop is scaffolded**, not yet steering live runs.
- **The handbook retrieval interface exists but is unused** — the real
  Managed-Care Operations Handbook is gated; we inject a stub + handbook-as-system-prompt.

## Running

caseworker runs on top of the vendored, Apache-licensed chi-bench, which needs the
**gated** χ-bench dataset, Docker, and API keys — none redistributed here. See
[chi-bench/README.md](chi-bench/README.md) for benchmark setup, then register and run
the `caseworker` agent. The container is Anthropic-only; Nebius/Nemotron is used only
for **offline** distillation in `distill/` (never imported in-container).

Key env vars: `CASEWORKER_MEMORY_MODE` (`frontier`|`lstm`), `CASEWORKER_MAX_TURNS`,
`CASEWORKER_PLANNER_EFFORT`, `CASEWORKER_EXECUTOR_EFFORT`, `CASEWORKER_PLAYBOOK`.
LSTM weights are not committed (`*.pt` gitignored); point `CASEWORKER_LSTM_WEIGHTS`
at a trained checkpoint or train one via `distill/train_lstm.py`.
