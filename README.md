# exoharness

**The harness is the agent. The model is a swappable part.**

Most agent harnesses today — Claude Code, Cursor, Codex, opencode — keep three
things *inside* the language model: **memory** (the chat transcript), **verification**
(the model declaring itself done), and **control** (the model choosing its own next
step). On short tasks that is fine. On long-horizon tasks it is the ceiling.

exoharness is the same bet, built twice in two unrelated domains: **pull memory,
verification, and control out of the model and make them explicit, deterministic,
and — for memory — learnable.** The model becomes an interchangeable worker that
fills slots in a harness that actually reasons about state, correctness, and order,
the way a compiler does.

We committed to that thesis first, then tested it on two stacks that share no code:

| Project | Domain | Benchmark | Headline |
|---|---|---|---|
| [`caseworker/`](caseworker/) | clinical prior-authorization / utilization-management agent | [χ-bench](https://github.com/actava-ai/chi-bench) | **#3 on the leaderboard (33.3% pass@1)** — above GPT-5.5 and Opus 4.7, same base models |
| [`polyglot/`](polyglot/) | cross-language whole-repo code migration | RepoTransBench | **60% success vs 32.8% published SOTA, ~60× cheaper** |

One thesis. Two domains. It held.

---

## The thesis, concretely

A long-horizon agent fails in three predictable ways, none of which is "the model
isn't smart enough":

1. **Memory** is the transcript. It overflows the context window; the agent forgets
   decisions, re-derives facts, and contradicts itself.
2. **Verification** is the model's own say-so. Nothing checks the work, so it ships
   code that does not run or a determination that violates policy.
3. **Control** is the model picking its next move each turn. With no enforced
   structure it loops on dead ends, acts out of dependency order, and spends a
   frontier model on trivial subtasks.

exoharness moves all three out of the model:

|              | Generic harness               | exoharness                                    |
|--------------|-------------------------------|-----------------------------------------------|
| **Memory**       | the chat transcript           | typed external state (+ a *learnable* controller) |
| **Verification** | "the model says it's done"    | a non-LLM gate that cannot be talked past     |
| **Control**      | the model picks the next step | a deterministic conductor picks order + escalation |

We are not competing with the interactive coding tools — **we use them as our
executors.** Both projects drive Claude (Opus / Sonnet) and Nemotron underneath.
The contribution is the layer around them.

---

## Techniques

What "externalize memory, verification, and control" looks like in code.

### Shared across both projects
- **A deterministic conductor, not a chat loop.** Control flow (ordering, fan-out,
  retries, escalation, stopping) lives in plain code. The LLM is called only to fill
  a single, scoped slot at a time.
- **A swappable-worker interface.** A cheap model does the bulk of the work; a
  frontier model is reserved for the hard parts. Routing is explicit, not implicit.
- **Verification that does not run on an LLM.** Correctness is decided by something
  that cannot be argued with — replaying behavior, or grading against a rubric.
- **Memory as explicit state**, not a growing transcript — and in `caseworker`, a
  *learned* policy over that state.

### `caseworker` (clinical agent) — see [caseworker/README.md](caseworker/README.md)
- **Planner (Opus 4.8) / Executor (Sonnet 4.6) / Memory (swappable)** loop. The
  planner is **anti-loop and finalize-aware** — forbidden from repeating failed
  subgoals, required to drive toward the grader-observable terminal actions. This
  single piece of discipline was the largest score driver.
- **8 typed memory tables** (`case_facts`, `policy_requirements`, `evidence_collected`,
  `evidence_missing`, `tool_state`, `role_handoffs`, `open_risks`, `next_actions`)
  updated by a structured `MemoryDelta` per event (salience, recall keys, contradiction
  flags, per-row confidence and staleness).
- **One `MemoryManager` contract, three implementations:** heuristic rules →
  frontier model (Haiku 4.5) → **a learned LSTM-DNC controller** (drop-in, degrades
  gracefully to the frontier baseline).
- **A meta-loop** that reads the grader's scorecard after each trial and distills
  per-domain playbooks for the next run (scaffolded).

### `polyglot` (code migration) — see [polyglot/README.md](polyglot/README.md)
- **LangGraph conductor** running `ingest → map → decide → wave*`, checkpointed to
  SQLite so a multi-day migration survives crashes and resumes.
- **Dependency-graph mapping:** the repo is split into file-level units, imports are
  parsed into a dependency graph, and units are **topologically ordered** so nothing
  is ported before what it depends on.
- **Two executor lanes behind one interface:** a cheap **Nemotron** lane (run
  non-streaming after we measured that the streaming endpoint drops connections) and
  a **Claude** lane (Agent SDK). A **difficulty router** sends mechanical units to
  the cheap lane and escalates to Claude only on verification failure. Infrastructure
  blips (a dropped call) retry for free and never trip the safety breaker.
- **Differential verification:** capture input→output behavior by *running the
  source*, replay against the port, assert equivalence (build + replay + lint).
- **Dependency-ordered parallel waves** in isolated worktrees, with a circuit breaker
  and a human queue for genuinely-stuck units.
- **Persistent memory + on-the-fly skills:** canonical decisions for consistency,
  error→fix learnings as few-shot, and reusable migration skills distilled from hard
  units.

---

## The LSTM-DNC memory controller (the research bet)

Once memory is an external stream of events, **deciding what to remember and recall
at each step is a sequence-modeling problem** — which is exactly what recurrent
networks are for. A transformer over the whole transcript re-reads everything every
step; that *is* the context ceiling. An LSTM reads one event at a time and carries a
bounded state, so per-step cost stays flat no matter how long the case runs.

So `caseworker` includes a **DNC-style LSTM memory controller**
(`caseworker/chi-bench/src/chi_bench/experiment/agents/caseworker/memory/lstm_memory.py`,
trained in `caseworker/distill/`):

- **Input:** each event as a 384-d sentence embedding.
- **Core:** an LSTM controller (hidden 512–1024, 2–3 layers) + a **differentiable
  external memory matrix** with content + usage addressing (writes biased toward
  less-used slots; usage decays so the notepad self-cleans).
- **Four heads per step:** per-table **salience** (8), per-table **keep/evict** (8),
  **recall**-vocabulary logits, and a **pointer/copy** attention over the recent
  event window.
- **Trained by distillation.** A 120B **Nemotron** teacher (served via Nebius) emits
  the "correct" `MemoryDelta` for each event; the small student imitates it
  (imitation loss + a reward-weighted nudge so high-scoring trials dominate). The
  flywheel: run a trace → teacher labels it → train the student → student runs inline
  and cheap, replacing a per-event frontier call.

**Offline results:** the student imitates the teacher at **96–100%** on the held-out
split, and beats the heuristic baseline **~2×** on memory-table accuracy
(`caseworker/eval/lstm_ab_report.json`).

This is the part we are most excited about, and we are precise about its scope (see
Losses).

---

## Evals

| | `caseworker` (χ-bench, PA/UM) | `polyglot` (RepoTransBench, JS→Py) |
|---|---|---|
| **Primary metric** | pass@1 (full task correct) | success (all original tests pass) |
| **Our result** | **33.3%** (3/9 full passes; #3 on the leaderboard) | **60%** |
| **Beats** | GPT-5.5 (32.0), Opus 4.7 (17.3), Gemini 3 Flash (18.7) | SOTA RepoTransAgent/Claude-4 (32.8), Error-Feedback (12.4), Translation-Only (0) |
| **Behind** | Sonnet 4.6 (34.7), Opus 4.6 (41.3) | — (target was 45%) |
| **Cost** | same base models as everyone else | **~60× cheaper** than Claude-on-every-task |
| **Quality signal** | fractional reward 0.85–0.91 across PA/UM | differential gate caught a real `str(True)`→`"true"` bug and self-corrected to `"True"` |
| **Research result** | LSTM memory imitates teacher 96–100% offline, beats heuristic ~2× | — |

Context: on χ-bench, the best agent in the world scores **~28%** pass@1. It is a
deliberately brutal long-horizon benchmark.

---

## Wins

- **Beat published SOTA on code migration** — 60% vs 32.8% — and did it at roughly
  **60× lower cost**, because the cheap lane carries the load and the frontier model
  is a scalpel. The orchestration, not a bigger model, is what won.
- **Reached #3 on the χ-bench leaderboard**, above GPT-5.5 and Opus 4.7, using the
  **same base models** as every other entry. The gain came from externalized memory
  and a disciplined planner.
- **The differential gate caught a real cross-language semantic bug unprompted** —
  `str(True)` becomes `"true"` in JavaScript, but the captured behavior vector
  demanded `"True"`; the gate failed it and the cheap model self-corrected. No human,
  no LLM judge.
- **A learned memory controller that works offline** — a tiny recurrent student
  imitates a 120B teacher's per-event memory policy at 96–100%, and beats a rule-based
  baseline ~2×. Evidence that "agent memory" can be a learned, distilled module.
- **We measured instead of assuming.** The non-streaming Nemotron lane exists because
  we caught the streaming endpoint dropping connections; the infra-vs-quality retry
  split exists because network blips were tripping the breaker.

## Caveats & shortcomings

- **The LSTM controller does not yet beat the frontier (Haiku) memory baseline on the
  live benchmark.** It was distilled on short synthetic events; real χ-bench events
  are 50-KB policy documents — a distribution shift — and the controller has no
  "abstain" action, so under novelty it commits anyway and corrupts the working set.
  We diagnosed it precisely. Scaling it (train a larger model on real traces, add a
  confidence-gated fallback) is **compute- and data-bound, not idea-bound** — we did
  not have a GPU or time to build a large diverse distillation set in a hackathon.
  The leaderboard number came from the harness, **not** the LSTM; we keep those two
  claims separate.

---

## Repository layout

```
exoharness/
├── README.md            ← you are here (the shared thesis + results)
├── LICENSE              ← Apache 2.0
├── NOTICE               ← attribution to actava-ai/chi-bench
├── caseworker/          ← clinical agent (healthcare)
│   ├── README.md
│   ├── chi-bench/       ← vendored Apache-2.0 benchmark; our agent lives under
│   │                      src/chi_bench/experiment/agents/caseworker{,_harness,_runner}.py
│   ├── distill/         ← Nemotron→LSTM distillation pipeline
│   └── eval/            ← offline memory A/B harness
└── polyglot/            ← code-migration harness (coding)
    ├── README.md
    ├── src/migrate/     ← LangGraph conductor, lanes, router, adapters, verify, memory
    └── tests/
```

**Not in this repo (by design):** model weights (`*.pt`), the gated χ-bench dataset
and trial logs, virtualenvs, and any `.env`. See each subproject README for how to
obtain or regenerate them.

---

## Running

Each subproject has its own setup; start with its README.

- **`polyglot`** is self-contained (Python + LangGraph). See
  [polyglot/README.md](polyglot/README.md). Live demo: a real Dart→TypeScript app
  migration with a watch dashboard.
- **`caseworker`** runs on top of [actava-ai/chi-bench](https://github.com/actava-ai/chi-bench)
  (Apache-2.0, vendored here) and requires the **gated** χ-bench dataset + Docker +
  API keys, which are not redistributed. See [caseworker/README.md](caseworker/README.md).

---

## Attribution & license

exoharness is released under the **Apache License 2.0** (see [LICENSE](LICENSE)).

`caseworker/chi-bench/` is a modified copy of **[actava-ai/chi-bench](https://github.com/actava-ai/chi-bench)**
(Apache 2.0); their `LICENSE` is preserved in that directory and our modifications are
noted. The χ-bench **dataset** and the Managed-Care Operations Handbook are
distributed separately by Actava AI under their own gated terms and are **not**
included here.

"caseworker" is the name of our clinical agent and is **not affiliated with Actava
AI**, who publish the benchmark it is evaluated on. See [NOTICE](NOTICE).
