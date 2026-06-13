# polyglot

A **cross-language whole-repository migration harness**: a deterministic
**LangGraph conductor** driving two off-the-shelf coding agents (**Nemotron** via a
non-streaming tool-loop, **Claude** via the Agent SDK) over **pluggable language
adapters**, with differential-test verification, persistent memory, and
dependency-ordered parallel execution. Built for a large, real migration (a multi-day
run over thousands of files), not toy snippets.

polyglot is the code half of [exoharness](../README.md): the same thesis as
[`caseworker`](../caseworker/), in an unrelated domain. **Control, verification, and
memory live outside the model; the model is a swappable worker.**

---

## Headline results

Official **RepoTransBench** (JavaScript→Python slice), scored by the benchmark's own
`run_tests.sh`:

| Metric | This harness | Baselines |
|---|---|---|
| **Success (all tests pass)** | **60%** | RepoTransAgent/Claude-4 SOTA **32.8%**, Error-Feedback 12.4%, Translation-Only 0% |
| Target | beat 45% | — |
| Routing | Nemotron-first → Claude only on failure | RepoTransAgent: Claude every task |

**60% > 45% target > 32.8% published SOTA.** Plus a controlled cross-language proof
(python→javascript, branching/recursion/strings/cross-file deps): **100%, with the
differential gate automatically catching a subtle `str(True)`→`"True"` semantic bug.**

### Cost (cheap lane carries the load)

Most units are mechanical and clear the reliable Nemotron lane; only genuinely hard
units escalate to Claude. On controlled tasks the split measured **~60× cheaper than
Claude-only at identical correctness** (py→py: $0.005 vs $0.31; py→js repo: $0.008).
On a large repo the dominant cost is the long Nemotron tail, not the rare Claude
escalation — which is what makes a multi-day, thousands-of-unit migration economically
viable.

---

## Live demo: a real Flutter app → TypeScript

polyglot migrates a real Dart/Flutter patient app into a TypeScript monorepo, live,
with a watch dashboard in a second terminal:

```bash
# Terminal 1 — the migration run
migrate run \
  --source /path/to/thb-max-patient-app --source-lang dart \
  --target /path/to/Nucleus           --target-lang typescript \
  --in-place --dest-subdir apps/patient-app/src/migrated \
  --run-id thb-patient \
  --db  /path/to/Nucleus/.migrate/state.sqlite \
  --mem /path/to/Nucleus/.migrate/mem.sqlite

# Terminal 2 — live dashboard
migrate status --db /path/to/Nucleus/.migrate/state.sqlite --run-id thb-patient --watch
```

You watch the dependency graph build, parallel waves fire, the router send easy files
to Nemotron and hard files to Claude, the gate pass/fail each unit, and files commit.

---

## Why generic agents fail at migration (the problems we solve)

- **Context ceiling vs repo size** — a large repo never fits one context; read-as-you-go loses the global plan.
- **No dependency-order awareness** — porting a module before its deps breaks the build mid-flight.
- **Statelessness** — the same pattern ported five different ways; no canonical decisions → inconsistency.
- **No hard verification** — "looks migrated" ships hallucinated APIs because nothing gates it.
- **Cost-blindness** — a frontier model burned on trivial transforms; most work is mechanical.
- **No escalation** — guesses on ambiguity instead of flagging, so errors compound.

## Architecture decisions

### 1. LangGraph is the conductor, not a tool-caller
The orchestrator never calls a file/bash tool itself. It builds the unit queue, picks
a lane, hands a **scoped context packet** to an off-the-shelf agent, runs a
deterministic gate, updates memory, escalates. Determinism (loops, ordering, fan-out)
lives in code; only the per-unit translation is model-driven. Resumable via a SQLite
checkpointer — essential for a multi-day run that must survive crashes.

### 2. Two executor lanes behind one interface
`ExecutorLane.migrate(packet, workdir) -> Diff`. Swappable, no hand-rolled agent loop:
- **Nemotron lane** — a small **non-streaming** tool-loop (read/write/list/bash) over
  Nebius. Chosen after measuring that the *streaming* endpoint drops connections
  intermittently while non-streaming is 100% reliable. The cheap lane must be reliable
  or the cost goal collapses — so we don't stream.
- **Claude lane** — headless `claude -p --output-format json`, real token cost reported.

### 3. Difficulty router + escalation ladder + auto-fallback
A difficulty heuristic routes mechanical units to Nemotron; on real verify failure it
escalates Nemotron→Claude. Transient infra failures (no file produced) **retry for
free** — they do not count toward the escalation cap or the circuit breaker. Sustained
infra failure auto-falls-back to Claude rather than stalling. This is the cost lever.

### 4. Pluggable language adapters, file-level units
`SourceAdapter` (partition / signatures / capture) + `TargetAdapter`
(build / lint / replay / map_path). Units are **file-level** — matches how humans
migrate, avoids two units clobbering a shared target file in parallel, aligns with
repo-level test layouts. Adding a language = point at its toolchain; LSP servers
auto-download on demand.

### 5. Differential verification — the anti-slop gate
The verify gate is **deterministic and non-LLM**: build + replay + lint. For repos
without tests we **capture behavior by running the source** (input→output vectors) and
replay on the target, asserting equivalence. For the benchmark we use the provided
`run_tests.sh`. The gate cannot be talked past.

### 6. Dependency-ordered parallel waves
Independent ready units (all deps verified) run **concurrently in isolated git
worktrees**; verified files merge + commit; blocked units go to a human queue
**without stalling others**. The whole repo is never loaded; per-unit context packets
are built from the dependency graph. This is the scaling primitive a multi-day
migration needs.

### 7. Persistent memory + on-the-fly skills
SQLite-backed: a **decision registry** (canonical mappings applied everywhere for
consistency), **learnings** (error→fix exemplars fed back as few-shot), **style
profiles** (conventions discovered during exploration), and **skills distilled on the
fly** from hard/retried units and injected into future packets. The harness gets
cheaper and better as it goes.

## Smart things that earned their place

- **The differential gate caught a real cross-language bug unprompted.** Translating
  `str(True)`, the naive JS port gives `"true"`; the vectors captured from the source
  demanded `"True"`, so the cheap lane self-corrected. The same replay catches bugs a
  type checker never sees — for instance, JavaScript reorders integer-like object keys,
  so a `dict`→object port silently resequences its output:

  ```js
  // a JS object reorders numeric-like keys
  const out = {}; for (const r of recs) out[String(r.id)] = r.amount;
  return Object.entries(out);     // "4", "30", "100"  (reordered)
  // a Map preserves insertion order
  const out = new Map(); for (const r of recs) out.set(String(r.id), r.amount);
  return [...out];                // "30", "4", "100"  (preserved)
  ```

  The captured order fails the object port; the fix is a `Map`. Behavioral equivalence,
  enforced automatically, on the cheap lane.
- **Infra-failure vs quality-failure split.** Early runs tripped the breaker on
  network blips. A human wouldn't abandon a migration over a dropped connection — so
  transient failures retry free and only genuine verify failures count toward
  escalation/breaker.
- **Measured, didn't assume, the provider.** Streaming flakiness was found by hitting
  Nebius directly, not guessed — which led to the reliable non-stream lane.
- **Name preservation for differential testing.** Cross-language renames
  (snake_case→camelCase) break test calls; the harness mandates exact public-name
  preservation so behavior can be verified by name.

## Roadmap

- **More language directions** — dynamic→static (→Rust, →Java) needs those target
  toolchains wired; static→dynamic is in place.
- **Deeper LSP context** — symbol-level resolution to both lanes is the next lever.
- **Scale the run** across more repos and language pairs.

## Repository layout

```
polyglot/
├── src/migrate/
│   ├── harness.py        ← the LangGraph conductor (ingest → map → decide → wave*)
│   ├── routing.py        ← difficulty heuristic + lane router
│   ├── verify.py         ← differential gate (build + replay + lint)
│   ├── state.py          ← typed migration state
│   ├── lanes/            ← nemotron (non-stream tool-loop) + claude (Agent SDK) lanes
│   ├── adapters/         ← pluggable source/target language adapters
│   ├── memory/           ← decision registry, learnings, distilled skills
│   ├── lsp/              ← multilspy-based symbol context
│   ├── bench.py          ← RepoTransBench runner
│   └── cli.py            ← `migrate run | status | bench | skills`
└── tests/
```

Quickstart: `pip install -e .` (or `uv sync`), then `migrate --help`. Set `NEBIUS_*`
for the Nemotron lane and have the `claude` CLI authenticated for the Claude lane.
