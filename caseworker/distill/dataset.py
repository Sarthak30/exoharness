"""Event windows -> embedding sequences + MemoryDelta targets.

Loads paired (events, deltas) JSONL produced by distill/synthesize.py (or, when
real chi-bench traces exist, the post-processed teacher labels emitted by
distill/gen_teacher_data.py). Embeds events with sentence-transformers
all-MiniLM-L6-v2 (dim 384), with a deterministic hashing fallback so the dataset
loads on machines without the model cached.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

EMBED_DIM = 384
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
TABLE_INDEX = {t: i for i, t in enumerate(MEMORY_TABLES)}
N_TABLES = len(MEMORY_TABLES)

# A compact, deterministic vocab for the recall-key head + copy pointer.
HEALTHCARE_VOCAB: tuple[str, ...] = tuple(
    sorted(
        {
            # core PA / UM
            "prior", "auth", "authorization", "coverage", "policy", "requirement",
            "criteria", "denial", "appeal", "approve", "deny", "pending", "submit",
            "fax", "p2p", "peer", "review", "medical", "necessity", "step",
            "therapy", "formulary", "tier", "noncovered", "covered",
            # clinical
            "diagnosis", "patient", "chart", "lab", "labs", "hba1c", "bmi",
            "imaging", "biopsy", "ekg", "mri", "ct", "scan", "results", "value",
            "negative", "positive", "documented", "missing", "evidence",
            # drugs / classes
            "semaglutide", "tirzepatide", "adalimumab", "pembrolizumab", "etanercept",
            "metformin", "insulin", "biologic", "infusion", "injection", "oral",
            # workflow
            "intake", "triage", "handoff", "escalate", "nurse", "physician",
            "director", "agent", "simulator", "tool", "call", "result",
            "subgoal", "observation", "note", "warn", "error", "risk",
            "schedule", "deadline", "followup", "pending",
            # eligibility
            "member", "plan", "group", "claim", "claims", "eligibility", "benefit",
            "deductible", "copay", "network", "innetwork", "outofnetwork",
            # outcomes
            "approved", "denied", "withdrawn", "expired", "renewed", "modified",
            # operational
            "case", "facts", "open", "next", "action", "actions", "complete",
            "incomplete", "blocked", "ready",
            # care management
            "outreach", "barriers", "transport", "food", "housing", "literacy",
            "anxious", "depressed", "engaged", "noresponse",
            # misc verbs
            "verify", "confirm", "request", "send", "receive", "log", "update",
            "insert", "evict", "summarize", "search", "lookup", "fetch", "rate",
            "limit", "retry", "queue", "report", "summary",
        }
    )
)
# Pad to >= 256 deterministically so token logits are stable.
if len(HEALTHCARE_VOCAB) < 256:
    pad = tuple(f"_pad{i:03d}" for i in range(256 - len(HEALTHCARE_VOCAB)))
    HEALTHCARE_VOCAB = HEALTHCARE_VOCAB + pad
VOCAB_INDEX = {w: i for i, w in enumerate(HEALTHCARE_VOCAB)}
VOCAB_SIZE = len(HEALTHCARE_VOCAB)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _HashingEncoder:
    """Deterministic fallback when sentence-transformers isn't available."""

    dim = EMBED_DIM

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class EventEncoder:
    """Wraps all-MiniLM-L6-v2 with a hashing fallback."""

    def __init__(self, use_st: bool = True) -> None:
        self._model: Any = None
        if use_st:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception:
                self._model = None
        if self._model is None:
            self._model = _HashingEncoder()

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts) if texts else np.zeros((0, EMBED_DIM), dtype=np.float32)
        if isinstance(vecs, list):
            vecs = np.asarray(vecs, dtype=np.float32)
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.shape[-1] != EMBED_DIM:
            # Re-shape via mean-pool / truncate to keep downstream shape stable.
            if vecs.shape[-1] > EMBED_DIM:
                vecs = vecs[:, :EMBED_DIM]
            else:
                pad = np.zeros((vecs.shape[0], EMBED_DIM - vecs.shape[-1]), dtype=np.float32)
                vecs = np.concatenate([vecs, pad], axis=1)
        return vecs


def _event_text(ev: dict[str, Any]) -> str:
    return f"{ev.get('kind','')}|{ev.get('source','')}|{ev.get('content','')}"


def tokenize_recall_keys(keys: Iterable[str]) -> list[int]:
    out: list[int] = []
    for k in keys:
        for tok in str(k).lower().split():
            if tok in VOCAB_INDEX:
                out.append(VOCAB_INDEX[tok])
    return out


def delta_targets(delta: dict[str, Any]) -> dict[str, Any]:
    """Turn one MemoryDelta JSON into compact per-step training targets."""
    updates = delta.get("updates", {}) or {}
    table_mask = np.zeros(N_TABLES, dtype=np.float32)
    for t in updates:
        if t in TABLE_INDEX:
            table_mask[TABLE_INDEX[t]] = 1.0
    # keep/evict per (table, row) — collapse into one keep prob per table.
    keep_per_table = np.zeros(N_TABLES, dtype=np.float32)
    for t, rows in updates.items():
        if t not in TABLE_INDEX or not rows:
            continue
        kept = sum(0 if r.get("stale") else 1 for r in rows)
        keep_per_table[TABLE_INDEX[t]] = kept / max(1, len(rows))
    sal = float(delta.get("salience", 0.0))
    recall_tokens = tokenize_recall_keys(delta.get("recall_keys", []) or [])
    return {
        "table_mask": table_mask,
        "keep_per_table": keep_per_table,
        "salience": sal,
        "recall_tokens": recall_tokens,
    }


def reward_weight(fractional_reward: float, floor: float = 0.1) -> float:
    return floor + (1.0 - floor) * max(0.0, min(1.0, fractional_reward))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pair_traces_deltas(
    traces_path: str | Path, deltas_path: str | Path
) -> list[dict[str, Any]]:
    """Join events and deltas by task_id; both files are jsonl from synthesize.py."""
    traces = {r["task_id"]: r for r in _load_jsonl(Path(traces_path))}
    deltas = {r["task_id"]: r for r in _load_jsonl(Path(deltas_path))}
    out: list[dict[str, Any]] = []
    for tid, trace in traces.items():
        d = deltas.get(tid)
        if not d:
            continue
        evs = list(trace.get("events", []))
        ds = list(d.get("deltas", []))
        n = min(len(evs), len(ds))
        if n == 0:
            continue
        out.append({
            "task_id": tid,
            "reward": float(trace.get("reward", d.get("reward", 1.0))),
            "events": evs[:n],
            "deltas": ds[:n],
        })
    return out


class MemoryDeltaDataset(Dataset):
    """Yields (event_embedding_seq, prior_state_vec, delta_targets, reward_weight)."""

    def __init__(
        self,
        traces_path: str | Path,
        deltas_path: str | Path,
        encoder: EventEncoder | None = None,
        state_dim: int = 64,
    ) -> None:
        self.rows = pair_traces_deltas(traces_path, deltas_path)
        self.encoder = encoder or EventEncoder()
        self.state_dim = state_dim
        self._cache: list[np.ndarray] = []
        for r in self.rows:
            texts = [_event_text(e) for e in r["events"]]
            self._cache.append(self.encoder.encode(texts))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        x = self._cache[idx]
        targets = [delta_targets(d) for d in row["deltas"]]
        table_masks = np.stack([t["table_mask"] for t in targets])
        keep = np.stack([t["keep_per_table"] for t in targets])
        sal = np.array([t["salience"] for t in targets], dtype=np.float32)
        prior_state = np.zeros(self.state_dim, dtype=np.float32)
        return {
            "events": torch.from_numpy(x.astype(np.float32)),
            "prior_state": torch.from_numpy(prior_state),
            "table_mask": torch.from_numpy(table_masks),
            "keep": torch.from_numpy(keep),
            "salience": torch.from_numpy(sal),
            "recall_tokens": [t["recall_tokens"] for t in targets],
            "weight": torch.tensor(reward_weight(float(row["reward"])), dtype=torch.float32),
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [b["events"].shape[0] for b in batch]
    t_max = max(lengths)
    e = batch[0]["events"].shape[1]
    bsz = len(batch)
    events = torch.zeros(bsz, t_max, e)
    table_mask = torch.zeros(bsz, t_max, N_TABLES)
    keep = torch.zeros(bsz, t_max, N_TABLES)
    sal = torch.zeros(bsz, t_max)
    mask = torch.zeros(bsz, t_max)
    weight = torch.zeros(bsz)
    prior_state = torch.stack([b["prior_state"] for b in batch])
    recall_tokens: list[list[list[int]]] = []
    for i, b in enumerate(batch):
        t = lengths[i]
        events[i, :t] = b["events"]
        table_mask[i, :t] = b["table_mask"]
        keep[i, :t] = b["keep"]
        sal[i, :t] = b["salience"]
        mask[i, :t] = 1.0
        weight[i] = b["weight"]
        padded = b["recall_tokens"] + [[]] * (t_max - t)
        recall_tokens.append(padded)
    return {
        "events": events,
        "prior_state": prior_state,
        "table_mask": table_mask,
        "keep": keep,
        "salience": sal,
        "mask": mask,
        "weight": weight,
        "recall_tokens": recall_tokens,
    }
