"""LSTM-DNC MemoryManager — drop-in for FrontierMemoryManager.

Loads a baked weight blob from ``/workspace/actava-weights/lstm_controller.pt``
inside the container, or the distill host path as a dev fallback. If weights are
unavailable (file missing or torch not installed) the manager degrades to the
``FrontierMemoryManager`` it composes, so the eval harness never breaks. The
controller runs on CPU only — no MPS in container.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import anthropic

from chi_bench.experiment.agents.caseworker.interfaces import Event, MemoryManager, MemoryOp
from chi_bench.experiment.agents.caseworker.memory.delta import MemoryDelta, apply_delta
from chi_bench.experiment.agents.caseworker.memory.frontier_memory import FrontierMemoryManager
from chi_bench.experiment.agents.caseworker.memory.table_store import (
    MEMORY_TABLES,
    DictTableStore,
    MemoryRow,
    row_id,
)

logger = logging.getLogger(__name__)

_CONTAINER_WEIGHTS = Path("/workspace/actava-weights/lstm_controller.pt")
_HOST_WEIGHTS = Path(
    "distill/weights/lstm_controller.pt"
)
_EMBED_DIM = 384
_TABLE_INDEX = {t: i for i, t in enumerate(MEMORY_TABLES)}

# Mirror distill/dataset.py vocab; kept inline so the container doesn't need
# distill on sys.path. Updates must be kept in sync.
_VOCAB_CORE: tuple[str, ...] = tuple(
    sorted({
        "prior", "auth", "authorization", "coverage", "policy", "requirement",
        "criteria", "denial", "appeal", "approve", "deny", "pending", "submit",
        "fax", "p2p", "peer", "review", "medical", "necessity", "step",
        "therapy", "formulary", "tier", "noncovered", "covered",
        "diagnosis", "patient", "chart", "lab", "labs", "hba1c", "bmi",
        "imaging", "biopsy", "ekg", "mri", "ct", "scan", "results", "value",
        "negative", "positive", "documented", "missing", "evidence",
        "semaglutide", "tirzepatide", "adalimumab", "pembrolizumab", "etanercept",
        "metformin", "insulin", "biologic", "infusion", "injection", "oral",
        "intake", "triage", "handoff", "escalate", "nurse", "physician",
        "director", "agent", "simulator", "tool", "call", "result",
        "subgoal", "observation", "note", "warn", "error", "risk",
        "schedule", "deadline", "followup",
        "member", "plan", "group", "claim", "claims", "eligibility", "benefit",
        "deductible", "copay", "network", "innetwork", "outofnetwork",
        "approved", "denied", "withdrawn", "expired", "renewed", "modified",
        "case", "facts", "open", "next", "action", "actions", "complete",
        "incomplete", "blocked", "ready",
        "outreach", "barriers", "transport", "food", "housing", "literacy",
        "anxious", "depressed", "engaged", "noresponse",
        "verify", "confirm", "request", "send", "receive", "log", "update",
        "insert", "evict", "summarize", "search", "lookup", "fetch", "rate",
        "limit", "retry", "queue", "report", "summary",
    })
)
if len(_VOCAB_CORE) < 256:
    _VOCAB_CORE = _VOCAB_CORE + tuple(
        f"_pad{i:03d}" for i in range(256 - len(_VOCAB_CORE))
    )
_VOCAB = _VOCAB_CORE
_VOCAB_INDEX = {w: i for i, w in enumerate(_VOCAB)}


def _hashing_embed(text: str, dim: int = _EMBED_DIM) -> Any:
    """Deterministic embedding fallback used when sentence-transformers is absent."""
    import numpy as np

    vec = np.zeros(dim, dtype=np.float32)
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    n = float((vec * vec).sum() ** 0.5)
    if n > 0:
        vec /= n
    return vec


def _resolve_weights() -> Path | None:
    env_path = os.environ.get("CASEWORKER_LSTM_WEIGHTS")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p
    for cand in (_CONTAINER_WEIGHTS, _HOST_WEIGHTS):
        if cand.exists():
            return cand
    return None


class LSTMMemoryManager(MemoryManager):
    """LSTM-DNC memory controller. Degrades to FrontierMemoryManager on failure."""

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        store: DictTableStore | None = None,
        max_rows_per_table: int = 8,
        weights_path: str | Path | None = None,
    ) -> None:
        self._store = store or DictTableStore()
        self._max_rows = max_rows_per_table
        self._ops: list[MemoryOp] = []
        self._ingested = 0
        self._deltas: list[MemoryDelta] = []
        self._fallback: FrontierMemoryManager | None = None
        self._model: Any = None
        self._encoder: Any = None
        self._weights_path: Path | None = None

        wp = Path(weights_path) if weights_path else _resolve_weights()
        if wp is None or not wp.exists():
            logger.warning(
                "LSTMMemoryManager: weights not found at %s; degrading to FrontierMemoryManager",
                wp or "<unset>",
            )
            self._fallback = FrontierMemoryManager(client=client, store=self._store)
            return
        self._weights_path = wp
        try:
            self._load(wp)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LSTMMemoryManager: load failed (%s); degrading", exc)
            self._fallback = FrontierMemoryManager(client=client, store=self._store)

    # -- MemoryManager contract -------------------------------------------
    def ingest(self, event: Event) -> None:
        self._ingested += 1
        if self._fallback is not None:
            self._fallback.ingest(event)
            return
        delta = self._step(event)
        self._apply(delta)

    def working_set(self, query: str) -> str:
        if self._fallback is not None:
            return self._fallback.working_set(query)
        snapshot = self._store.snapshot()
        lines: list[str] = []
        for table in MEMORY_TABLES:
            rows = [r for r in snapshot.get(table, []) if not r.stale]
            if not rows:
                continue
            rows.sort(key=lambda r: (r.confidence, r.ts), reverse=True)
            rows = rows[: self._max_rows]
            lines.append(f"## {table}")
            for r in rows:
                tag_blob = f" [{','.join(r.tags)}]" if r.tags else ""
                lines.append(f"- ({r.confidence:.2f}){tag_blob} {r.value}")
        if not lines:
            return "(memory empty)"
        return "WORKING MEMORY (LSTM-controlled, 8 tables):\n" + "\n".join(lines)

    @property
    def ops(self) -> Sequence[MemoryOp]:
        if self._fallback is not None:
            return self._fallback.ops
        return tuple(self._ops)

    def state(self) -> Mapping[str, Any]:
        if self._fallback is not None:
            base = dict(self._fallback.state())
            base["mode"] = "frontier_fallback"
            return base
        return {
            "mode": "lstm",
            "weights": str(self._weights_path) if self._weights_path else "",
            "ingested": self._ingested,
            "ops": len(self._ops),
            "deltas": len(self._deltas),
            "tables": dict(self._store.tables()),
        }

    # -- internals --------------------------------------------------------
    def _load(self, wp: Path) -> None:
        import torch

        torch.set_num_threads(1)
        blob = torch.load(wp, map_location="cpu", weights_only=False)
        cfg = blob.get("config", {})
        self._model = _build_controller(cfg)
        self._model.load_state_dict(blob["model"])
        self._model.eval()
        self._encoder = _load_encoder()
        # carry hidden state across ingests so the controller is truly recurrent
        self._h = None
        self._c = None
        self._mem = None
        self._usage = None
        self._prev_read = None
        logger.info("LSTMMemoryManager: loaded %s", wp)

    def _step(self, event: Event) -> MemoryDelta:
        import torch

        text = f"{event.kind}|{event.source}|{event.content}"
        vec = self._encoder(text)
        x = torch.from_numpy(vec).float().unsqueeze(0).unsqueeze(0)  # [1,1,E]
        with torch.no_grad():
            out, state = self._model.step(
                x, self._h, self._c, self._mem, self._usage, self._prev_read
            )
        self._h, self._c, self._mem, self._usage, self._prev_read = state
        sal_per_table = out["salience_per_table"][0, 0].tolist()
        keep_per_table = out["keep_per_table"][0, 0].tolist()
        recall_logits = out["recall_logits"][0, 0]
        top_k = recall_logits.topk(min(6, recall_logits.numel())).indices.tolist()
        recall_keys = [_VOCAB[i] for i in top_k if not _VOCAB[i].startswith("_pad")]
        # Decide which tables to write to (threshold), value derives from event content.
        updates: dict[str, list[MemoryRow]] = {}
        salience_global = float(max(sal_per_table)) if sal_per_table else 0.0
        flags: list[str] = []
        for i, table in enumerate(MEMORY_TABLES):
            if sal_per_table[i] < 0.45:
                continue
            value = self._render_value(table, event)
            if not value:
                continue
            rid = row_id(table, value)
            stale = keep_per_table[i] < 0.4
            updates[table] = [
                MemoryRow(
                    id=rid,
                    value=value,
                    confidence=float(sal_per_table[i]),
                    tags=[event.kind, event.source.split(":")[0]],
                    stale=stale,
                )
            ]
            if stale:
                flags.append(f"evict:{table}")
        return MemoryDelta(
            updates=updates,
            salience=salience_global,
            recall_keys=recall_keys,
            contradiction_flags=flags,
        )

    @staticmethod
    def _render_value(table: str, ev: Event) -> str:
        body = ev.content.strip()
        if not body:
            return ""
        if table == "tool_state":
            return f"{ev.source}: {body[:300]}"
        if table == "role_handoffs":
            return body[:300]
        return body[:1000]

    def _apply(self, delta: MemoryDelta) -> None:
        self._deltas.append(delta)
        snapshot = self._store.snapshot()
        merged = apply_delta(snapshot, delta)
        for table, rows in delta.updates.items():
            existing_ids = {r.id for r in snapshot.get(table, [])}
            for row in rows:
                self._store.upsert(table, row)
                kind = "update" if row.id in existing_ids else "insert"
                if row.stale:
                    self._store.evict(table, row.id)
                    self._ops.append(MemoryOp(kind="evict", table=table, row_id=row.id))
                else:
                    self._ops.append(MemoryOp(kind=kind, table=table, row_id=row.id))
        del merged


def _build_controller(cfg: dict[str, Any]) -> Any:
    """Reconstruct the controller from a config dict baked alongside weights."""
    import torch.nn as nn
    import torch
    import torch.nn.functional as F

    embed_dim = int(cfg.get("embed_dim", _EMBED_DIM))
    hidden = int(cfg.get("hidden", 512))
    n_layers = int(cfg.get("n_layers", 2))
    n_slots = int(cfg.get("n_slots", 64))
    slot_dim = int(cfg.get("slot_dim", 128))
    vocab_size = int(cfg.get("vocab_size", len(_VOCAB)))
    n_tables = int(cfg.get("n_tables", len(MEMORY_TABLES)))

    class _Mem(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_slots = n_slots
            self.slot_dim = slot_dim

        def init_state(self, bsz: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.zeros(bsz, n_slots, slot_dim, device=dev),
                torch.zeros(bsz, n_slots, device=dev),
            )

        def address(self, mem, usage, key, beta):
            m = F.normalize(mem, dim=-1)
            k = F.normalize(key, dim=-1).unsqueeze(1)
            content = (m * k).sum(-1) * beta.view(-1, 1)
            return F.softmax(content - usage, dim=-1)

        def write(self, mem, usage, ptr, w_vec, gate):
            p = ptr.unsqueeze(-1)
            g = gate.view(-1, 1, 1)
            new_mem = mem * (1 - p * g) + p * w_vec.unsqueeze(1) * g
            new_usage = 0.99 * usage + ptr * gate.view(-1, 1)
            return new_mem, new_usage

    class _Ctrl(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden = hidden
            self.n_layers = n_layers
            self.memory = _Mem()
            self.input_proj = nn.Linear(embed_dim + slot_dim, hidden)
            self.lstm = nn.LSTM(hidden, hidden, num_layers=n_layers, batch_first=True)
            self.key = nn.Linear(hidden, slot_dim)
            self.beta = nn.Linear(hidden, 1)
            self.write_vec = nn.Linear(hidden, slot_dim)
            self.write_gate = nn.Linear(hidden, 1)
            feat = hidden + slot_dim
            self.salience_head = nn.Linear(feat, n_tables)
            self.keep_head = nn.Linear(feat, n_tables)
            self.recall_head = nn.Linear(feat, vocab_size)
            self.copy_proj = nn.Linear(feat, embed_dim)

        def step(self, x, h, c, mem, usage, prev_read):
            bsz = x.shape[0]
            dev = x.device
            if h is None:
                h = torch.zeros(self.n_layers, bsz, self.hidden, device=dev)
                c = torch.zeros(self.n_layers, bsz, self.hidden, device=dev)
            if mem is None:
                mem, usage = self.memory.init_state(bsz, dev)
            if prev_read is None:
                prev_read = torch.zeros(bsz, slot_dim, device=dev)
            inp = torch.cat([x.squeeze(1), prev_read], dim=-1)
            inp = torch.tanh(self.input_proj(inp)).unsqueeze(1)
            out, (h, c) = self.lstm(inp, (h, c))
            top = out.squeeze(1)
            beta = F.softplus(self.beta(top)).squeeze(-1) + 1.0
            ptr = self.memory.address(mem, usage, self.key(top), beta)
            read = (ptr.unsqueeze(-1) * mem).sum(1)
            gate = torch.sigmoid(self.write_gate(top))
            mem, usage = self.memory.write(mem, usage, ptr, self.write_vec(top), gate)
            feat = torch.cat([top, read], dim=-1)
            outd = {
                "salience_per_table": torch.sigmoid(self.salience_head(feat))
                .unsqueeze(1),
                "keep_per_table": torch.sigmoid(self.keep_head(feat)).unsqueeze(1),
                "recall_logits": self.recall_head(feat).unsqueeze(1),
            }
            return outd, (h, c, mem, usage, read)

    return _Ctrl()


def _load_encoder() -> Any:
    """Return a callable text -> np.ndarray[EMBED_DIM]. Hashing fallback."""
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")

        def enc(text: str) -> Any:
            v = model.encode([text])
            import numpy as np

            arr = np.asarray(v[0], dtype="float32")
            if arr.shape[0] < _EMBED_DIM:
                pad = np.zeros(_EMBED_DIM - arr.shape[0], dtype="float32")
                arr = np.concatenate([arr, pad])
            return arr[:_EMBED_DIM]

        return enc
    except Exception:
        return _hashing_embed


__all__ = ["LSTMMemoryManager"]


def _self_test() -> None:  # pragma: no cover
    mgr = LSTMMemoryManager()
    mgr.ingest(Event(kind="note", content="prior auth for patient", source="system"))
    print(json.dumps(dict(mgr.state()), default=str))
    print(mgr.working_set("?"))


if __name__ == "__main__":  # pragma: no cover
    _self_test()
