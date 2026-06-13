"""DNC-style LSTM controller for actava memory.

Inputs: per-event sentence embeddings (dim 384). Outputs per step:
  - per-table salience logits (8)
  - per-table keep/evict probs (8)
  - recall-key vocab logits (VOCAB_SIZE)
  - pointer/copy distribution over the input event window (T positions)

Trains by imitating teacher/synthetic MemoryDelta labels, reward-weighted, plus a
reward-weighted policy-gradient signal on the salience scalar so high-reward
trials dominate. Smoke mode trains 3 epochs on the synthetic split, saves
weights, then re-loads + runs forward to confirm round-tripping.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (
    EMBED_DIM,
    N_TABLES,
    VOCAB_SIZE,
    MemoryDeltaDataset,
    collate,
    pick_device,
)

ROOT = Path(__file__).resolve().parent
WEIGHTS_PATH = ROOT / "weights" / "lstm_controller.pt"
SYNTH_TRACES = ROOT / "synth_traces" / "synth.jsonl"
SYNTH_DELTAS = ROOT / "synth_deltas" / "synth.jsonl"


class ExternalMemory(nn.Module):
    """Differentiable memory matrix with content + usage addressing."""

    def __init__(self, n_slots: int = 64, slot_dim: int = 128) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.slot_dim = slot_dim

    def init_state(self, bsz: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        mem = torch.zeros(bsz, self.n_slots, self.slot_dim, device=device)
        usage = torch.zeros(bsz, self.n_slots, device=device)
        return mem, usage

    def address(
        self, mem: torch.Tensor, usage: torch.Tensor, key: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        m = F.normalize(mem, dim=-1)
        k = F.normalize(key, dim=-1).unsqueeze(1)
        content = (m * k).sum(-1) * beta.view(-1, 1)
        # bias addressing toward less-used slots for writes
        return F.softmax(content - usage, dim=-1)

    def write(
        self,
        mem: torch.Tensor,
        usage: torch.Tensor,
        ptr: torch.Tensor,
        w_vec: torch.Tensor,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = ptr.unsqueeze(-1)
        g = gate.view(-1, 1, 1)
        new_mem = mem * (1 - p * g) + p * w_vec.unsqueeze(1) * g
        new_usage = 0.99 * usage + ptr * gate.view(-1, 1)
        return new_mem, new_usage


class LSTMMemoryController(nn.Module):
    """LSTM controller (hidden=512, 2 layers) + DNC memory + 4 output heads."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden: int = 512,
        n_layers: int = 2,
        n_slots: int = 64,
        slot_dim: int = 128,
        vocab_size: int = VOCAB_SIZE,
        n_tables: int = N_TABLES,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.memory = ExternalMemory(n_slots, slot_dim)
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

    def forward(
        self,
        events: torch.Tensor,
        prior_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, t, _ = events.shape
        dev = events.device
        h = torch.zeros(self.n_layers, bsz, self.hidden, device=dev)
        c = torch.zeros(self.n_layers, bsz, self.hidden, device=dev)
        if prior_state is not None and prior_state.numel() > 0:
            seed = prior_state.mean(dim=-1, keepdim=True).expand(bsz, self.hidden)
            h[0] = seed
        mem, usage = self.memory.init_state(bsz, dev)
        sal, keep, recall, copy_attn, ptr_out = [], [], [], [], []
        read = torch.zeros(bsz, self.memory.slot_dim, device=dev)
        for step in range(t):
            x = torch.cat([events[:, step], read], dim=-1)
            x = torch.tanh(self.input_proj(x)).unsqueeze(1)
            out, (h, c) = self.lstm(x, (h, c))
            top = out.squeeze(1)
            beta = F.softplus(self.beta(top)).squeeze(-1) + 1.0
            ptr = self.memory.address(mem, usage, self.key(top), beta)
            read = (ptr.unsqueeze(-1) * mem).sum(1)
            gate = torch.sigmoid(self.write_gate(top))
            mem, usage = self.memory.write(mem, usage, ptr, self.write_vec(top), gate)
            feat = torch.cat([top, read], dim=-1)
            sal.append(torch.sigmoid(self.salience_head(feat)))
            keep.append(torch.sigmoid(self.keep_head(feat)))
            recall.append(self.recall_head(feat))
            copy_q = self.copy_proj(feat)
            # pointer/copy attention over the *input* event embeddings
            scores = torch.einsum("bd,btd->bt", copy_q, events)
            copy_attn.append(F.softmax(scores, dim=-1))
            ptr_out.append(ptr)
        return {
            "salience_per_table": torch.stack(sal, 1),  # [B,T,N_TABLES]
            "keep_per_table": torch.stack(keep, 1),  # [B,T,N_TABLES]
            "recall_logits": torch.stack(recall, 1),  # [B,T,VOCAB]
            "copy_attn": torch.stack(copy_attn, 1),  # [B,T,T]
            "slot_pointer": torch.stack(ptr_out, 1),  # [B,T,N_SLOTS]
        }


def compute_loss(out: dict[str, torch.Tensor], batch: dict) -> torch.Tensor:
    mask = batch["mask"]
    w = batch["weight"].view(-1, 1)
    # 1. per-table salience BCE against the table-presence mask (multi-label)
    sal_target = batch["table_mask"]
    sal_loss = F.binary_cross_entropy(
        out["salience_per_table"], sal_target, reduction="none"
    ).mean(-1)
    # 2. keep/evict MSE per table
    keep_loss = ((out["keep_per_table"] - batch["keep"]) ** 2).mean(-1)
    # 3. recall vocab multi-label BCE from the batch's recall_tokens
    bsz, t_max, vocab = out["recall_logits"].shape
    recall_target = torch.zeros(bsz, t_max, vocab, device=out["recall_logits"].device)
    for bi, per_step in enumerate(batch["recall_tokens"]):
        for ti, toks in enumerate(per_step):
            for tok in toks:
                if 0 <= tok < vocab:
                    recall_target[bi, ti, tok] = 1.0
    recall_loss = F.binary_cross_entropy_with_logits(
        out["recall_logits"], recall_target, reduction="none"
    ).mean(-1)
    # 4. policy-gradient nudge: scale mean salience by reward weight (encourages
    #    the controller to allocate more salience on high-reward trials).
    mean_sal = out["salience_per_table"].mean(-1)
    pg_loss = -(mean_sal * batch["salience"].clamp(0, 1)) * w
    per_step = (sal_loss + keep_loss + recall_loss + pg_loss) * mask * w
    return per_step.sum() / mask.sum().clamp_min(1.0)


def _build_loader(traces: Path, deltas: Path, batch: int) -> DataLoader:
    ds = MemoryDeltaDataset(traces, deltas)
    if len(ds) == 0:
        raise SystemExit(f"no labeled windows in {traces} / {deltas}")
    return DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=collate)


def train(args: argparse.Namespace) -> dict[str, float | str]:
    device = pick_device()
    dl = _build_loader(Path(args.traces), Path(args.deltas), args.batch)
    hidden = getattr(args, "hidden", 1024)
    n_layers = getattr(args, "n_layers", 3)
    n_slots = getattr(args, "n_slots", 128)
    slot_dim = getattr(args, "slot_dim", 256)
    model = LSTMMemoryController(
        hidden=hidden, n_layers=n_layers, n_slots=n_slots, slot_dim=slot_dim
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    last_loss = float("nan")
    for epoch in range(args.epochs):
        total = 0.0
        for batch in dl:
            batch_dev = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            out = model(batch_dev["events"], batch_dev["prior_state"])
            loss = compute_loss(out, batch_dev)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
        last_loss = total / max(1, len(dl))
        print(f"epoch {epoch + 1}/{args.epochs} loss={last_loss:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "embed_dim": EMBED_DIM,
                "hidden": hidden,
                "n_layers": n_layers,
                "n_slots": n_slots,
                "slot_dim": slot_dim,
                "vocab_size": VOCAB_SIZE,
                "n_tables": N_TABLES,
            },
        },
        out_path,
    )
    print(f"saved weights -> {out_path}")
    return {"final_loss": last_loss, "weights": str(out_path)}


def smoke() -> dict[str, float | str]:
    """Train 3 epochs on synthetic data, then re-load + run a forward pass."""
    if not SYNTH_TRACES.exists() or not SYNTH_DELTAS.exists():
        from synthesize import write_split

        write_split()
    args = argparse.Namespace(
        traces=str(SYNTH_TRACES),
        deltas=str(SYNTH_DELTAS),
        out=str(WEIGHTS_PATH),
        epochs=3,
        batch=4,
        lr=1e-3,
    )
    result = train(args)
    # Verify round-trip.
    blob = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
    model = LSTMMemoryController()
    model.load_state_dict(blob["model"])
    model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 5, EMBED_DIM)
        out = model(x)
    print(
        "smoke forward ok:",
        {k: tuple(v.shape) for k, v in out.items()},
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LSTM-DNC memory controller.")
    ap.add_argument("--traces", default=str(SYNTH_TRACES))
    ap.add_argument("--deltas", default=str(SYNTH_DELTAS))
    ap.add_argument("--out", default=str(WEIGHTS_PATH))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=3)
    ap.add_argument("--n-slots", dest="n_slots", type=int, default=128)
    ap.add_argument("--slot-dim", dest="slot_dim", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    train(args)


if __name__ == "__main__":
    main()
