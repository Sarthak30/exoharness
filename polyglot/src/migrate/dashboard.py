from __future__ import annotations

import contextlib
import io
import time

from langgraph.checkpoint.sqlite import SqliteSaver
from rich.align import Align
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from migrate.config import settings
from migrate.state import UnitStatus

_COLOR = {UnitStatus.VERIFIED: "green", UnitStatus.BLOCKED: "red",
          UnitStatus.IN_PROGRESS: "yellow", UnitStatus.READY: "cyan",
          UnitStatus.PENDING: "dim"}
_ICON = {UnitStatus.VERIFIED: "✓", UnitStatus.BLOCKED: "✗", UnitStatus.IN_PROGRESS: "▶",
         UnitStatus.READY: "○", UnitStatus.PENDING: "·"}


def read_state(db: str, run_id: str) -> dict:
    import os
    import sqlite3
    if not os.path.exists(db):
        return {}
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            with SqliteSaver.from_conn_string(db) as saver:
                cp = saver.get_tuple({"configurable": {"thread_id": run_id}})
                return cp.checkpoint.get("channel_values", {}) if cp else {}
    except (sqlite3.OperationalError, sqlite3.DatabaseError):
        return {}


def _bar(done: int, total: int) -> ProgressBar:
    return ProgressBar(total=max(total, 1), completed=done, width=46)


def render(state: dict, run_id: str) -> Panel:
    units = state.get("units", {})
    total = len(units)
    counts = {s: 0 for s in UnitStatus}
    for u in units.values():
        counts[UnitStatus(u["status"])] += 1
    verified = counts[UnitStatus.VERIFIED]

    lane_cost = {"nemotron": 0.0, "claude": 0.0}
    lane_units = {"nemotron": 0, "claude": 0}
    for ev in state.get("ledger", []):
        ln = ev.get("lane")
        if ln in lane_cost:
            lane_cost[ln] += ev.get("cost_usd", 0.0)
            if ev.get("event") == "migrated":
                lane_units[ln] += 1
    tot_cost = state.get("total_cost_usd", 0.0)

    head = Table.grid(expand=True)
    head.add_column(); head.add_column(justify="right")
    src = state.get("source_lang", "?"); tgt = state.get("target_lang", "?")
    head.add_row(Text(f" {src} → {tgt}", style="bold magenta"),
                 Text(f"run: {run_id}  ", style="dim"))
    head.add_row(_bar(verified, total),
                 Text(f" {verified}/{total} verified ", style="bold green"))

    stat = Table.grid(padding=(0, 2))
    stat.add_row(*[Text(f"{_ICON[s]} {s.value}: {counts[s]}", style=_COLOR[s])
                   for s in UnitStatus])

    cost = Table(box=None, expand=True, show_header=True, header_style="dim")
    cost.add_column("lane"); cost.add_column("units", justify="right")
    cost.add_column("cost $", justify="right"); cost.add_column("share", justify="right")
    for ln in ("nemotron", "claude"):
        share = (lane_units[ln] / max(sum(lane_units.values()), 1)) * 100
        cost.add_row(ln, str(lane_units[ln]), f"{lane_cost[ln]:.4f}",
                     Text(f"{share:.0f}%", style="green" if ln == "nemotron" else "yellow"))
    cost.add_row(Text("TOTAL", style="bold"), str(sum(lane_units.values())),
                 Text(f"{tot_cost:.4f}", style="bold"), "")

    active = Table(box=None, expand=True, header_style="dim")
    active.add_column("unit"); active.add_column("st"); active.add_column("try", justify="right")
    active.add_column("lanes"); active.add_column("$", justify="right")
    shown = [u for u in units.values()
             if u["status"] in (UnitStatus.IN_PROGRESS, UnitStatus.BLOCKED, UnitStatus.READY)]
    shown.sort(key=lambda u: (u["status"] != UnitStatus.BLOCKED, u["status"] != UnitStatus.IN_PROGRESS))
    for u in shown[:14]:
        s = UnitStatus(u["status"])
        active.add_row(Text(u["qualname"][:40], style=_COLOR[s]),
                       Text(_ICON[s], style=_COLOR[s]), str(u["attempts"]),
                       ",".join(u["lane_history"][-3:]), f"{u['cost_usd']:.3f}")
    if not shown:
        active.add_row(Text("— all units settled —", style="dim"), "", "", "", "")

    events = Table(box=None, expand=True, header_style="dim")
    events.add_column("event"); events.add_column("unit"); events.add_column("detail")
    ev_color = {"committed": "green", "verify_pass": "green", "verify_fail": "yellow",
                "blocked": "red", "escalated": "yellow", "skill_generated": "magenta",
                "infra_retry": "dim", "migrated": "cyan"}
    for ev in state.get("ledger", [])[-8:]:
        e = ev.get("event", "")
        events.add_row(Text(e, style=ev_color.get(e, "white")),
                       Text(str(ev.get("unit_id", ""))[:28], style="dim"),
                       Text(str(ev.get("detail", ""))[:46], style="dim"))

    hq = state.get("human_queue", [])
    hq_line = Text(f" human queue ({len(hq)}): {', '.join(hq[:6])}",
                   style="red") if hq else Text(" human queue: empty", style="dim green")
    breaker = Text("  ⚡ BREAKER TRIPPED", style="bold red") if state.get("breaker_tripped") else Text("")

    body = Group(
        head, Text(""),
        Panel(Align.center(stat), title="status", border_style="dim"),
        Panel(cost, title="cost lever (nemotron-first)", border_style="dim"),
        Panel(active, title="active / blocked / ready", border_style="dim"),
        Panel(events, title="recent events", border_style="dim"),
        hq_line, breaker,
    )
    return Panel(body, title="[bold]migration harness[/]", border_style="magenta")


def show(db: str, run_id: str, watch: bool) -> None:
    from rich.console import Console
    con = Console()
    if not watch:
        con.print(render(read_state(db, run_id), run_id))
        return
    with Live(render(read_state(db, run_id), run_id), console=con, refresh_per_second=2) as live:
        while True:
            time.sleep(2)
            live.update(render(read_state(db, run_id), run_id))
