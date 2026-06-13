from __future__ import annotations

from pathlib import Path

import typer
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.table import Table

from migrate.harness import Harness
from migrate.state import UnitStatus

app = typer.Typer(add_completion=False)
con = Console()


def _report(state: dict) -> None:
    units = state.get("units", {})
    by = {}
    for u in units.values():
        by[u["status"]] = by.get(u["status"], 0) + 1
    lane_cost = {"nemotron": 0.0, "claude": 0.0}
    lane_units = {"nemotron": 0, "claude": 0}
    for u in units.values():
        for ln in u["lane_history"]:
            lane_units[ln] = lane_units.get(ln, 0) + 1
    for ev in state.get("ledger", []):
        if ev.get("lane"):
            lane_cost[ev["lane"]] = lane_cost.get(ev["lane"], 0) + ev.get("cost_usd", 0)

    t = Table(title="Migration result")
    t.add_column("metric"); t.add_column("value", justify="right")
    total = len(units)
    verified = by.get(UnitStatus.VERIFIED, 0)
    blocked = by.get(UnitStatus.BLOCKED, 0)
    t.add_row("units total", str(total))
    t.add_row("verified (Success@1-ish)", f"{verified}/{total}")
    t.add_row("blocked -> human queue", str(blocked))
    t.add_row("nemotron lane attempts", str(lane_units.get("nemotron", 0)))
    t.add_row("claude lane attempts", str(lane_units.get("claude", 0)))
    t.add_row("nemotron $", f"{lane_cost['nemotron']:.4f}")
    t.add_row("claude $", f"{lane_cost['claude']:.4f}")
    t.add_row("TOTAL $", f"{state.get('total_cost_usd', 0):.4f}")
    if state.get("breaker_tripped"):
        t.add_row("breaker", "TRIPPED")
    con.print(t)
    if state.get("human_queue"):
        con.print(f"[yellow]Human queue:[/] {state['human_queue']}")


@app.command()
def run(
    source: str = typer.Option(..., "--source"),
    target: str = typer.Option(..., "--target"),
    source_lang: str = typer.Option("python", "--source-lang"),
    target_lang: str = typer.Option("python", "--target-lang"),
    vectors_source: str = typer.Option("captured", "--vectors-source"),
    run_id: str = typer.Option("run1", "--run-id"),
    db: str = typer.Option(".migrate/state.sqlite", "--db"),
    mem: str = typer.Option(".migrate/memory.sqlite", "--mem"),
    force_lane: str = typer.Option("", "--force-lane", help="nemotron|claude"),
    in_place: bool = typer.Option(False, "--in-place", help="work inside existing target repo (monorepo)"),
    dest_subdir: str = typer.Option("", "--dest-subdir", help="subdir in target for ported files"),
    verbose: bool = typer.Option(False, "--verbose", help="print per-unit progress"),
    fresh: bool = typer.Option(False, "--fresh", help="wipe db/mem/output and start clean"),
):
    import shutil
    if fresh:
        for f in (db, mem, str(Path(db).parent / "live.json")):
            Path(f).unlink(missing_ok=True)
        if dest_subdir:
            shutil.rmtree(Path(target) / dest_subdir, ignore_errors=True)
    live_path = str(Path(db).parent / "live.json")
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    Path(live_path).write_text("{}")
    h = Harness(str(Path(source).resolve()), str(Path(target).resolve()),
                source_lang, target_lang, mem, vectors_source,
                force_lane=force_lane or None, in_place=in_place, verbose=verbose,
                live_path=live_path)
    if dest_subdir and hasattr(h.tgt, "dest_subdir"):
        h.tgt.dest_subdir = dest_subdir.strip("/")
    g = h.build()
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(db) as cp:
        appg = g.compile(checkpointer=cp)
        cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 100000}
        final = appg.invoke({"run_id": run_id, "source_repo": h.source_repo,
                             "target_repo": h.target_repo, "source_lang": source_lang,
                             "target_lang": target_lang, "vectors_source": vectors_source}, cfg)
    _report(final)


@app.command()
def status(run_id: str = typer.Option("run1", "--run-id"),
           db: str = typer.Option(".migrate/state.sqlite", "--db"),
           watch: bool = typer.Option(False, "--watch", help="live-refresh dashboard")):
    from migrate import dashboard
    dashboard.show(db, run_id, watch)


@app.command()
def bench(
    workspace: str = typer.Option(..., "--workspace"),
    source_lang: str = typer.Option("JavaScript", "--source-lang"),
    target_lang: str = typer.Option("Python", "--target-lang"),
    limit: int = typer.Option(5, "--limit"),
    cheap_only: bool = typer.Option(False, "--cheap-only", help="nemotron only, no claude escalation"),
):
    from migrate import bench as B
    from migrate.lanes.claude_lane import ClaudeLane
    from migrate.lanes.nemotron_loop import NemotronLoopLane
    lanes = [("nemotron", NemotronLoopLane())]
    if not cheap_only:
        lanes.append(("claude", ClaudeLane()))
    projects = B.list_projects(workspace, source_lang, target_lang)[:limit]
    con.print(f"[cyan]{len(projects)} tasks {source_lang}->{target_lang}[/]: {projects}")
    recs = []
    for p in projects:
        con.print(f"… {p}")
        r = B.run_task(workspace, source_lang, target_lang, p, lanes)
        recs.append(r)
        con.print(f"   s@1={r['success_at_1']} success={r['success']} "
                  f"lanes={r['lanes']} ${r['cost']:.4f}")
    n = len(recs) or 1
    s1 = sum(r["success_at_1"] for r in recs)
    sany = sum(r["success"] for r in recs)
    cost = sum(r["cost"] for r in recs)
    t = Table(title=f"RepoTransBench {source_lang}->{target_lang} ({n} tasks)")
    t.add_column("metric"); t.add_column("value", justify="right")
    t.add_row("Success@1 (nemotron alone)", f"{s1}/{n} = {100*s1/n:.1f}%")
    t.add_row("Success (nemotron→claude)", f"{sany}/{n} = {100*sany/n:.1f}%")
    t.add_row("total $", f"{cost:.4f}")
    t.add_row("$/task", f"{cost/n:.4f}")
    t.add_row("baseline: Translation-Only", "0.0%")
    t.add_row("baseline: Error-Feedback", "12.4%")
    t.add_row("baseline: RepoTransAgent(Claude-4)", "32.8%")
    con.print(t)


@app.command()
def serve(run_id: str = typer.Option("run1", "--run-id"),
          db: str = typer.Option(".migrate/state.sqlite", "--db"),
          port: int = typer.Option(8765, "--port"),
          open_browser: bool = typer.Option(True, "--open/--no-open")):
    from migrate import webdash
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    webdash.serve(db, run_id, port)


@app.command()
def skills(mem: str = typer.Option(".migrate/memory.sqlite", "--mem")):
    from migrate.memory.store import Memory
    t = Table(title="Generated skills (invocable later)")
    t.add_column("name"); t.add_column("lang_pair"); t.add_column("uses", justify="right")
    t.add_column("trigger")
    for s in Memory(mem).list_skills():
        t.add_row(s["name"], s["lang_pair"], str(s["uses"]), s["trigger"][:60])
    con.print(t)


if __name__ == "__main__":
    app()
