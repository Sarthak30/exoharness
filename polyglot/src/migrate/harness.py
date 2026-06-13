from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from migrate.adapters.base import SourceAdapter, StyleProfile, TargetAdapter, Vectors
from migrate.adapters.dart_adapter import DartSource, ReactNativeTarget
from migrate.adapters.js_adapter import JavascriptTarget
from migrate.adapters.python_adapter import PythonSource, PythonTarget
from migrate.config import settings
from migrate.lanes.base import Packet
from migrate.lanes.claude_lane import ClaudeLane
from migrate.lanes.nemotron_loop import NemotronLoopLane
from migrate.lanes.opencode_lane import OpenCodeLane
from migrate.memory.skills import distill
from migrate.memory.store import Memory
from migrate.routing import difficulty, pick_lane
from migrate.state import MigrationState, Unit, UnitStatus
from migrate.verify import verify as run_verify

SOURCE_ADAPTERS = {"python": PythonSource, "dart": DartSource}
TARGET_ADAPTERS = {"python": PythonTarget, "javascript": JavascriptTarget,
                   "typescript": ReactNativeTarget}


def _git(args: list[str], cwd: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout


def _topo(units: list[Unit]) -> list[str]:
    import networkx as nx
    g = nx.DiGraph()
    ids = {u.id for u in units}
    for u in units:
        g.add_node(u.id)
        for d in u.deps:
            if d in ids:
                g.add_edge(d, u.id)
    try:
        return list(nx.topological_sort(g))
    except nx.NetworkXUnfeasible:
        return [u.id for u in units]


class Harness:
    def __init__(self, source_repo, target_repo, source_lang, target_lang, mem_path,
                 vectors_source="captured", auto_approve=True, force_lane=None, in_place=False,
                 verbose=False, live_path=None):
        self.force_lane = force_lane
        self.in_place = in_place
        self.verbose = verbose
        self.live_path = live_path
        self.source_repo = source_repo
        self.target_repo = target_repo
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.vectors_source = vectors_source
        self.auto_approve = auto_approve
        self.src: SourceAdapter = SOURCE_ADAPTERS[source_lang]()
        self.tgt: TargetAdapter = TARGET_ADAPTERS[target_lang]()
        self.mem = Memory(mem_path)
        self.lanes = {"nemotron": NemotronLoopLane(), "claude": ClaudeLane(),
                      "nemotron_opencode": OpenCodeLane()}
        self.lang_pair = f"{source_lang}->{target_lang}"

    def _committed(self) -> list[str]:
        return _git(["ls-files"], self.target_repo).split()

    def _seed_worktask(self) -> str:
        d = tempfile.mkdtemp(prefix="wt-")
        for rel in self._committed():
            if rel == ".gitkeep":
                continue
            srcf = Path(self.target_repo, rel)
            dst = Path(d, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(srcf, dst)
        _git(["init"], d)
        _git(["config", "user.email", "h@h"], d)
        _git(["config", "user.name", "h"], d)
        Path(d, ".gitkeep").write_text("")
        _git(["add", "-A"], d)
        _git(["commit", "-m", "seed"], d)
        return d

    def _packet(self, unit: Unit, vectors: Vectors, dep_sigs, rules, style_txt, ex_txt) -> Packet:
        return Packet(
            unit_id=unit.id, qualname=unit.qualname,
            source_lang=self.source_lang, target_lang=self.target_lang,
            source_code=self.src._src(self.source_repo, unit), target_path=unit.target_path,
            dep_signatures=dep_sigs,
            decision_rules=(rules + "\n" + style_txt).strip(),
            examples=ex_txt, behavior_spec=vectors.render(), prior_error=unit.last_error)

    def _hb(self, unit_id: str, phase: str, lane: str = "") -> None:
        if not self.live_path:
            return
        try:
            Path(self.live_path).write_text(json.dumps(
                {"unit": unit_id, "phase": phase, "lane": lane, "ts": time.time()}))
        except OSError:
            pass

    def _run_unit(self, unit: Unit, dep_sigs, rules, style_txt, ex_txt) -> dict:
        if self.vectors_source == "captured":
            vectors = self.src.capture(self.source_repo, unit)
        else:
            vectors = Vectors(unit_id=unit.id, source="benchmark-tests")
        src_code = self.src._src(self.source_repo, unit)
        if self.force_lane:
            lane = self.force_lane
        else:
            lane = pick_lane(src_code, len(unit.deps), unit.attempts)
            if lane == "nemotron" and unit.infra_retries >= 2:
                lane = "claude"
        packet = self._packet(unit, vectors, dep_sigs, rules, style_txt, ex_txt)
        if self.in_place:
            self._hb(unit.id, "translating", lane)
            res = self.lanes[lane].migrate(packet, self.target_repo)
            self._hb(unit.id, "verifying", lane)
            vr = run_verify(self.tgt, self.target_repo, unit, vectors)
            return {"uid": unit.id, "lane": lane, "cost": res.cost_usd, "ok": vr.ok,
                    "report": vr.report, "files": {}, "diff": res.diff, "lane_ok": res.ok,
                    "difficulty": difficulty(src_code, len(unit.deps))}
        wt = self._seed_worktask()
        try:
            self._hb(unit.id, "translating", lane)
            res = self.lanes[lane].migrate(packet, wt)
            self._hb(unit.id, "verifying", lane)
            vr = run_verify(self.tgt, wt, unit, vectors)
            files = {rel: Path(wt, rel).read_text()
                     for rel in res.files_written if Path(wt, rel).exists()}
            return {"uid": unit.id, "lane": lane, "cost": res.cost_usd, "ok": vr.ok,
                    "report": vr.report, "files": files,
                    "diff": res.diff, "lane_ok": res.ok,
                    "difficulty": difficulty(src_code, len(unit.deps))}
        finally:
            shutil.rmtree(wt, ignore_errors=True)

    # ---- nodes ----
    def n_ingest(self, st: MigrationState) -> dict:
        Path(self.target_repo).mkdir(parents=True, exist_ok=True)
        if not Path(self.target_repo, ".git").exists():
            _git(["init"], self.target_repo)
            _git(["config", "user.email", "h@h"], self.target_repo)
            _git(["config", "user.name", "h"], self.target_repo)
            Path(self.target_repo, ".gitkeep").write_text("")
            _git(["add", "-A"], self.target_repo)
            _git(["commit", "-m", "init"], self.target_repo)
        return {}

    def n_map(self, st: MigrationState) -> dict:
        units = self.src.partition(self.source_repo)
        for u in units:
            u.target_path = self.tgt.map_path(u.source_files[0])
        return {"units": {u.id: u.model_dump() for u in units}, "order": _topo(units),
                "total_cost_usd": 0.0, "recent_outcomes": [], "human_queue": []}

    def n_decide(self, st: MigrationState) -> dict:
        ss = self.src.discover_style(self.source_repo)
        ts = self.tgt.discover_style(self.target_repo) or StyleProfile(language=self.target_lang)
        self.mem.save_style(self.source_lang, ss.model_dump())
        self.mem.save_style(self.target_lang, ts.model_dump())
        decisions = self.mem.load_decisions()
        if self.auto_approve:
            for d in decisions:
                d["approved"] = True
        return {"decisions": decisions}

    def _actionable(self, units: dict) -> list[str]:
        cap = settings().nemotron_max_attempts + settings().claude_max_attempts
        out = []
        for uid, u in units.items():
            if u["status"] in (UnitStatus.VERIFIED, UnitStatus.BLOCKED):
                continue
            if u["attempts"] >= cap:
                continue
            if all(units[d]["status"] == UnitStatus.VERIFIED for d in u["deps"] if d in units):
                out.append(uid)
        return out

    def n_wave(self, st: MigrationState) -> dict:
        units = st["units"]
        ready = [uid for uid in st["order"] if uid in self._actionable(units)]
        if not ready:
            return {}
        if self.in_place:
            ready = ready[:1]
        rules = "\n".join(f"- {d['key']}: {d['source_pattern']} -> {d['target_idiom']}"
                          for d in st.get("decisions", []) if d.get("approved"))
        style = self.mem.load_style(self.target_lang)
        style_txt = StyleProfile(**style).render() if style else ""

        tasks = []
        for uid in ready:
            u = Unit(**units[uid])
            dep_files = [units[d]["target_path"] for d in u.deps
                         if units[d]["status"] == UnitStatus.VERIFIED]
            dep_sigs = self.tgt.signatures(self.target_repo, dep_files) if dep_files else ""
            ex = self.mem.similar_learnings(self.lang_pair, u.last_error) if u.last_error else []
            ex_txt = "\n".join(f"error: {e['error_sig']}\nfix: {e['fix']}" for e in ex)
            skills = self.mem.match_skills(self.lang_pair, u.qualname)
            for sk in skills:
                self.mem.bump_skill(sk["name"])
                ex_txt += f"\n## skill: {sk['name']}\nwhen: {sk['trigger']}\nhow: {sk['recipe']}"
            tasks.append((u, dep_sigs, rules, style_txt, ex_txt))

        workers = 1 if self.in_place else settings().wave_concurrency
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda t: self._run_unit(*t), tasks))

        cap = settings().nemotron_max_attempts + settings().claude_max_attempts
        upd_units, ledger = {}, []
        total = st.get("total_cost_usd", 0.0)
        outcomes = list(st.get("recent_outcomes", []))
        hq = list(st.get("human_queue", []))
        res_by = {r["uid"]: r for r in results}
        infra_cap = settings().infra_max_retries
        for uid in ready:
            r = res_by[uid]
            u = Unit(**units[uid])
            total += r["cost"]
            u.cost_usd += r["cost"]
            if not r["lane_ok"]:
                if self.verbose:
                    print(f"  … {uid}  [{r['lane']}] infra retry {u.infra_retries + 1}", flush=True)
                u.infra_retries += 1
                if u.infra_retries >= infra_cap:
                    u.status = UnitStatus.BLOCKED
                    hq.append(uid)
                    ledger.append({"unit_id": uid, "event": "blocked",
                                   "detail": "infra: lane never produced output"})
                else:
                    u.status = UnitStatus.READY
                    ledger.append({"unit_id": uid, "event": "infra_retry",
                                   "detail": f"transient, retry {u.infra_retries}"})
                upd_units[uid] = u.model_dump()
                continue
            u.attempts += 1
            u.lane_history.append(r["lane"])
            ledger.append({"unit_id": uid, "event": "migrated", "lane": r["lane"],
                           "cost_usd": r["cost"], "detail": f"d={r['difficulty']:.2f}"})
            if r["ok"]:
                for rel, content in r["files"].items():
                    p = Path(self.target_repo, rel)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content)
                _git(["add", "-A"], self.target_repo)
                _git(["commit", "-m", f"port {u.qualname}"], self.target_repo)
                u.status = UnitStatus.VERIFIED
                if self.verbose:
                    print(f"  ✓ {uid}  [{r['lane']}]  ${r['cost']:.4f}", flush=True)
                if u.attempts > 1:
                    self.mem.add_learning(self.lang_pair, u.last_error, r["diff"][:1500], uid)
                outcomes.append(True)
                ledger.append({"unit_id": uid, "event": "verify_pass"})
                ledger.append({"unit_id": uid, "event": "committed"})
                if r["difficulty"] >= 0.3 or u.attempts > 1:
                    tp = Path(self.target_repo, u.target_path)
                    if tp.is_dir():
                        tgt_code = "\n".join(f.read_text(errors="ignore")[:2000]
                                             for f in list(tp.rglob("*.ts*"))[:5])
                    elif tp.is_file():
                        tgt_code = tp.read_text(errors="ignore")
                    else:
                        tgt_code = next(iter(r["files"].values()), "")
                    sk = distill(self.lang_pair, u.qualname,
                                 self.src._src(self.source_repo, u), tgt_code)
                    if sk:
                        self.mem.add_skill(sk["name"], self.lang_pair, sk["trigger"],
                                           sk["recipe"], sk["example"])
                        ledger.append({"unit_id": uid, "event": "skill_generated",
                                       "detail": sk["name"]})
            else:
                u.last_error = r["report"][:1500]
                outcomes.append(False)
                if u.attempts >= cap:
                    u.status = UnitStatus.BLOCKED
                    hq.append(uid)
                    ledger.append({"unit_id": uid, "event": "blocked", "detail": r["report"][:300]})
                else:
                    u.status = UnitStatus.READY
                    ledger.append({"unit_id": uid, "event": "verify_fail", "detail": r["report"][:300]})
                if self.verbose:
                    tag = "BLOCKED" if u.status == UnitStatus.BLOCKED else "retry"
                    print(f"  ✗ {uid}  [{r['lane']}] verify fail → {tag}: {r['report'][:80]}",
                          flush=True)
                if self.in_place:
                    _git(["checkout", "--", "."], self.target_repo)
                    _git(["clean", "-fd"], self.target_repo)
            upd_units[uid] = u.model_dump()

        merged = dict(units); merged.update(upd_units)
        for uid, u in merged.items():
            if u["status"] == UnitStatus.PENDING and all(
                    merged[d]["status"] == UnitStatus.VERIFIED for d in u["deps"] if d in merged):
                u = dict(u); u["status"] = UnitStatus.READY; upd_units[uid] = u

        outcomes = outcomes[-settings().breaker_window:]
        breaker = (len(outcomes) >= settings().breaker_window and
                   sum(not o for o in outcomes) / len(outcomes) >= settings().breaker_failure_rate)
        return {"units": upd_units, "ledger": ledger, "total_cost_usd": total,
                "recent_outcomes": outcomes, "human_queue": hq, "breaker_tripped": breaker}

    def e_after_wave(self, st: MigrationState) -> str:
        if st.get("breaker_tripped"):
            return END
        return "wave" if self._actionable(st["units"]) else END

    def build(self):
        g = StateGraph(MigrationState)
        g.add_node("ingest", self.n_ingest)
        g.add_node("map", self.n_map)
        g.add_node("decide", self.n_decide)
        g.add_node("wave", self.n_wave)
        g.add_edge(START, "ingest")
        g.add_edge("ingest", "map")
        g.add_edge("map", "decide")
        g.add_edge("decide", "wave")
        g.add_conditional_edges("wave", self.e_after_wave, {"wave": "wave", END: END})
        return g
