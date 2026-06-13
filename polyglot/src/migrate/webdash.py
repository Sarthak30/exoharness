from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from migrate.dashboard import read_state
from migrate.state import UnitStatus


def _live(db: str) -> dict:
    p = Path(db).parent / "live.json"
    if not p.exists():
        return {}
    try:
        d = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    if not d.get("unit"):
        return {}
    d["elapsed"] = max(0, int(time.time() - d.get("ts", time.time())))
    return d


def summarize(db: str, run_id: str) -> dict:
    st = read_state(db, run_id)
    units = st.get("units", {})
    counts = {s.value: 0 for s in UnitStatus}
    for u in units.values():
        counts[u["status"]] = counts.get(u["status"], 0) + 1
    lane_cost = {"nemotron": 0.0, "claude": 0.0}
    lane_units = {"nemotron": 0, "claude": 0}
    for ev in st.get("ledger", []):
        ln = ev.get("lane")
        if ln in lane_cost:
            lane_cost[ln] += ev.get("cost_usd", 0.0)
            if ev.get("event") == "migrated":
                lane_units[ln] += 1
    active = [{"qualname": u["qualname"], "status": u["status"], "attempts": u["attempts"],
               "lanes": u["lane_history"][-3:], "cost": round(u["cost_usd"], 3)}
              for u in units.values()
              if u["status"] in (UnitStatus.IN_PROGRESS, UnitStatus.BLOCKED, UnitStatus.READY)]
    active.sort(key=lambda u: (u["status"] != "blocked", u["status"] != "in_progress"))
    return {
        "run_id": run_id, "source": st.get("source_lang", "?"), "target": st.get("target_lang", "?"),
        "total": len(units), "verified": counts.get("verified", 0), "counts": counts,
        "lanes": {ln: {"units": lane_units[ln], "cost": round(lane_cost[ln], 4)}
                  for ln in ("nemotron", "claude")},
        "total_cost": round(st.get("total_cost_usd", 0.0), 4),
        "active": active[:25], "events": st.get("ledger", [])[-12:],
        "human_queue": st.get("human_queue", []), "breaker": bool(st.get("breaker_tripped")),
        "now": _live(db),
    }


_HTML = """<!doctype html><html><head><meta charset=utf-8><title>migration harness</title>
<style>
*{box-sizing:border-box;margin:0;font-family:ui-monospace,Menlo,monospace}
body{background:#0d0d14;color:#d8d8e0;padding:22px;font-size:13px}
h1{color:#c792ea;font-size:18px;margin-bottom:2px}.sub{color:#666;margin-bottom:14px}
.bar{height:18px;background:#1c1c28;border-radius:9px;overflow:hidden;margin:8px 0}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,#42d392,#3aa);transition:width .4s}
.panel{background:#13131d;border:1px solid #232332;border-radius:10px;padding:12px 14px;margin:10px 0}
.panel h2{font-size:11px;color:#7a7a8c;text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px}
.row{display:flex;gap:18px;flex-wrap:wrap}.chip{font-size:13px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:3px 8px;font-weight:400}
th{color:#666;font-size:11px}.r{text-align:right}
.verified{color:#42d392}.blocked{color:#ff5370}.in_progress{color:#ffcb6b}.ready{color:#89ddff}.pending{color:#555}
.ev-committed,.ev-verify_pass{color:#42d392}.ev-verify_fail,.ev-escalated{color:#ffcb6b}
.ev-blocked{color:#ff5370}.ev-skill_generated{color:#c792ea}.ev-migrated{color:#89ddff}.ev-infra_retry{color:#666}
.big{font-size:15px;color:#42d392}.warn{color:#ff5370;font-weight:bold}
</style></head><body>
<h1>migration harness</h1><div class=sub id=hdr>connecting…</div>
<div class=bar><i id=pbar style=width:0%></i></div>
<div class=panel id=nowp style="border-color:#3a3a55"><b id=now style=color:#ffcb6b>idle</b></div>
<div class=panel><h2>status</h2><div class=row id=counts></div></div>
<div class=panel><h2>cost lever (nemotron-first) — measured only</h2>
<table id=cost><tr><th>lane<th class=r>units<th class=r>cost $<th class=r>share</tr></table></div>
<div class=panel><h2>active / blocked / ready</h2><table id=active><tr><th>unit<th>st<th class=r>try<th>lanes<th class=r>$</tr></table></div>
<div class=panel><h2>recent events</h2><table id=events><tr><th>event<th>unit<th>detail</tr></table></div>
<div class=panel id=foot></div>
<script>
const $=id=>document.getElementById(id);
async function tick(){
 let d; try{d=await (await fetch('/state.json')).json()}catch(e){$('hdr').textContent='waiting for run…';return}
 $('hdr').innerHTML=`${d.source} → ${d.target} &nbsp;·&nbsp; run: ${d.run_id} &nbsp;·&nbsp; <b class=big>${d.verified}/${d.total} verified</b>`;
 $('pbar').style.width=(d.total?100*d.verified/d.total:0)+'%';
 const n=d.now||{};
 $('now').innerHTML = n.unit ? `▶ ${n.phase} <span style=color:#89ddff>${n.unit}</span> [${n.lane}] · ${n.elapsed}s` : 'idle (between units / not running)';
 $('counts').innerHTML=Object.entries(d.counts).map(([k,v])=>`<span class="chip ${k}">${k}: ${v}</span>`).join('');
 let tot=d.lanes.nemotron.units+d.lanes.claude.units||1;
 $('cost').innerHTML='<tr><th>lane<th class=r>units<th class=r>cost $<th class=r>share</tr>'+
  ['nemotron','claude'].map(l=>`<tr><td>${l}<td class=r>${d.lanes[l].units}<td class=r>${d.lanes[l].cost.toFixed(4)}<td class=r>${Math.round(100*d.lanes[l].units/tot)}%</tr>`).join('')+
  `<tr><td><b>TOTAL</b><td class=r>${tot}<td class=r><b>${d.total_cost.toFixed(4)}</b><td></tr>`;
 $('active').innerHTML='<tr><th>unit<th>st<th class=r>try<th>lanes<th class=r>$</tr>'+
  (d.active.length?d.active.map(u=>`<tr><td class="${u.status}">${u.qualname.slice(0,52)}<td class="${u.status}">${u.status}<td class=r>${u.attempts}<td>${u.lanes.join(',')}<td class=r>${u.cost.toFixed(3)}</tr>`).join(''):'<tr><td colspan=5 class=pending>— all settled —</tr>');
 $('events').innerHTML='<tr><th>event<th>unit<th>detail</tr>'+
  d.events.slice().reverse().map(e=>`<tr><td class="ev-${e.event}">${e.event||''}<td class=pending>${(e.unit_id||'').slice(0,30)}<td class=pending>${(e.detail||'').slice(0,60)}</tr>`).join('');
 $('foot').innerHTML=(d.human_queue.length?`<span class=warn>human queue (${d.human_queue.length}): ${d.human_queue.slice(0,8).join(', ')}</span>`:'<span class=verified>human queue: empty</span>')+(d.breaker?' &nbsp; <span class=warn>⚡ BREAKER TRIPPED</span>':'');
}
tick();setInterval(tick,2000);
</script></body></html>"""


def serve(db: str, run_id: str, port: int) -> None:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/state.json"):
                body = json.dumps(summarize(db, run_id)).encode()
                ctype = "application/json"
            else:
                body = _HTML.encode()
                ctype = "text/html"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"migration dashboard → http://127.0.0.1:{port}  (Ctrl-C to stop)")
    srv.serve_forever()
