from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

RUNNER = r"""
const file=process.env.MIG_FILE, cases=JSON.parse(process.env.MIG_CASES);
let mod; const out=[];
try { mod=require(file); } catch(e){ console.log(JSON.stringify({load_error:String(e)})); process.exit(0); }
for(const c of cases){
  let fn = (mod && mod[c.func]!==undefined) ? mod[c.func] : (typeof mod==='function'?mod:undefined);
  if(typeof fn!=='function'){ out.push({error:'missing:'+c.func}); continue; }
  try { out.push({value: fn.apply(null, c.args||[])}); }
  catch(e){ out.push({error:String(e)}); }
}
console.log(JSON.stringify({results:out}));
"""


def run_cases_js(file_path: str, cases: list[dict], timeout: int = 60) -> dict:
    if not Path(file_path).exists():
        return {"load_error": f"missing file {file_path}"}
    env = {**os.environ, "MIG_FILE": str(Path(file_path).resolve()),
           "MIG_CASES": json.dumps(cases)}
    proc = subprocess.run(["node", "-e", RUNNER], capture_output=True, text=True,
                          timeout=timeout, env=env)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"load_error": (proc.stderr or proc.stdout)[-2000:] or "no output"}
