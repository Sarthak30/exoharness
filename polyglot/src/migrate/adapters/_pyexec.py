from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RUNNER = r"""
import json, sys, importlib.util, traceback
spec_path, modname, payload = sys.argv[1], sys.argv[2], sys.argv[3]
cases = json.loads(payload)
sys.path.insert(0, str(__import__('pathlib').Path(spec_path).parent))
spec = importlib.util.spec_from_file_location(modname, spec_path)
mod = importlib.util.module_from_spec(spec)
out = []
try:
    spec.loader.exec_module(mod)
except Exception:
    print(json.dumps({"load_error": traceback.format_exc()})); sys.exit(0)
for c in cases:
    fn = getattr(mod, c["func"], None)
    if fn is None:
        out.append({"error": "missing:" + c["func"]}); continue
    try:
        r = fn(*c.get("args", []), **c.get("kwargs", {}))
        out.append({"value": r})
    except Exception as e:
        out.append({"error": f"{type(e).__name__}:{e}"})
print(json.dumps({"results": out}))
"""


def run_cases(file_path: str, module: str, cases: list[dict], timeout: int = 60) -> dict:
    if not Path(file_path).exists():
        return {"load_error": f"missing file {file_path}"}
    proc = subprocess.run(
        [sys.executable, "-c", RUNNER, file_path, module, json.dumps(cases)],
        capture_output=True, text=True, timeout=timeout,
    )
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"load_error": proc.stderr[-2000:] or "no output"}
