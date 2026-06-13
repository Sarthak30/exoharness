from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from migrate.adapters._jsexec import run_cases_js
from migrate.adapters.base import StyleProfile, TargetAdapter, Vectors
from migrate.state import Unit


class JavascriptTarget(TargetAdapter):
    lang = "javascript"

    def build(self, workdir: str) -> tuple[bool, str]:
        bad = []
        for f in Path(workdir).rglob("*.js"):
            if "node_modules" in f.parts:
                continue
            r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
            if r.returncode:
                bad.append(r.stderr.strip())
        return (not bad, "\n".join(bad) or "build ok")

    def lint(self, workdir: str) -> tuple[bool, str]:
        eslint = shutil.which("eslint")
        if not eslint:
            return True, "eslint unavailable, skipped"
        r = subprocess.run([eslint, workdir], capture_output=True, text=True)
        return (r.returncode == 0, (r.stdout + r.stderr)[-2000:] or "lint ok")

    def replay(self, workdir: str, unit: Unit, vectors: Vectors) -> tuple[bool, str]:
        if vectors.test_cmd:
            r = subprocess.run(vectors.test_cmd, cwd=workdir, capture_output=True, text=True)
            return (r.returncode == 0, (r.stdout + r.stderr)[-2000:])
        if not vectors.cases:
            return True, "no vectors (uncaptured) — flagged"
        fp = str(Path(workdir, unit.target_path))
        res = run_cases_js(fp, vectors.cases)
        if "load_error" in res:
            return False, "load_error: " + res["load_error"][-800:]
        fails = []
        for c, r in zip(vectors.cases, res.get("results", [])):
            got = r.get("value", f"<{r.get('error')}>")
            if json.dumps(got, sort_keys=True) != json.dumps(c["expected"], sort_keys=True):
                fails.append(f"{c['func']}{tuple(c.get('args', []))}: want {c['expected']!r} got {got!r}")
        return (not fails, "\n".join(fails) or f"{len(vectors.cases)} vectors ok")

    def discover_style(self, repo: str) -> StyleProfile:
        return StyleProfile(language="javascript",
                            conventions=["CommonJS: export via module.exports",
                                         "Preserve EXACT source function names (do NOT camelCase "
                                         "exported names) so cross-language tests can call them"],
                            notes="Each ported file must `module.exports` its functions under their "
                                  "original names. Import deps with require('./name').")

    def signatures(self, workdir: str, rel_paths: list[str]) -> str:
        out = []
        for rel in rel_paths:
            f = Path(workdir, rel)
            if not f.exists():
                continue
            for m in re.finditer(r"function\s+(\w+)\s*\(([^)]*)\)", f.read_text()):
                out.append(f"// {rel}: function {m.group(1)}({m.group(2)})")
        return "\n".join(out)

    def map_path(self, source_rel: str) -> str:
        return re.sub(r"\.py$", ".js", source_rel)
