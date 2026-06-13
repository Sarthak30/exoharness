from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

from migrate.adapters._pyexec import run_cases
from migrate.adapters.base import SourceAdapter, StyleProfile, TargetAdapter, Vectors
from migrate.state import Unit, UnitStatus


def _modname(rel: str) -> str:
    return rel[:-3].replace("/", ".").replace("\\", ".") if rel.endswith(".py") else rel


def _py_files(repo: str) -> list[Path]:
    return [p for p in Path(repo).rglob("*.py")
            if ".migrate" not in p.parts and "test" not in p.name]


def _func_defs(text: str) -> list[ast.AST]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    return [n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def _imports(text: str) -> set[str]:
    out = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module.split(".")[0])
        elif isinstance(n, ast.Import):
            for a in n.names:
                out.add(a.name.split(".")[0])
    return out


class PythonSource(SourceAdapter):
    lang = "python"

    def partition(self, repo: str) -> list[Unit]:
        root = Path(repo)
        units: dict[str, Unit] = {}
        for f in _py_files(repo):
            rel = str(f.relative_to(root))
            mod = _modname(rel)
            units[mod] = Unit(id=mod, qualname=mod, source_files=[rel], target_path=rel)
        for f in _py_files(repo):
            rel = str(f.relative_to(root))
            mod = _modname(rel)
            deps = [m for m in _imports(f.read_text()) if m in units and m != mod]
            units[mod].deps = sorted(deps)
        for u in units.values():
            u.status = UnitStatus.READY if not u.deps else UnitStatus.PENDING
        return list(units.values())

    def _src(self, repo: str, unit: Unit) -> str:
        return Path(repo, unit.source_files[0]).read_text()

    def signatures(self, repo: str, rel_paths: list[str]) -> str:
        out = []
        for rel in rel_paths:
            f = Path(repo, rel)
            if not f.exists():
                continue
            for node in _func_defs(f.read_text()):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(f"def {node.name}({ast.unparse(node.args)})")
                else:
                    out.append(f"class {node.name}")
        return "\n".join(out)

    def capture(self, repo: str, unit: Unit) -> Vectors:
        sidecar = Path(repo, ".migrate", "vectors.json")
        spec = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        file_path = str(Path(repo, unit.source_files[0]))
        cases_in = []
        for qn, inputs in spec.items():
            mod, _, fn = qn.rpartition(".")
            if mod != unit.qualname:
                continue
            for c in inputs:
                cases_in.append({"func": fn, "args": c.get("args", []),
                                 "kwargs": c.get("kwargs", {})})
        if not cases_in:
            return Vectors(unit_id=unit.id, cases=[])
        res = run_cases(file_path, _modname(unit.source_files[0]), cases_in)
        cases = []
        for ci, r in zip(cases_in, res.get("results", [])):
            if "value" in r:
                cases.append({**ci, "expected": r["value"]})
        return Vectors(unit_id=unit.id, cases=cases, source="captured")

    def discover_style(self, repo: str) -> StyleProfile:
        conv = []
        pp = Path(repo, "pyproject.toml")
        if pp.exists() and "ruff" in pp.read_text():
            conv.append("ruff-configured project")
        if any("->" in p.read_text() for p in _py_files(repo)[:20]):
            conv.append("uses type hints")
        return StyleProfile(language="python", conventions=conv,
                            formatter="ruff format", linter="ruff")


class PythonTarget(TargetAdapter):
    lang = "python"

    def build(self, workdir: str) -> tuple[bool, str]:
        bad = []
        for f in Path(workdir).rglob("*.py"):
            r = subprocess.run([sys.executable, "-m", "py_compile", str(f)],
                               capture_output=True, text=True)
            if r.returncode:
                bad.append(r.stderr.strip())
        return (not bad, "\n".join(bad) or "build ok")

    def lint(self, workdir: str) -> tuple[bool, str]:
        ruff = shutil.which("ruff")
        if not ruff:
            return True, "ruff unavailable, skipped"
        r = subprocess.run([ruff, "check", workdir], capture_output=True, text=True)
        return (r.returncode == 0, (r.stdout + r.stderr)[-2000:] or "lint ok")

    def replay(self, workdir: str, unit: Unit, vectors: Vectors) -> tuple[bool, str]:
        if vectors.test_cmd:
            r = subprocess.run(vectors.test_cmd, cwd=workdir, capture_output=True, text=True)
            return (r.returncode == 0, (r.stdout + r.stderr)[-2000:])
        if not vectors.cases:
            return True, "no vectors (uncaptured) — flagged"
        file_path = str(Path(workdir, unit.target_path))
        res = run_cases(file_path, _modname(unit.target_path), vectors.cases)
        if "load_error" in res:
            return False, "load_error: " + res["load_error"][-800:]
        fails = []
        for c, r in zip(vectors.cases, res.get("results", [])):
            got = r.get("value", f"<{r.get('error')}>")
            if got != c["expected"]:
                fails.append(f"{c['func']}{tuple(c.get('args', []))}: want {c['expected']!r} got {got!r}")
        return (not fails, "\n".join(fails) or f"{len(vectors.cases)} vectors ok")

    def discover_style(self, repo: str) -> StyleProfile:
        return PythonSource().discover_style(repo)

    def signatures(self, workdir: str, rel_paths: list[str]) -> str:
        return PythonSource().signatures(workdir, rel_paths)

    def map_path(self, source_rel: str) -> str:
        return source_rel
