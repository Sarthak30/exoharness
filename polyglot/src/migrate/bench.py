from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from migrate.lanes.claude_lane import ClaudeLane
from migrate.lanes.nemotron_loop import NemotronLoopLane

_EXT = {"C++": [".cpp", ".hpp", ".cc", ".h"], "C": [".c", ".h"], "Java": [".java"],
        "JavaScript": [".js", ".jsx", ".ts"], "Python": [".py"], "Matlab": [".m"],
        "C#": [".cs"], "Go": [".go"], "Rust": [".rs"]}


def _resolve(workspace: str, src: str, tgt: str):
    ws = Path(workspace)
    for s, t in [(src, tgt)]:
        for base in [ws / "target_projects" / s / t, ws / "target_projects" / t / s]:
            if base.exists():
                src_base = ws / "source_projects" / s
                return base, src_base
    return None, None


def list_projects(workspace: str, src: str, tgt: str) -> list[str]:
    base, _ = _resolve(workspace, src, tgt)
    if not base:
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir())


def _sample_sources(src_proj: Path, lang: str, n: int = 5) -> str:
    exts = _EXT.get(lang, [".txt"])
    files = [p for p in src_proj.rglob("*") if p.suffix in exts and p.is_file()][:n]
    out = []
    for f in files:
        out.append(f"### {f.relative_to(src_proj)}\n```\n{f.read_text(errors='ignore')[:3000]}\n```")
    return "\n".join(out) or "no source files found"


def _tests_text(target_base: Path) -> str:
    out = []
    for d in ["public_tests", "tests", "test"]:
        td = target_base / d
        if td.exists():
            for f in list(td.rglob("*"))[:6]:
                if f.is_file():
                    out.append(f"### {f.relative_to(target_base)}\n```\n{f.read_text(errors='ignore')[:2500]}\n```")
    return "\n".join(out) or "no public tests found"


def _tree(p: Path, limit: int = 60) -> str:
    items = [str(x.relative_to(p)) for x in sorted(p.rglob("*"))[:limit] if x.is_file()]
    return "\n".join(items)


def build_prompt(src: str, tgt: str, project: str, target_base: Path, src_base: Path) -> str:
    rt = (target_base / "run_tests.sh")
    rt_text = rt.read_text()[:1500] if rt.exists() else "(./run_tests.sh)"
    return f"""Translate the {src} project '{project}' into {tgt}. GOAL: make ALL tests pass.

WORKFLOW (follow exactly):
1. Read the FULL {src} source — it is mounted at `.srcref/` in this directory. Use list_files
   and read_file to read every relevant source file (not just samples). Understand the real logic.
2. Read the public tests below + the test files to learn the exact module/function names and
   import paths the tests expect. Your {tgt} files MUST match those import paths and names.
3. Create complete {tgt} implementations (no stubs, no TODOs) translating the real source logic.
4. Run `./run_tests.sh` with run_bash. Read failures. Fix. Repeat until ALL tests pass.
   Do not stop while tests still fail and you have steps left.

## TARGET PROJECT STRUCTURE (tests already here; build impl alongside)
{_tree(target_base)}

## FULL {src} SOURCE TREE (mounted at .srcref/ — read these with read_file)
{_tree(src_base / project, 80)}

## PUBLIC TESTS (the spec — match these names/imports exactly)
{_tests_text(target_base)}

## TEST RUNNER (./run_tests.sh)
```
{rt_text}
```"""


def score(workdir: str) -> tuple[bool, str]:
    rt = Path(workdir, "run_tests.sh")
    if not rt.exists():
        return False, "no run_tests.sh"
    subprocess.run(["chmod", "+x", "run_tests.sh"], cwd=workdir, capture_output=True)
    try:
        r = subprocess.run(["bash", "run_tests.sh"], cwd=workdir,
                           capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return False, "test timeout"
    out = r.stdout + r.stderr
    return r.returncode == 0, out[-1500:]


def run_task(workspace: str, src: str, tgt: str, project: str, lanes, max_steps: int = 45,
             rounds: int = 2) -> dict:
    target_base, src_base = _resolve(workspace, src, tgt)
    workdir = tempfile.mkdtemp(prefix="bench-")
    shutil.rmtree(workdir)
    shutil.copytree(target_base / project, workdir)
    src_proj = src_base / project
    if src_proj.exists():
        shutil.copytree(src_proj, Path(workdir, ".srcref"),
                        ignore=shutil.ignore_patterns("node_modules", ".git", "*.lock",
                                                       "package-lock.json"))
    full_prompt = build_prompt(src, tgt, project, target_base / project, src_base)
    rec = {"project": project, "pair": f"{src}->{tgt}", "lanes": [], "cost": 0.0,
           "success_at_1": False, "success": False}
    first_attempt = True
    last_out = ""
    for i, (name, lane) in enumerate(lanes):
        lane_ok = False
        for _rnd in range(rounds):
            if first_attempt:
                prompt = full_prompt
                first_attempt = False
            else:
                prompt = (f"A {tgt} translation of '{project}' already exists in this directory "
                          f"but its tests fail. DO NOT rewrite from scratch — read the existing "
                          f"files and the failing tests, then fix only what's broken. Run "
                          f"`./run_tests.sh` and iterate until ALL pass.\n\n## Failing test output\n"
                          f"```\n{last_out}\n```")
            res = lane.run_agent(prompt, workdir, max_steps=max_steps)
            rec["cost"] += res.cost_usd
            rec["lanes"].append(name)
            ok, last_out = score(workdir)
            if ok:
                lane_ok = True
                break
        if i == 0:
            rec["success_at_1"] = lane_ok
        if lane_ok:
            rec["success"] = True
            rec["winner"] = name
            break
    shutil.rmtree(workdir, ignore_errors=True)
    return rec
