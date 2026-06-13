from __future__ import annotations

from migrate.adapters.base import TargetAdapter, Vectors
from migrate.state import Unit, VerifyResult


def verify(target: TargetAdapter, workdir: str, unit: Unit, vectors: Vectors) -> VerifyResult:
    build_ok, build_rep = target.build(workdir)
    if not build_ok:
        return VerifyResult(ok=False, build_ok=False, report="BUILD FAIL\n" + build_rep)
    vec_ok, vec_rep = target.replay(workdir, unit, vectors)
    lint_ok, lint_rep = target.lint(workdir)
    ok = build_ok and vec_ok
    report = f"build: ok\nvectors: {vec_rep}\nlint: {lint_rep}"
    return VerifyResult(ok=ok, build_ok=build_ok, vectors_ok=vec_ok, lint_ok=lint_ok,
                        diagnostics_ok=build_ok, report=report)
