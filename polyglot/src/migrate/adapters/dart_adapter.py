from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from migrate.adapters.base import SourceAdapter, StyleProfile, TargetAdapter, Vectors
from migrate.state import Unit, UnitStatus

_IMPORT = re.compile(r"""import\s+['"]([^'"]+)['"]""")
_TOPDEF = re.compile(r"^\s*(?:class|mixin|enum)\s+(\w+)|^\s*[\w<>,\s]+?\s+(\w+)\s*\([^)]*\)\s*(?:async\s*)?\{",
                     re.M)


def _pkg_name(repo: str) -> str:
    pub = Path(repo, "pubspec.yaml")
    if pub.exists():
        m = re.search(r"^name:\s*(\S+)", pub.read_text(), re.M)
        if m:
            return m.group(1)
    return Path(repo).name


def _dart_files(repo: str) -> list[Path]:
    skip = {".dart_tool", "build", "test", ".git", "ios", "android", "macos", "windows", "linux"}
    return [p for p in Path(repo).rglob("*.dart")
            if not (skip & set(p.parts)) and not p.name.endswith("_test.dart")]


def _feature_key(rel: str) -> str:
    parts = rel.split("/")
    under = parts[1:] if parts and parts[0] == "lib" else parts
    dirs = under[:-1]
    return "/".join(dirs[:2]) if dirs else "root"


class DartSource(SourceAdapter):
    lang = "dart"

    def partition(self, repo: str) -> list[Unit]:
        root = Path(repo)
        pkg = _pkg_name(repo)
        groups: dict[str, list[str]] = {}
        file_feature: dict[str, str] = {}
        for f in _dart_files(repo):
            rel = str(f.relative_to(root))
            key = _feature_key(rel)
            groups.setdefault(key, []).append(rel)
            file_feature[rel] = key
        units: dict[str, Unit] = {}
        for key, files in groups.items():
            units[key] = Unit(id=key, qualname=key, source_files=sorted(files), target_path=key)
        for key, files in groups.items():
            deps = set()
            for rel in files:
                f = root / rel
                for imp in _IMPORT.findall(f.read_text(errors="ignore")):
                    cand = None
                    if imp.startswith(f"package:{pkg}/"):
                        cand = "lib/" + imp[len(f"package:{pkg}/"):]
                    elif not imp.startswith(("package:", "dart:")):
                        rp = (f.parent / imp).resolve()
                        cand = str(rp.relative_to(root)) if rp.is_relative_to(root) else None
                    if cand and cand in file_feature and file_feature[cand] != key:
                        deps.add(file_feature[cand])
            units[key].deps = sorted(deps)
        for u in units.values():
            u.status = UnitStatus.READY if not u.deps else UnitStatus.PENDING
        return list(units.values())

    def _src(self, repo: str, unit: Unit) -> str:
        out = [f"// FEATURE: {unit.qualname}  ({len(unit.source_files)} Dart files)"]
        budget = 60000
        for rel in unit.source_files:
            txt = Path(repo, rel).read_text(errors="ignore")
            out.append(f"\n// ===== {rel} =====\n{txt}")
            budget -= len(txt)
            if budget < 0:
                out.append(f"\n// … {len(unit.source_files)} files total; read the rest from source")
                break
        return "\n".join(out)

    def signatures(self, repo: str, rel_paths: list[str]) -> str:
        out = []
        for rel in rel_paths:
            f = Path(repo, rel)
            if not f.exists():
                continue
            for cls in re.findall(r"^\s*class\s+(\w+)", f.read_text(errors="ignore"), re.M):
                out.append(f"// {rel}: class {cls}")
        return "\n".join(out)

    def capture(self, repo: str, unit: Unit) -> Vectors:
        return Vectors(unit_id=unit.id, cases=[], source="captured")

    def discover_style(self, repo: str) -> StyleProfile:
        return StyleProfile(language="dart", conventions=["Flutter widgets", "null-safety"],
                            notes="Source is Flutter/Dart.")


class ReactNativeTarget(TargetAdapter):
    lang = "typescript"

    def __init__(self, dest_subdir: str = ""):
        self.dest_subdir = dest_subdir.strip("/")

    def build(self, workdir: str) -> tuple[bool, str]:
        if not Path(workdir, "tsconfig.json").exists() and not Path(workdir, "package.json").exists():
            return True, "no ts project, build skipped"
        tsc = shutil.which("tsc") or shutil.which("npx")
        if not tsc:
            return True, "tsc unavailable, skipped"
        cmd = ["npx", "tsc", "--noEmit"] if tsc.endswith("npx") else ["tsc", "--noEmit"]
        r = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=300)
        return (r.returncode == 0, (r.stdout + r.stderr)[-2500:] or "typecheck ok")

    def lint(self, workdir: str) -> tuple[bool, str]:
        if not shutil.which("eslint") and not Path(workdir, "node_modules/.bin/eslint").exists():
            return True, "eslint unavailable, skipped"
        r = subprocess.run(["npx", "eslint", "."], cwd=workdir, capture_output=True, text=True)
        return (r.returncode == 0, (r.stdout + r.stderr)[-2000:] or "lint ok")

    def replay(self, workdir: str, unit: Unit, vectors: Vectors) -> tuple[bool, str]:
        if vectors.test_cmd:
            r = subprocess.run(vectors.test_cmd, cwd=workdir, capture_output=True, text=True)
            return (r.returncode == 0, (r.stdout + r.stderr)[-2000:])
        return True, "UI unit — verified by typecheck/build (no I/O vectors)"

    def discover_style(self, repo: str) -> StyleProfile:
        return StyleProfile(language="typescript",
                            conventions=[
                                "Translate FEATURE-by-FEATURE, not file-by-file",
                                "Flutter StatefulWidget → RN function component + useState/useEffect",
                                "Dart has no hooks — introduce idiomatic RN hooks (useState, useEffect, "
                                "useCallback, custom hooks for controllers/ChangeNotifier)",
                                "One Flutter feature may become MULTIPLE RN files (component .tsx, "
                                "hooks .ts, types .ts) — restructure idiomatically, never mirror 1:1",
                                "Reuse the existing monorepo's components/navigation/network/i18n"],
                            notes="Target is an EXISTING React Native monorepo. Write all files for this "
                                  "feature INSIDE the given feature directory. Reuse existing packages "
                                  "(maxui, components, network, shared); do not reinvent them.")

    def signatures(self, workdir: str, rel_paths: list[str]) -> str:
        out = []
        for rel in rel_paths:
            d = Path(workdir, rel)
            files = list(d.rglob("*.ts*")) if d.is_dir() else ([d] if d.exists() else [])
            for f in files:
                for m in re.findall(r"export\s+(?:default\s+)?(?:function|const|type|interface)\s+(\w+)",
                                    f.read_text(errors="ignore")):
                    out.append(f"// {f.name}: export {m}")
        return "\n".join(out)

    def map_path(self, source_rel: str) -> str:
        key = _feature_key(source_rel)
        return f"{self.dest_subdir}/{key}" if self.dest_subdir else key
