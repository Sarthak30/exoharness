from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from migrate.state import Unit


class StyleProfile(BaseModel):
    language: str
    conventions: list[str] = []
    formatter: str = ""
    linter: str = ""
    notes: str = ""

    def render(self) -> str:
        if not self.conventions and not self.notes:
            return ""
        lines = [f"### {self.language} style"]
        lines += [f"- {c}" for c in self.conventions]
        if self.formatter:
            lines.append(f"- formatter: {self.formatter}")
        if self.notes:
            lines.append(self.notes)
        return "\n".join(lines)


class Vectors(BaseModel):
    unit_id: str
    cases: list[dict] = []      # {func, args, kwargs, expected}
    source: str = "captured"    # captured | benchmark-tests
    test_cmd: list[str] = []    # used when source == benchmark-tests

    def render(self) -> str:
        if self.test_cmd:
            return f"Must pass: `{' '.join(self.test_cmd)}`"
        if not self.cases:
            return ""
        lines = []
        for c in self.cases[:20]:
            a = ", ".join(repr(x) for x in c.get("args", []))
            kw = ", ".join(f"{k}={v!r}" for k, v in c.get("kwargs", {}).items())
            call = ", ".join(x for x in (a, kw) if x)
            lines.append(f"{c['func']}({call}) == {c['expected']!r}")
        return "\n".join(lines)


class SourceAdapter(ABC):
    lang: str

    @abstractmethod
    def partition(self, repo: str) -> list[Unit]: ...
    @abstractmethod
    def signatures(self, repo: str, qualnames: list[str]) -> str: ...
    @abstractmethod
    def capture(self, repo: str, unit: Unit) -> Vectors: ...
    @abstractmethod
    def discover_style(self, repo: str) -> StyleProfile: ...


class TargetAdapter(ABC):
    lang: str

    @abstractmethod
    def build(self, workdir: str) -> tuple[bool, str]: ...
    @abstractmethod
    def lint(self, workdir: str) -> tuple[bool, str]: ...
    @abstractmethod
    def replay(self, workdir: str, unit: Unit, vectors: Vectors) -> tuple[bool, str]: ...
    @abstractmethod
    def discover_style(self, repo: str) -> StyleProfile: ...
    @abstractmethod
    def signatures(self, workdir: str, qualnames: list[str]) -> str: ...
    @abstractmethod
    def map_path(self, source_rel: str) -> str: ...
