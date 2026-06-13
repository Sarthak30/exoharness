from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from migrate.state import LaneResult


class Packet(BaseModel):
    unit_id: str
    qualname: str
    source_lang: str
    target_lang: str
    source_code: str
    target_path: str
    dep_signatures: str = ""
    decision_rules: str = ""
    examples: str = ""
    behavior_spec: str = ""
    prior_error: str = ""

    def build_prompt(self) -> str:
        p = [
            f"Port this {self.source_lang} unit to {self.target_lang}.",
            f"Write output under `{self.target_path}` with your file tools. If it is a feature "
            f"directory, create the idiomatic {self.target_lang} files INSIDE it (a feature may "
            f"become several files — component, hooks, types — do NOT mirror source files 1:1).",
            "Preserve behavior exactly. Do not invent APIs. Satisfy the behavior spec.",
            "",
            f"## Unit: {self.qualname}",
            f"```{self.source_lang}\n{self.source_code}\n```",
        ]
        if self.dep_signatures:
            p += ["## Migrated dependency signatures (use these)",
                  f"```{self.target_lang}\n{self.dep_signatures}\n```"]
        if self.decision_rules:
            p += ["## Canonical decisions (follow for consistency)", self.decision_rules]
        if self.examples:
            p += ["## Reference exemplars", self.examples]
        if self.behavior_spec:
            p += ["## Behavior spec (port must satisfy this)", self.behavior_spec,
                  "Export functions under the EXACT names called above — do not rename them."]
        if self.prior_error:
            p += ["## Previous attempt FAILED — fix this", f"```\n{self.prior_error}\n```"]
        p += ["", "Resolve symbols via LSP tools, not whole-file reads. Write the port, then stop."]
        return "\n".join(p)


def target_done(workdir: str, target_path: str) -> bool:
    from pathlib import Path
    p = Path(workdir, target_path)
    if p.is_file():
        return True
    if p.is_dir():
        return any(f.is_file() for f in p.rglob("*"))
    return False


class ExecutorLane(ABC):
    name: str

    @abstractmethod
    def migrate(self, packet: Packet, workdir: str, timeout: int = 600) -> LaneResult: ...
