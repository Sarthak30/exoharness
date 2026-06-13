from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from migrate.config import settings
from migrate.lanes._common import git_diff, is_transient
from migrate.lanes.base import ExecutorLane, Packet
from migrate.state import LaneResult


class ClaudeLane(ExecutorLane):
    name = "claude"

    def _run(self, prompt: str, workdir: str, timeout: int, cont: bool) -> tuple[dict, str, int]:
        s = settings()
        cmd = ["claude", "-p", prompt, "--output-format", "json", "--model", s.claude_model,
               "--allowedTools", "Read,Write,Edit,Glob,Grep,Bash", "--permission-mode", "acceptEdits"]
        if cont:
            cmd.insert(1, "--continue")
        try:
            p = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {}, "timeout", 1
        try:
            return json.loads(p.stdout), p.stdout, p.returncode
        except json.JSONDecodeError:
            return {}, (p.stdout + p.stderr), p.returncode

    def run_agent(self, prompt: str, workdir: str, max_steps: int = 0,
                  timeout: int = 900) -> LaneResult:
        d, out, rc = self._run(prompt, workdir, timeout, cont=False)
        u = d.get("usage", {})
        return LaneResult(ok=rc == 0 and bool(d), cost_usd=float(d.get("total_cost_usd", 0.0)),
                          input_tokens=int(u.get("input_tokens", 0)),
                          output_tokens=int(u.get("output_tokens", 0)),
                          raw=str(d.get("result", out))[-4000:])

    def migrate(self, packet: Packet, workdir: str, timeout: int = 600) -> LaneResult:
        from migrate.lanes.base import target_done
        prompt = packet.build_prompt()
        cost, in_tok, out_tok, raw = 0.0, 0, 0, ""
        for attempt in range(3):
            nudge = (prompt if attempt == 0 else
                     f"You stopped without finishing. Complete the port under "
                     f"`{packet.target_path}` now, then stop.")
            d, out, rc = self._run(nudge, workdir, timeout, cont=attempt > 0)
            raw += out
            cost += float(d.get("total_cost_usd", 0.0))
            u = d.get("usage", {})
            in_tok += int(u.get("input_tokens", 0)); out_tok += int(u.get("output_tokens", 0))
            if target_done(workdir, packet.target_path):
                break
            if is_transient(out, rc):
                time.sleep(1.5 * (attempt + 1))
        diff, files = git_diff(workdir)
        return LaneResult(ok=target_done(workdir, packet.target_path), diff=diff, files_written=files,
                          cost_usd=cost, input_tokens=in_tok, output_tokens=out_tok, raw=raw[-4000:])
