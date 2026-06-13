from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from migrate.config import settings
from migrate.lanes._common import est_tokens, git_diff, is_transient, price
from migrate.lanes.base import ExecutorLane, Packet
from migrate.state import LaneResult


class OpenCodeLane(ExecutorLane):
    name = "nemotron"

    def _config(self, workdir: str) -> str:
        s = settings()
        ref = f"nebius/{s.nemotron_model}"
        Path(workdir, "opencode.json").write_text(json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "provider": {"nebius": {"npm": "@ai-sdk/openai-compatible", "name": "Nebius",
                                    "options": {"baseURL": s.nemotron_base_url,
                                                "apiKey": s.nebius_api_key},
                                    "models": {s.nemotron_model: {"name": "Nemotron"}}}},
            "model": ref}))
        return ref

    def _run(self, args: list[str], workdir: str, timeout: int) -> tuple[str, int]:
        try:
            p = subprocess.run(["opencode", "run", *args], cwd=workdir,
                               capture_output=True, text=True, timeout=timeout)
            return p.stdout + p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            return f"timeout\n{e.stdout or ''}", 1

    def migrate(self, packet: Packet, workdir: str, timeout: int = 150) -> LaneResult:
        ref = self._config(workdir)
        prompt = packet.build_prompt()
        target = Path(workdir, packet.target_path)
        raw, ran = "", False
        for attempt in range(6):
            if not ran:
                args = ["--model", ref, prompt]
            else:
                args = ["--continue", "--model", ref,
                        f"You stopped without finishing. Write the complete port to "
                        f"`{packet.target_path}` now, then stop."]
            out, rc = self._run(args, workdir, timeout)
            raw += out
            if target.exists():
                break
            if is_transient(out, rc):
                time.sleep(min(2 ** attempt, 20))
            else:
                ran = True
        Path(workdir, "opencode.json").unlink(missing_ok=True)
        diff, files = git_diff(workdir)
        in_tok, out_tok = est_tokens(prompt), est_tokens(raw)
        return LaneResult(ok=target.exists(), diff=diff, files_written=files,
                          cost_usd=price(settings().nemotron_model, in_tok, out_tok),
                          input_tokens=in_tok, output_tokens=out_tok, raw=raw[-4000:])
