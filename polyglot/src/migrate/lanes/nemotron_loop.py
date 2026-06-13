from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import httpx

from migrate.config import settings
from migrate.lanes._common import git_diff, price
from migrate.lanes.base import ExecutorLane, Packet
from migrate.state import LaneResult

_TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                    "required": ["path"]}}},
    {"type": "function", "function": {"name": "list_files", "description": "List files in the workdir",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "write_file",
     "description": "Write/overwrite a file with full content",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                     "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_bash", "description": "Run a shell command in workdir",
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"]}}},
]

_SYS = ("You are a code-migration agent. Read context with tools, then call write_file to "
        "create the port at the requested path. Preserve behavior exactly. When the port is "
        "written and correct, reply with a short final message and no tool call.")


class NemotronLoopLane(ExecutorLane):
    name = "nemotron"

    def _safe(self, workdir: str, path: str) -> Path:
        p = (Path(workdir) / path).resolve()
        if not str(p).startswith(str(Path(workdir).resolve())):
            raise ValueError("path escapes workdir")
        return p

    def _exec(self, workdir: str, name: str, args: dict) -> str:
        try:
            if name == "read_file":
                p = self._safe(workdir, args["path"])
                return p.read_text()[:8000] if p.exists() else "FILE NOT FOUND"
            if name == "list_files":
                return "\n".join(sorted(
                    str(p.relative_to(workdir)) for p in Path(workdir).rglob("*")
                    if p.is_file() and ".git" not in p.parts))[:4000]
            if name == "write_file":
                p = self._safe(workdir, args["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(args["content"])
                return f"wrote {args['path']}"
            if name == "run_bash":
                r = subprocess.run(args["cmd"], shell=True, cwd=workdir,
                                   capture_output=True, text=True, timeout=60)
                return (r.stdout + r.stderr)[:4000]
        except Exception as e:
            return f"error: {e}"
        return "unknown tool"

    def _post(self, body: dict, retries: int = 5) -> dict:
        s = settings()
        url = s.nemotron_base_url.rstrip("/") + "/chat/completions"
        last = ""
        for i in range(retries):
            try:
                r = httpx.post(url, json=body, timeout=90,
                               headers={"Authorization": f"Bearer {s.nebius_api_key}"})
                if r.status_code == 200:
                    return r.json()
                last = f"{r.status_code}:{r.text[:160]}"
            except httpx.HTTPError as e:
                last = str(e)
            time.sleep(min(2 ** i, 15))
        return {"__error__": last}

    def run_agent(self, prompt: str, workdir: str, max_steps: int = 10,
                  timeout: int = 600) -> LaneResult:
        s = settings()
        msgs = [{"role": "system", "content": _SYS}, {"role": "user", "content": prompt}]
        in_tok = out_tok = 0
        raw = ""
        for _step in range(max_steps):
            resp = self._post({"model": s.nemotron_model, "messages": msgs, "tools": _TOOLS,
                               "tool_choice": "auto", "max_tokens": 2500, "temperature": 0.1,
                               "stream": False})
            if "__error__" in resp:
                raw += f"\n[api error] {resp['__error__']}"
                break
            u = resp.get("usage", {})
            in_tok += u.get("prompt_tokens", 0); out_tok += u.get("completion_tokens", 0)
            m = resp["choices"][0]["message"]
            msgs.append(m)
            calls = m.get("tool_calls") or []
            if not calls:
                raw += "\n" + (m.get("content") or "")
                break
            for c in calls:
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._exec(workdir, c["function"]["name"], args)
                raw += f"\n[{c['function']['name']}] {result[:200]}"
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result[:6000]})
        return LaneResult(ok="[api error]" not in raw,
                          cost_usd=price(s.nemotron_model, in_tok, out_tok),
                          input_tokens=in_tok, output_tokens=out_tok, raw=raw[-4000:])

    def migrate(self, packet: Packet, workdir: str, timeout: int = 600) -> LaneResult:
        from migrate.lanes.base import target_done
        r = self.run_agent(packet.build_prompt(), workdir, max_steps=14, timeout=timeout)
        diff, files = git_diff(workdir)
        r.ok = target_done(workdir, packet.target_path)
        r.diff, r.files_written = diff, files
        return r
