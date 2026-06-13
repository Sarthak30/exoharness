from __future__ import annotations

import subprocess
import time

from migrate.config import settings

_TRANSIENT = ["unexpected server error", "unknownerror", "rate limit", "429",
              "overloaded", "503", "502", "timeout", "connection error", "econnrefused"]


def is_transient(raw: str, rc: int) -> bool:
    low = raw.lower()
    return rc != 0 or any(m in low for m in _TRANSIENT)


def with_retry(fn, attempts: int = 3):
    last = None
    for i in range(attempts):
        res = fn()
        if res.ok or not is_transient(res.raw, 0):
            return res
        last = res
        time.sleep(1.5 * (i + 1))
    return last


def git_diff(workdir: str) -> tuple[str, list[str]]:
    subprocess.run(["git", "add", "-A"], cwd=workdir, capture_output=True)
    diff = subprocess.run(["git", "diff", "--cached"], cwd=workdir,
                          capture_output=True, text=True).stdout
    names = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=workdir,
                           capture_output=True, text=True).stdout.split()
    return diff, names


def price(model: str, in_tok: int, out_tok: int) -> float:
    p = settings().prices.get(model)
    if not p:
        return 0.0
    return in_tok / 1e6 * p.input_per_mtok + out_tok / 1e6 * p.output_per_mtok


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)
