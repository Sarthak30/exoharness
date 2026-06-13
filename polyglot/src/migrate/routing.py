from __future__ import annotations

import re

from migrate.config import settings
from migrate.state import Lane

_HARD = [r"\basync\b", r"\bawait\b", r"\byield\b", r"@\w+", r"\bmetaclass\b",
         r"\bthreading\b", r"\basyncio\b", r"\bre\.", r"\bstruct\b", r"\bctypes\b",
         r"\bglobal\b", r"\bnonlocal\b", r"\b__\w+__\b"]


def difficulty(source_code: str, dep_count: int) -> float:
    loc = source_code.count("\n") + 1
    score = min(loc / 120, 0.4)
    score += min(dep_count * 0.08, 0.3)
    hits = sum(bool(re.search(p, source_code)) for p in _HARD)
    score += min(hits * 0.1, 0.4)
    return min(score, 1.0)


def pick_lane(source_code: str, dep_count: int, attempts: int) -> Lane:
    if attempts >= settings().nemotron_max_attempts:
        return "claude"
    return "claude" if difficulty(source_code, dep_count) >= \
        settings().difficulty_escalate_threshold else "nemotron"
