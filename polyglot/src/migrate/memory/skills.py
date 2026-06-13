from __future__ import annotations

import json
import re

from migrate.lanes.nemotron_chat import chat

_PROMPT = """You distill a reusable code-migration SKILL from one successful port.
Return ONLY JSON: {{"name": kebab-case-id, "trigger": "when to apply this", "recipe": "1-3 step how-to"}}

Porting {pair}. Source:
```
{src}
```
Produced target:
```
{tgt}
```"""


def distill(lang_pair: str, qualname: str, source_code: str, target_code: str) -> dict | None:
    out = chat([{"role": "user", "content": _PROMPT.format(
        pair=lang_pair, src=source_code[:1500], tgt=target_code[:1500])}], max_tokens=400)
    if out.startswith("__error__"):
        return None
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    if "name" not in d or "recipe" not in d:
        return None
    d["example"] = f"# {qualname}\n## from\n{source_code[:600]}\n## to\n{target_code[:600]}"
    d.setdefault("trigger", qualname)
    return d
