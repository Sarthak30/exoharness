from __future__ import annotations

import time

import httpx

from migrate.config import settings


def chat(messages: list[dict], max_tokens: int = 800, temperature: float = 0.2,
         retries: int = 4) -> str:
    s = settings()
    url = s.nemotron_base_url.rstrip("/") + "/chat/completions"
    body = {"model": s.nemotron_model, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature, "stream": False}
    last = ""
    for i in range(retries):
        try:
            r = httpx.post(url, json=body, timeout=90,
                           headers={"Authorization": f"Bearer {s.nebius_api_key}"})
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"] or ""
            last = f"{r.status_code}:{r.text[:200]}"
        except (httpx.HTTPError, KeyError, IndexError) as e:
            last = str(e)
        time.sleep(min(2 ** i, 12))
    return f"__error__ {last}"
