"""Central config: env keys (reused from ../inference/.env), model prices, thresholds."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[2]
# Keys live in the sibling χ-Bench repo per the plan; fall back to local .env.
ENV_CANDIDATES = [
    REPO_ROOT.parent / "inference" / ".env",
    REPO_ROOT / ".env",
]


def _load_env() -> None:
    """Parse the first existing .env into os.environ without overwriting set vars."""
    for path in ENV_CANDIDATES:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)
        return


_load_env()


class ModelPrice(BaseModel):
    input_per_mtok: float
    output_per_mtok: float


class Settings(BaseModel):
    # lanes
    anthropic_api_key: str = ""
    nebius_api_key: str = ""
    nemotron_base_url: str = ""
    nemotron_model: str = ""
    claude_model: str = "claude-sonnet-4-6"
    critic_model: str = "claude-opus-4-8"

    # routing / escalation
    nemotron_max_attempts: int = 2
    claude_max_attempts: int = 2
    infra_max_retries: int = 8
    difficulty_escalate_threshold: float = 0.6  # >= routes straight to Claude

    # sub-agents
    max_subagent_depth: int = 2
    max_subagent_concurrency: int = 4

    # parallel wave scheduler
    wave_concurrency: int = 4

    # circuit breaker
    breaker_failure_rate: float = 0.5  # rolling fail rate over window halts run
    breaker_window: int = 8
    breaker_human_queue_depth: int = 5

    # budget (USD); None = unbounded
    budget_usd: float | None = None

    prices: dict[str, ModelPrice] = {}


@lru_cache
def settings() -> Settings:
    s = Settings(
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        nebius_api_key=os.environ.get("NEBIUS_API_KEY", ""),
        nemotron_base_url=os.environ.get("NEMOTRON_BASE_URL", ""),
        nemotron_model=os.environ.get("NEMOTRON_MODEL", ""),
    )
    prices_path = REPO_ROOT / "configs" / "prices.yaml"
    if prices_path.exists():
        raw = yaml.safe_load(prices_path.read_text()) or {}
        s.prices = {k: ModelPrice(**v) for k, v in raw.items()}
    return s
