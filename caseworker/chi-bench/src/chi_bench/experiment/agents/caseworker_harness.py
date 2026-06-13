"""Harbor agent harness for actava (Opus planner + Sonnet executor + memory).

Installs the ``anthropic`` + ``mcp`` SDKs into the container venv, then exec's
the actava runner module as the agent user. Anthropic-only: the runner forwards
``ANTHROPIC_API_KEY`` and never touches another provider.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.agents.installed.base import BaseInstalledAgent, CliFlag, with_prompt_template

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

logger = logging.getLogger(__name__)

# In-container path the LSTMMemoryManager reads from; the install() step uploads
# distill/weights/lstm_controller.pt here (no image rebuild needed).
_LSTM_WEIGHTS_DIR = "/workspace/actava-weights"
_LSTM_WEIGHTS_NAME = "lstm_controller.pt"
_HOST_WEIGHTS_PATH = Path(
    os.environ.get(
        "CASEWORKER_LSTM_HOST_WEIGHTS",
        "distill/weights/lstm_controller.pt",
    )
)


class CaseworkerHarness(BaseInstalledAgent):
    """Runs the actava planner/executor/memory loop inside a Harbor container."""

    SUPPORTS_ATIF: bool = False

    CLI_FLAGS = [
        CliFlag(
            "max_turns", cli="--max-turns", type="int", default=10, env_fallback="CASEWORKER_MAX_TURNS"
        ),
        CliFlag(
            "planner_effort",
            cli="--planner-effort",
            type="str",
            default="medium",
            env_fallback="CASEWORKER_PLANNER_EFFORT",
        ),
        CliFlag(
            "executor_effort",
            cli="--executor-effort",
            type="str",
            default="medium",
            env_fallback="CASEWORKER_EXECUTOR_EFFORT",
        ),
    ]

    @staticmethod
    def name() -> str:
        return "caseworker"

    def get_version_command(self) -> str | None:
        return (
            "uv pip show --python /workspace/.venv anthropic 2>/dev/null "
            "| grep '^Version:' | cut -d' ' -f2"
        )

    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(
            environment,
            command="uv pip install --no-cache-dir --python /workspace/.venv anthropic mcp",
        )
        # Task fixtures invoke `python -m healthverse.verifier.task_runtime`
        # but the image ships `chi_bench`. Symlink so the dotted path resolves.
        await self.exec_as_root(
            environment,
            command=(
                "SP=$(/workspace/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])') "
                "&& ln -sfn /workspace/src/chi_bench \"$SP/healthverse\""
            ),
        )
        # Stub handbook if missing (gated dataset). Single-line content tells the
        # planner to stop trying to read it and proceed with general knowledge.
        await self.exec_as_root(
            environment,
            command=(
                "HB=/workspace/skills/managed-care-operations-handbook; "
                "mkdir -p $HB; "
                "[ -f $HB/SKILL.md ] || printf '# Handbook unavailable in this environment.\\n"
                "Proceed using general managed-care knowledge and the MCP tools. "
                "Do not retry reading this file.\\n' > $HB/SKILL.md"
            ),
        )
        await self.exec_as_root(
            environment,
            command=f"mkdir -p {_LSTM_WEIGHTS_DIR} && chmod 755 {_LSTM_WEIGHTS_DIR}",
        )
        target = f"{_LSTM_WEIGHTS_DIR}/{_LSTM_WEIGHTS_NAME}"
        if _HOST_WEIGHTS_PATH.exists():
            try:
                await environment.upload_file(_HOST_WEIGHTS_PATH, target)
                # Torch + sentence-transformers are needed at runtime when the
                # LSTM manager actually loads. Install them only when weights
                # are present, so the frontier baseline image stays slim.
                # Install torch CPU-only + numpy. Skip sentence-transformers
                # (LSTMMemoryManager falls back to deterministic hashing embed).
                await self.exec_as_root(
                    environment,
                    command=(
                        "uv pip install --no-cache-dir --python /workspace/.venv "
                        "--index-url https://download.pytorch.org/whl/cpu "
                        "torch "
                        "&& uv pip install --no-cache-dir --python /workspace/.venv numpy"
                    ),
                )
                await self.exec_as_root(
                    environment,
                    command=f"chmod -R a+rX {_LSTM_WEIGHTS_DIR}",
                )
                logger.info("actava: uploaded LSTM weights to %s", target)
            except Exception as exc:  # noqa: BLE001
                logger.warning("actava: failed to upload LSTM weights (%s)", exc)
        else:
            logger.info(
                "actava: host weights %s missing; skipping LSTM upload", _HOST_WEIGHTS_PATH
            )

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        mcp_url = next((s.url for s in self.mcp_servers if s.url), "")
        if not mcp_url:
            raise RuntimeError(
                "No MCP server URL found in task config. "
                "Ensure task.toml defines an MCP server with a URL."
            )

        api_key = self._extra_env.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is required for actava (planner/executor/memory "
                "and the judge all run on Anthropic)."
            )

        env: dict[str, str] = {
            "ANTHROPIC_API_KEY": api_key,
            "CASEWORKER_MAX_TURNS": str(self._resolved_flags.get("max_turns", 20)),
            "CASEWORKER_PLANNER_EFFORT": str(self._resolved_flags.get("planner_effort", "high")),
            "CASEWORKER_EXECUTOR_EFFORT": str(self._resolved_flags.get("executor_effort", "medium")),
            "CASEWORKER_LSTM_WEIGHTS_DIR": _LSTM_WEIGHTS_DIR,
            "CASEWORKER_LSTM_WEIGHTS": f"{_LSTM_WEIGHTS_DIR}/{_LSTM_WEIGHTS_NAME}",
            "CASEWORKER_MEMORY_MODE": os.environ.get("CASEWORKER_MEMORY_MODE", "frontier"),
            # uv pip install of torch may clobber the editable .pth; force the
            # source path in via PYTHONPATH so chi_bench imports survive.
            "PYTHONPATH": "/workspace/src",
        }

        # Harbor merges self._extra_env *over* the env we pass, so strip
        # ANTHROPIC_API_KEY out of the extras for this exec (we already forward
        # the resolved value above) and restore it afterwards.
        saved_extra_env = self._extra_env
        self._extra_env = {k: v for k, v in saved_extra_env.items() if k != "ANTHROPIC_API_KEY"}

        escaped = shlex.quote(instruction)
        try:
            await self.exec_as_agent(
                environment,
                command=(
                    f"echo {escaped} > /tmp/instruction.md && "
                    "PYTHONPATH=/workspace/src "
                    "/workspace/.venv/bin/python -m chi_bench.experiment.agents.caseworker_runner "
                    "--instruction-file /tmp/instruction.md "
                    f"--mcp-url {shlex.quote(mcp_url)} "
                    "2>&1 | tee /logs/agent/run_log.txt"
                ),
                env=env,
            )
        finally:
            self._extra_env = saved_extra_env

    def populate_context_post_run(self, context: AgentContext) -> None:
        result_path = self.logs_dir / "run_result.json"
        if not result_path.exists():
            return
        try:
            data: dict[str, Any] = json.loads(result_path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            logger.debug("failed to read %s: %s", result_path, exc)
            return
        if (v := data.get("input_tokens")) is not None:
            context.n_input_tokens = v
        if (v := data.get("output_tokens")) is not None:
            context.n_output_tokens = v
        if (v := data.get("cached_tokens")) is not None:
            context.n_cache_tokens = v
        if (v := data.get("cost_usd")) is not None:
            context.cost_usd = v
