"""Lazy-loaded ManagedCLIRunner wrapper around agy CLI invocations."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING

from engine._models._primitives import ModelTier, UsageSource, utc_now_iso
from engine.guards_core import (
    PROTECTED_DELEGATION_PROMPT_RE as _PROTECTED_DELEGATION_PROMPT_RE,
    check_safety_gates as _shared_check_safety_gates,
    classify_cli_error,
)
from engine.redactor import redact_text
from engine.routing import route_agent_task

if TYPE_CHECKING:
    from engine.governor import UsageGovernor
    from engine.models import CLIRunOutcome

logger = logging.getLogger(__name__)

_MODEL_TIER_RANK: dict[ModelTier, int] = {
    ModelTier.LOCAL: 0,
    ModelTier.FLASH_LITE: 1,
    ModelTier.FLASH: 2,
    ModelTier.STRONG: 3,
}

from engine import models as _m

def _cli_model_tier(model: str) -> ModelTier:
    """Map an agy CLI model identifier to abstract ModelTier for parity checks."""
    low = model.strip().lower()
    if "lite" in low:
        return ModelTier.FLASH_LITE
    if "low" in low or "flash" in low:
        return ModelTier.FLASH
    return ModelTier.STRONG


def _default_cli_executor(cmd: list[str]) -> tuple[int, str, str]:
    """Run an Antigravity CLI command synchronously without shell interpolation."""
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    return (completed.returncode, completed.stdout, completed.stderr)


class ManagedCLIRunner:
    """Budget-checked, session-reusing wrapper around agy.exe CLI invocations."""

    def __init__(
        self,
        governor: UsageGovernor,
        cli_binary: str | None = None,
        executor: Callable[[list[str]], tuple[int, str, str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        available_cli_models: set[str] | None = None,
    ) -> None:
        """Initialize ManagedCLIRunner with UsageGovernor and optional mock executor."""
        self.governor = governor
        self.cli_binary = cli_binary or str(Path.home() / ".gemini" / "bin" / "agy.exe")
        self.executor = executor or _default_cli_executor
        self.sleep_fn = sleep_fn
        self.available_cli_models = available_cli_models

    def run_prompt(
        self,
        prompt: str,
        task_id: str,
        agent_name: str = "master-orchestrator",
        model: str = "gemini-4-hydrogen-low",
        session_id: str | None = None,
        effort: str = "medium",
    ) -> CLIRunOutcome:
        """Execute a single controlled CLI call with safety, budget guard, and retry classification."""
        safety = _shared_check_safety_gates("run_command", {"CommandLine": prompt})
        if safety is not None or _PROTECTED_DELEGATION_PROMPT_RE.search(prompt):
            return _m.CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr="DestructiveGuard: ManagedCLIRunner blocked prompt targeting destructive disk/git-history command.",
                error_class="non_retryable_permission",
                session_id=session_id or "",
            )

        if self.available_cli_models is not None and model not in self.available_cli_models:
            logger.warning("Rejected CLI run_prompt: model %r not in available_cli_models", model)
            return _m.CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr=f"CLI model {model!r} is not configured in available_cli_models.",
                error_class="non_retryable_config",
                session_id=session_id or "",
            )

        state = self.governor.store.get_session_state(session_id or task_id)
        if state.circuit_open:
            return _m.CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr=f"UsageGovernor circuit breaker open: {state.halt_reason}",
                error_class="circuit_open",
                session_id=session_id or "",
            )

        norm_role = agent_name.strip().lower()
        effective_role = "researcher" if norm_role in {"", "master-orchestrator"} else norm_role
        cli_tier = _cli_model_tier(model)
        route_dec = route_agent_task(
            role=effective_role,
            task_description=prompt,
            requested_model=cli_tier,
        )
        if _MODEL_TIER_RANK[cli_tier] < _MODEL_TIER_RANK[route_dec.recommended_model]:
            logger.warning(
                "Blocked CLI capability downgrade role=%s model=%s required=%s",
                norm_role,
                model,
                route_dec.recommended_model.value,
            )
            return _m.CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr=(
                    f"UsageGovernor capability guard: Role '{norm_role}' / task requires "
                    f"'{route_dec.recommended_model.value}' (cannot run on {model!r})."
                ),
                error_class="non_retryable_capability",
                session_id=session_id or "",
            )

        if state.cli_calls >= self.governor.budget.max_cli_calls_per_session:
            return _m.CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr="CLI budget exhausted before execution.",
                error_class="budget_hard_stop",
                session_id=session_id or "",
            )

        cmd = [
            self.cli_binary,
            "-p",
            prompt,
            "--model",
            model,
            "--effort",
            effort,
            "--output-format",
            "json",
        ]
        if session_id:
            cmd.extend(["--conversation", session_id])

        start_ts = utc_now_iso()
        retries = 0
        max_retries = self.governor.budget.max_cli_retries
        exit_code = 1
        stdout = ""
        stderr = ""
        err_class = ""

        while True:
            state.cli_calls += 1
            self.governor.store.save_session_state(state)
            exit_code, stdout, stderr = self.executor(cmd)
            if exit_code == 0:
                err_class = ""
                break
            err_class = classify_cli_error(stderr or stdout)
            if err_class != "retryable" or retries >= max_retries:
                break
            retries += 1
            self.sleep_fn(min(8.0, 0.5 * (2 ** (retries - 1))))

        in_tok: int | None = None
        out_tok: int | None = None
        cache_tok: int | None = None
        actual_model = "UNKNOWN"
        observed_cid = session_id or ""
        token_src = UsageSource.UNAVAILABLE
        if stdout.strip().startswith("{"):
            try:
                parsed = json.loads(stdout)
                if isinstance(parsed, dict):
                    usage_obj = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else parsed
                    if "input_tokens" in usage_obj:
                        in_tok = int(usage_obj["input_tokens"])
                        token_src = UsageSource.PROVIDER_REPORTED
                    if "output_tokens" in usage_obj:
                        out_tok = int(usage_obj["output_tokens"])
                        token_src = UsageSource.PROVIDER_REPORTED
                    if "cache_read_tokens" in usage_obj:
                        cache_tok = int(usage_obj["cache_read_tokens"])
                    if parsed.get("conversation_id"):
                        observed_cid = str(parsed["conversation_id"])
                    if parsed.get("model"):
                        actual_model = str(parsed["model"])
                    elif exit_code == 0:
                        actual_model = model
            except json.JSONDecodeError:
                pass
        elif exit_code == 0:
            actual_model = model

        key_suffix = f"{task_id}-{observed_cid or 'local'}"
        self.governor.store.record_usage(
            _m.UsageRecord(
                record_id=f"cli-use-{key_suffix}",
                provider="antigravity-cli",
                model=model,
                agent_name=agent_name,
                task_id=task_id,
                session_id=observed_cid or task_id,
                start_time=start_ts,
                end_time=utc_now_iso(),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=cache_tok,
                token_source=token_src,
                requested_model=model,
                resolved_model=model,
                actual_execution_model=actual_model,
                retry_count=retries,
                status="completed" if exit_code == 0 else (err_class or "failed"),
            )
        )
        self.governor.store.record_cost_entry(
            _m.CostLedgerEntry(
                entry_id=f"cost-cli-{key_suffix}",
                conversation_id=observed_cid or task_id,
                task_id=task_id,
                agent_name=agent_name,
                model=actual_model if actual_model != "UNKNOWN" else model,
                requested_model=model,
                resolved_model=model,
                actual_execution_model=actual_model,
                workflow_phase="execution",
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=cache_tok,
                token_source=token_src,
                model_calls=1 + retries,
                subagent_calls=0,
                retry_count=retries,
                error_count=retries + (0 if exit_code == 0 else 1),
                succeeded=(exit_code == 0),
            )
        )

        return _m.CLIRunOutcome(
            succeeded=(exit_code == 0),
            exit_code=exit_code,
            stdout=stdout,
            stderr=redact_text(stderr),
            retry_count=retries,
            error_class=err_class,
            session_id=observed_cid,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
