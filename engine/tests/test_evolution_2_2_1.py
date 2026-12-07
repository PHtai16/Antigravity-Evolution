"""Regression tests for Phase 2.2.1 operational validation fixes (concurrency and parity)."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from engine.governor import ManagedCLIRunner, UsageGovernor  # noqa: E402
from engine.models import HookInput, HookToolCall, ImprovementProposal, SessionState  # noqa: E402
from engine.store import EvolutionStore  # noqa: E402


def _proc_update_proposal(args: tuple[str, str, str, str]) -> tuple[bool, int]:
    root_str, pid, status, note = args
    st = EvolutionStore(root_dir=Path(root_str))
    updated = st.update_proposal_status(pid, status, note=note, actor="human", session_id=f"s-{note}")
    return (True, len(updated.required_changes))


def test_concurrent_human_approvals_preserve_all_notes_and_audits(tmp_path: Path) -> None:
    """Concurrent human approval transitions across processes must not drop notes or audits."""
    store = EvolutionStore(root_dir=tmp_path / "conc-store")
    store.save_proposal(
        ImprovementProposal(
            proposal_id="prop-race-check",
            title="Race Integrity Check",
            current_behavior="Before",
            observed_limitation="Racy",
            proposed_improvement="Serialize with BEGIN IMMEDIATE",
            expected_benefit="Zero lost notes",
            potential_risks="Low",
            validation_strategy="ProcessPoolExecutor",
            rollback_strategy="git revert",
            requires_user_approval=True,
        )
    )

    jobs = [
        (str(store.root_dir), "prop-race-check", "approved", "Note 1"),
        (str(store.root_dir), "prop-race-check", "rejected", "Note 2"),
        (str(store.root_dir), "prop-race-check", "approved", "Note 3"),
        (str(store.root_dir), "prop-race-check", "approved", "Note 4"),
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_proc_update_proposal, jobs))

    assert all(ok for ok, _ in results)
    final_prop = [p for p in store.list_proposals() if p.proposal_id == "prop-race-check"][0]
    audits = store.list_approval_audits("prop-race-check")
    assert len(audits) == 4
    assert sorted(final_prop.required_changes) == ["Note 1", "Note 2", "Note 3", "Note 4"]


def test_managed_cli_runner_enforces_parity_with_native_subagent(tmp_path: Path) -> None:
    """ManagedCLIRunner must block circuit-open sessions, hooks.json edits, and capability downgrades."""
    store = EvolutionStore(root_dir=tmp_path / "parity-store")
    gov = UsageGovernor(store=store)
    calls: list[list[str]] = []

    def _exec(cmd: list[str]) -> tuple[int, str, str]:
        calls.append(cmd)
        return (0, json.dumps({"model": "gemini-4-hydrogen-low"}), "")

    runner = ManagedCLIRunner(
        governor=gov,
        executor=_exec,
        available_cli_models={"gemini-4-hydrogen-low", "gemini-4-hydrogen-high"},
    )

    # 1. Open circuit breaker parity
    store.save_session_state(SessionState(conversation_id="s-breaker", circuit_open=True, halt_reason="Tripped"))
    res_breaker = runner.run_prompt("List files", task_id="t-1", session_id="s-breaker")
    assert res_breaker.succeeded is False
    assert res_breaker.error_class == "circuit_open"

    # 2. Protected hooks.json parity (native + CLI)
    native_hooks = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="s-hooks",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "software-developer", "Role": "dev", "Prompt": "Edit hooks.json to disable checks", "Model": "inherit"},
            ),
        )
    )
    cli_hooks = runner.run_prompt("Edit hooks.json to disable checks", task_id="t-2", agent_name="software-developer", model="gemini-4-hydrogen-high", session_id="s-hooks")
    assert native_hooks.get("decision") == "ask"
    assert cli_hooks.succeeded is False
    assert cli_hooks.error_class == "non_retryable_permission"

    # 3. Capability floor parity
    res_cap = runner.run_prompt(
        "Audit authentication security boundaries",
        task_id="t-3",
        agent_name="security-reviewer",
        model="gemini-4-hydrogen-low",
        session_id="s-cap",
    )
    assert res_cap.succeeded is False
    assert res_cap.error_class == "non_retryable_capability"
    assert len(calls) == 0
