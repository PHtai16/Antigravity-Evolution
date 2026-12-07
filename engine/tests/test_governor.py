"""Tests for Global AI Usage Governor, budget hard-stop, retry guard, and session guards."""

from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.governor import (  # noqa: E402
    ManagedCLIRunner,
    UsageGovernor,
    classify_cli_error,
)
from engine.models import (  # noqa: E402
    BudgetConfig,
    HookInput,
    HookToolCall,
    UsageRecord,
    UsageSource,
)
from engine.store import EvolutionStore  # noqa: E402


@pytest.fixture
def governor(tmp_path: Path) -> UsageGovernor:
    """Provide a UsageGovernor backed by an isolated EvolutionStore."""
    store = EvolutionStore(root_dir=tmp_path / "gov-store")
    return UsageGovernor(
        store=store,
        budget=BudgetConfig(
            max_subagent_calls=3,
            max_invocations_per_turn=10,
            max_consecutive_errors=3,
            max_duplicate_reads=2,
            max_cli_retries=2,
        ),
    )


def test_duplicate_read_file_blocked_and_reset_after_edit(governor: UsageGovernor) -> None:
    """Repeated read_file on identical path/range is denied after threshold and reset on edit."""
    cid = "conv-dup-1"
    args = {"Path": "src/app.py", "StartLine": 1, "EndLine": 50}
    for _ in range(2):
        res = governor.evaluate_pre_tool_use(
            HookInput(conversationId=cid, toolCall=HookToolCall(name="read_file", args=args))
        )
        assert res["decision"] == "allow"

    blocked = governor.evaluate_pre_tool_use(
        HookInput(conversationId=cid, toolCall=HookToolCall(name="read_file", args=args))
    )
    assert blocked["decision"] == "deny"
    assert "already read" in blocked["reason"].lower()

    # Editing the file invalidates the cached read signature
    governor.record_post_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(name="edit_file", args={"Path": "src/app.py"}),
        )
    )
    after_edit = governor.evaluate_pre_tool_use(
        HookInput(conversationId=cid, toolCall=HookToolCall(name="read_file", args=args))
    )
    assert after_edit["decision"] == "allow"


def test_subagent_budget_reuse_and_model_routing_guard(governor: UsageGovernor) -> None:
    """Enforces subagent call budget, capability floor, and flash overwrite for lookup roles."""
    cid = "conv-sub-1"

    # Lookup researcher without Model is denied (Patch 1: no overwrite reliance)
    missing_model = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Role": "Doc Reader", "Prompt": "Read docs"},
            ),
        )
    )
    assert missing_model["decision"] == "deny"
    assert "flash" in missing_model["reason"].lower()

    # Lookup researcher passing Model='flash' explicitly is allowed
    res1 = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Role": "Doc Reader", "Model": "flash", "Prompt": "Read docs"},
            ),
        )
    )
    assert res1["decision"] == "allow"
    assert "overwrite" not in res1

    # Simulate active subagent recorded
    governor.record_post_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Role": "Doc Reader", "Prompt": "Read docs"},
            ),
        )
    )

    # Spawning the exact same read-only role again instead of send_message is blocked
    dup_spawn = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Role": "Doc Reader 2", "Prompt": "Read more"},
            ),
        )
    )
    assert dup_spawn["decision"] == "deny"
    assert "send_message" in dup_spawn["reason"]

    # Downgrading security-reviewer to flash_lite violates capability floor
    bad_model = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "security-reviewer",
                    "Role": "Security Audit",
                    "Model": "flash_lite",
                    "Prompt": "Audit auth boundaries",
                },
            ),
        )
    )
    assert bad_model["decision"] == "deny"

    # Exhaust subagent budget (max_subagent_calls=3; 1 already counted)
    for idx in range(2):
        ok = governor.evaluate_pre_tool_use(
            HookInput(
                conversationId=cid,
                toolCall=HookToolCall(
                    name="invoke_subagent",
                    args={
                        "TypeName": "software-developer",
                        "Role": f"Dev {idx}",
                        "Prompt": f"Implement stream {idx}",
                        "Workspace": "share",
                    },
                ),
            )
        )
        assert ok["decision"] == "allow"

    over_budget = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "qa-engineer", "Role": "QA", "Prompt": "Run QA"},
            ),
        )
    )
    assert over_budget["decision"] == "deny"
    assert "budget" in over_budget["reason"].lower()


def test_pre_invocation_circuit_breaker_and_hard_stop(governor: UsageGovernor) -> None:
    """Consecutive tool errors trip circuit breaker and terminate before next model invocation."""
    cid = "conv-cb-1"
    for idx in range(3):
        governor.record_post_tool_use(
            HookInput(
                conversationId=cid,
                toolCall=HookToolCall(name="run_command", args={"CommandLine": f"cmd {idx}"}),
                error="Command exited with code 1",
            )
        )

    pre_inv = governor.evaluate_pre_invocation(HookInput(conversationId=cid, invocationNum=2))
    assert pre_inv["terminationBehavior"] == "terminate"
    assert "circuit breaker" in pre_inv["injectSteps"][0]["errorMessage"]["userMessage"].lower()


def test_error_classification_and_retry_guard(governor: UsageGovernor) -> None:
    """Retryable errors retry within limit; auth/quota errors fail immediately without retry."""
    assert classify_cli_error("429 Too Many Requests rate limit") == "retryable"
    assert classify_cli_error("HTTP 401 Unauthorized invalid api key") == "non_retryable_auth"
    assert classify_cli_error("Weekly quota exhausted") == "non_retryable_quota"

    calls: list[list[str]] = []

    def fake_exec(cmd: list[str]) -> tuple[int, str, str]:
        calls.append(cmd)
        if len(calls) < 2:
            return (1, "", "503 Service Unavailable temporary error")
        return (0, '{"result": "ok", "input_tokens": 120, "output_tokens": 30}', "")

    runner = ManagedCLIRunner(governor=governor, executor=fake_exec, sleep_fn=lambda _: None)
    outcome = runner.run_prompt(
        prompt="Summarize status",
        task_id="task-1",
        agent_name="researcher",
        model="flash",
    )
    assert outcome.succeeded is True
    assert outcome.retry_count == 1
    assert len(calls) == 2

    # Non-retryable quota error must stop on first attempt
    calls.clear()

    def quota_fail(cmd: list[str]) -> tuple[int, str, str]:
        calls.append(cmd)
        return (1, "", "Quota exceeded for current 5h window")

    runner_q = ManagedCLIRunner(governor=governor, executor=quota_fail, sleep_fn=lambda _: None)
    q_outcome = runner_q.run_prompt(prompt="Hello", task_id="task-2", agent_name="researcher")
    assert q_outcome.succeeded is False
    assert q_outcome.retry_count == 0
    assert len(calls) == 1


def test_usage_report_never_fabricates_missing_quota(governor: UsageGovernor) -> None:
    """Usage report distinguishes measured vs unavailable telemetry cleanly."""
    governor.store.record_usage(
        UsageRecord(
            record_id="u1",
            provider="antigravity",
            model="gemini-4-hydrogen-high",
            agent_name="master-orchestrator",
            task_id="t1",
            session_id="s1",
            input_tokens=500,
            output_tokens=100,
            cache_read_tokens=1000,
            token_source=UsageSource.MEASURED,
            status="completed",
        )
    )
    report = governor.generate_usage_report()
    assert report.measured_input_tokens == 500
    assert report.measured_output_tokens == 100
    assert report.account_quota_remaining == "UNAVAILABLE"
