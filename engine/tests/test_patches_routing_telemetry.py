"""Tests for Patch 1 (explicit Model Routing without overwrite) and Patch 2 (idempotent Telemetry Attribution)."""

import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.governor import ManagedCLIRunner, UsageGovernor  # noqa: E402
from engine.models import BudgetConfig, HookInput, HookToolCall, ModelTier  # noqa: E402
from engine.routing import route_agent_task  # noqa: E402
from engine.store import EvolutionStore  # noqa: E402
from engine.transcript_analyzer import analyze_and_record  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore."""
    return EvolutionStore(root_dir=tmp_path / "patch-store")


@pytest.fixture
def governor(store: EvolutionStore) -> UsageGovernor:
    """Provide a UsageGovernor with bounded test limits."""
    return UsageGovernor(
        store=store,
        budget=BudgetConfig(
            max_subagent_calls=4,
            max_consecutive_errors=3,
            max_duplicate_reads=2,
            max_routing_denies=2,
        ),
    )


# --- Patch 1: Model Routing Tests (7 scenarios) ---


def test_patch1_lightweight_task_missing_model_is_denied(governor: UsageGovernor) -> None:
    """1. Lightweight reading/classification without explicit Model is denied without consuming budget."""
    res = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId="p1-c1",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Role": "Doc Reader", "Prompt": "Read and summarize module docs"},
            ),
        )
    )
    assert res["decision"] == "deny"
    assert "overwrite" not in res
    assert "flash" in res["reason"].lower()
    # Budget must NOT be consumed on deny
    assert governor.store.get_session_state("p1-c1").subagent_calls == 0


def test_patch1_lightweight_task_with_flash_allowed(governor: UsageGovernor) -> None:
    """2. Lightweight reading task passing Model='flash' explicitly is allowed."""
    res = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId="p1-c2",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "researcher",
                    "Role": "Doc Reader",
                    "Model": "flash",
                    "Prompt": "Read and summarize two files",
                },
            ),
        )
    )
    assert res["decision"] == "allow"
    assert "overwrite" not in res
    assert governor.store.get_session_state("p1-c2").subagent_calls == 1


def test_patch1_classification_task_with_flash_lite_allowed(governor: UsageGovernor) -> None:
    """3. Pure classification/metadata extraction passing Model='flash_lite' is allowed."""
    res = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId="p1-c3",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "researcher",
                    "Role": "Log Classifier",
                    "Model": "flash_lite",
                    "Prompt": "Classify error tags and extract metadata fields",
                },
            ),
        )
    )
    assert res["decision"] == "allow"
    assert governor.store.get_session_state("p1-c3").subagent_calls == 1


def test_patch1_complex_task_requires_strong_model(governor: UsageGovernor) -> None:
    """4. Architecture, security, and complex bug tasks refuse flash/flash_lite and allow strong."""
    denied = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId="p1-c4",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "planner-architect",
                    "Role": "Architect",
                    "Model": "flash",
                    "Prompt": "Design distributed auth architecture",
                },
            ),
        )
    )
    assert denied["decision"] == "deny"

    allowed = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId="p1-c4",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "planner-architect",
                    "Role": "Architect",
                    "Model": "inherit",
                    "Prompt": "Design distributed auth architecture",
                },
            ),
        )
    )
    assert allowed["decision"] == "allow"


def test_patch1_invalid_model_rejected_and_unavailable_flash_handled(governor: UsageGovernor) -> None:
    """5. Invalid Model values are denied; unavailable flash/flash_lite falls back safely."""
    bad = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId="p1-c5",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "researcher",
                    "Model": "non-existent-model-xyz",
                    "Prompt": "Read docs",
                },
            ),
        )
    )
    assert bad["decision"] == "deny"
    assert "invalid" in bad["reason"].lower()

    # If runtime config marks flash/flash_lite unavailable, lightweight omitted model is not trapped in deny loop
    gov_no_flash = UsageGovernor(
        store=governor.store,
        budget=BudgetConfig(available_subagent_models=["inherit", "pro"]),
    )
    fallback = gov_no_flash.evaluate_pre_tool_use(
        HookInput(
            conversationId="p1-c5b",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Prompt": "Read docs"},
            ),
        )
    )
    assert fallback["decision"] == "allow"


def test_patch1_unknown_complexity_defaults_conservatively_to_strong() -> None:
    """6. Ambiguous/unknown complexity on general dev/unknown roles does not downgrade to flash_lite."""
    decision = route_agent_task(
        role="software-developer",
        task_description="Handle miscellaneous changes in core module",
    )
    assert decision.recommended_model == ModelTier.STRONG

    unknown_role = route_agent_task(
        role="custom-specialist",
        task_description="Investigate unexpected behavior in subsystem X",
    )
    assert unknown_role.recommended_model == ModelTier.STRONG


def test_patch1_retry_after_deny_does_not_exceed_budget_or_loop_infinitely(
    governor: UsageGovernor,
) -> None:
    """7. Main Agent retry with Flash succeeds on budget=1; repeated wrong calls hit routing loop guard."""
    cid = "p1-c7"
    first = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Prompt": "Summarize API docs"},
            ),
        )
    )
    assert first["decision"] == "deny"
    assert governor.store.get_session_state(cid).subagent_calls == 0

    retry_ok = governor.evaluate_pre_tool_use(
        HookInput(
            conversationId=cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "researcher", "Model": "flash", "Prompt": "Summarize API docs"},
            ),
        )
    )
    assert retry_ok["decision"] == "allow"
    assert governor.store.get_session_state(cid).subagent_calls == 1

    # Repeated omitted-Model denials trip circuit breaker after max_routing_denies=2 (no infinite loop)
    cid_loop = "p1-c7-loop"
    for _ in range(2):
        r = governor.evaluate_pre_tool_use(
            HookInput(
                conversationId=cid_loop,
                toolCall=HookToolCall(
                    name="invoke_subagent",
                    args={"TypeName": "researcher", "Prompt": "Summarize API docs"},
                ),
            )
        )
        assert r["decision"] == "deny"
    assert governor.store.get_session_state(cid_loop).circuit_open is True


def test_patch1_managed_cli_runner_checks_available_models(governor: UsageGovernor) -> None:
    """ManagedCLIRunner refuses unconfigured CLI model instead of assuming flash exists in agy models."""
    calls: list[list[str]] = []

    def fake_exec(cmd: list[str]) -> tuple[int, str, str]:
        calls.append(cmd)
        return (0, "{}", "")

    runner = ManagedCLIRunner(
        governor=governor,
        executor=fake_exec,
        available_cli_models={"gemini-4-hydrogen-low", "gemini-4-hydrogen-high"},
    )
    bad = runner.run_prompt(prompt="Hi", task_id="cli-1", model="flash")
    assert bad.succeeded is False
    assert bad.error_class == "non_retryable_config"
    assert len(calls) == 0


# --- Patch 2: Telemetry Attribution & Upsert Tests (8 scenarios) ---


def test_patch2_main_agent_transcript_attributed_to_master(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """1. Transcript with USER_INPUT is attributed to master-orchestrator."""
    t_path = tmp_path / "main.jsonl"
    t_path.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "Inspect config"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-4-hydrogen-high", "input_tokens": 500, "output_tokens": 50, "cache_read_tokens": 1000}),
        ]),
        encoding="utf-8",
    )
    res = analyze_and_record(store, t_path, conversation_id="main-conv-1")
    assert res["agent_name"] == "master-orchestrator"
    stats = {s["agent_name"]: s for s in store.get_agent_stats()}
    assert stats["master-orchestrator"]["total_input_tokens"] == 500


def test_patch2_subagent_transcript_attributed_via_parent_link(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """2. Subagent transcript without USER_INPUT resolves its role from sibling parent transcript."""
    brain_root = tmp_path / "brain"
    parent_id = "parent-uuid-1111"
    sub_id = "sub-uuid-2222"

    parent_log = brain_root / parent_id / ".system_generated" / "logs" / "transcript.jsonl"
    parent_log.parent.mkdir(parents=True, exist_ok=True)
    parent_log.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Do work"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "\"researcher\"", "Model": "\"flash\""}}]}),
            json.dumps({"step_index": 2, "type": "GENERIC", "status": "DONE", "content": f"Created the following subagent:\n{{\n  \"conversationId\": \"{sub_id}\"\n}}"}),
        ]),
        encoding="utf-8",
    )

    sub_log = brain_root / sub_id / ".system_generated" / "logs" / "transcript.jsonl"
    sub_log.parent.mkdir(parents=True, exist_ok=True)
    sub_log.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": f"[Message] sender={parent_id} priority=HIGH content=Read files"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-3.8-flash-tiered", "input_tokens": 800, "output_tokens": 90, "cache_read_tokens": 200}),
        ]),
        encoding="utf-8",
    )

    res = analyze_and_record(store, sub_log, conversation_id=sub_id)
    assert res["agent_name"] == "researcher"
    stats = {s["agent_name"]: s for s in store.get_agent_stats()}
    assert "researcher" in stats
    assert "master-orchestrator" not in stats
    assert stats["researcher"]["total_input_tokens"] == 800


def test_patch2_reanalyzing_same_transcript_is_idempotent(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """3. Analyzing the exact same transcript repeatedly never duplicates or inflates tokens."""
    t_path = tmp_path / "repeat.jsonl"
    t_path.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Task A"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-4-hydrogen-high", "input_tokens": 1000, "output_tokens": 100, "cache_read_tokens": 2000}),
        ]),
        encoding="utf-8",
    )
    analyze_and_record(store, t_path, conversation_id="conv-idem-1")
    analyze_and_record(store, t_path, conversation_id="conv-idem-1")
    analyze_and_record(store, t_path, conversation_id="conv-idem-1")

    report = UsageGovernor(store=store).generate_usage_report()
    assert report.total_runs == 1
    assert report.total_usage_records == 1
    assert report.measured_input_tokens == 1000
    assert report.measured_output_tokens == 100


def test_patch2_two_subagents_in_same_parent_conversation(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """4. Two subagent calls in one parent conversation are tracked distinctly without token double-counting."""
    t_path = tmp_path / "two_subs.jsonl"
    t_path.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Build and test"}),
            json.dumps({
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "model": "gemini-4-hydrogen-high",
                "input_tokens": 2000,
                "output_tokens": 300,
                "tool_calls": [
                    {"name": "invoke_subagent", "args": {"TypeName": "researcher", "Model": "flash"}},
                    {"name": "invoke_subagent", "args": {"TypeName": "qa-engineer", "Model": "flash"}},
                ],
            }),
        ]),
        encoding="utf-8",
    )
    analyze_and_record(store, t_path, conversation_id="conv-two-subs")
    analyze_and_record(store, t_path, conversation_id="conv-two-subs")

    stats = {s["agent_name"]: s for s in store.get_agent_stats()}
    assert stats["master-orchestrator"]["runs"] == 1
    assert stats["researcher"]["runs"] == 1
    assert stats["qa-engineer"]["runs"] == 1
    report = UsageGovernor(store=store).generate_usage_report()
    assert report.measured_input_tokens == 2000


def test_patch2_transcript_missing_role_falls_back_safely(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """5. Partial/truncated transcript without USER_INPUT or sender falls back to unknown-agent."""
    t_path = tmp_path / "no_role.jsonl"
    t_path.write_text(
        json.dumps({"step_index": 0, "type": "PLANNER_RESPONSE", "status": "DONE", "content": "Partial"}),
        encoding="utf-8",
    )
    res = analyze_and_record(store, t_path, conversation_id="conv-unknown")
    assert res["agent_name"] == "unknown-agent"
    stats = {s["agent_name"]: s for s in store.get_agent_stats()}
    assert "unknown-agent" in stats


def test_patch2_multiple_stop_hooks_upsert_without_double_counting(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """6. Multiple Stop turns updating the same transcript upsert session metrics cleanly."""
    t_path = tmp_path / "multi_stop.jsonl"
    t_path.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Multi-turn"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "input_tokens": 400, "output_tokens": 40}),
        ]),
        encoding="utf-8",
    )
    analyze_and_record(store, t_path, conversation_id="conv-ms-1")

    # Turn 2 appends a step to the same transcript
    with t_path.open("a", encoding="utf-8") as f:
        f.write("\n" + json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "status": "DONE", "input_tokens": 600, "output_tokens": 60}))
    analyze_and_record(store, t_path, conversation_id="conv-ms-1")

    report = UsageGovernor(store=store).generate_usage_report()
    assert report.total_runs == 1
    assert report.total_usage_records == 1
    # Cumulative total for the conversation is 1000 (not 400 + 1000 = 1400!)
    assert report.measured_input_tokens == 1000
    assert report.measured_output_tokens == 100
    assert report.total_steps == 3


def test_patch2_null_token_data_never_fabricated(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """7. Transcript without token fields keeps tokens None/unavailable without fabrication."""
    t_path = tmp_path / "no_tok.jsonl"
    t_path.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "No tokens"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE"}),
        ]),
        encoding="utf-8",
    )
    res = analyze_and_record(store, t_path, conversation_id="conv-notok")
    assert res["input_tokens"] is None
    assert res["output_tokens"] is None
    usages = store.list_usage()
    assert len(usages) == 1
    assert usages[0].token_source.value == "unavailable"
    assert usages[0].input_tokens is None


def test_patch2_aggregate_consistency_across_sessions_and_cli_events(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """8. UsageReport consistently combines session-level and individual CLI usage records."""
    t_path = tmp_path / "s1.jsonl"
    t_path.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Session 1"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "input_tokens": 700, "output_tokens": 70}),
        ]),
        encoding="utf-8",
    )
    analyze_and_record(store, t_path, conversation_id="conv-agg-1")

    gov = UsageGovernor(store=store)
    runner = ManagedCLIRunner(
        governor=gov,
        executor=lambda _: (0, json.dumps({"input_tokens": 300, "output_tokens": 30}), ""),
        available_cli_models={"gemini-4-hydrogen-low"},
    )
    runner.run_prompt(prompt="Quick check", task_id="cli-agg-1", model="gemini-4-hydrogen-low")

    report = gov.generate_usage_report()
    assert report.total_usage_records == 2
    assert report.measured_input_tokens == 1000
    assert report.measured_output_tokens == 100
