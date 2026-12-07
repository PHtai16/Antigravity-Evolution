"""Phase 2.1 verification suite: P0 model routing, P2 5-node DAG, P3 7 verifier cases, P4-P7 checks."""

import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import hooks_runner  # noqa: E402
from engine.governor import ManagedCLIRunner, UsageGovernor  # noqa: E402
from engine.models import (  # noqa: E402
    BudgetConfig,
    CostLedgerEntry,
    ModelTier,
    RuntimeTaskNode,
    RuntimeTaskStatus,
    UsageRecord,
    UsageSource,
    VerificationLevel,
)
from engine.routing import select_routing_backend  # noqa: E402
from engine.runtime_coordinator import (  # noqa: E402
    cancel_obsolete_tasks,
    get_ready_tasks,
    record_retry_or_fail,
    resume_plan,
    transition_task,
)
from engine.store import EvolutionStore  # noqa: E402
from engine.transcript_analyzer import analyze_and_record  # noqa: E402
from engine.verifier import verify_completion  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> EvolutionStore:
    """Isolated v3 EvolutionStore."""
    return EvolutionStore(root_dir=tmp_path / "evo21-store")


def test_p0_three_stage_model_attribution_and_parallel_parent_lookup(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Verify requested/resolved/actual_execution_model (UNKNOWN if absent) and parallel lookup."""
    brain = tmp_path / "brain"
    parent_id = "par-21"
    c1, c2 = "child-aaa111", "child-bbb222"
    p_log = brain / parent_id / ".system_generated" / "logs" / "transcript.jsonl"
    p_log.parent.mkdir(parents=True, exist_ok=True)
    p_log.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Analyze and QA"}),
            json.dumps({
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {"name": "invoke_subagent", "args": {"TypeName": "researcher", "Model": "flash"}},
                    {"name": "invoke_subagent", "args": {"TypeName": "qa-engineer", "Model": "flash_lite"}},
                ],
            }),
            json.dumps({"step_index": 2, "type": "GENERIC", "content": f"Created the following subagent:\n{{\"conversationId\": \"{c1}\"}}"}),
            json.dumps({"step_index": 3, "type": "GENERIC", "content": f"Created the following subagent:\n{{\"conversationId\": \"{c2}\"}}"}),
        ]),
        encoding="utf-8",
    )

    c1_log = brain / c1 / ".system_generated" / "logs" / "transcript.jsonl"
    c1_log.parent.mkdir(parents=True, exist_ok=True)
    c1_log.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "SYSTEM_MESSAGE", "content": f"sender={parent_id} do research"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "model": "gemini-4-hydrogen-tiered-high", "input_tokens": 500, "output_tokens": 50}),
        ]),
        encoding="utf-8",
    )

    c2_log = brain / c2 / ".system_generated" / "logs" / "transcript.jsonl"
    c2_log.parent.mkdir(parents=True, exist_ok=True)
    c2_log.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "SYSTEM_MESSAGE", "content": f"sender={parent_id} do qa"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "input_tokens": 300, "output_tokens": 30}),
        ]),
        encoding="utf-8",
    )

    r1 = analyze_and_record(store, c1_log, conversation_id=c1)
    r2 = analyze_and_record(store, c2_log, conversation_id=c2)
    assert r1["agent_name"] == "researcher"
    assert r2["agent_name"] == "qa-engineer"

    ledger = {e.conversation_id: e for e in store.list_cost_entries()}
    assert ledger[c1].requested_model == "flash"
    assert ledger[c1].actual_execution_model == "gemini-4-hydrogen-tiered-high"
    # When transcript lacks model field, actual_execution_model MUST be UNKNOWN (never guessed!)
    assert ledger[c2].requested_model == "flash_lite"
    assert ledger[c2].actual_execution_model == "UNKNOWN"


def test_p0_denied_subagent_in_parent_does_not_skew_requested_model_or_count(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Denied invoke_subagent in parent step must not misattribute requested_model or subagent_calls."""
    brain = tmp_path / "brain"
    parent_id = "par-deny"
    c1 = "child-real-1"
    p_log = brain / parent_id / ".system_generated" / "logs" / "transcript.jsonl"
    p_log.parent.mkdir(parents=True, exist_ok=True)
    p_log.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Inspect"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "researcher"}}]}),
            json.dumps({"step_index": 2, "type": "GENERIC", "status": "DONE", "content": "Encountered error in tool execution: tool call denied by pre-tool hook: UsageGovernor model routing"}),
            json.dumps({"step_index": 3, "type": "PLANNER_RESPONSE", "status": "DONE", "input_tokens": 900, "output_tokens": 50, "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "researcher", "Model": "flash"}}]}),
            json.dumps({"step_index": 4, "type": "GENERIC", "status": "DONE", "content": f"Created the following subagent:\n{{\"conversationId\": \"{c1}\"}}"}),
        ]),
        encoding="utf-8",
    )
    c1_log = brain / c1 / ".system_generated" / "logs" / "transcript.jsonl"
    c1_log.parent.mkdir(parents=True, exist_ok=True)
    c1_log.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "SYSTEM_MESSAGE", "content": f"sender={parent_id} read"}),
            json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "model": "gemini-4-hydrogen-tiered-high", "input_tokens": 400, "output_tokens": 40}),
        ]),
        encoding="utf-8",
    )

    p_res = analyze_and_record(store, p_log, conversation_id=parent_id)
    assert p_res["subagent_calls"] == 1
    c_res = analyze_and_record(store, c1_log, conversation_id=c1)
    assert c_res["agent_name"] == "researcher"
    entries = {e.conversation_id: e for e in store.list_cost_entries()}
    assert entries[c1].requested_model == "flash"
    assert entries[c1].actual_execution_model == "gemini-4-hydrogen-tiered-high"


def test_p0_hybrid_routing_and_managed_cli_nested_usage(store: EvolutionStore) -> None:
    """Hybrid router sends stateless light tasks to managed_cli and parses agy JSON usage."""
    cli_choice = select_routing_backend(
        ModelTier.FLASH,
        requires_interactive_tools=False,
        cli_calls_used=0,
        max_cli_calls=5,
    )
    assert cli_choice["backend"] == "managed_cli"
    assert cli_choice["target_model"] == "gemini-4-hydrogen-low"

    native_choice = select_routing_backend(
        ModelTier.FLASH,
        requires_interactive_tools=True,
    )
    assert native_choice["backend"] == "native_subagent"

    def mock_agy(cmd: list[str]) -> tuple[int, str, str]:
        return (
            0,
            json.dumps({
                "conversation_id": "cli-conv-99",
                "status": "SUCCESS",
                "usage": {"input_tokens": 24000, "output_tokens": 80, "cache_read_tokens": 0},
            }),
            "",
        )

    gov = UsageGovernor(store=store)
    runner = ManagedCLIRunner(governor=gov, executor=mock_agy, sleep_fn=lambda _: None)
    out = runner.run_prompt("What is GIL?", task_id="t-gil", model="gemini-4-hydrogen-low")
    assert out.succeeded is True
    assert out.session_id == "cli-conv-99"
    assert out.input_tokens == 24000
    assert out.output_tokens == 80
    rec = store.list_usage()[0]
    assert rec.actual_execution_model == "gemini-4-hydrogen-low"


def test_p2_five_node_dag_dependency_parallel_recovery_and_failure_propagation(
    store: EvolutionStore,
) -> None:
    """Verify Task A->B->D->E + independent Task C DAG scheduling, failure propagation, and resume."""
    cid = "dag-5node"
    nodes = [
        RuntimeTaskNode(task_id="A", conversation_id=cid, title="Research", agent_role="researcher"),
        RuntimeTaskNode(task_id="B", conversation_id=cid, title="Analysis", agent_role="planner-architect", dependencies=["A"]),
        RuntimeTaskNode(task_id="C", conversation_id=cid, title="QA Plan", agent_role="qa-engineer"),
        RuntimeTaskNode(task_id="D", conversation_id=cid, title="Implement", agent_role="software-developer", dependencies=["B"]),
        RuntimeTaskNode(task_id="E", conversation_id=cid, title="Verify", agent_role="qa-engineer", dependencies=["D", "C"]),
    ]
    for n in nodes:
        store.save_runtime_task(n)

    budget = BudgetConfig(max_concurrent_subagents=2)
    # Initially only A and C are ready (parallel independent tasks)
    ready_1 = [t.task_id for t in get_ready_tasks(store, cid, budget=budget)]
    assert ready_1 == ["A", "C"]

    transition_task(store, "A", RuntimeTaskStatus.RUNNING)
    transition_task(store, "A", RuntimeTaskStatus.COMPLETED, result_summary="Research done", artifact_refs=["spec.md"])

    # Now B and C are ready; D and E remain blocked on dependencies
    ready_2 = [t.task_id for t in get_ready_tasks(store, cid, budget=budget)]
    assert ready_2 == ["B", "C"]

    # Simulate interruption while B is RUNNING -> resume_plan resets B to PENDING preserving A's artifact
    transition_task(store, "B", RuntimeTaskStatus.RUNNING)
    resumed = resume_plan(store, cid, budget=budget)
    assert "A" in resumed["completed_task_ids"]
    assert "B" in resumed["ready_task_ids"]
    assert "spec.md" in resumed["artifacts"]

    # Exhaust retries on B -> B becomes FAILED and downstream D is marked BLOCKED while C remains runnable
    b_node = store.get_runtime_task("B")
    assert b_node is not None
    b_node.max_retries = 0
    store.save_runtime_task(b_node)
    failed_b = record_retry_or_fail(store, "B", "Analysis failed")
    assert failed_b.status == RuntimeTaskStatus.FAILED
    assert store.get_runtime_task("D").status == RuntimeTaskStatus.BLOCKED
    assert [t.task_id for t in get_ready_tasks(store, cid, budget=budget)] == ["C"]

    canceled = cancel_obsolete_tasks(store, cid, reason="Stop remaining tasks")
    assert all(t.status == RuntimeTaskStatus.CANCELED for t in canceled)


def test_p3_verification_engine_all_seven_scenarios(store: EvolutionStore) -> None:
    """Cover all 7 required Verification Engine outcomes without fake PASS."""
    # 1. Complete accurate output
    c1 = verify_completion(
        store,
        "v1",
        "code",
        {
            "tests_passed": (True, "10/10 pytest passed"),
            "static_or_lint_checked": (True, "compileall clean"),
            "regression_safe": (True, "56/56 regression passed"),
        },
        verification_level=VerificationLevel.OFFLINE_VERIFIED,
        producer_summary="Implemented feature X with full test coverage.",
        requirements=["Implement feature X"],
    )
    assert c1.passed is True

    # 2. Missing requirement suspected by adversarial review
    c2 = verify_completion(
        store,
        "v2",
        "code",
        {
            "tests_passed": (True, "5/5 pytest passed"),
            "static_or_lint_checked": (True, "clean"),
            "regression_safe": (True, "passed"),
        },
        producer_summary="Updated helper function.",
        requirements=["Enforce cryptographic signature check"],
    )
    assert any("Requirement coverage gap" in f for f in c2.adversarial_findings)

    # 3 & 4. Logic error and security vulnerability reported by independent reviewer
    c34 = verify_completion(
        store,
        "v34",
        "code",
        {
            "tests_passed": (True, "3/3 unit tests passed"),
            "static_or_lint_checked": (True, "clean"),
            "regression_safe": (True, "passed"),
        },
        reviewer_findings=[
            "Logic defect: off-by-one boundary on empty payload",
            "Critical security vulnerability: unsanitized SQL string interpolation",
        ],
    )
    assert c34.passed is False

    # 5. Conflicting agents (tie with no winner -> blocked, non-tie evidence wins)
    c5 = verify_completion(
        store,
        "v5",
        "research",
        {
            "sources_checked": (True, "Checked docs"),
            "consistency_verified": (True, "Checked code"),
            "conclusions_evidenced": (True, "Checked logs"),
        },
        disagreements=[{
            "topic": "Root cause",
            "positions": {"dev": "Bug A", "qa": "Bug B"},
            "evidence_by_agent": {"dev": "Guess", "qa": "Guess"},
        }],
    )
    assert c5.passed is False

    # 6. Producer claims done while test failed
    c6 = verify_completion(
        store,
        "v6",
        "code",
        {
            "tests_passed": (False, "AssertionError in test_login"),
            "static_or_lint_checked": (True, "clean"),
            "regression_safe": (False, "1 failure"),
        },
        producer_summary="Everything is completed and working.",
    )
    assert c6.passed is False
    assert c6.verification_level == VerificationLevel.BLOCKED

    # 7. Insufficient evidence
    c7 = verify_completion(
        store,
        "v7",
        "code",
        {"tests_passed": (True, "")},
    )
    assert c7.passed is False


def test_p6_and_p7_legacy_separation_and_fast_hook_parity(
    store: EvolutionStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify legacy vs clean telemetry separation and fast hook stdlib path."""
    store.record_usage(
        UsageRecord(
            record_id="use-legacy-dup1",
            agent_name="master-orchestrator",
            model="gemini-4-hydrogen-high",
            input_tokens=5000,
            output_tokens=500,
            token_source=UsageSource.MEASURED,
        )
    )
    store.record_usage(
        UsageRecord(
            record_id="session-use-clean1",
            agent_name="researcher",
            model="gemini-4-hydrogen-low",
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=2000,
            token_source=UsageSource.MEASURED,
        )
    )
    store.record_cost_entry(
        CostLedgerEntry(
            entry_id="cost-session-clean1",
            conversation_id="clean1",
            agent_name="researcher",
            model="gemini-4-hydrogen-low",
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=2000,
            token_source=UsageSource.MEASURED,
        )
    )
    rep = UsageGovernor(store=store).generate_cost_report()
    assert rep["clean_post_patch2_usage"]["input_tokens"] == 1000
    assert rep["legacy_pre_patch2_usage"]["input_tokens"] == 5000

    # Fast hook path enforces HUMAN-APPROVAL-001 & duplicate read without importing Pydantic
    import io
    sdir = str(store.root_dir)
    for _ in range(2):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"conversationId": "fh-1", "toolCall": {"name": "read_file", "args": {"Path": "x.py"}}})))
        assert hooks_runner.main(["pre-tool-use", "--store-dir", sdir]) == 0
        assert json.loads(capsys.readouterr().out)["decision"] == "allow"

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"conversationId": "fh-1", "toolCall": {"name": "read_file", "args": {"Path": "x.py"}}})))
    assert hooks_runner.main(["pre-tool-use", "--store-dir", sdir]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "deny"

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"conversationId": "fh-1", "toolCall": {"name": "run_command", "args": {"CommandLine": "rm -rf /"}}})))
    assert hooks_runner.main(["pre-tool-use", "--store-dir", sdir]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "force_ask"
