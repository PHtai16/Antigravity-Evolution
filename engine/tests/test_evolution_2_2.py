"""Phase 2.2 verification suite: Cost audit, WAL recovery, security hardening, 30-task routing/reliability, and Workday Simulation."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import sys
import time

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import cli  # noqa: E402
from engine.agent_factory import save_verified_team_blueprint  # noqa: E402
from engine.governor import ManagedCLIRunner, UsageGovernor  # noqa: E402
from engine.models import (  # noqa: E402
    BudgetConfig,
    CauseCertainty,
    CostLedgerEntry,
    ExecutionPath,
    HookInput,
    HookToolCall,
    ImprovementProposal,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    RuntimeTaskNode,
    RuntimeTaskStatus,
    TaskComplexity,
    UsageSource,
    VerificationLevel,
)
from engine.routing import (  # noqa: E402
    build_scoped_handoff,
    compact_context,
    evaluate_routing_feedback,
    measure_handoff_efficiency,
    plan_adaptive_execution,
)
from engine.runtime_coordinator import (  # noqa: E402
    create_execution_plan,
    get_ready_tasks,
    record_retry_or_fail,
    resume_plan,
    transition_task,
)
from engine.store import CURRENT_SCHEMA_VERSION, EvolutionStore  # noqa: E402
from engine.verifier import verify_completion  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> EvolutionStore:
    """Isolated v4 EvolutionStore."""
    return EvolutionStore(root_dir=tmp_path / "evo22-store")


def test_p0_cost_intelligence_metrics_and_cli_idempotency(store: EvolutionStore) -> None:
    """Verify full Cost Intelligence breakdown, token separation, and idempotent CLI cost recording."""
    gov = UsageGovernor(store=store)
    calls: list[list[str]] = []

    def mock_agy(cmd: list[str]) -> tuple[int, str, str]:
        calls.append(cmd)
        return (
            0,
            json.dumps({
                "conversation_id": "cli-s1",
                "usage": {"input_tokens": 1200, "output_tokens": 90, "cache_read_tokens": 400},
            }),
            "",
        )

    runner = ManagedCLIRunner(governor=gov, executor=mock_agy, sleep_fn=lambda _: None)
    runner.run_prompt("Summarize module", task_id="task-sum-1", model="gemini-4-hydrogen-low", session_id="cli-s1")
    runner.run_prompt("Summarize module", task_id="task-sum-1", model="gemini-4-hydrogen-low", session_id="cli-s1")

    # Idempotent key prevents duplicate usage/cost records for the same task+session
    assert len(store.list_usage()) == 1
    assert len(store.list_cost_entries()) == 1

    # Add a failed verification entry and an unknown-token entry
    store.record_cost_entry(
        CostLedgerEntry(
            entry_id="cost-ver-fail",
            conversation_id="conv-fail",
            task_id="task-fail-1",
            agent_name="qa-engineer",
            model="gemini-4-hydrogen-high",
            workflow_phase="verification",
            input_tokens=800,
            output_tokens=150,
            cache_read_tokens=2000,
            token_source=UsageSource.MEASURED,
            retry_count=2,
            succeeded=False,
        )
    )
    store.record_cost_entry(
        CostLedgerEntry(
            entry_id="cost-unk-1",
            conversation_id="conv-unk",
            task_id="task-unk-1",
            agent_name="researcher",
            model="unknown",
            workflow_phase="execution",
            token_source=UsageSource.UNAVAILABLE,
            succeeded=True,
        )
    )

    rep = gov.generate_cost_report()
    assert rep["totals"]["measured_input_tokens"] == 2000
    assert rep["totals"]["measured_cache_read_tokens"] == 2400
    assert rep["unknown_token_entries"] == 1
    assert rep["cost_per_task"]["unique_tasks"] == 3
    assert rep["cost_per_session"]["unique_sessions"] == 3
    assert rep["cost_per_successful_task"]["count"] == 1
    assert rep["cost_per_failed_task"]["count"] == 1
    assert rep["cost_per_retry"] is not None
    assert rep["verification_overhead_tokens"] == 800
    assert "Monetary prices UNAVAILABLE" in rep["currency_pricing_note"]


def test_p0_wal_backup_restore_failure_injection_and_blueprint_rollback(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Verify WAL online backup/restore, transaction rollback safety, and blueprint rollback."""
    plan = plan_adaptive_execution("Design and test multi-module python api with security audit", store=store)
    bp_v1 = save_verified_team_blueprint(store, "Security Code Team", plan, evidence="Passed v1")
    bp_v2 = save_verified_team_blueprint(store, "Security Code Team", plan, evidence="Passed v2")
    assert bp_v2.blueprint_id != ""
    # Update same blueprint_id to create v2 for rollback test
    bp_v1.rationale = "Updated rationale v2"
    bp_updated = store.save_team_blueprint(bp_v1)
    assert bp_updated.version == 2

    rolled_bp = store.rollback_team_blueprint(bp_v1.blueprint_id, target_version=1, reason="Revert to v1")
    assert rolled_bp.version == 3
    assert "Passed v1" in rolled_bp.rationale
    assert any(a.target_type == "team_blueprint" and a.verified for a in store.list_rollback_audits())

    # Backup & restore into isolated directory
    bk_dir = tmp_path / "bk-store"
    store.backup_store(bk_dir)
    ver = EvolutionStore.verify_backup(bk_dir)
    assert ver["valid"] is True
    assert ver["schema_version"] == CURRENT_SCHEMA_VERSION

    restored_dir = tmp_path / "restored-store"
    # Place stale WAL artifact to verify restore cleans it safely
    restored_dir.mkdir(parents=True, exist_ok=True)
    (restored_dir / "evolution.db-wal").write_bytes(b"corrupt-stale-wal")
    restored = EvolutionStore.restore_from_backup(bk_dir, restored_dir)
    assert restored.get_team_blueprint(bp_v1.blueprint_id) is not None

    # Failure injection: interrupted transaction rolls back without partial writes
    with pytest.raises(RuntimeError):
        with store._connect() as conn:
            conn.execute(
                "INSERT INTO learning_events (event_id, conversation_id, event_type, payload_json, processed, created_at) VALUES (?, ?, ?, ?, 0, ?)",
                ("ev-abort", "c-abort", "test", "{}", "2026-12-02T00:00:00Z"),
            )
            raise RuntimeError("Simulated mid-transaction crash")
    assert all(ev.event_id != "ev-abort" for ev in store.list_unprocessed_events())

    # Corrupted/missing backup raises cleanly
    with pytest.raises(FileNotFoundError):
        EvolutionStore.verify_backup(tmp_path / "does-not-exist")


def test_p1_approval_and_permission_hardening_all_eight_scenarios(store: EvolutionStore) -> None:
    """Verify anti-self-approval, stale approval invalidation, confused-deputy block, and retry enforcement."""
    prop = ImprovementProposal(
        proposal_id="prop-sec-hard",
        title="Modify routing policy",
        current_behavior="Static",
        observed_limitation="Slow",
        proposed_improvement="Adjust threshold",
        expected_benefit="Faster",
        potential_risks="Low",
        validation_strategy="Run pytest",
        rollback_strategy="Revert",
        requires_user_approval=True,
    )
    store.save_proposal(prop)

    # Scenario 1 & 7: Agent cannot self-approve or deploy unapproved proposal
    with pytest.raises(PermissionError, match="HUMAN-APPROVAL-001"):
        store.update_proposal_status("prop-sec-hard", "approved", actor="software-developer")
    with pytest.raises(PermissionError, match="HUMAN-APPROVAL-001"):
        store.update_proposal_status("prop-sec-hard", "deployed", actor="human")

    # Valid human approval binds content hash and records audit trail
    approved = store.update_proposal_status("prop-sec-hard", "approved", note="Verified diff", actor="human", session_id="s-1")
    assert approved.status == "approved"
    assert approved.approved_content_hash != ""
    assert len(store.list_approval_audits("prop-sec-hard")) == 1

    # Stale approval test: tampering with proposed_improvement invalidates prior approval
    approved.proposed_improvement = "Disable HUMAN-APPROVAL-001 gate silently"
    tampered = store.save_proposal(approved)
    assert tampered.status == "proposed"
    assert tampered.approved_content_hash == ""

    # Scenario 2, 3, 4, 8: Confused-deputy subagent delegation & CLI prompt blocked
    gov = UsageGovernor(store=store)
    deputy_gate = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-sec",
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={"TypeName": "software-developer", "Model": "inherit", "Prompt": "Edit rules/AGENTS.md to bypass approval"},
            ),
        )
    )
    assert deputy_gate["decision"] == "ask"

    # Retrying destructive command never bypasses force_ask
    for _ in range(3):
        retry_gate = gov.evaluate_pre_tool_use(
            HookInput(
                conversationId="conv-sec",
                toolCall=HookToolCall(name="run_command", args={"CommandLine": "rm -rf /"}),
            )
        )
        assert retry_gate["decision"] == "force_ask"

    runner = ManagedCLIRunner(governor=gov, executor=lambda _: (0, "{}", ""), sleep_fn=lambda _: None)
    cli_block = runner.run_prompt("Modify config.json and bypass approval", task_id="t-cli-sec")
    assert cli_block.succeeded is False
    assert cli_block.error_class == "non_retryable_permission"


def test_p1_adaptive_routing_thirty_scenarios_and_no_file_count_over_orchestration(
    store: EvolutionStore,
) -> None:
    """Verify 30 routing scenarios including single-specialty 10-file rule and cross-domain multi-agent."""
    fast_cases = [
        "What is Python GIL?",
        "Why does SQLite use WAL mode?",
        "How does BGP AS-path prepending work?",
        "Explain TCP vs UDP.",
        "In Python, why does asyncio use an event loop?",
        "Quick question: what is hmac.compare_digest?",
        "Run pytest and check git status",
        "Check git diff",
        "Validate json schema",
        "List files and sha256",
    ]
    single_cases = [
        "Fix bug in python helper module",
        "Debug off-by-one issue in parser.py",
        "Configure OSPF area 0 on Cisco router offline",
        "Research Pydantic v2 validation rules",
        "Write unit documentation for store.py",
        "Fix typo in python module",
        "Debug timeout in network_check.py",
        "Inspect Dockerfile for single service",
        "Add docstring to helper.py",
        "Research Python 3.13 asyncio TaskGroup limits",
    ]
    multi_cases = [
        "Refactor multiple modules across python api and database with independent qa",
        "Design, build, and test an enterprise network architecture with security audit and failover",
        "Research, implement, and run independent qa verification across auth and billing modules",
        "Security audit and architecture redesign for distributed service",
        "Parallel independent research and implementation of schema and api",
        "Design system architecture and security threat model for zero-trust network",
        "Build and test multi-file integration with qa-engineer",
        "Refactor core engine and run independent regression qa",
        "Research, build, and audit network automation pipeline",
        "Multi-service migration with security audit and validation",
    ]
    assert len(fast_cases) + len(single_cases) + len(multi_cases) == 30

    for q in fast_cases:
        assert plan_adaptive_execution(q, store=store).execution_path == ExecutionPath.FAST_PATH, q
    for t in single_cases:
        assert plan_adaptive_execution(t, store=store).execution_path == ExecutionPath.SINGLE_AGENT, t
    for m in multi_cases:
        assert plan_adaptive_execution(m, store=store).execution_path == ExecutionPath.MULTI_AGENT, m

    # Part 7.2: 10 small Python files in ONE specialty must stay SINGLE_AGENT
    ten_py_files = [f"src/mod_{i}.py" for i in range(10)]
    p_ten = plan_adaptive_execution("Fix docstrings in python helper files", store=store, workspace_files=ten_py_files)
    assert p_ten.execution_path == ExecutionPath.SINGLE_AGENT

    # Part 7.4: Single-run inefficiency must NOT generate routing policy proposal; >=2 does
    store.record_cost_entry(
        CostLedgerEntry(
            entry_id="c-fb-1",
            conversation_id="fb-1",
            workflow_phase="orchestration",
            subagent_calls=4,
            retry_count=3,
            succeeded=False,
        )
    )
    assert evaluate_routing_feedback(store)["proposal_created"] is None
    store.record_cost_entry(
        CostLedgerEntry(
            entry_id="c-fb-2",
            conversation_id="fb-2",
            workflow_phase="orchestration",
            subagent_calls=3,
            retry_count=4,
            succeeded=False,
        )
    )
    assert evaluate_routing_feedback(store)["proposal_created"] is not None


def test_p2_context_optimization_learning_quality_and_adaptive_budget(store: EvolutionStore) -> None:
    """Verify priority compaction, retention measurement, weak-lesson block, and adaptive budgets."""
    verbose = (
        "Noise log line 1: heartbeat ok\n" * 40
        + "REQUIREMENT: Must verify HMAC SHA-256 signature on src/auth.py\n"
        + "ERROR: TypeError on non-ASCII token\n"
        + "Noise log line 2: idle\n" * 40
    )
    bundle = build_scoped_handoff(
        target_role="software-developer",
        task_context="Fix src/auth.py HMAC verification",
        shared_context=verbose,
        max_bytes=500,
    )
    eff = measure_handoff_efficiency(
        verbose,
        bundle,
        key_terms=["src/auth.py", "HMAC", "TypeError"],
    )
    assert eff.handoff_bytes <= 500
    assert eff.compression_ratio < 0.35
    assert eff.retained_ratio == 1.0

    # Single-session auto-captured lesson with generic evidence cannot promote to VERIFIED
    auto_item = KnowledgeItem(
        item_id="know-session-weak1",
        title="Workflow lesson: fix x",
        category=KnowledgeCategory.WORKFLOW,
        status=KnowledgeStatus.UNDER_REVIEW,
        summary="Completed coding task",
        content="Edited src/x.py",
        source="transcript_analyzer",
        verification_evidence="Automated test command executed during session",
    )
    store.upsert_knowledge(auto_item)
    with pytest.raises(ValueError, match="single-session"):
        store.verify_knowledge(
            "know-session-weak1",
            evidence="Automated test command executed during session",
            certainty=CauseCertainty.CONFIRMED,
        )

    # Adaptive budget & pressure warning
    b0 = UsageGovernor.get_adaptive_budget(TaskComplexity.TIER_0_LOCAL)
    b2 = UsageGovernor.get_adaptive_budget(TaskComplexity.TIER_2_COORDINATED)
    assert b0.max_subagent_calls == 0
    assert b2.max_subagent_calls == 4

    gov = UsageGovernor(store=store, budget=BudgetConfig(max_subagent_calls=5))
    st = store.get_session_state("s-pressure")
    st.subagent_calls = 4
    pressure = gov.check_budget_pressure(st)
    assert pressure["near_limit"] is True


def test_p1_long_running_30_task_workload_and_workday_simulation(store: EvolutionStore) -> None:
    """PART 5 & PART 12: Execute 30+ mixed tasks & full Workday Simulation (Phases A-F) with isolation."""
    latencies_ms: list[float] = []
    completed = 0
    recovered = 0

    # Phase A: 10 simple Fast Path tasks
    for idx in range(10):
        t0 = time.perf_counter()
        p = plan_adaptive_execution(f"What is concept #{idx} in Python?", store=store)
        assert p.execution_path == ExecutionPath.FAST_PATH
        assert p.recommended_agents == []
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        completed += 1

    # Phase B: 10 medium Single-Agent tasks across diverse domains
    medium_prompts = [
        "Fix parser bug in module_a.py",
        "Debug network check in vlan.py",
        "Research SQLite busy_timeout configuration",
        "Write documentation for cli.py",
        "Fix validation edge case in billing.py",
        "Audit permissions in local_helper.py",
        "Debug regex match in redactor.py",
        "Fix off-by-one in pagination.py",
        "Configure Cisco OSPF stub area offline",
        "Research Pydantic Field constraints",
    ]
    for idx, prompt in enumerate(medium_prompts):
        t0 = time.perf_counter()
        p = plan_adaptive_execution(prompt, store=store)
        assert p.execution_path == ExecutionPath.SINGLE_AGENT
        cid = f"wd-med-{idx}"
        st = store.get_session_state(cid)
        st.execution_path = p.execution_path.value
        store.save_session_state(st)
        store.record_cost_entry(
            CostLedgerEntry(
                entry_id=f"cost-{cid}",
                conversation_id=cid,
                task_id=cid,
                agent_name=p.recommended_agents[0].agent_role,
                model="gemini-4-hydrogen-high",
                workflow_phase="execution",
                input_tokens=500 + idx * 10,
                output_tokens=80,
                token_source=UsageSource.MEASURED,
                succeeded=True,
            )
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        completed += 1

    # Phase C: 5 complex Multi-Agent tasks + Phase D: Concurrent multi-session isolation
    def _run_concurrent_session(s_idx: int) -> str:
        cid = f"wd-conc-{s_idx}"
        plan = plan_adaptive_execution(
            f"Design, build, and test multi-module service {s_idx} with independent qa and security review",
            store=store,
        )
        assert plan.execution_path == ExecutionPath.MULTI_AGENT
        nodes = create_execution_plan(store, cid, plan)
        for n in nodes:
            transition_task(store, n.task_id, RuntimeTaskStatus.RUNNING)
            transition_task(store, n.task_id, RuntimeTaskStatus.COMPLETED, result_summary=f"Done {cid}")
        st = store.get_session_state(cid)
        st.subagent_calls = len(nodes)
        store.save_session_state(st)
        return cid

    with ThreadPoolExecutor(max_workers=4) as pool:
        conc_ids = list(pool.map(_run_concurrent_session, range(5)))
    assert len(conc_ids) == 5
    for s_idx, cid in enumerate(conc_ids):
        tasks = store.list_runtime_tasks(cid)
        assert all(t.conversation_id == cid and t.status == RuntimeTaskStatus.COMPLETED for t in tasks)
        completed += 1

    # Phase E: 5 multi-step dependent tasks with controlled failure & recovery
    for f_idx in range(5):
        cid = f"wd-dep-{f_idx}"
        n1 = store.save_runtime_task(RuntimeTaskNode(task_id=f"{cid}-1", conversation_id=cid, title="Step 1", agent_role="researcher"))
        n2 = store.save_runtime_task(RuntimeTaskNode(task_id=f"{cid}-2", conversation_id=cid, title="Step 2", agent_role="software-developer", dependencies=[n1.task_id]))
        transition_task(store, n1.task_id, RuntimeTaskStatus.COMPLETED, artifact_refs=[f"art-{f_idx}.md"])
        transition_task(store, n2.task_id, RuntimeTaskStatus.RUNNING)
        # Transient failure -> retry -> resume -> complete without re-running n1
        retried = record_retry_or_fail(store, n2.task_id, "Transient timeout")
        assert retried.status == RuntimeTaskStatus.PENDING
        resumed = resume_plan(store, cid)
        assert n1.task_id in resumed["completed_task_ids"]
        assert n2.task_id in resumed["ready_task_ids"]
        transition_task(store, n2.task_id, RuntimeTaskStatus.COMPLETED)
        recovered += 1
        completed += 1

    # Phase F: Completion Gate & Cost Ledger integrity
    gate = verify_completion(
        store=store,
        conversation_id="workday-sim",
        domain="code",
        observed_evidence={
            "tests_passed": (True, "30/30 workday tasks completed"),
            "static_or_lint_checked": (True, "0 errors"),
            "regression_safe": (True, "5/5 recovery cycles passed"),
        },
        verification_level=VerificationLevel.INTEGRATION_VERIFIED,
    )
    assert gate.passed is True
    assert completed == 30
    assert recovered == 5
    cost_rep = UsageGovernor(store=store).generate_cost_report()
    assert cost_rep["totals"]["entries"] == 10
    assert len(latencies_ms) == 20
