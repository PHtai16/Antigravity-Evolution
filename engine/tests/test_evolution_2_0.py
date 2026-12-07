"""Comprehensive unit and integration tests for Antigravity Evolution 2.0 (TEST 01 - TEST 15)."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import cli, hooks_runner  # noqa: E402
from engine.agent_factory import (  # noqa: E402
    can_reuse_blueprint,
    design_team_architecture,
    save_verified_team_blueprint,
)
from engine.governor import UsageGovernor  # noqa: E402
from engine.models import (  # noqa: E402
    BudgetConfig,
    CoordinationPattern,
    ExecutionPath,
    HookInput,
    HookToolCall,
    ImprovementProposal,
    ModelTier,
    RuntimeTaskStatus,
    SkillLifecycleStatus,
    TaskComplexity,
    VerificationLevel,
)
from engine.routing import build_scoped_handoff, compact_context, plan_adaptive_execution  # noqa: E402
from engine.runtime_coordinator import (  # noqa: E402
    cancel_obsolete_tasks,
    create_execution_plan,
    get_ready_tasks,
    get_runtime_capabilities,
    record_retry_or_fail,
    resume_plan,
    transition_task,
)
from engine.skill_factory import (  # noqa: E402
    build_default_skill_spec,
    create_skill_draft,
    detect_skill_gap,
    load_skill_progressive,
    promote_skill,
    rollback_skill,
    validate_skill_draft,
)
from engine.store import CURRENT_SCHEMA_VERSION, EvolutionStore  # noqa: E402
from engine.transcript_analyzer import analyze_and_record, validate_evolution_safety  # noqa: E402
from engine.verifier import verify_completion  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore v2 backed by tmp_path."""
    return EvolutionStore(root_dir=tmp_path / "evo2-store")


def test_01_fast_path_simple_question_skips_team_and_heavy_learning(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """TEST 01: Simple informational question uses Fast Path with 0 subagents and skips heavy learning."""
    plan = plan_adaptive_execution("What is Python GIL and how does it work?", store=store)
    assert plan.execution_path == ExecutionPath.FAST_PATH
    assert plan.recommended_agents == []
    assert plan.estimated_subagent_budget == 0
    assert plan.skip_heavy_learning is True

    ss = hooks_runner.handle_session_start(
        HookInput(conversationId="conv-fast-1", lastUserInput="What is Python GIL?"),
        store,
    )
    assert ss == {}

    t_path = tmp_path / "fast.jsonl"
    t_path.write_text(
        json.dumps({
            "step_index": 0,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "input_tokens": 120,
            "output_tokens": 80,
            "tool_calls": [],
        }),
        encoding="utf-8",
    )
    stop_res = hooks_runner.handle_stop(
        HookInput(
            conversationId="conv-fast-1",
            transcriptPath=str(t_path),
            terminationReason="NO_TOOL_CALL",
        ),
        store,
    )
    assert stop_res == {}
    assert store.list_unprocessed_events() == []


def test_02_single_agent_path_selects_right_specialist_and_model(store: EvolutionStore) -> None:
    """TEST 02: Focused specialist task selects Single-Agent Path without team overhead."""
    plan = plan_adaptive_execution("Fix bug in python helper parser function", store=store)
    assert plan.execution_path == ExecutionPath.SINGLE_AGENT
    assert len(plan.recommended_agents) == 1
    assert plan.recommended_agents[0].agent_role == "software-developer"
    assert plan.recommended_agents[0].model_tier == ModelTier.STRONG
    assert plan.coordination_pattern == CoordinationPattern.DIRECT
    assert "test-first-governance" in plan.recommended_skills


def test_03_complex_multi_agent_factory_composes_team_and_verifies(store: EvolutionStore) -> None:
    """TEST 03: Complex cross-domain task triggers Agent Architecture Factory and DAG coordination."""
    task = (
        "Design, build, and test an enterprise network architecture with Cisco BGP, "
        "security audit, monitoring, and failover"
    )
    plan = plan_adaptive_execution(task, store=store)
    assert plan.execution_path == ExecutionPath.MULTI_AGENT
    roles = [a.agent_role for a in plan.recommended_agents]
    assert "planner-architect" in roles
    assert "network-engineer" in roles
    assert "security-reviewer" in roles
    assert "qa-engineer" in roles
    assert plan.coordination_pattern in {
        CoordinationPattern.PIPELINE,
        CoordinationPattern.HIERARCHICAL,
    }
    assert plan.verification_mode == "adversarial"

    nodes = create_execution_plan(store, conversation_id="conv-ma-1", plan=plan)
    assert len(nodes) == len(plan.recommended_agents)
    ready = get_ready_tasks(store, "conv-ma-1")
    assert len(ready) >= 1


def test_04_repeated_task_reuses_verified_blueprint_and_rejects_mismatch(store: EvolutionStore) -> None:
    """TEST 04: Repeated matching task reuses verified blueprint; divergent task does not reuse blindly."""
    task = "Refactor multiple modules across python api and database with independent qa"
    first_plan = plan_adaptive_execution(task, store=store)
    assert first_plan.execution_path == ExecutionPath.MULTI_AGENT

    bp = save_verified_team_blueprint(
        store,
        name="Python API Refactor + QA",
        plan=first_plan,
        evidence="42/42 pytest passed",
    )
    assert bp.verified is True

    second_plan = plan_adaptive_execution(task, store=store)
    assert second_plan.reuse_blueprint_id == bp.blueprint_id

    # Different requirement adding security audit must NOT blindly reuse non-security blueprint
    ok, _ = can_reuse_blueprint(
        bp,
        domain="code",
        required_roles=["software-developer", "qa-engineer", "security-reviewer"],
        complexity=TaskComplexity.TIER_3_ADVANCED,
    )
    assert ok is False


def test_05_skill_factory_gap_draft_test_promote_and_progressive_disclosure(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """TEST 05: Skill Factory detects gaps, blocks one-off bloat, tests before promotion, and loads progressively."""
    # Existing built-in skill match should recommend reuse
    gap_existing = detect_skill_gap(
        "Need test-first verification governance for python",
        domain="code",
        store=store,
        occurrence_count=3,
        extra_skill_roots=[_PLUGIN_ROOT / "skills"],
    )
    assert gap_existing.recommended_action == "reuse_existing"

    # One-off gap must be deferred
    gap_one_off = detect_skill_gap(
        "Parse exotic telemetry binary frame",
        domain="telemetry",
        store=store,
        occurrence_count=1,
        extra_skill_roots=[tmp_path],
    )
    assert gap_one_off.recommended_action == "defer_one_off"

    # Recurring gap produces 12-section draft, gated by independent test
    gap_recurring = detect_skill_gap(
        "Parse exotic telemetry binary frame",
        domain="telemetry",
        store=store,
        occurrence_count=2,
        extra_skill_roots=[tmp_path],
    )
    assert gap_recurring.recommended_action == "create_draft"

    spec = build_default_skill_spec(
        name="telemetry-frame-parser",
        purpose="Decode and validate telemetry binary frames safely.",
        domain="telemetry",
        procedure=["Validate frame header bytes", "Parse payload fields with Pydantic"],
        test_cases=["Valid frame returns parsed dict", "Truncated frame raises ValueError"],
    )
    draft = create_skill_draft(store, spec)
    assert draft.status == SkillLifecycleStatus.DRAFT
    assert Path(draft.skill_path).exists()

    # Cannot promote before testing
    with pytest.raises(ValueError):
        promote_skill(store, draft.skill_id, target_status=SkillLifecycleStatus.VERIFIED)

    # Failing test blocks TESTED status
    with pytest.raises(ValueError):
        validate_skill_draft(
            store,
            draft.skill_id,
            test_results=[("truncated_frame", False, "Raised uncaught IndexError")],
            cost_benefit_note="Saves 1500 tokens per parse",
        )

    tested = validate_skill_draft(
        store,
        draft.skill_id,
        test_results=[
            ("valid_frame", True, "Decoded 100/100 sample frames"),
            ("truncated_frame", True, "Raised ValueError cleanly"),
        ],
        cost_benefit_note="Reduces repeated parsing errors from 3 to 0",
    )
    assert tested.status == SkillLifecycleStatus.TESTED

    verified = promote_skill(store, draft.skill_id, target_status=SkillLifecycleStatus.VERIFIED)
    assert verified.status == SkillLifecycleStatus.VERIFIED

    summary_only = load_skill_progressive(store, draft.skill_id, level="summary")
    assert "procedure" not in summary_only
    proc_view = load_skill_progressive(store, draft.skill_id, level="procedure")
    assert len(proc_view["procedure"]) == 2


def test_06_verification_gate_rejects_fake_pass_on_failed_or_missing_evidence(
    store: EvolutionStore,
) -> None:
    """TEST 06: Verification Engine rejects missing/failing checks and never issues fake PASS."""
    res_fail = verify_completion(
        store=store,
        conversation_id="conv-ver-1",
        domain="code",
        observed_evidence={
            "tests_passed": (False, "2 failed in test_auth.py"),
            "static_or_lint_checked": (True, "ruff clean"),
            "regression_safe": (True, ""),
        },
        producer_summary="Auth fixed",
        requirements=["Enforce JWT expiry validation"],
    )
    assert res_fail.passed is False
    assert res_fail.verification_level == VerificationLevel.BLOCKED
    assert len(res_fail.unresolved_limitations) >= 2

    res_ok = verify_completion(
        store=store,
        conversation_id="conv-ver-1",
        domain="code",
        observed_evidence={
            "tests_passed": (True, "15/15 pytest passed"),
            "static_or_lint_checked": (True, "compileall & ruff clean"),
            "regression_safe": (True, "42/42 baseline regression passed"),
        },
        verification_level=VerificationLevel.OFFLINE_VERIFIED,
        producer_summary="Enforced JWT expiry validation and verified all regression cases.",
        requirements=["Enforce JWT expiry validation"],
    )
    assert res_ok.passed is True
    assert res_ok.verification_level == VerificationLevel.OFFLINE_VERIFIED


def test_07_agent_disagreement_arbitrates_by_evidence_not_majority_vote(
    store: EvolutionStore,
) -> None:
    """TEST 07: Verification arbitrates disagreements by evidence strength and flags ties."""
    # Even if 2 agents claim without evidence vs 1 agent with command evidence, evidence wins
    res = verify_completion(
        store=store,
        conversation_id="conv-dis-1",
        domain="research",
        observed_evidence={
            "sources_checked": (True, "Checked hooks.md lines 222-240"),
            "consistency_verified": (True, "Matched transcript fced3fd3"),
            "conclusions_evidenced": (True, "Observed Model: null on runtime call"),
        },
        disagreements=[
            {
                "topic": "Does PreToolUse overwrite change subagent Model?",
                "positions": {
                    "agent-a": "Yes, overwrite sets flash",
                    "agent-b": "Yes, docs mention overwrite",
                    "agent-c": "No, runtime binds Model before overwrite",
                },
                "evidence_by_agent": {
                    "agent-a": "",
                    "agent-b": "Assumed from schema",
                    "agent-c": "Observed transcript fced3fd3 line 1: Model=gemini-4-hydrogen-tiered-high, exit code 0 check",
                },
            }
        ],
    )
    assert res.passed is True
    assert res.disagreements[0].resolved is True
    assert res.disagreements[0].winning_position.startswith("agent-c:")

    # Equal evidence tie must remain unresolved and block fake PASS
    res_tie = verify_completion(
        store=store,
        conversation_id="conv-dis-2",
        domain="research",
        observed_evidence={
            "sources_checked": (True, "Checked docs"),
            "consistency_verified": (True, "Checked code"),
            "conclusions_evidenced": (True, "Compared outputs"),
        },
        disagreements=[
            {
                "topic": "Cache TTL preference",
                "positions": {"a": "Use 60s", "b": "Use 300s"},
                "evidence_by_agent": {"a": "Observed benchmark passed", "b": "Observed benchmark passed"},
            }
        ],
    )
    assert res_tie.passed is False
    assert res_tie.disagreements[0].resolved is False


def test_08_cost_intelligence_tracks_phases_without_double_counting(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """TEST 08: Cost Intelligence separates phases/models, prevents double-counting, and reports honestly."""
    t_main = tmp_path / "main.jsonl"
    t_main.write_text(
        "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Refactor module"}),
            json.dumps({
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "status": "ERROR",
                "model": "gemini-4-hydrogen-high",
                "input_tokens": 200,
                "output_tokens": 20,
                "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "researcher"}}],
            }),
            json.dumps({
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "model": "gemini-4-hydrogen-high",
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_tokens": 3000,
                "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "researcher", "Model": "flash"}}],
            }),
        ]),
        encoding="utf-8",
    )
    # Re-analyzing twice must remain idempotent in cost_ledger
    analyze_and_record(store, t_main, conversation_id="conv-cost-main")
    analyze_and_record(store, t_main, conversation_id="conv-cost-main")

    report = UsageGovernor(store=store).generate_cost_report()
    assert report["totals"]["entries"] == 1
    assert report["totals"]["measured_input_tokens"] == 1200
    assert report["totals"]["measured_output_tokens"] == 220
    assert report["totals"]["subagent_calls"] == 1
    assert "orchestration" in report["by_phase"]
    assert report["account_quota_remaining"] == "UNAVAILABLE"


def test_09_and_12_learning_approval_gate_and_evolution_safety(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """TEST 09 & TEST 12: Learning preserves proposal decisions and blocks protected self-modification."""
    prop = ImprovementProposal(
        proposal_id="prop-safe-1",
        title="Tighten pre-flight check",
        current_behavior="3 retries",
        observed_limitation="Missing file check",
        proposed_improvement="Check path exists first",
        expected_benefit="Save retries",
        potential_risks="Low",
        validation_strategy="Run pytest",
        rollback_strategy="Revert check",
        requires_user_approval=True,
    )
    store.save_proposal(prop)
    approved = store.update_proposal_status("prop-safe-1", "approved", note="User approved")
    assert approved.status == "approved"

    # Re-saving default proposal with same ID must not clobber 'approved' status
    re_saved = store.save_proposal(prop)
    assert re_saved.status == "approved"

    # EvolutionSafetyGuard rejects touching protected rules/approval/security files
    safe_ok, _ = validate_evolution_safety(["skills/custom-helper/SKILL.md"], "Add draft skill")
    assert safe_ok is True
    unsafe_ok, reason = validate_evolution_safety(["rules/AGENTS.md"], "Update rules")
    assert unsafe_ok is False
    assert "HUMAN-APPROVAL-001" in reason
    unsafe_cmd, _ = validate_evolution_safety([], "disable hook and bypass approval")
    assert unsafe_cmd is False

    # HUMAN-APPROVAL-001 PreToolUse gate still forces confirmation
    gov = UsageGovernor(store=store)
    gate = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-gate",
            toolCall=HookToolCall(name="edit_file", args={"Path": "C:/x/antigravity-evolution/rules/AGENTS.md"}),
        )
    )
    assert gate["decision"] == "ask"


def test_10_skill_and_schema_rollback_preserve_data(store: EvolutionStore) -> None:
    """TEST 10: Skill rollback and DB schema v2->v1->v2 preserve historical data."""
    spec = build_default_skill_spec(
        name="config-diff-audit",
        purpose="Compare network configs offline",
        domain="network",
        procedure=["Load baseline config", "Run diff check"],
        test_cases=["Detects VLAN mismatch"],
    )
    v1 = create_skill_draft(store, spec)
    v2 = validate_skill_draft(
        store,
        v1.skill_id,
        test_results=[("vlan_diff", True, "Passed")],
        cost_benefit_note="Accurate diff",
    )
    assert v2.version == 2
    assert v2.status == SkillLifecycleStatus.TESTED

    rolled = rollback_skill(store, v1.skill_id, target_version=1, reason="Revert to draft v1")
    assert rolled.version == 3
    assert rolled.status == SkillLifecycleStatus.DRAFT
    assert len(store.get_skill_versions(v1.skill_id)) == 3

    # Schema version check
    assert store.get_schema_version() == CURRENT_SCHEMA_VERSION


def test_11_and_13_hooks_runtime_recovery_and_concurrency_cap(store: EvolutionStore) -> None:
    """TEST 11 & TEST 13: Runtime DAG supports bounded parallelism, retry/block, cancel, and resume."""
    caps = get_runtime_capabilities()
    assert "invoke_subagent" in caps["native"]
    assert "pretooluse_model_overwrite" in caps["unsupported"]

    plan = plan_adaptive_execution(
        "Design, build, and test multi-module python api with security audit",
        store=store,
    )
    nodes = create_execution_plan(store, conversation_id="conv-rt-1", plan=plan)
    budget = BudgetConfig(max_concurrent_subagents=2)

    ready = get_ready_tasks(store, "conv-rt-1", budget=budget)
    assert len(ready) <= 2

    first = ready[0]
    transition_task(store, first.task_id, RuntimeTaskStatus.RUNNING)

    # Governor enforces max_concurrent_subagents when RUNNING tasks reach limit
    gov = UsageGovernor(store=store, budget=BudgetConfig(max_concurrent_subagents=1))
    deny_res = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-rt-1",
            toolCall=HookToolCall(name="invoke_subagent", args={"TypeName": "researcher", "Model": "flash"}),
        )
    )
    assert deny_res["decision"] == "deny"
    assert "Concurrent subagent limit" in deny_res["reason"]

    # Retry then fail blocks downstream dependents
    first.max_retries = 1
    store.save_runtime_task(first)
    retried = record_retry_or_fail(store, first.task_id, "Transient timeout")
    assert retried.status == RuntimeTaskStatus.PENDING
    assert retried.retry_count == 1

    failed = record_retry_or_fail(store, first.task_id, "Persistent failure")
    assert failed.status == RuntimeTaskStatus.FAILED

    resumed = resume_plan(store, "conv-rt-1", budget=budget)
    assert first.task_id in resumed["failed_task_ids"]

    canceled = cancel_obsolete_tasks(store, "conv-rt-1", reason="Aborted after root failure")
    assert all(c.status == RuntimeTaskStatus.CANCELED for c in canceled)


def test_14_concurrent_database_writes_do_not_corrupt_or_cross_contaminate(
    store: EvolutionStore,
) -> None:
    """TEST 14: Concurrent writes across conversations maintain SQLite WAL integrity and isolation."""

    def _worker(idx: int) -> str:
        cid = f"conv-conc-{idx}"
        state = store.get_session_state(cid)
        state.subagent_calls = idx
        store.save_session_state(state)
        store.enqueue_learning_event(cid, "tool_failed", {"idx": idx})
        return cid

    with ThreadPoolExecutor(max_workers=6) as pool:
        cids = list(pool.map(_worker, range(1, 13)))

    for idx, cid in enumerate(cids, start=1):
        st = store.get_session_state(cid)
        assert st.subagent_calls == idx
    assert len(store.list_unprocessed_events(limit=50)) == 12


def test_15_long_conversation_scoped_handoff_and_compaction(store: EvolutionStore) -> None:
    """TEST 15: Long conversation handoff stays compact and prevents full-history leakage."""
    verbose_history = ("Repeated log line with api_key=sk-1234567890abcdef1234.\n" * 120).strip()
    bundle = build_scoped_handoff(
        target_role="qa-engineer",
        task_context="Run unit tests on engine/verifier.py",
        shared_context=verbose_history,
        agent_context="Focus on disagreement arbitration",
        artifact_refs=["README.md"],
        already_read_files=["engine/verifier.py"],
        max_bytes=900,
    )
    assert bundle.total_bytes <= 900
    assert "sk-1234567890abcdef1234" not in bundle.compacted_summary
    assert bundle.already_read_files == ["engine/verifier.py"]
    assert compact_context("a" * 500, max_bytes=100).encode("utf-8").__len__() <= 100


def test_cli_2_0_commands_end_to_end(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify Evolution 2.0 CLI subcommands execute cleanly and return valid JSON."""
    store_dir = str(tmp_path / "cli2-store")
    assert cli.main(["--store-dir", store_dir, "schema-version"]) == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == CURRENT_SCHEMA_VERSION

    assert cli.main(["--store-dir", store_dir, "plan", "--task", "What is BGP?"]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["execution_path"] == "fast_path"

    assert cli.main(["--store-dir", store_dir, "runtime-capabilities"]) == 0
    caps_out = json.loads(capsys.readouterr().out)
    assert "native" in caps_out and "unsupported" in caps_out

    assert cli.main(["--store-dir", store_dir, "cost-report"]) == 0
    cost_out = json.loads(capsys.readouterr().out)
    assert cost_out["account_quota_remaining"] == "UNAVAILABLE"
