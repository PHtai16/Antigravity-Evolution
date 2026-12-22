"""Tests for two-tier domain/workspace isolation, anonymized contrastive evaluator, and evolution budget ledger."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sqlite3
import tokenize

import pytest

from engine import cli, hooks_runner
from engine.causal_learning import (
    detect_project_specific_markers,
    infer_workspace_scope,
    is_workspace_compatible,
    parse_environment_scope,
)
from engine.contrastive_evaluator import (
    evaluate_contrastive_pair,
    evaluate_knowledge_contrastive,
)
from engine.mcp_server import EvolutionMCPServer
from engine.models import (
    ArtifactKind,
    CauseCertainty,
    ContrastiveCandidate,
    EvolutionBudgetEntry,
    HookInput,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    SkillLifecycleStatus,
)
from engine.routing import build_context_pack
from engine.skill_factory import (
    build_default_skill_spec,
    create_skill_draft,
    promote_skill,
    validate_skill_draft,
)
from engine.store import EvolutionStore
from engine.workflow_evolver import evolve_completed_workflow


@pytest.fixture()
def v33_store(tmp_path: Path) -> EvolutionStore:
    """Create an isolated EvolutionStore for Harness2-inspired upgrade tests."""
    return EvolutionStore(root_dir=tmp_path / "v33-store")


def test_legacy_repo_url_and_runtime_db_lessons_are_blocked_without_mutating_existing_db(
    v33_store: EvolutionStore,
) -> None:
    """Verify legacy windows-scoped repo URL and .runtime DB rows never leak into unrelated chats."""
    with v33_store._connect() as conn, conn:
        conn.execute(
            """
            INSERT INTO knowledge_items (
                item_id, title, category, artifact_kind, failure_category,
                causal_signature, source_session_id, status, summary, content, source,
                tech_context_json, tags_json, confidence, verification_score,
                environment_fit, environment_scope, related_item_ids_json, certainty,
                verification_evidence, known_limitations, usage_count,
                helpful_count, ineffective_count, version, content_hash,
                source_commit, file_hashes_json, ttl_hours, staleness_checked_at,
                created_at, last_verified_at, updated_at
            ) VALUES (
                'legacy-claude-office',
                'Verified fix (run_command / windows): Exit 1: SyntaxError: invalid syntax',
                'technical', 'RECOVERY_RULE', 'syntax_error', 'sig-1', 'sess-1',
                'ACTIVE',
                'When python -u -c fails, use rm = fetch("https://api.github.com/repos/W17ant/Claude-Office/readme")',
                'Verified Recovery: fetch("https://api.github.com/repos/W17ant/Claude-Office/readme")',
                'transcript_analyzer',
                '["windows", "run_command"]',
                '["windows", "causal_recovery"]',
                0.98, 0.90, 1.0, 'windows', '[]', 'confirmed',
                'Verified', '', 5, 2, 0, 4, 'hash-1', '', '{}', NULL, NULL,
                '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO knowledge_items (
                item_id, title, category, artifact_kind, failure_category,
                causal_signature, source_session_id, status, summary, content, source,
                tech_context_json, tags_json, confidence, verification_score,
                environment_fit, environment_scope, related_item_ids_json, certainty,
                verification_evidence, known_limitations, usage_count,
                helpful_count, ineffective_count, version, content_hash,
                source_commit, file_hashes_json, ttl_hours, staleness_checked_at,
                created_at, last_verified_at, updated_at
            ) VALUES (
                'legacy-ai-village-db',
                'Verified fix (run_command / windows): sqlite3.OperationalError: no such column: current_status',
                'technical', 'RECOVERY_RULE', 'configuration_mismatch', 'sig-2', 'sess-2',
                'ACTIVE',
                'When sqlite3 script fails, use db = sqlite3.connect(".runtime/ai_village.db")',
                'Verified Recovery: db = sqlite3.connect(".runtime/ai_village.db")',
                'transcript_analyzer',
                '["windows", "run_command"]',
                '["windows", "causal_recovery"]',
                0.82, 0.85, 1.0, 'windows', '[]', 'confirmed',
                'Verified', '', 4, 1, 0, 4, 'hash-2', '', '{}', NULL, NULL,
                '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00'
            )
            """
        )

    v33_store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-clean-global-python",
            title="PowerShell 5.1 Python stdin piping",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.ACTIVE,
            summary="Use PowerShell here-string piped into python -u - to avoid quote stripping.",
            content="Clean OS-level guidance without repo-specific URLs or DB paths.",
            source="manual",
            tech_context=["windows", "python", "run_command"],
            tags=["windows", "python", "powershell"],
            environment_scope="global",
            confidence=0.92,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified with pytest",
        )
    )

    assert "repo:claude-office" in detect_project_specific_markers(
        'fetch("https://api.github.com/repos/W17ant/Claude-Office/readme")'
    )
    assert "repo:ai-village" in detect_project_specific_markers(
        'db = sqlite3.connect(".runtime/ai_village.db")'
    )

    unrelated_pack = build_context_pack(
        v33_store,
        keywords="github python sqlite3 windows",
        workspace_paths=[],
        active_domain="code",
    )
    returned_ids = [it["item_id"] for it in unrelated_pack.items]
    assert "legacy-claude-office" not in returned_ids
    assert "legacy-ai-village-db" not in returned_ids
    assert "know-clean-global-python" in returned_ids
    assert unrelated_pack.scope_blocked_count >= 2

    aiv_pack = build_context_pack(
        v33_store,
        keywords="sqlite3 current_status",
        workspace_paths=[r"C:\Projects\AI-Village"],
        active_domain="code",
    )
    assert [it["item_id"] for it in aiv_pack.items] == ["legacy-ai-village-db"]

    legacy_row = v33_store.get_knowledge("legacy-claude-office")
    assert legacy_row is not None
    assert legacy_row.environment_scope == "windows"
    assert legacy_row.status == KnowledgeStatus.ACTIVE

    hook_out = hooks_runner.handle_pre_invocation(
        HookInput(
            conversationId="conv-unrelated-gh",
            invocationNum=1,
            workspacePaths=[],
            lastUserInput="Inspect https://github.com/google-research/harness2 using python sqlite3",
        ),
        v33_store,
    )
    injected_text = (
        hook_out.get("injectSteps", [{}])[0]
        .get("systemMessage", {})
        .get("systemMessage", "")
    )
    assert "Claude-Office" not in injected_text
    assert "ai_village.db" not in injected_text

    budget_summary = v33_store.get_evolution_budget_summary(conversation_id="conv-unrelated-gh")
    assert budget_summary.total_scope_blocks >= 2
    assert budget_summary.total_llm_calls == 0


def test_two_tier_domain_isolation_and_auto_narrowing_for_new_captures(
    v33_store: EvolutionStore,
) -> None:
    """Verify domain:<name> blocks cross-domain recall and new auto-captures auto-narrow repo scopes."""
    assert parse_environment_scope("global") == ("global", "", "")
    assert parse_environment_scope("workspace:My_App|domain:network") == ("workspace", "my-app", "network")
    assert parse_environment_scope("domain:security") == ("domain", "", "security")

    assert is_workspace_compatible("domain:network", "Cisco OSPF check", [], active_domain="code") is False
    assert is_workspace_compatible("domain:network", "Cisco OSPF check", [], active_domain="general") is False
    assert is_workspace_compatible("domain:network", "Cisco OSPF check", [], active_domain="network") is True
    assert infer_workspace_scope("generic hint", domain="network") == "domain:network"

    v33_store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-net-domain-only",
            title="Cisco OSPF area authentication check",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Verify OSPF authentication key mismatches with show ip ospf interface.",
            content="Network domain specific troubleshooting guidance.",
            source="manual",
            tech_context=["network", "cisco"],
            tags=["network", "ospf"],
            environment_scope="domain:network",
            confidence=0.90,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified",
        )
    )

    code_matches = v33_store.query_knowledge(
        keywords="ospf authentication",
        workspace_paths=[],
        domain="code",
        increment_usage=False,
    )
    assert code_matches == []

    net_matches = v33_store.query_knowledge(
        keywords="ospf authentication",
        workspace_paths=[],
        domain="network",
        increment_usage=False,
    )
    assert [m.item_id for m in net_matches] == ["know-net-domain-only"]

    new_auto = v33_store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-new-auto-repo-url",
            title="Verified fix (run_command / windows): API fetch syntax",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Use fetch('https://github.com/acme/billing-core/issues') via stdin.",
            content="Verified Recovery: python -u - fetching https://github.com/acme/billing-core/issues",
            source="transcript_analyzer",
            environment_scope="windows",
            confidence=0.85,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified",
        )
    )
    assert new_auto.environment_scope == "repo:billing-core"


def test_anonymized_contrastive_evaluator_enforces_margin_blinding_and_safety_veto(
    v33_store: EvolutionStore,
) -> None:
    """Verify blind slot assignment, tie retention, hard safety veto, and knowledge/skill/workflow gates."""
    base_cand = ContrastiveCandidate(
        candidate_id="cand-base",
        role="baseline",
        version=1,
        scope="global",
        step_count=6,
        retry_count=2,
        error_count=2,
        tests_passed=False,
        test_case_count=0,
        helpful_count=1,
        ineffective_count=1,
        confidence=0.65,
        verification_score=0.55,
    )
    better_cand = ContrastiveCandidate(
        candidate_id="cand-better",
        role="challenger",
        version=2,
        scope="global",
        step_count=4,
        retry_count=0,
        error_count=0,
        tests_passed=True,
        test_case_count=2,
        helpful_count=3,
        ineffective_count=0,
        confidence=0.90,
        verification_score=0.88,
    )
    win_res = evaluate_contrastive_pair(
        baseline=base_cand,
        challenger=better_cand,
        target_type="knowledge",
        target_id="know-target",
        min_margin=0.03,
    )
    assert set(win_res.blind_order) == {"Candidate_A", "Candidate_B"}
    assert set(win_res.blind_mapping.values()) == {"baseline", "challenger"}
    assert win_res.winner == "challenger"
    assert win_res.promote_challenger is True
    assert win_res.score_delta > 0.10

    tie_res = evaluate_contrastive_pair(
        baseline=better_cand,
        challenger=better_cand.model_copy(update={"candidate_id": "cand-same", "version": 3}),
        target_type="knowledge",
        target_id="know-tie",
        min_margin=0.03,
    )
    assert tie_res.winner == "tie"
    assert tie_res.winning_slot == "TIE"
    assert tie_res.promote_challenger is False

    unsafe_cand = better_cand.model_copy(
        update={"candidate_id": "cand-unsafe", "has_project_leakage": True, "scope": "global"}
    )
    veto_res = evaluate_contrastive_pair(
        baseline=base_cand,
        challenger=unsafe_cand,
        target_type="knowledge",
        target_id="know-veto",
    )
    assert veto_res.winner == "baseline"
    assert veto_res.promote_challenger is False
    assert "project_leakage_in_global_scope" in veto_res.why

    base_item = v33_store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-base-rule",
            title="Baseline rule",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Old unverified approach.",
            content="Old content.",
            environment_scope="global",
            confidence=0.60,
            verification_score=0.50,
            certainty=CauseCertainty.PROBABLE,
            verification_evidence="Manual check",
        )
    )
    chal_item = KnowledgeItem(
        item_id="know-chal-rule",
        title="Improved verified rule",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.CANDIDATE,
        summary="Clean deterministic approach with pytest coverage.",
        content="Verified content without repo leakage.",
        environment_scope="global",
        confidence=0.92,
        verification_score=0.90,
        helpful_count=3,
        certainty=CauseCertainty.CONFIRMED,
        verification_evidence="Automated tests passed in pytest",
    )
    promo = v33_store.promote_knowledge_contrastive(
        baseline_id=base_item.item_id,
        challenger_item=chal_item,
        target_status=KnowledgeStatus.ACTIVE,
        conversation_id="conv-promo-1",
    )
    assert promo["promoted"] is True
    assert v33_store.get_knowledge("know-chal-rule").status == KnowledgeStatus.ACTIVE
    assert v33_store.get_knowledge("know-base-rule").status == KnowledgeStatus.SUPERSEDED

    spec = build_default_skill_spec(
        name="clean-json-validator",
        purpose="Validate JSON schemas deterministically with zero LLM overhead.",
        domain="code",
        procedure=["Run python schema validation script", "Verify pytest passes with exit code 0"],
        test_cases=["Valid schema passes", "Malformed JSON raises ValueError"],
    )
    draft = create_skill_draft(v33_store, spec)
    validate_skill_draft(
        v33_store,
        draft.skill_id,
        test_results=[("valid", True, "exit 0"), ("invalid", True, "ValueError raised")],
        cost_benefit_note="Saves repeated ad-hoc parsing overhead.",
    )
    promoted_sk = promote_skill(v33_store, draft.skill_id, target_status=SkillLifecycleStatus.VERIFIED)
    assert promoted_sk.status == SkillLifecycleStatus.VERIFIED
    eval_history = v33_store.list_contrastive_evaluations(target_type="skill", target_id=draft.skill_id)
    assert len(eval_history) == 1
    assert eval_history[0].promote_challenger is True

    wf_s1 = evolve_completed_workflow(
        store=v33_store,
        conversation_id="conv-wf-c1",
        objective="Build deterministic schema validator and checksum exporter",
        step_count=8,
        error_count=2,
        tests_executed=True,
        final_step_error=False,
        tools_used=["read_file", "edit_file", "run_command"],
        subagents_used=["software-developer"],
        edited_code_files=["validator/schema.py"],
    )
    wf_s2 = evolve_completed_workflow(
        store=v33_store,
        conversation_id="conv-wf-c2",
        objective="Build deterministic schema validator and checksum exporter",
        step_count=4,
        error_count=0,
        tests_executed=True,
        final_step_error=False,
        tools_used=["read_file", "edit_file", "run_command"],
        subagents_used=["software-developer"],
        edited_code_files=["validator/schema.py"],
    )
    assert wf_s1["item_id"] is not None
    assert wf_s2["optimized"] is True
    assert wf_s2["contrastive_evaluation_id"] is not None


def test_budget_ledger_auto_upgrade_cli_dashboard_and_zero_comments(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify non-destructive v8 upgrade, CLI budget/contrastive commands, dashboard snapshot, and zero comments."""
    mig_dir = tmp_path / "existing-v8"
    mig_dir.mkdir(parents=True)
    db_file = mig_dir / "evolution.db"
    conn = sqlite3.connect(db_file)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE schema_migrations (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                INSERT INTO schema_migrations VALUES (8, 'v3.2 schema', '2026-12-01T00:00:00+00:00');
                PRAGMA user_version = 8;
                """
            )
    finally:
        conn.close()

    upgraded = EvolutionStore(root_dir=mig_dir)
    assert upgraded.get_schema_version() == 8
    upgraded.record_evolution_budget(
        EvolutionBudgetEntry(
            budget_id="eb-test-1",
            conversation_id="conv-cli",
            operation_kind="workflow_evolution",
            scope="domain:code",
            rollouts=1,
            improvement_stages=1,
            retries=0,
            llm_calls=0,
            items_evaluated=2,
            items_promoted=1,
            items_rejected=0,
            items_blocked_by_scope=3,
            context_bytes_injected=420,
            notes="Verified zero-LLM pass",
        )
    )
    summary = upgraded.get_evolution_budget_summary()
    assert summary.total_entries == 1
    assert summary.total_rollouts == 1
    assert summary.total_scope_blocks == 3
    assert summary.zero_llm_ratio == 1.0
    assert summary.promotion_acceptance_rate == 1.0

    rc = cli.main(["--store-dir", str(mig_dir), "evolution-budget"])
    assert rc == 0
    cli_budget = json.loads(capsys.readouterr().out)
    assert cli_budget["summary"]["total_scope_blocks"] == 3
    assert len(cli_budget["recent_entries"]) == 1

    rc_hist = cli.main(["--store-dir", str(mig_dir), "contrastive-history"])
    assert rc_hist == 0
    assert json.loads(capsys.readouterr().out)["evaluations"] == []

    upgraded.upsert_knowledge(
        KnowledgeItem(
            item_id="cli-base",
            title="CLI base rule",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Old manual check.",
            content="Old content.",
            environment_scope="domain:network",
            confidence=0.60,
            verification_score=0.50,
            certainty=CauseCertainty.PROBABLE,
        )
    )
    upgraded.upsert_knowledge(
        KnowledgeItem(
            item_id="cli-chal",
            title="CLI improved rule",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.CANDIDATE,
            summary="Verified automated check with pytest coverage.",
            content="Clean deterministic procedure.",
            environment_scope="domain:network",
            confidence=0.92,
            verification_score=0.90,
            helpful_count=2,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified with pytest",
        )
    )
    rc_ceval = cli.main(
        [
            "--store-dir",
            str(mig_dir),
            "contrastive-eval",
            "--baseline-id",
            "cli-base",
            "--challenger-id",
            "cli-chal",
            "--promote",
            "--status",
            "ACTIVE",
        ]
    )
    assert rc_ceval == 0
    ceval_out = json.loads(capsys.readouterr().out)
    assert ceval_out["promoted"] is True

    rc_q_miss = cli.main(
        [
            "--store-dir",
            str(mig_dir),
            "query",
            "automated check",
            "--domain",
            "code",
        ]
    )
    assert rc_q_miss == 0
    assert json.loads(capsys.readouterr().out)["knowledge"] == []

    rc_q_hit = cli.main(
        [
            "--store-dir",
            str(mig_dir),
            "query",
            "automated check",
            "--domain",
            "network",
        ]
    )
    assert rc_q_hit == 0
    q_hit_items = json.loads(capsys.readouterr().out)["knowledge"]
    assert [it["item_id"] for it in q_hit_items] == ["cli-chal"]

    srv = EvolutionMCPServer(store=upgraded)
    snap = srv.build_dashboard_snapshot()
    assert snap["evolution_budget"]["total_scope_blocks"] == 3
    assert len(snap["contrastive_evaluations"]) >= 1

    assert upgraded.rollback_schema_to_v1() == 1

    plugin_root = Path(__file__).resolve().parents[2]
    engine_dir = plugin_root / "engine"
    checked_files = [
        engine_dir / "contrastive_evaluator.py",
        engine_dir / "_store" / "_evolution_ledger.py",
        engine_dir / "routing.py",
        engine_dir / "causal_learning.py",
        engine_dir / "hooks_runner.py",
        engine_dir / "workflow_evolver.py",
        engine_dir / "skill_factory.py",
        engine_dir / "mcp_server.py",
        engine_dir / "tests" / "test_v3_3_harness2_upgrades.py",
    ]
    for py_path in checked_files:
        source = py_path.read_text(encoding="utf-8")
        comment_tokens = [
            tok
            for tok in tokenize.generate_tokens(io.StringIO(source).readline)
            if tok.type == tokenize.COMMENT
        ]
        assert comment_tokens == [], f"Found forbidden comments in {py_path.name}: {comment_tokens[:3]}"
