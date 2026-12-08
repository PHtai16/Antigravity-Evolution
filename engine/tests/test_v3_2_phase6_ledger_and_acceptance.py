"""Phase 6 tests: unified telemetry_ledger migration/reconciliation, zero-comment guard, and v3.2.0 security parity."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import sqlite3
import tokenize

from engine import hooks_runner
from engine.guards_core import check_safety_gates, write_last_error_flag
from engine.mcp_server import EvolutionMCPServer
from engine.models import (
    AgentMetricRecord,
    CauseCertainty,
    CostLedgerEntry,
    HookInput,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    TelemetryRecordKind,
    UsageRecord,
    UsageSource,
)
from engine.store import CURRENT_SCHEMA_VERSION, EvolutionStore


def test_unified_telemetry_ledger_backfill_dual_write_and_reconciliation(
    tmp_path: Path,
) -> None:
    """Verify non-destructive backfill and live dual-write maintain 100% row and token parity."""
    store = EvolutionStore(root_dir=tmp_path / "ledger-store")
    assert CURRENT_SCHEMA_VERSION == 8
    assert store.get_schema_version() == 8

    with store._connect() as conn, conn:
        conn.execute(
            """
            INSERT INTO agent_metrics (
                metric_id, agent_name, conversation_id, task_category, model_name,
                succeeded, test_passed, qa_rejected, retry_count, step_count,
                duration_seconds, input_tokens, output_tokens, cache_read_tokens,
                subagent_calls, duplicate_reads, loop_count, knowledge_reused,
                context_bytes, local_ops, notes, created_at
            ) VALUES (
                'legacy-am-1', 'master-orchestrator', 'conv-leg-1', 'coding', 'gemini-pro',
                1, 1, 0, 1, 7, 12.5, 1400, 320, 600, 2, 0, 0, 1, 4096, 3, 'legacy row', '2026-12-01T00:00:00+00:00'
            )
            """
        )

    sync_first = store.sync_telemetry_ledger()
    assert sync_first["agent_metrics_synced"] >= 1
    sync_second = store.sync_telemetry_ledger()
    assert sync_second["agent_metrics_synced"] >= 1

    store.record_agent_metric(
        AgentMetricRecord(
            metric_id="am-live-2",
            agent_name="software-developer",
            conversation_id="conv-live-2",
            task_category="coding",
            model_name="gemini-pro",
            succeeded=True,
            test_passed=True,
            retry_count=0,
            step_count=5,
            input_tokens=2000,
            output_tokens=450,
            cache_read_tokens=900,
        )
    )
    store.record_usage(
        UsageRecord(
            record_id="ur-live-2",
            provider="antigravity",
            model="gemini-pro",
            agent_name="software-developer",
            task_id="task-2",
            session_id="conv-live-2",
            input_tokens=2000,
            output_tokens=450,
            cache_read_tokens=900,
            token_source=UsageSource.MEASURED,
            status="completed",
        )
    )
    store.record_cost_entry(
        CostLedgerEntry(
            entry_id="cl-live-2",
            conversation_id="conv-live-2",
            task_id="task-2",
            agent_name="software-developer",
            model="gemini-pro",
            workflow_phase="execution",
            input_tokens=2000,
            output_tokens=450,
            cache_read_tokens=900,
            token_source=UsageSource.MEASURED,
            model_calls=2,
            subagent_calls=1,
            succeeded=True,
        )
    )

    recon = store.reconcile_telemetry_ledger()
    assert recon["reconciled"] is True
    assert recon["total_ledger_rows"] == 4
    assert recon["agent_performance"]["ledger"]["rows"] == 2
    assert recon["agent_performance"]["ledger"]["input_tokens"] == 3400
    assert recon["resource_consumption"]["ledger"]["rows"] == 1
    assert recon["phase_cost_attribution"]["ledger"]["rows"] == 1

    perf_entries = store.list_telemetry_ledger(
        record_kind=TelemetryRecordKind.AGENT_PERFORMANCE
    )
    assert len(perf_entries) == 2
    conv_entries = store.list_telemetry_ledger(conversation_id="conv-live-2")
    assert len(conv_entries) == 3

    reverted_ver = store.rollback_schema_to_v1()
    assert reverted_ver == 1


def test_automatic_schema_v6_to_v8_migration_backfills_all_three_legacy_tables(
    tmp_path: Path,
) -> None:
    """Verify opening an existing Schema v6 DB automatically upgrades to v8 and backfills all 3 tables."""
    mig_dir = tmp_path / "v6-upgrade-store"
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
                INSERT INTO schema_migrations VALUES (6, 'v3.0 schema', '2026-12-01T00:00:00+00:00');

                CREATE TABLE agent_metrics (
                    metric_id TEXT PRIMARY KEY,
                    agent_name TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    task_category TEXT NOT NULL,
                    model_name TEXT NOT NULL DEFAULT '',
                    succeeded INTEGER NOT NULL,
                    test_passed INTEGER,
                    qa_rejected INTEGER NOT NULL,
                    retry_count INTEGER NOT NULL,
                    step_count INTEGER NOT NULL,
                    duration_seconds REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cache_read_tokens INTEGER,
                    subagent_calls INTEGER NOT NULL DEFAULT 0,
                    duplicate_reads INTEGER NOT NULL DEFAULT 0,
                    loop_count INTEGER NOT NULL DEFAULT 0,
                    knowledge_reused INTEGER NOT NULL DEFAULT 0,
                    context_bytes INTEGER NOT NULL DEFAULT 0,
                    local_ops INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                INSERT INTO agent_metrics VALUES (
                    'v6-am-1', 'qa-engineer', 'conv-v6', 'verification', 'flash',
                    1, 1, 0, 0, 4, 5.2, 800, 190, 300, 0, 0, 0, 1, 2048, 2, 'v6 row', '2026-12-01T00:00:00+00:00'
                );

                CREATE TABLE usage_records (
                    record_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT NOT NULL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cached_input_tokens INTEGER,
                    cache_read_tokens INTEGER,
                    token_source TEXT NOT NULL,
                    estimated_cost REAL,
                    actual_cost REAL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL
                );
                INSERT INTO usage_records VALUES (
                    'v6-ur-1', 'antigravity', 'flash', 'qa-engineer', 't-v6', 'conv-v6',
                    '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:05+00:00',
                    800, 190, 0, 300, 'measured', NULL, NULL, 0, 'completed'
                );

                CREATE TABLE cost_ledger (
                    entry_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    model TEXT NOT NULL,
                    skill_name TEXT NOT NULL,
                    workflow_phase TEXT NOT NULL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cache_read_tokens INTEGER,
                    cache_write_tokens INTEGER,
                    token_source TEXT NOT NULL,
                    model_calls INTEGER NOT NULL DEFAULT 0,
                    subagent_calls INTEGER NOT NULL DEFAULT 0,
                    duration_seconds REAL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    error_count INTEGER NOT NULL DEFAULT 0,
                    succeeded INTEGER NOT NULL DEFAULT 1,
                    estimated_cost_usd REAL,
                    created_at TEXT NOT NULL
                );
                INSERT INTO cost_ledger VALUES (
                    'v6-cl-1', 'conv-v6', 't-v6', 'qa-engineer', 'flash', 'evolution-ops', 'verification',
                    800, 190, 300, 0, 'measured', 1, 0, 5.2, 0, 0, 1, NULL, '2026-12-01T00:00:05+00:00'
                );
                PRAGMA user_version = 6;
                """
            )
    finally:
        conn.close()

    upgraded_store = EvolutionStore(root_dir=mig_dir)
    assert upgraded_store.get_schema_version() == 8
    recon = upgraded_store.reconcile_telemetry_ledger()
    assert recon["reconciled"] is True
    assert recon["total_ledger_rows"] == 3
    assert recon["agent_performance"]["ledger"]["input_tokens"] == 800
    assert recon["resource_consumption"]["ledger"]["input_tokens"] == 800
    assert recon["phase_cost_attribution"]["ledger"]["input_tokens"] == 800


def test_v3_2_modules_tests_and_dashboard_contain_zero_code_comments() -> None:
    """Enforce mandatory user rule: zero inline or block comments across all v3.2 Python & UI files."""
    plugin_root = Path(__file__).resolve().parents[2]
    engine_dir = plugin_root / "engine"
    target_py_files = [
        *sorted((engine_dir / "_models").glob("*.py")),
        *sorted((engine_dir / "_store").glob("*.py")),
        engine_dir / "store.py",
        engine_dir / "models.py",
        engine_dir / "agent_registry.py",
        engine_dir / "mcp_server.py",
        engine_dir / "workflow_evolver.py",
        engine_dir / "causal_learning.py",
        engine_dir / "governor.py",
        engine_dir / "guards_core.py",
        engine_dir / "hooks_runner.py",
        engine_dir / "skill_registry.py",
        engine_dir / "migrations_legacy.py",
        engine_dir / "cli_runner.py",
        *sorted((engine_dir / "tests").glob("test_v3_2_phase*.py")),
    ]

    for py_path in target_py_files:
        assert py_path.exists(), f"Expected v3.2 file missing: {py_path}"
        source = py_path.read_text(encoding="utf-8")
        comment_tokens = [
            tok
            for tok in tokenize.generate_tokens(io.StringIO(source).readline)
            if tok.type == tokenize.COMMENT
        ]
        assert comment_tokens == [], f"Found forbidden comments in {py_path.name}: {comment_tokens[:3]}"

    dashboard_path = engine_dir / "ui" / "dashboard.html"
    html_text = dashboard_path.read_text(encoding="utf-8")
    assert "<!--" not in html_text
    assert "/*" not in html_text
    assert 'k.startsWith("--")' in html_text
    stripped_schemes = re.sub(r"(?:https?|ui|file):", "", html_text)
    assert "//" not in stripped_schemes


def test_v3_2_0_manifest_security_hardening_and_jit_workspace_isolation(
    tmp_path: Path,
) -> None:
    """Verify 3.2.0 versions, PostToolUse manage_subagents matcher, shell guards, and JIT workspace scope."""
    plugin_root = Path(__file__).resolve().parents[2]
    manifest = json.loads((plugin_root / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "3.2.0"

    hooks_cfg = json.loads((plugin_root / "hooks.json").read_text(encoding="utf-8"))
    post_matcher = hooks_cfg["evolution-lifecycle"]["PostToolUse"][0]["matcher"]
    assert "manage_subagents" in post_matcher

    pyproject_text = (plugin_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "3.2.0"' in pyproject_text

    assert check_safety_gates(
        "edit_file",
        {"Path": str(plugin_root / "rules" / "AGENTS.md")},
    ) is None
    assert check_safety_gates(
        "run_command",
        {"CommandLine": "git push origin main"},
    ) is None
    force_push_gate = check_safety_gates(
        "run_command",
        {"CommandLine": "git push origin main --force"},
    )
    assert force_push_gate is not None and force_push_gate["decision"] == "ask"
    wipe_gate = check_safety_gates(
        "run_command",
        {"CommandLine": "Format-Volume -DriveLetter D"},
    )
    assert wipe_gate is not None and wipe_gate["decision"] == "force_ask"

    store = EvolutionStore(root_dir=tmp_path / "ver-store")
    srv = EvolutionMCPServer(store=store)
    init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["version"] == "3.2.0"

    store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-jit-other-repo",
            title="Repo-isolated sqlite lock fix",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Fix sqliteOperationalError inside repo other-service only.",
            content="Repo specific fix.",
            environment_scope="repo:other-service",
            confidence=0.9,
            certainty=CauseCertainty.CONFIRMED,
        )
    )
    write_last_error_flag(store.root_dir, "conv-jit-scope", "run_command", "sqliteOperationalError")
    jit_out = hooks_runner.handle_pre_invocation(
        HookInput(
            conversationId="conv-jit-scope",
            invocationNum=1,
            workspacePaths=[],
            lastUserInput="Check status",
        ),
        store,
    )
    assert "injectSteps" not in jit_out
