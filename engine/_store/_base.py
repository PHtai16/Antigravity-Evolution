"""Internal EvolutionStore domain mixin (_base)."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
from typing import TYPE_CHECKING, Any
import uuid

from engine._models._primitives import (
    ArtifactKind,
    CauseCertainty,
    CoordinationPattern,
    FailureCategory,
    KnowledgeCategory,
    KnowledgeStatus,
    ModelTier,
    RuntimeTaskStatus,
    SkillLifecycleStatus,
    TaskComplexity,
    UsageSource,
    utc_now_iso,
)
from engine._store._helpers import (
    CURRENT_SCHEMA_VERSION,
    DEFAULT_STORE_DIR,
    _CERTAINTY_RANK,
    _GENERIC_META_TERMS,
    _RETIRED_OR_BLOCKED_STATUSES,
    _RETRIEVAL_STOPWORDS,
    _STATUS_RANK,
    _TECH_2CHAR_ALLOWLIST,
    _TRUSTED_CONTEXT_STATUSES,
    _build_fts5_or_query,
    _extract_search_terms,
    _file_sha256,
    _parse_iso,
    _sanitize_slug,
    compute_body_hash,
    compute_content_hash,
    logger,
)
from engine.redactor import redact_data, redact_text

if TYPE_CHECKING:
    from engine.models import (
        AdaptiveRoutePlan,
        AgentAssignment,
        AgentMetricRecord,
        ApprovalAuditRecord,
        BatchLearningReport,
        BudgetConfig,
        CLIRunOutcome,
        CausalLinkAssessment,
        CausalRecoveryLesson,
        CommandIntegrityResult,
        CompletionGateResult,
        ContextPack,
        CostLedgerEntry,
        DisagreementRecord,
        ExperienceRecord,
        FailurePattern,
        HandoffEfficiencyReport,
        HookInput,
        HookToolCall,
        ImprovementProposal,
        IntakeClarityAssessment,
        KnowledgeItem,
        KnowledgeVersion,
        LearningEffectivenessReport,
        LearningEvent,
        MaintenanceReport,
        RollbackAuditRecord,
        RoutingDecision,
        RuntimeTaskNode,
        ScopedContextBundle,
        SessionState,
        SkillGapReport,
        SkillSpec,
        TeamBlueprint,
        UsageRecord,
        UsageReport,
        VerificationCriterion,
    )

_VERIFIED_SCHEMA_CACHE: set[tuple[str, int, int]] = set()


class _StoreConnectionBase:
    """Responsibility-scoped EvolutionStore methods (_base)."""

    def __init__(self, root_dir: Path | None = None) -> None:
        """Initialize store directories and database schema.

        Args:
            root_dir: Directory where evolution.db and artifacts live.
        """
        self.root_dir: Path = root_dir if root_dir is not None else DEFAULT_STORE_DIR
        self.db_path: Path = self.root_dir / "evolution.db"
        self.versions_dir: Path = self.root_dir / "versions"
        self.draft_skills_dir: Path = self.root_dir / "draft_skills"
        self.proposals_dir: Path = self.root_dir / "proposals"
        self._ensure_layout()
        self._init_schema()

    def _ensure_layout(self) -> None:
        """Create required storage subdirectories if missing."""
        for directory in (
            self.root_dir,
            self.versions_dir,
            self.draft_skills_dir,
            self.proposals_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with row factory and WAL mode."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @staticmethod
    def _ensure_columns(
        conn: sqlite3.Connection, table: str, columns: dict[str, str]
    ) -> None:
        """Idempotently add missing columns to existing SQLite tables with strict identifier validation."""
        ident_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
        if not ident_re.match(table):
            raise ValueError(f"Unsafe SQLite table identifier: {table!r}")
        existing = {
            row["name"] for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        }
        for col_name, col_def in columns.items():
            if not ident_re.match(col_name):
                raise ValueError(f"Unsafe SQLite column identifier: {col_name!r}")
            if col_name not in existing:
                conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{col_name}" {col_def}')

    def get_schema_version(self) -> int:
        """Return the current SQLite PRAGMA user_version for evolution.db."""
        with closing(self._connect()) as conn:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])

    def _init_schema(self) -> None:
        """Create database tables, indexes, and versioned non-destructive migrations."""
        db_key: tuple[str, int, int] | None = None
        if self.db_path.exists():
            try:
                st = self.db_path.stat()
                if st.st_size >= 4096:
                    db_key = (str(self.db_path), st.st_mtime_ns, st.st_size)
                    if db_key in _VERIFIED_SCHEMA_CACHE:
                        return
            except OSError:
                db_key = None
        with closing(self._connect()) as conn:
            current_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if current_ver >= CURRENT_SCHEMA_VERSION:
                has_mig = conn.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
                    "AND name IN ('schema_migrations', 'evolution_budget_ledger', 'contrastive_evaluations')"
                ).fetchone()
                if has_mig is not None and int(has_mig[0]) == 3:
                    if db_key is not None:
                        _VERIFIED_SCHEMA_CACHE.add(db_key)
                    return

        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_items (
                    item_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    tech_context_json TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    certainty TEXT NOT NULL,
                    verification_evidence TEXT NOT NULL,
                    known_limitations TEXT NOT NULL,
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    content_hash TEXT NOT NULL,
                    source_commit TEXT NOT NULL DEFAULT '',
                    file_hashes_json TEXT NOT NULL DEFAULT '{}',
                    ttl_hours INTEGER,
                    staleness_checked_at TEXT,
                    created_at TEXT NOT NULL,
                    last_verified_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_knowledge_status
                    ON knowledge_items (status);
                CREATE INDEX IF NOT EXISTS idx_knowledge_hash
                    ON knowledge_items (content_hash);

                CREATE TABLE IF NOT EXISTS knowledge_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    content TEXT NOT NULL,
                    change_description TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    validation_result TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (item_id, version)
                );

                CREATE TABLE IF NOT EXISTS failure_patterns (
                    failure_id TEXT PRIMARY KEY,
                    environment TEXT NOT NULL,
                    technology TEXT NOT NULL,
                    symptoms TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    certainty TEXT NOT NULL,
                    failed_approaches_json TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    verification_method TEXT NOT NULL,
                    applicability_conditions TEXT NOT NULL,
                    known_limitations TEXT NOT NULL,
                    related_items_json TEXT NOT NULL,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    signature_hash TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experience_records (
                    experience_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    category TEXT NOT NULL,
                    tools_used_json TEXT NOT NULL,
                    subagents_used_json TEXT NOT NULL,
                    errors_encountered_json TEXT NOT NULL,
                    recoveries_json TEXT NOT NULL,
                    tests_executed INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    verification_evidence TEXT NOT NULL,
                    environment_info TEXT NOT NULL,
                    meaningful_learning INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS improvement_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    current_behavior TEXT NOT NULL,
                    observed_limitation TEXT NOT NULL,
                    proposed_improvement TEXT NOT NULL,
                    expected_benefit TEXT NOT NULL,
                    potential_risks TEXT NOT NULL,
                    required_changes_json TEXT NOT NULL,
                    validation_strategy TEXT NOT NULL,
                    rollback_strategy TEXT NOT NULL,
                    requires_user_approval INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_metrics (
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

                CREATE TABLE IF NOT EXISTS usage_records (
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

                CREATE TABLE IF NOT EXISTS session_states (
                    conversation_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learning_events (
                    event_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    processed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_learning_events_proc
                    ON learning_events (processed, created_at);

                CREATE TABLE IF NOT EXISTS team_blueprints (
                    blueprint_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    complexity TEXT NOT NULL,
                    coordination_pattern TEXT NOT NULL,
                    roles_json TEXT NOT NULL,
                    assignments_json TEXT NOT NULL,
                    skills_json TEXT NOT NULL,
                    verification_mode TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    avg_tokens INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS skill_registry (
                    skill_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    status TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    body_hash TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    skill_path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS skill_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    change_reason TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (skill_id, version)
                );

                CREATE TABLE IF NOT EXISTS runtime_tasks (
                    task_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    parent_task_id TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    agent_role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    task_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_runtime_tasks_conv
                    ON runtime_tasks (conversation_id, status);

                CREATE TABLE IF NOT EXISTS verification_runs (
                    run_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    verification_level TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cost_ledger (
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

                CREATE INDEX IF NOT EXISTS idx_cost_ledger_conv
                    ON cost_ledger (conversation_id, workflow_phase);

                CREATE TABLE IF NOT EXISTS approval_audit (
                    audit_id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rollback_audit (
                    rollback_id TEXT PRIMARY KEY,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    previous_version INTEGER NOT NULL,
                    new_version INTEGER NOT NULL,
                    previous_state TEXT NOT NULL,
                    current_state TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS team_blueprint_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    blueprint_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (blueprint_id, version)
                );

                CREATE TABLE IF NOT EXISTS resource_leases (
                    lease_id TEXT PRIMARY KEY,
                    resource_path TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    parent_conversation_id TEXT NOT NULL DEFAULT '',
                    agent_role TEXT NOT NULL DEFAULT '',
                    lease_mode TEXT NOT NULL DEFAULT 'WRITE',
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    ttl_seconds INTEGER NOT NULL DEFAULT 900,
                    acquired_at TEXT NOT NULL,
                    released_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_resource_leases_active
                    ON resource_leases (resource_path, status);
                CREATE INDEX IF NOT EXISTS idx_resource_leases_conv
                    ON resource_leases (conversation_id, status);

                CREATE TABLE IF NOT EXISTS resource_conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    resource_path TEXT NOT NULL,
                    holder_conversation_id TEXT NOT NULL,
                    requester_conversation_id TEXT NOT NULL,
                    parent_conversation_id TEXT NOT NULL DEFAULT '',
                    resolution_action TEXT NOT NULL DEFAULT 'deny_serialize',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_resource_conflicts_parent
                    ON resource_conflicts (parent_conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS telemetry_ledger (
                    ledger_id TEXT PRIMARY KEY,
                    record_kind TEXT NOT NULL,
                    legacy_source_table TEXT NOT NULL,
                    legacy_source_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    task_id TEXT NOT NULL DEFAULT '',
                    agent_name TEXT NOT NULL,
                    model_name TEXT NOT NULL DEFAULT '',
                    requested_model TEXT NOT NULL DEFAULT 'UNKNOWN',
                    resolved_model TEXT NOT NULL DEFAULT 'UNKNOWN',
                    actual_execution_model TEXT NOT NULL DEFAULT 'UNKNOWN',
                    provider TEXT NOT NULL DEFAULT 'antigravity',
                    skill_name TEXT NOT NULL DEFAULT '',
                    workflow_phase TEXT NOT NULL DEFAULT '',
                    task_category TEXT NOT NULL DEFAULT '',
                    token_source TEXT NOT NULL DEFAULT 'unavailable',
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cached_input_tokens INTEGER,
                    cache_read_tokens INTEGER,
                    cache_write_tokens INTEGER,
                    model_calls INTEGER NOT NULL DEFAULT 0,
                    subagent_calls INTEGER NOT NULL DEFAULT 0,
                    step_count INTEGER NOT NULL DEFAULT 0,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    error_count INTEGER NOT NULL DEFAULT 0,
                    duplicate_reads INTEGER NOT NULL DEFAULT 0,
                    loop_count INTEGER NOT NULL DEFAULT 0,
                    local_ops INTEGER NOT NULL DEFAULT 0,
                    knowledge_reused INTEGER NOT NULL DEFAULT 0,
                    context_bytes INTEGER NOT NULL DEFAULT 0,
                    duration_seconds REAL,
                    succeeded INTEGER,
                    test_passed INTEGER,
                    qa_rejected INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT '',
                    estimated_cost_usd REAL,
                    actual_cost REAL,
                    notes TEXT NOT NULL DEFAULT '',
                    start_time TEXT NOT NULL DEFAULT '',
                    end_time TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE (legacy_source_table, legacy_source_id)
                );

                CREATE INDEX IF NOT EXISTS idx_telemetry_ledger_kind
                    ON telemetry_ledger (record_kind, created_at);
                CREATE INDEX IF NOT EXISTS idx_telemetry_ledger_conv
                    ON telemetry_ledger (conversation_id, record_kind);

                CREATE TABLE IF NOT EXISTS evolution_budget_ledger (
                    budget_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    operation_kind TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'global',
                    rollouts INTEGER NOT NULL DEFAULT 0,
                    improvement_stages INTEGER NOT NULL DEFAULT 0,
                    retries INTEGER NOT NULL DEFAULT 0,
                    llm_calls INTEGER NOT NULL DEFAULT 0,
                    items_evaluated INTEGER NOT NULL DEFAULT 0,
                    items_promoted INTEGER NOT NULL DEFAULT 0,
                    items_rejected INTEGER NOT NULL DEFAULT 0,
                    items_blocked_by_scope INTEGER NOT NULL DEFAULT 0,
                    context_bytes_injected INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_evolution_budget_op
                    ON evolution_budget_ledger (operation_kind, created_at);
                CREATE INDEX IF NOT EXISTS idx_evolution_budget_scope
                    ON evolution_budget_ledger (scope, created_at);

                CREATE TABLE IF NOT EXISTS contrastive_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'global',
                    blind_order_json TEXT NOT NULL,
                    blind_mapping_json TEXT NOT NULL,
                    winning_slot TEXT NOT NULL,
                    winner TEXT NOT NULL,
                    promote_challenger INTEGER NOT NULL DEFAULT 0,
                    baseline_score REAL NOT NULL DEFAULT 0.0,
                    challenger_score REAL NOT NULL DEFAULT 0.0,
                    score_delta REAL NOT NULL DEFAULT 0.0,
                    min_margin REAL NOT NULL DEFAULT 0.03,
                    axis_breakdown_json TEXT NOT NULL,
                    why TEXT NOT NULL DEFAULT '',
                    experience_lesson TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_contrastive_eval_target
                    ON contrastive_evaluations (target_type, target_id, created_at);
                """
            )
            self._ensure_columns(
                conn,
                "knowledge_items",
                {
                    "source_commit": "TEXT NOT NULL DEFAULT ''",
                    "file_hashes_json": "TEXT NOT NULL DEFAULT '{}'",
                    "ttl_hours": "INTEGER",
                    "staleness_checked_at": "TEXT",
                    "helpful_count": "INTEGER NOT NULL DEFAULT 0",
                    "ineffective_count": "INTEGER NOT NULL DEFAULT 0",
                    "artifact_kind": "TEXT NOT NULL DEFAULT 'KNOWLEDGE'",
                    "failure_category": "TEXT NOT NULL DEFAULT ''",
                    "causal_signature": "TEXT NOT NULL DEFAULT ''",
                    "source_session_id": "TEXT NOT NULL DEFAULT ''",
                    "verification_score": "REAL NOT NULL DEFAULT 0.5",
                    "environment_fit": "REAL NOT NULL DEFAULT 1.0",
                    "environment_scope": "TEXT NOT NULL DEFAULT 'windows'",
                    "related_item_ids_json": "TEXT NOT NULL DEFAULT '[]'",
                },
            )
            conn.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                    item_id UNINDEXED,
                    title,
                    summary,
                    content,
                    tags,
                    tech_context
                );

                CREATE TRIGGER IF NOT EXISTS trg_knowledge_fts_ai
                AFTER INSERT ON knowledge_items BEGIN
                    DELETE FROM knowledge_fts WHERE item_id = new.item_id;
                    INSERT INTO knowledge_fts (item_id, title, summary, content, tags, tech_context)
                    VALUES (new.item_id, new.title, new.summary, new.content, new.tags_json, new.tech_context_json);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_knowledge_fts_au
                AFTER UPDATE ON knowledge_items BEGIN
                    DELETE FROM knowledge_fts WHERE item_id = old.item_id;
                    INSERT INTO knowledge_fts (item_id, title, summary, content, tags, tech_context)
                    VALUES (new.item_id, new.title, new.summary, new.content, new.tags_json, new.tech_context_json);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_knowledge_fts_ad
                AFTER DELETE ON knowledge_items BEGIN
                    DELETE FROM knowledge_fts WHERE item_id = old.item_id;
                END;
                """
            )
            k_count = int(conn.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0])
            fts_count = int(conn.execute("SELECT COUNT(*) FROM knowledge_fts").fetchone()[0])
            if k_count != fts_count:
                conn.execute("DELETE FROM knowledge_fts")
                conn.execute(
                    """
                    INSERT INTO knowledge_fts (item_id, title, summary, content, tags, tech_context)
                    SELECT item_id, title, summary, content, tags_json, tech_context_json
                    FROM knowledge_items
                    """
                )
            self._ensure_columns(
                conn,
                "failure_patterns",
                {
                    "occurrence_count": "INTEGER NOT NULL DEFAULT 1",
                    "signature_hash": "TEXT NOT NULL DEFAULT ''",
                },
            )
            self._ensure_columns(
                conn,
                "agent_metrics",
                {
                    "model_name": "TEXT NOT NULL DEFAULT ''",
                    "cache_read_tokens": "INTEGER",
                    "subagent_calls": "INTEGER NOT NULL DEFAULT 0",
                    "duplicate_reads": "INTEGER NOT NULL DEFAULT 0",
                    "loop_count": "INTEGER NOT NULL DEFAULT 0",
                    "knowledge_reused": "INTEGER NOT NULL DEFAULT 0",
                    "context_bytes": "INTEGER NOT NULL DEFAULT 0",
                    "local_ops": "INTEGER NOT NULL DEFAULT 0",
                },
            )
            self._ensure_columns(
                conn,
                "usage_records",
                {
                    "requested_model": "TEXT NOT NULL DEFAULT 'UNKNOWN'",
                    "resolved_model": "TEXT NOT NULL DEFAULT 'UNKNOWN'",
                    "actual_execution_model": "TEXT NOT NULL DEFAULT 'UNKNOWN'",
                },
            )
            self._ensure_columns(
                conn,
                "cost_ledger",
                {
                    "requested_model": "TEXT NOT NULL DEFAULT 'UNKNOWN'",
                    "resolved_model": "TEXT NOT NULL DEFAULT 'UNKNOWN'",
                    "actual_execution_model": "TEXT NOT NULL DEFAULT 'UNKNOWN'",
                },
            )
            self._ensure_columns(
                conn,
                "improvement_proposals",
                {
                    "approved_content_hash": "TEXT NOT NULL DEFAULT ''",
                    "approved_by": "TEXT NOT NULL DEFAULT ''",
                    "approved_at": "TEXT",
                },
            )
            now = utc_now_iso()
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (1, "Baseline 1.0 schema verified", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (2, "Evolution 2.0 adaptive factory, skill registry, runtime DAG, verification, and cost ledger", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (3, "Phase 2.1 3-stage model routing attribution (requested, resolved, actual_execution_model)", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (4, "Phase 2.2 approval audit, rollback audit, blueprint versions, and WAL recovery hardening", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (5, "Phase 2.4 FTS5 BM25 full-text index and closed-loop lesson effectiveness counters", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (6, "Evolution 3.0 causal learning lifecycle, artifact kinds, truncation quarantine, and multi-axis scores", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (7, "Evolution 3.2 dynamic subagent resource leases and write-conflict audit", now),
            )
            self._backfill_telemetry_ledger_on_conn(conn)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (8, "Evolution 3.2 unified non-destructive telemetry_ledger with 3-table reconciliation", now),
            )
            conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")

    @staticmethod
    def _backfill_telemetry_ledger_on_conn(conn: sqlite3.Connection) -> dict[str, int]:
        """Idempotently synchronize all agent_metrics, usage_records, and cost_ledger rows into telemetry_ledger."""
        am_cur = conn.execute(
            """
            INSERT OR REPLACE INTO telemetry_ledger (
                ledger_id, record_kind, legacy_source_table, legacy_source_id,
                conversation_id, task_id, agent_name, model_name,
                requested_model, resolved_model, actual_execution_model,
                provider, skill_name, workflow_phase, task_category, token_source,
                input_tokens, output_tokens, cached_input_tokens, cache_read_tokens, cache_write_tokens,
                model_calls, subagent_calls, step_count, retry_count, error_count,
                duplicate_reads, loop_count, local_ops, knowledge_reused, context_bytes,
                duration_seconds, succeeded, test_passed, qa_rejected, status,
                estimated_cost_usd, actual_cost, notes, start_time, end_time, created_at
            )
            SELECT
                'am:' || metric_id,
                'AGENT_PERFORMANCE',
                'agent_metrics',
                metric_id,
                conversation_id,
                conversation_id,
                agent_name,
                COALESCE(model_name, ''),
                'UNKNOWN',
                'UNKNOWN',
                COALESCE(NULLIF(model_name, ''), 'UNKNOWN'),
                'antigravity',
                '',
                '',
                task_category,
                CASE WHEN input_tokens IS NOT NULL OR output_tokens IS NOT NULL THEN 'measured' ELSE 'unavailable' END,
                input_tokens,
                output_tokens,
                NULL,
                cache_read_tokens,
                NULL,
                0,
                COALESCE(subagent_calls, 0),
                step_count,
                retry_count,
                0,
                COALESCE(duplicate_reads, 0),
                COALESCE(loop_count, 0),
                COALESCE(local_ops, 0),
                COALESCE(knowledge_reused, 0),
                COALESCE(context_bytes, 0),
                duration_seconds,
                succeeded,
                test_passed,
                qa_rejected,
                CASE WHEN succeeded = 1 THEN 'succeeded' ELSE 'failed' END,
                NULL,
                NULL,
                notes,
                '',
                '',
                created_at
            FROM agent_metrics
            """
        )
        ur_cur = conn.execute(
            """
            INSERT OR REPLACE INTO telemetry_ledger (
                ledger_id, record_kind, legacy_source_table, legacy_source_id,
                conversation_id, task_id, agent_name, model_name,
                requested_model, resolved_model, actual_execution_model,
                provider, skill_name, workflow_phase, task_category, token_source,
                input_tokens, output_tokens, cached_input_tokens, cache_read_tokens, cache_write_tokens,
                model_calls, subagent_calls, step_count, retry_count, error_count,
                duplicate_reads, loop_count, local_ops, knowledge_reused, context_bytes,
                duration_seconds, succeeded, test_passed, qa_rejected, status,
                estimated_cost_usd, actual_cost, notes, start_time, end_time, created_at
            )
            SELECT
                'ur:' || record_id,
                'RESOURCE_CONSUMPTION',
                'usage_records',
                record_id,
                session_id,
                task_id,
                agent_name,
                model,
                COALESCE(requested_model, 'UNKNOWN'),
                COALESCE(resolved_model, 'UNKNOWN'),
                COALESCE(actual_execution_model, 'UNKNOWN'),
                provider,
                '',
                '',
                '',
                token_source,
                input_tokens,
                output_tokens,
                cached_input_tokens,
                cache_read_tokens,
                NULL,
                0,
                0,
                0,
                COALESCE(retry_count, 0),
                0,
                0,
                0,
                0,
                0,
                0,
                NULL,
                NULL,
                NULL,
                0,
                status,
                estimated_cost,
                actual_cost,
                '',
                start_time,
                end_time,
                end_time
            FROM usage_records
            """
        )
        cl_cur = conn.execute(
            """
            INSERT OR REPLACE INTO telemetry_ledger (
                ledger_id, record_kind, legacy_source_table, legacy_source_id,
                conversation_id, task_id, agent_name, model_name,
                requested_model, resolved_model, actual_execution_model,
                provider, skill_name, workflow_phase, task_category, token_source,
                input_tokens, output_tokens, cached_input_tokens, cache_read_tokens, cache_write_tokens,
                model_calls, subagent_calls, step_count, retry_count, error_count,
                duplicate_reads, loop_count, local_ops, knowledge_reused, context_bytes,
                duration_seconds, succeeded, test_passed, qa_rejected, status,
                estimated_cost_usd, actual_cost, notes, start_time, end_time, created_at
            )
            SELECT
                'cl:' || entry_id,
                'PHASE_COST_ATTRIBUTION',
                'cost_ledger',
                entry_id,
                conversation_id,
                task_id,
                agent_name,
                model,
                COALESCE(requested_model, 'UNKNOWN'),
                COALESCE(resolved_model, 'UNKNOWN'),
                COALESCE(actual_execution_model, 'UNKNOWN'),
                'antigravity',
                skill_name,
                workflow_phase,
                '',
                token_source,
                input_tokens,
                output_tokens,
                NULL,
                cache_read_tokens,
                cache_write_tokens,
                COALESCE(model_calls, 0),
                COALESCE(subagent_calls, 0),
                0,
                COALESCE(retry_count, 0),
                COALESCE(error_count, 0),
                0,
                0,
                0,
                0,
                0,
                duration_seconds,
                succeeded,
                NULL,
                0,
                CASE WHEN succeeded = 1 THEN 'succeeded' ELSE 'failed' END,
                estimated_cost_usd,
                NULL,
                '',
                '',
                '',
                created_at
            FROM cost_ledger
            """
        )
        return {
            "agent_metrics_synced": int(am_cur.rowcount or 0),
            "usage_records_synced": int(ur_cur.rowcount or 0),
            "cost_ledger_synced": int(cl_cur.rowcount or 0),
        }

    def rollback_schema_to_v1(self) -> int:
        """Non-destructively revert schema version marker and drop empty 2.0 tables if needed.

        Returns:
            Resulting PRAGMA user_version (1).
        """
        v2_tables = (
            "team_blueprints",
            "team_blueprint_versions",
            "skill_registry",
            "skill_versions",
            "runtime_tasks",
            "verification_runs",
            "cost_ledger",
            "approval_audit",
            "rollback_audit",
            "resource_leases",
            "resource_conflicts",
            "telemetry_ledger",
            "evolution_budget_ledger",
            "contrastive_evaluations",
            "schema_migrations",
        )
        with closing(self._connect()) as conn, conn:
            for trg in ("trg_knowledge_fts_ai", "trg_knowledge_fts_au", "trg_knowledge_fts_ad"):
                conn.execute(f"DROP TRIGGER IF EXISTS {trg}")
            conn.execute("DROP TABLE IF EXISTS knowledge_fts")
            for tbl in v2_tables:
                conn.execute(f"DROP TABLE IF EXISTS {tbl}")
            conn.execute("PRAGMA user_version = 1")
        return self.get_schema_version()

    def backup_store(self, backup_dir: Path) -> Path:
        """Create a WAL-consistent online SQLite backup plus artifact directories."""
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest_db = backup_dir / "evolution.db"
        src_conn = self._connect()
        try:
            dst_conn = sqlite3.connect(dest_db, timeout=5.0)
            try:
                with dst_conn:
                    src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
        finally:
            src_conn.close()

        for sub in ("versions", "draft_skills", "proposals"):
            src_sub = self.root_dir / sub
            if src_sub.exists():
                shutil.copytree(src_sub, backup_dir / sub, dirs_exist_ok=True)
        return backup_dir

    @staticmethod
    def verify_backup(backup_dir: Path) -> dict[str, Any]:
        """Verify integrity, foreign keys, schema version, and counts of a backup directory."""
        db_file = backup_dir / "evolution.db"
        if not db_file.exists():
            raise FileNotFoundError(f"Backup database missing at {db_file}")
        ident_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
        with closing(sqlite3.connect(db_file, timeout=5.0)) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_issues = conn.execute("PRAGMA foreign_key_check").fetchall()
            user_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            table_names = [
                str(t[0])
                for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            ]
            tables: dict[str, int] = {}
            for tbl in table_names:
                if not ident_re.match(tbl):
                    raise ValueError(f"Backup database contains unsafe table identifier: {tbl!r}")
                tables[tbl] = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
        return {
            "valid": integrity == "ok" and len(fk_issues) == 0,
            "integrity": integrity,
            "foreign_key_issues": len(fk_issues),
            "schema_version": user_ver,
            "table_counts": tables,
        }

    @classmethod
    def restore_from_backup(cls, backup_dir: Path, target_dir: Path) -> "EvolutionStore":
        """Verify a backup and restore it cleanly into target_dir."""
        report = cls.verify_backup(backup_dir)
        if not report["valid"]:
            raise ValueError(f"Backup verification failed: {report}")
        target_dir.mkdir(parents=True, exist_ok=True)
        for wal_ext in ("-wal", "-shm"):
            stale_wal = target_dir / f"evolution.db{wal_ext}"
            if stale_wal.exists():
                stale_wal.unlink()
        shutil.copy2(backup_dir / "evolution.db", target_dir / "evolution.db")
        for sub in ("versions", "draft_skills", "proposals"):
            src_sub = backup_dir / sub
            if src_sub.exists():
                shutil.copytree(src_sub, target_dir / sub, dirs_exist_ok=True)
        return cls(root_dir=target_dir)
