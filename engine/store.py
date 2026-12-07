"""Persistent versioned storage for knowledge, failures, metrics, usage, and learning events."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any
import uuid

from engine.models import (
    AgentAssignment,
    AgentMetricRecord,
    ApprovalAuditRecord,
    CauseCertainty,
    CompletionGateResult,
    CoordinationPattern,
    CostLedgerEntry,
    ExperienceRecord,
    FailurePattern,
    ImprovementProposal,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    KnowledgeVersion,
    LearningEvent,
    MaintenanceReport,
    ModelTier,
    RollbackAuditRecord,
    RuntimeTaskNode,
    RuntimeTaskStatus,
    SessionState,
    SkillLifecycleStatus,
    SkillSpec,
    TaskComplexity,
    TeamBlueprint,
    UsageRecord,
    UsageSource,
    utc_now_iso,
)
from engine.redactor import redact_data, redact_text

logger = logging.getLogger(__name__)

DEFAULT_STORE_DIR = Path.home() / ".gemini" / "antigravity" / "evolution-store"
CURRENT_SCHEMA_VERSION = 5

_STATUS_RANK: dict[str, int] = {
    KnowledgeStatus.VERIFIED.value: 3,
    KnowledgeStatus.UNDER_REVIEW.value: 2,
    KnowledgeStatus.RAW.value: 1,
}

_CERTAINTY_RANK: dict[str, int] = {
    CauseCertainty.CONFIRMED.value: 3,
    CauseCertainty.PROBABLE.value: 2,
    CauseCertainty.UNVERIFIED.value: 1,
}


def compute_content_hash(title: str, content: str) -> str:
    """Compute a normalized SHA-256 hash for deduplication checks.

    Args:
        title: Knowledge item title.
        content: Knowledge item body.

    Returns:
        Hexadecimal SHA-256 digest string.
    """
    normalized = re.sub(r"\s+", " ", f"{title.strip().lower()}::{content.strip().lower()}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_body_hash(summary: str, content: str) -> str:
    """Compute a normalized SHA-256 hash of summary and content for skill deduplication."""
    normalized = re.sub(r"\s+", " ", f"{summary.strip().lower()}::{content.strip().lower()}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _sanitize_slug(name: str) -> str:
    """Convert arbitrary text into a lowercase hyphenated directory slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "unnamed-skill"


def _build_fts5_or_query(keywords: str) -> str:
    """Tokenize free-form keywords or stderr text into a safe FTS5 OR expression.

    Args:
        keywords: Raw user prompt or diagnostic error string.

    Returns:
        Quoted FTS5 OR query string, or empty string when no >=2-char tokens exist.
    """
    raw_tokens = re.findall(r"[A-Za-z0-9_]{2,}", keywords.lower())
    unique_tokens = list(dict.fromkeys(raw_tokens))[:24]
    return " OR ".join(f'"{tok}"' for tok in unique_tokens)


def _file_sha256(path: Path) -> str | None:
    """Compute SHA-256 of a local file, returning None if unreadable."""
    try:
        if not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _parse_iso(raw_ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp safely."""
    if not raw_ts:
        return None
    try:
        parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class EvolutionStore:
    """SQLite and filesystem backed repository for Antigravity Evolution."""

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
        """Idempotently add missing columns to existing SQLite tables."""
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_def in columns.items():
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    def get_schema_version(self) -> int:
        """Return the current SQLite PRAGMA user_version for evolution.db."""
        with closing(self._connect()) as conn:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])

    def _init_schema(self) -> None:
        """Create database tables, indexes, and versioned non-destructive migrations."""
        with closing(self._connect()) as conn:
            current_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if current_ver >= CURRENT_SCHEMA_VERSION:
                has_mig = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
                ).fetchone()
                if has_mig is not None:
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
            conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")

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
        with closing(sqlite3.connect(db_file, timeout=5.0)) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_issues = conn.execute("PRAGMA foreign_key_check").fetchall()
            user_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            tables = {
                t[0]: int(conn.execute(f"SELECT COUNT(*) FROM {t[0]}").fetchone()[0])
                for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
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

    @staticmethod
    def _sanitize_knowledge(item: KnowledgeItem) -> KnowledgeItem:
        """Return a redacted copy of a KnowledgeItem with updated hash."""
        payload = redact_data(item.model_dump())
        sanitized = KnowledgeItem.model_validate(payload)
        sanitized.content_hash = compute_content_hash(sanitized.title, sanitized.content)
        return sanitized

    @staticmethod
    def _row_to_knowledge(row: sqlite3.Row) -> KnowledgeItem:
        """Convert a SQLite row into a validated KnowledgeItem."""
        keys = set(row.keys())
        return KnowledgeItem(
            item_id=row["item_id"],
            title=row["title"],
            category=KnowledgeCategory(row["category"]),
            status=KnowledgeStatus(row["status"]),
            summary=row["summary"],
            content=row["content"],
            source=row["source"],
            tech_context=json.loads(row["tech_context_json"]),
            tags=json.loads(row["tags_json"]),
            confidence=float(row["confidence"]),
            certainty=CauseCertainty(row["certainty"]),
            verification_evidence=row["verification_evidence"],
            known_limitations=row["known_limitations"],
            usage_count=int(row["usage_count"]),
            helpful_count=int(row["helpful_count"] or 0) if "helpful_count" in keys else 0,
            ineffective_count=int(row["ineffective_count"] or 0) if "ineffective_count" in keys else 0,
            version=int(row["version"]),
            content_hash=row["content_hash"],
            source_commit=row["source_commit"] if "source_commit" in keys else "",
            file_hashes=(
                json.loads(row["file_hashes_json"])
                if "file_hashes_json" in keys and row["file_hashes_json"]
                else {}
            ),
            ttl_hours=row["ttl_hours"] if "ttl_hours" in keys else None,
            staleness_checked_at=(
                row["staleness_checked_at"] if "staleness_checked_at" in keys else None
            ),
            created_at=row["created_at"],
            last_verified_at=row["last_verified_at"],
            updated_at=row["updated_at"],
        )

    def _write_version_snapshot(
        self,
        conn: sqlite3.Connection,
        item: KnowledgeItem,
        change_description: str,
        reason: str,
        validation_result: str = "",
    ) -> None:
        """Persist a version record in SQLite and JSON snapshot on disk."""
        snapshot_json = item.model_dump_json(indent=2)
        version_rec = KnowledgeVersion(
            item_id=item.item_id,
            version=item.version,
            title=item.title,
            status=item.status,
            summary=item.summary,
            content=item.content,
            change_description=redact_text(change_description),
            reason=redact_text(reason),
            validation_result=redact_text(validation_result),
            snapshot_json=snapshot_json,
        )
        conn.execute(
            """
            INSERT INTO knowledge_versions (
                item_id, version, title, status, summary, content,
                change_description, reason, validation_result, snapshot_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version_rec.item_id,
                version_rec.version,
                version_rec.title,
                version_rec.status.value,
                version_rec.summary,
                version_rec.content,
                version_rec.change_description,
                version_rec.reason,
                version_rec.validation_result,
                version_rec.snapshot_json,
                version_rec.created_at,
            ),
        )
        snapshot_file = self.versions_dir / f"{_sanitize_slug(item.item_id)}_v{item.version}.json"
        snapshot_file.write_text(snapshot_json, encoding="utf-8")

    def get_knowledge(self, item_id: str) -> KnowledgeItem | None:
        """Fetch a single knowledge item by ID."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_items WHERE item_id = ?",
                (item_id,),
            ).fetchone()
            return self._row_to_knowledge(row) if row is not None else None

    def upsert_knowledge(
        self,
        item: KnowledgeItem,
        change_description: str = "Initial capture",
        reason: str = "Recorded by learning workflow",
    ) -> KnowledgeItem:
        """Insert or update a knowledge item, creating a new immutable version snapshot.

        Args:
            item: Knowledge item payload to save.
            change_description: Human-readable summary of the change.
            reason: Rationale for the update.

        Returns:
            Saved and sanitized KnowledgeItem with updated version number.
        """
        sanitized = self._sanitize_knowledge(item)
        now = utc_now_iso()
        with closing(self._connect()) as conn, conn:
            existing = conn.execute(
                "SELECT version, created_at FROM knowledge_items WHERE item_id = ?",
                (sanitized.item_id,),
            ).fetchone()
            max_ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM knowledge_versions WHERE item_id = ?",
                (sanitized.item_id,),
            ).fetchone()
            max_hist_ver = int(max_ver_row["max_ver"]) if max_ver_row is not None else 0
            if existing is not None:
                sanitized.version = max(int(existing["version"]), max_hist_ver) + 1
                sanitized.created_at = existing["created_at"]
            else:
                sanitized.version = max_hist_ver + 1
            sanitized.updated_at = now
            conn.execute(
                """
                INSERT INTO knowledge_items (
                    item_id, title, category, status, summary, content, source,
                    tech_context_json, tags_json, confidence, certainty,
                    verification_evidence, known_limitations, usage_count,
                    helpful_count, ineffective_count, version,
                    content_hash, source_commit, file_hashes_json, ttl_hours,
                    staleness_checked_at, created_at, last_verified_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    title = excluded.title,
                    category = excluded.category,
                    status = excluded.status,
                    summary = excluded.summary,
                    content = excluded.content,
                    source = excluded.source,
                    tech_context_json = excluded.tech_context_json,
                    tags_json = excluded.tags_json,
                    confidence = excluded.confidence,
                    certainty = excluded.certainty,
                    verification_evidence = excluded.verification_evidence,
                    known_limitations = excluded.known_limitations,
                    usage_count = excluded.usage_count,
                    helpful_count = excluded.helpful_count,
                    ineffective_count = excluded.ineffective_count,
                    version = excluded.version,
                    content_hash = excluded.content_hash,
                    source_commit = excluded.source_commit,
                    file_hashes_json = excluded.file_hashes_json,
                    ttl_hours = excluded.ttl_hours,
                    staleness_checked_at = excluded.staleness_checked_at,
                    last_verified_at = excluded.last_verified_at,
                    updated_at = excluded.updated_at
                """,
                (
                    sanitized.item_id,
                    sanitized.title,
                    sanitized.category.value,
                    sanitized.status.value,
                    sanitized.summary,
                    sanitized.content,
                    sanitized.source,
                    json.dumps(sanitized.tech_context),
                    json.dumps(sanitized.tags),
                    sanitized.confidence,
                    sanitized.certainty.value,
                    sanitized.verification_evidence,
                    sanitized.known_limitations,
                    sanitized.usage_count,
                    sanitized.helpful_count,
                    sanitized.ineffective_count,
                    sanitized.version,
                    sanitized.content_hash,
                    sanitized.source_commit,
                    json.dumps(sanitized.file_hashes),
                    sanitized.ttl_hours,
                    sanitized.staleness_checked_at,
                    sanitized.created_at,
                    sanitized.last_verified_at,
                    sanitized.updated_at,
                ),
            )
            self._write_version_snapshot(
                conn,
                sanitized,
                change_description=change_description,
                reason=reason,
                validation_result=sanitized.verification_evidence,
            )
        logger.info(
            "Upserted knowledge item %s v%d (%s)",
            sanitized.item_id,
            sanitized.version,
            sanitized.status.value,
        )
        return sanitized

    def verify_knowledge(
        self,
        item_id: str,
        evidence: str,
        certainty: CauseCertainty = CauseCertainty.CONFIRMED,
        reason: str = "Verified with reproducible evidence",
    ) -> KnowledgeItem:
        """Promote a knowledge item to VERIFIED only when evidence is provided.

        Args:
            item_id: Identifier of the stored knowledge item.
            evidence: Observed command output, test result, or reproducible proof.
            certainty: Root-cause certainty (cannot be UNVERIFIED for verified items).
            reason: Rationale for verification.

        Returns:
            Updated KnowledgeItem at status VERIFIED.

        Raises:
            KeyError: If item_id does not exist.
            ValueError: If evidence is blank or certainty is UNVERIFIED.
        """
        cleaned_evidence = redact_text(evidence.strip())
        if not cleaned_evidence:
            raise ValueError(
                f"Cannot verify knowledge item {item_id!r} without verification evidence."
            )
        if certainty == CauseCertainty.UNVERIFIED:
            raise ValueError(
                f"Cannot promote knowledge item {item_id!r} to VERIFIED with UNVERIFIED certainty."
            )
        existing = self.get_knowledge(item_id)
        if existing is None:
            raise KeyError(f"Knowledge item {item_id!r} not found.")
        if (
            existing.source == "transcript_analyzer"
            and existing.category == KnowledgeCategory.WORKFLOW
            and existing.item_id.startswith("know-session-")
            and cleaned_evidence.lower() == "automated test command executed during session"
        ):
            raise ValueError(
                f"Cannot promote single-session auto-captured lesson {item_id!r} without independent reproducible evidence."
            )

        existing.status = KnowledgeStatus.VERIFIED
        existing.certainty = certainty
        existing.verification_evidence = cleaned_evidence
        existing.confidence = max(existing.confidence, 0.85)
        existing.last_verified_at = utc_now_iso()
        return self.upsert_knowledge(
            existing,
            change_description="Promoted to VERIFIED",
            reason=reason,
        )

    def invalidate_knowledge(
        self,
        item_id: str,
        reason: str,
        target_status: KnowledgeStatus = KnowledgeStatus.INVALID,
    ) -> KnowledgeItem:
        """Mark a knowledge item INVALID, DEPRECATED, or SUPERSEDED.

        Args:
            item_id: Identifier of the item to retire.
            reason: Why the lesson is no longer trusted.
            target_status: One of INVALID, DEPRECATED, SUPERSEDED.

        Returns:
            Updated KnowledgeItem.

        Raises:
            KeyError: If item_id is missing.
            ValueError: If target_status is not a retirement state or reason is empty.
        """
        if target_status not in {
            KnowledgeStatus.INVALID,
            KnowledgeStatus.DEPRECATED,
            KnowledgeStatus.SUPERSEDED,
        }:
            raise ValueError(f"Invalid retirement status: {target_status.value}")
        if not reason.strip():
            raise ValueError("A non-empty reason is required to invalidate knowledge.")
        existing = self.get_knowledge(item_id)
        if existing is None:
            raise KeyError(f"Knowledge item {item_id!r} not found.")
        existing.status = target_status
        return self.upsert_knowledge(
            existing,
            change_description=f"Marked {target_status.value}",
            reason=reason,
        )

    def rollback_knowledge(
        self,
        item_id: str,
        target_version: int,
        reason: str = "Rolled back after regression or stale behavior",
    ) -> KnowledgeItem:
        """Restore a knowledge item's content and status from a prior version snapshot.

        Args:
            item_id: Identifier of the knowledge item.
            target_version: Historical version number to restore.
            reason: Reason for rollback.

        Returns:
            Newly saved KnowledgeItem containing restored fields at an incremented version.

        Raises:
            KeyError: If item_id or target_version snapshot is not found.
        """
        current = self.get_knowledge(item_id)
        prev_ver = current.version if current is not None else 0
        prev_state = current.status.value if current is not None else "UNKNOWN"
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT snapshot_json FROM knowledge_versions WHERE item_id = ? AND version = ?",
                (item_id, target_version),
            ).fetchone()
            if row is None:
                raise KeyError(
                    f"Version {target_version} for knowledge item {item_id!r} not found."
                )
            restored = KnowledgeItem.model_validate_json(row["snapshot_json"])
        saved = self.upsert_knowledge(
            restored,
            change_description=f"Rollback to v{target_version}",
            reason=reason,
        )
        self._record_rollback_audit(
            RollbackAuditRecord(
                rollback_id=f"rb-{uuid.uuid4().hex[:8]}",
                target_type="knowledge",
                target_id=item_id,
                previous_version=prev_ver,
                new_version=saved.version,
                previous_state=prev_state,
                current_state=saved.status.value,
                reason=reason,
                verified=True,
            )
        )
        return saved

    def get_versions(self, item_id: str) -> list[KnowledgeVersion]:
        """Return version history for an item ordered oldest to newest."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_versions WHERE item_id = ? ORDER BY version ASC",
                (item_id,),
            ).fetchall()
        return [
            KnowledgeVersion(
                item_id=r["item_id"],
                version=int(r["version"]),
                title=r["title"],
                status=KnowledgeStatus(r["status"]),
                summary=r["summary"],
                content=r["content"],
                change_description=r["change_description"],
                reason=r["reason"],
                validation_result=r["validation_result"],
                snapshot_json=r["snapshot_json"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    @staticmethod
    def is_item_stale(item: KnowledgeItem, now: datetime | None = None) -> bool:
        """Check locally whether a KnowledgeItem is stale via file hashes or TTL."""
        current_time = now or datetime.now(timezone.utc)
        for raw_path, expected_hash in item.file_hashes.items():
            actual = _file_sha256(Path(raw_path))
            if actual is None or actual != expected_hash:
                return True
        if item.ttl_hours is not None:
            ref_ts = _parse_iso(item.last_verified_at) or _parse_iso(item.updated_at)
            if ref_ts is not None and current_time - ref_ts > timedelta(hours=item.ttl_hours):
                return True
        return False

    def refresh_staleness(self) -> list[str]:
        """Check active knowledge items for file-hash or TTL staleness and deprecate stale ones.

        Returns:
            List of item IDs transitioned to DEPRECATED.
        """
        active_statuses = (
            KnowledgeStatus.VERIFIED.value,
            KnowledgeStatus.UNDER_REVIEW.value,
        )
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_items WHERE status IN (?, ?)",
                active_statuses,
            ).fetchall()

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        deprecated_ids: list[str] = []
        for row in rows:
            item = self._row_to_knowledge(row)
            if self.is_item_stale(item, now=now):
                item.staleness_checked_at = now_iso
                item.status = KnowledgeStatus.DEPRECATED
                self.upsert_knowledge(
                    item,
                    change_description="Marked DEPRECATED due to staleness",
                    reason="Referenced source file hash changed/missing or TTL expired",
                )
                deprecated_ids.append(item.item_id)
        return deprecated_ids

    def query_knowledge(
        self,
        keywords: str = "",
        category: KnowledgeCategory | None = None,
        include_unverified: bool = False,
        tech_context: str = "",
        limit: int = 5,
        increment_usage: bool = True,
    ) -> list[KnowledgeItem]:
        """Retrieve relevant knowledge prioritizing VERIFIED items and keyword match score.

        Args:
            keywords: Space-separated search terms.
            category: Optional KnowledgeCategory filter.
            include_unverified: Whether RAW and UNDER_REVIEW items may be returned.
            tech_context: Optional technology/version token to boost matching entries.
            limit: Maximum number of records to return.
            increment_usage: Whether to increment usage_count on returned items.

        Returns:
            Ranked list of matching KnowledgeItem objects.
        """
        allowed_statuses = (
            [
                KnowledgeStatus.VERIFIED.value,
                KnowledgeStatus.UNDER_REVIEW.value,
                KnowledgeStatus.RAW.value,
            ]
            if include_unverified
            else [KnowledgeStatus.VERIFIED.value]
        )
        placeholders = ",".join("?" for _ in allowed_statuses)
        fts_expr = _build_fts5_or_query(keywords)
        tech_token = tech_context.strip().lower()
        scored: list[tuple[tuple[int, float, float, int], KnowledgeItem]] = []

        with closing(self._connect()) as conn:
            if fts_expr:
                params: list[Any] = [fts_expr, *allowed_statuses]
                sql = (
                    "SELECT k.*, (-bm25(knowledge_fts, 0.0, 5.0, 3.0, 1.5, 4.0, 4.0)) AS bm25_score "
                    "FROM knowledge_fts "
                    "JOIN knowledge_items k ON k.item_id = knowledge_fts.item_id "
                    f"WHERE knowledge_fts MATCH ? AND k.status IN ({placeholders})"
                )
                if category is not None:
                    sql += " AND k.category = ?"
                    params.append(category.value)
                rows = conn.execute(sql, params).fetchall()
                for row in rows:
                    item = self._row_to_knowledge(row)
                    rel_score = float(row["bm25_score"] or 0.0)
                    if tech_token and tech_token in " ".join(item.tech_context).lower():
                        rel_score += 2.5
                    rel_score += 0.35 * item.helpful_count - 0.60 * item.ineffective_count
                    rank_key = (
                        _STATUS_RANK.get(item.status.value, 0),
                        round(rel_score, 6),
                        item.confidence,
                        item.usage_count,
                    )
                    scored.append((rank_key, item))
            else:
                params = list(allowed_statuses)
                sql = f"SELECT * FROM knowledge_items WHERE status IN ({placeholders})"
                if category is not None:
                    sql += " AND category = ?"
                    params.append(category.value)
                rows = conn.execute(sql, params).fetchall()
                for row in rows:
                    item = self._row_to_knowledge(row)
                    rel_score = 1.0 + 0.35 * item.helpful_count - 0.60 * item.ineffective_count
                    if tech_token and tech_token in " ".join(item.tech_context).lower():
                        rel_score += 2.0
                    rank_key = (
                        _STATUS_RANK.get(item.status.value, 0),
                        round(rel_score, 6),
                        item.confidence,
                        item.usage_count,
                    )
                    scored.append((rank_key, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [item for _, item in scored[: max(1, limit)]]
        if selected and increment_usage:
            with closing(self._connect()) as conn, conn:
                conn.executemany(
                    "UPDATE knowledge_items SET usage_count = usage_count + 1 WHERE item_id = ?",
                    [(item.item_id,) for item in selected],
                )
        return selected

    def record_lesson_outcomes(
        self,
        item_ids: list[str],
        succeeded: bool,
    ) -> list[KnowledgeItem]:
        """Update helpful/ineffective counters and auto-demote repeatedly failing lessons.

        Args:
            item_ids: Knowledge item IDs injected into the session.
            succeeded: True when the session completed without repeating errors.

        Returns:
            List of updated KnowledgeItem instances.
        """
        unique_ids = list(dict.fromkeys(i for i in item_ids if i))
        updated_items: list[KnowledgeItem] = []
        for item_id in unique_ids:
            item = self.get_knowledge(item_id)
            if item is None:
                continue
            demoted = False
            if succeeded:
                item.helpful_count += 1
                item.confidence = min(0.99, round(item.confidence + 0.01, 4))
            else:
                item.ineffective_count += 1
                item.confidence = max(0.20, round(item.confidence - 0.08, 4))
                if (
                    item.ineffective_count >= 3
                    and item.ineffective_count > item.helpful_count
                    and item.status == KnowledgeStatus.VERIFIED
                ):
                    item.status = KnowledgeStatus.UNDER_REVIEW
                    demoted = True

            if demoted:
                saved = self.upsert_knowledge(
                    item,
                    change_description="Auto-demoted to UNDER_REVIEW after repeated ineffective runs",
                    reason=(
                        f"ineffective_count={item.ineffective_count} exceeded "
                        f"helpful_count={item.helpful_count}"
                    ),
                )
                updated_items.append(saved)
            else:
                now = utc_now_iso()
                with closing(self._connect()) as conn, conn:
                    conn.execute(
                        """
                        UPDATE knowledge_items
                        SET helpful_count = ?, ineffective_count = ?, confidence = ?, updated_at = ?
                        WHERE item_id = ?
                        """,
                        (
                            item.helpful_count,
                            item.ineffective_count,
                            item.confidence,
                            now,
                            item.item_id,
                        ),
                    )
                item.updated_at = now
                updated_items.append(item)
        return updated_items

    @staticmethod
    def _failure_signature(technology: str, symptoms: str) -> str:
        """Compute a normalized deduplication signature for a failure pattern."""
        norm = re.sub(
            r"\s+",
            " ",
            f"{technology.strip().lower()}::{symptoms.strip().lower()[:180]}",
        )
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]

    def save_failure_pattern(self, pattern: FailurePattern) -> FailurePattern:
        """Persist a redacted FailurePattern, deduplicating matching technology/symptom signatures."""
        sanitized = FailurePattern.model_validate(redact_data(pattern.model_dump()))
        sig = self._failure_signature(sanitized.technology, sanitized.symptoms)
        with closing(self._connect()) as conn, conn:
            existing = conn.execute(
                "SELECT * FROM failure_patterns WHERE signature_hash = ? AND signature_hash != '' LIMIT 1",
                (sig,),
            ).fetchone()
            if existing is not None and existing["failure_id"] != sanitized.failure_id:
                new_count = int(existing["occurrence_count"] or 1) + sanitized.occurrence_count
                keep_certainty = (
                    sanitized.certainty.value
                    if _CERTAINTY_RANK[sanitized.certainty.value]
                    > _CERTAINTY_RANK.get(existing["certainty"], 0)
                    else existing["certainty"]
                )
                keep_resolution = sanitized.resolution or existing["resolution"]
                conn.execute(
                    """
                    UPDATE failure_patterns
                    SET occurrence_count = ?, certainty = ?, resolution = ?
                    WHERE failure_id = ?
                    """,
                    (new_count, keep_certainty, keep_resolution, existing["failure_id"]),
                )
                sanitized.failure_id = existing["failure_id"]
                sanitized.occurrence_count = new_count
                sanitized.certainty = CauseCertainty(keep_certainty)
                sanitized.resolution = keep_resolution
                return sanitized

            conn.execute(
                """
                INSERT INTO failure_patterns (
                    failure_id, environment, technology, symptoms, root_cause, certainty,
                    failed_approaches_json, resolution, verification_method,
                    applicability_conditions, known_limitations, related_items_json,
                    occurrence_count, signature_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(failure_id) DO UPDATE SET
                    environment = excluded.environment,
                    technology = excluded.technology,
                    symptoms = excluded.symptoms,
                    root_cause = excluded.root_cause,
                    certainty = excluded.certainty,
                    failed_approaches_json = excluded.failed_approaches_json,
                    resolution = excluded.resolution,
                    verification_method = excluded.verification_method,
                    applicability_conditions = excluded.applicability_conditions,
                    known_limitations = excluded.known_limitations,
                    related_items_json = excluded.related_items_json,
                    occurrence_count = excluded.occurrence_count,
                    signature_hash = excluded.signature_hash
                """,
                (
                    sanitized.failure_id,
                    sanitized.environment,
                    sanitized.technology,
                    sanitized.symptoms,
                    sanitized.root_cause,
                    sanitized.certainty.value,
                    json.dumps(sanitized.failed_approaches),
                    sanitized.resolution,
                    sanitized.verification_method,
                    sanitized.applicability_conditions,
                    sanitized.known_limitations,
                    json.dumps(sanitized.related_items),
                    sanitized.occurrence_count,
                    sig,
                    sanitized.created_at,
                ),
            )
        logger.info("Saved failure pattern %s (%s)", sanitized.failure_id, sanitized.technology)
        return sanitized

    def query_failures(
        self,
        keywords: str = "",
        limit: int = 5,
        include_unverified: bool = True,
    ) -> list[FailurePattern]:
        """Search failure patterns matching keywords across symptoms, technology, or root cause."""
        with closing(self._connect()) as conn:
            if include_unverified:
                rows = conn.execute(
                    "SELECT * FROM failure_patterns ORDER BY occurrence_count DESC, created_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM failure_patterns WHERE certainty != ? ORDER BY occurrence_count DESC, created_at DESC",
                    (CauseCertainty.UNVERIFIED.value,),
                ).fetchall()
        terms = [t.lower() for t in re.split(r"[\s,;:/\\]+", keywords.strip()) if len(t) >= 2]
        results: list[FailurePattern] = []
        keys_cache: set[str] = set()
        for row in rows:
            if not keys_cache:
                keys_cache = set(row.keys())
            pattern = FailurePattern(
                failure_id=row["failure_id"],
                environment=row["environment"],
                technology=row["technology"],
                symptoms=row["symptoms"],
                root_cause=row["root_cause"],
                certainty=CauseCertainty(row["certainty"]),
                failed_approaches=json.loads(row["failed_approaches_json"]),
                resolution=row["resolution"],
                verification_method=row["verification_method"],
                applicability_conditions=row["applicability_conditions"],
                known_limitations=row["known_limitations"],
                related_items=json.loads(row["related_items_json"]),
                occurrence_count=(
                    int(row["occurrence_count"] or 1)
                    if "occurrence_count" in keys_cache
                    else 1
                ),
                created_at=row["created_at"],
            )
            blob = f"{pattern.technology} {pattern.symptoms} {pattern.root_cause} {pattern.resolution}".lower()
            if not terms or any(term in blob for term in terms):
                results.append(pattern)
                if len(results) >= max(1, limit):
                    break
        return results

    def save_experience(self, record: ExperienceRecord) -> ExperienceRecord:
        """Persist a redacted ExperienceRecord."""
        sanitized = ExperienceRecord.model_validate(redact_data(record.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experience_records (
                    experience_id, conversation_id, objective, category,
                    tools_used_json, subagents_used_json, errors_encountered_json,
                    recoveries_json, tests_executed, outcome, verification_evidence,
                    environment_info, meaningful_learning, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.experience_id,
                    sanitized.conversation_id,
                    sanitized.objective,
                    sanitized.category,
                    json.dumps(sanitized.tools_used),
                    json.dumps(sanitized.subagents_used),
                    json.dumps(sanitized.errors_encountered),
                    json.dumps(sanitized.recoveries),
                    1 if sanitized.tests_executed else 0,
                    sanitized.outcome,
                    sanitized.verification_evidence,
                    sanitized.environment_info,
                    1 if sanitized.meaningful_learning else 0,
                    sanitized.created_at,
                ),
            )
        return sanitized

    @staticmethod
    def _proposal_content_hash(proposal: ImprovementProposal) -> str:
        """Compute canonical hash over proposal body to detect post-approval tampering."""
        norm = json.dumps(
            {
                "title": proposal.title,
                "proposed_improvement": proposal.proposed_improvement,
                "validation_strategy": proposal.validation_strategy,
                "rollback_strategy": proposal.rollback_strategy,
                "requires_user_approval": proposal.requires_user_approval,
            },
            sort_keys=True,
        )
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _row_to_proposal(row: sqlite3.Row) -> ImprovementProposal:
        """Convert a SQLite improvement_proposals row into ImprovementProposal."""
        keys = set(row.keys())
        return ImprovementProposal(
            proposal_id=row["proposal_id"],
            title=row["title"],
            current_behavior=row["current_behavior"],
            observed_limitation=row["observed_limitation"],
            proposed_improvement=row["proposed_improvement"],
            expected_benefit=row["expected_benefit"],
            potential_risks=row["potential_risks"],
            required_changes=json.loads(row["required_changes_json"]),
            validation_strategy=row["validation_strategy"],
            rollback_strategy=row["rollback_strategy"],
            requires_user_approval=bool(row["requires_user_approval"]),
            status=row["status"],
            approved_content_hash=row["approved_content_hash"] if "approved_content_hash" in keys else "",
            approved_by=row["approved_by"] if "approved_by" in keys else "",
            approved_at=row["approved_at"] if "approved_at" in keys else None,
            created_at=row["created_at"],
        )

    def _write_proposal_markdown(self, prop: ImprovementProposal) -> None:
        """Write a human-readable markdown mirror of a proposal."""
        md_path = self.proposals_dir / f"{_sanitize_slug(prop.proposal_id)}.md"
        md_content = (
            f"# {prop.title}\n\n"
            f"- **ID**: `{prop.proposal_id}`\n"
            f"- **Status**: `{prop.status}`\n"
            f"- **Requires User Approval**: `{prop.requires_user_approval}`\n"
            f"- **Approved By**: `{prop.approved_by or 'pending'}`\n\n"
            f"## Current Behavior\n{prop.current_behavior}\n\n"
            f"## Observed Limitation\n{prop.observed_limitation}\n\n"
            f"## Proposed Improvement\n{prop.proposed_improvement}\n\n"
            f"## Expected Benefit\n{prop.expected_benefit}\n\n"
            f"## Potential Risks\n{prop.potential_risks}\n\n"
            f"## Validation Strategy\n{prop.validation_strategy}\n\n"
            f"## Rollback Strategy\n{prop.rollback_strategy}\n"
        )
        md_path.write_text(md_content, encoding="utf-8")

    @staticmethod
    def _upsert_proposal_row(conn: sqlite3.Connection, prop: ImprovementProposal) -> None:
        """Execute INSERT OR REPLACE on improvement_proposals inside an open transaction."""
        conn.execute(
            """
            INSERT OR REPLACE INTO improvement_proposals (
                proposal_id, title, current_behavior, observed_limitation,
                proposed_improvement, expected_benefit, potential_risks,
                required_changes_json, validation_strategy, rollback_strategy,
                requires_user_approval, status, approved_content_hash,
                approved_by, approved_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prop.proposal_id,
                prop.title,
                prop.current_behavior,
                prop.observed_limitation,
                prop.proposed_improvement,
                prop.expected_benefit,
                prop.potential_risks,
                json.dumps(prop.required_changes),
                prop.validation_strategy,
                prop.rollback_strategy,
                1 if prop.requires_user_approval else 0,
                prop.status,
                prop.approved_content_hash,
                prop.approved_by,
                prop.approved_at,
                prop.created_at,
            ),
        )

    def save_proposal(self, proposal: ImprovementProposal) -> ImprovementProposal:
        """Persist an ImprovementProposal atomically, preserving decisions and detecting stale approvals."""
        sanitized = ImprovementProposal.model_validate(redact_data(proposal.model_dump()))
        content_hash = self._proposal_content_hash(sanitized)
        with closing(self._connect()) as conn:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT status, approved_content_hash, approved_by, approved_at FROM improvement_proposals WHERE proposal_id = ?",
                    (sanitized.proposal_id,),
                ).fetchone()
                if existing is not None:
                    prev_status = existing["status"]
                    prev_hash = existing["approved_content_hash"] or ""
                    if (
                        prev_status in {"approved", "deployed"}
                        and prev_hash
                        and prev_hash != content_hash
                    ):
                        # Content changed after approval -> invalidate stale approval automatically
                        sanitized.status = "proposed"
                        sanitized.approved_content_hash = ""
                        sanitized.approved_by = ""
                        sanitized.approved_at = None
                    elif prev_status in {"approved", "rejected", "deployed", "rolled_back"} and sanitized.status == "proposed":
                        sanitized.status = prev_status
                        sanitized.approved_content_hash = prev_hash
                        sanitized.approved_by = existing["approved_by"] or ""
                        sanitized.approved_at = existing["approved_at"]
                self._upsert_proposal_row(conn, sanitized)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._write_proposal_markdown(sanitized)
        return sanitized

    def update_proposal_status(
        self,
        proposal_id: str,
        new_status: str,
        note: str = "",
        actor: str = "human",
        session_id: str = "",
        expected_content_hash: str = "",
    ) -> ImprovementProposal:
        """Atomically transition an ImprovementProposal with anti-self-approval and audit trail."""
        allowed = {"proposed", "approved", "rejected", "deployed", "rolled_back"}
        if new_status not in allowed:
            raise ValueError(f"Unsupported proposal status: {new_status!r}")
        if new_status in {"approved", "deployed"} and actor.strip().lower() != "human":
            raise PermissionError(
                f"HUMAN-APPROVAL-001: Agent/actor {actor!r} cannot self-approve proposal {proposal_id!r}."
            )

        with closing(self._connect()) as conn:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM improvement_proposals WHERE proposal_id = ?",
                    (proposal_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Proposal {proposal_id!r} not found.")
                prop = self._row_to_proposal(row)
                current_hash = self._proposal_content_hash(prop)

                if expected_content_hash and expected_content_hash != current_hash:
                    raise PermissionError(
                        f"Stale approval rejected: proposal {proposal_id!r} content hash changed."
                    )
                if new_status == "deployed" and prop.requires_user_approval and prop.status != "approved":
                    raise PermissionError(
                        f"HUMAN-APPROVAL-001: Cannot deploy unapproved proposal {proposal_id!r}."
                    )

                prop.status = new_status
                if new_status == "approved":
                    prop.approved_content_hash = current_hash
                    prop.approved_by = actor
                    prop.approved_at = utc_now_iso()
                if note.strip():
                    prop.required_changes = [*prop.required_changes, redact_text(note.strip())]

                self._upsert_proposal_row(conn, prop)
                audit = ApprovalAuditRecord(
                    audit_id=f"aud-{uuid.uuid4().hex[:8]}",
                    proposal_id=proposal_id,
                    content_hash=current_hash,
                    actor=actor,
                    session_id=session_id,
                    decision=new_status,
                    reason=redact_text(note.strip()),
                )
                conn.execute(
                    """
                    INSERT INTO approval_audit (
                        audit_id, proposal_id, content_hash, actor, session_id, decision, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        audit.audit_id,
                        audit.proposal_id,
                        audit.content_hash,
                        audit.actor,
                        audit.session_id,
                        audit.decision,
                        audit.reason,
                        audit.created_at,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        self._write_proposal_markdown(prop)
        return prop

    def list_approval_audits(self, proposal_id: str = "") -> list[ApprovalAuditRecord]:
        """Return immutable approval/rejection audit records newest first."""
        with closing(self._connect()) as conn:
            if proposal_id:
                rows = conn.execute(
                    "SELECT * FROM approval_audit WHERE proposal_id = ? ORDER BY created_at DESC",
                    (proposal_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM approval_audit ORDER BY created_at DESC"
                ).fetchall()
        return [
            ApprovalAuditRecord(
                audit_id=r["audit_id"],
                proposal_id=r["proposal_id"],
                content_hash=r["content_hash"],
                actor=r["actor"],
                session_id=r["session_id"],
                decision=r["decision"],
                reason=r["reason"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def list_proposals(self) -> list[ImprovementProposal]:
        """Return all stored improvement proposals newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM improvement_proposals ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_proposal(r) for r in rows]

    def record_agent_metric(self, metric: AgentMetricRecord) -> AgentMetricRecord:
        """Persist an observed AgentMetricRecord."""
        sanitized = AgentMetricRecord.model_validate(redact_data(metric.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_metrics (
                    metric_id, agent_name, conversation_id, task_category, model_name,
                    succeeded, test_passed, qa_rejected, retry_count, step_count,
                    duration_seconds, input_tokens, output_tokens, cache_read_tokens,
                    subagent_calls, duplicate_reads, loop_count, knowledge_reused,
                    context_bytes, local_ops, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.metric_id,
                    sanitized.agent_name,
                    sanitized.conversation_id,
                    sanitized.task_category,
                    sanitized.model_name,
                    1 if sanitized.succeeded else 0,
                    None if sanitized.test_passed is None else (1 if sanitized.test_passed else 0),
                    1 if sanitized.qa_rejected else 0,
                    sanitized.retry_count,
                    sanitized.step_count,
                    sanitized.duration_seconds,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.subagent_calls,
                    sanitized.duplicate_reads,
                    sanitized.loop_count,
                    sanitized.knowledge_reused,
                    sanitized.context_bytes,
                    sanitized.local_ops,
                    sanitized.notes,
                    sanitized.created_at,
                ),
            )
        return sanitized

    def get_agent_stats(self) -> list[dict[str, Any]]:
        """Aggregate measurable performance statistics per agent role."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    agent_name,
                    COUNT(*) AS runs,
                    SUM(succeeded) AS successes,
                    SUM(qa_rejected) AS qa_rejections,
                    AVG(retry_count) AS avg_retries,
                    AVG(step_count) AS avg_steps,
                    AVG(duration_seconds) AS avg_duration_seconds,
                    SUM(input_tokens) AS total_input_tokens,
                    SUM(output_tokens) AS total_output_tokens,
                    SUM(cache_read_tokens) AS total_cache_read_tokens,
                    SUM(subagent_calls) AS total_subagent_calls,
                    SUM(duplicate_reads) AS total_duplicate_reads,
                    SUM(loop_count) AS total_loops,
                    SUM(knowledge_reused) AS total_knowledge_reused,
                    SUM(local_ops) AS total_local_ops
                FROM agent_metrics
                GROUP BY agent_name
                ORDER BY runs DESC, agent_name ASC
                """
            ).fetchall()
        stats: list[dict[str, Any]] = []
        for r in rows:
            runs = int(r["runs"])
            successes = int(r["successes"] or 0)
            qa_rejections = int(r["qa_rejections"] or 0)
            stats.append(
                {
                    "agent_name": r["agent_name"],
                    "runs": runs,
                    "success_rate": round(successes / runs, 3) if runs else 0.0,
                    "qa_rejection_rate": round(qa_rejections / runs, 3) if runs else 0.0,
                    "avg_retries": round(float(r["avg_retries"] or 0.0), 2),
                    "avg_steps": round(float(r["avg_steps"] or 0.0), 1),
                    "avg_duration_seconds": (
                        round(float(r["avg_duration_seconds"]), 2)
                        if r["avg_duration_seconds"] is not None
                        else None
                    ),
                    "total_input_tokens": r["total_input_tokens"],
                    "total_output_tokens": r["total_output_tokens"],
                    "total_cache_read_tokens": r["total_cache_read_tokens"],
                    "total_subagent_calls": int(r["total_subagent_calls"] or 0),
                    "total_duplicate_reads": int(r["total_duplicate_reads"] or 0),
                    "total_loops": int(r["total_loops"] or 0),
                    "total_knowledge_reused": int(r["total_knowledge_reused"] or 0),
                    "total_local_ops": int(r["total_local_ops"] or 0),
                }
            )
        return stats

    def record_usage(self, record: UsageRecord) -> UsageRecord:
        """Persist a redacted UsageRecord for AI execution governance."""
        sanitized = UsageRecord.model_validate(redact_data(record.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO usage_records (
                    record_id, provider, model, agent_name, task_id, session_id,
                    start_time, end_time, input_tokens, output_tokens,
                    cached_input_tokens, cache_read_tokens, token_source,
                    requested_model, resolved_model, actual_execution_model,
                    estimated_cost, actual_cost, retry_count, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.record_id,
                    sanitized.provider,
                    sanitized.model,
                    sanitized.agent_name,
                    sanitized.task_id,
                    sanitized.session_id,
                    sanitized.start_time,
                    sanitized.end_time,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cached_input_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.token_source.value,
                    sanitized.requested_model,
                    sanitized.resolved_model,
                    sanitized.actual_execution_model,
                    sanitized.estimated_cost,
                    sanitized.actual_cost,
                    sanitized.retry_count,
                    sanitized.status,
                ),
            )
        return sanitized

    def list_usage(self) -> list[UsageRecord]:
        """Return stored UsageRecord entries ordered newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM usage_records ORDER BY end_time DESC"
            ).fetchall()
        results: list[UsageRecord] = []
        for r in rows:
            keys = set(r.keys())
            results.append(
                UsageRecord(
                    record_id=r["record_id"],
                    provider=r["provider"],
                    model=r["model"],
                    agent_name=r["agent_name"],
                    task_id=r["task_id"],
                    session_id=r["session_id"],
                    start_time=r["start_time"],
                    end_time=r["end_time"],
                    input_tokens=r["input_tokens"],
                    output_tokens=r["output_tokens"],
                    cached_input_tokens=r["cached_input_tokens"],
                    cache_read_tokens=r["cache_read_tokens"],
                    token_source=UsageSource(r["token_source"]),
                    requested_model=r["requested_model"] if "requested_model" in keys else "UNKNOWN",
                    resolved_model=r["resolved_model"] if "resolved_model" in keys else "UNKNOWN",
                    actual_execution_model=r["actual_execution_model"] if "actual_execution_model" in keys else "UNKNOWN",
                    estimated_cost=r["estimated_cost"],
                    actual_cost=r["actual_cost"],
                    retry_count=int(r["retry_count"] or 0),
                    status=r["status"],
                )
            )
        return results

    def get_session_state(self, conversation_id: str) -> SessionState:
        """Load or initialize persistent guard state for a conversation."""
        cid = conversation_id or "default"
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT state_json FROM session_states WHERE conversation_id = ?",
                (cid,),
            ).fetchone()
        if row is None:
            return SessionState(conversation_id=cid)
        try:
            return SessionState.model_validate_json(row["state_json"])
        except ValueError:
            return SessionState(conversation_id=cid)

    def save_session_state(self, state: SessionState) -> SessionState:
        """Persist updated SessionState safely and synchronize fast guard flags."""
        from engine.guards_core import sync_guard_flags  # noqa: PLC0415

        state.updated_at = utc_now_iso()
        payload = state.model_dump_json()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO session_states (conversation_id, state_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (state.conversation_id, payload, state.updated_at),
            )
        sync_guard_flags(self.root_dir, state.model_dump())
        return state

    def increment_knowledge_usage(self, item_ids: list[str]) -> None:
        """Increment usage_count for knowledge items injected into active sessions.

        Args:
            item_ids: List of KnowledgeItem IDs reused during SessionStart.
        """
        if not item_ids:
            return
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "UPDATE knowledge_items SET usage_count = usage_count + 1 WHERE item_id = ?",
                [(item_id,) for item_id in item_ids],
            )

    def prune_noisy_failures(self) -> dict[str, int]:
        """Remove legacy timestamp-prefixed or ephemeral non-actionable failure rows.

        Returns:
            Dictionary with `deleted_failures` and `remaining_failures` counts.
        """
        noise_Re = re.compile(
            r"(invalid\s+line\s+range|startline\s+\d+\s+is\s+greater\s+than\s+endline|"
            r"already\s+exists\.\s+to\s+overwrite\s+it|no\s+edits\s+were\s+applied|"
            r"target\s+is\s+inside\s+edit|target\s+content\s+not\s+found|"
            r"encountered\s+error\s+in\s+step\s+execution:\s*(tool|file)\s*$)",
            re.IGNORECASE,
        )
        deleted_ids: list[str] = []
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT failure_id, symptoms, resolution FROM failure_patterns"
            ).fetchall()
            for row in rows:
                symptoms = str(row["symptoms"] or "").strip()
                resolution = str(row["resolution"] or "").strip()
                is_legacy_generic = (
                    symptoms.startswith("Created At:")
                    and resolution == "Recovered after tool error within session"
                )
                if is_legacy_generic or noise_Re.search(symptoms):
                    deleted_ids.append(str(row["failure_id"]))

            if deleted_ids:
                conn.executemany(
                    "DELETE FROM failure_patterns WHERE failure_id = ?",
                    [(fid,) for fid in deleted_ids],
                )
            remaining = int(
                conn.execute("SELECT COUNT(*) FROM failure_patterns").fetchone()[0]
            )
        logger.info(
            "Pruned %d noisy failure patterns (%d remaining)",
            len(deleted_ids),
            remaining,
        )
        return {
            "deleted_failures": len(deleted_ids),
            "remaining_failures": remaining,
        }

    def consolidate_for_v24_upgrade(self) -> dict[str, int]:
        """Remove unnormalized pre-v2.4 causal rows and legacy boilerplate proposals before re-backfill.

        Returns:
            Counts of cleared causal knowledge items and legacy boilerplate proposals.
        """
        boilerplate_phrases = (
            "Enforce PreToolUse read deduplication and pre-flight validation checks.",
            "Add pre-flight environment/schema check or verified failure entry before retrying.",
        )
        with closing(self._connect()) as conn, conn:
            causal_rows = conn.execute(
                "SELECT item_id FROM knowledge_items WHERE item_id LIKE 'know-causal-%'"
            ).fetchall()
            causal_ids = [str(r["item_id"]) for r in causal_rows]
            if causal_ids:
                conn.executemany(
                    "DELETE FROM knowledge_items WHERE item_id = ?",
                    [(cid,) for cid in causal_ids],
                )
            conn.execute(
                """
                DELETE FROM knowledge_versions
                WHERE item_id LIKE 'know-causal-%'
                  AND item_id NOT IN (SELECT item_id FROM knowledge_items)
                """
            )
            prop_cur = conn.execute(
                """
                DELETE FROM improvement_proposals
                WHERE status = 'proposed'
                  AND proposed_improvement IN (?, ?)
                """,
                boilerplate_phrases,
            )
            deleted_props = int(prop_cur.rowcount or 0)
        return {
            "cleared_legacy_causal_items": len(causal_ids),
            "deleted_boilerplate_proposals": deleted_props,
        }

    def enqueue_learning_event(
        self,
        conversation_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> LearningEvent:
        """Record a local learning event without triggering any AI call."""
        event = LearningEvent(
            event_id=f"ev-{uuid.uuid4().hex[:10]}",
            conversation_id=conversation_id or "unknown",
            event_type=event_type,
            payload=redact_data(payload or {}),
        )
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO learning_events (
                    event_id, conversation_id, event_type, payload_json, processed, created_at
                ) VALUES (?, ?, ?, ?, 0, ?)
                """,
                (
                    event.event_id,
                    event.conversation_id,
                    event.event_type,
                    json.dumps(event.payload),
                    event.created_at,
                ),
            )
        return event

    def list_unprocessed_events(self, limit: int = 50) -> list[LearningEvent]:
        """Return queued local learning events that have not yet been aggregated."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM learning_events WHERE processed = 0 ORDER BY created_at ASC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [
            LearningEvent(
                event_id=r["event_id"],
                conversation_id=r["conversation_id"],
                event_type=r["event_type"],
                payload=json.loads(r["payload_json"]),
                processed=bool(r["processed"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def mark_events_processed(self, event_ids: list[str]) -> None:
        """Mark processed learning events so batch learning never repeats work."""
        if not event_ids:
            return
        placeholders = ",".join("?" for _ in event_ids)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                f"UPDATE learning_events SET processed = 1 WHERE event_id IN ({placeholders})",
                event_ids,
            )

    def generate_draft_skill(self, item_id: str, skill_name: str | None = None) -> Path:
        """Generate a valid Antigravity SKILL.md draft from a knowledge item.

        Args:
            item_id: Source knowledge item identifier.
            skill_name: Optional custom hyphenated skill directory name.

        Returns:
            Path to the created draft SKILL.md file.

        Raises:
            KeyError: If item_id does not exist.
            ValueError: If item is retired or duplicates an existing draft skill.
        """
        item = self.get_knowledge(item_id)
        if item is None:
            raise KeyError(f"Knowledge item {item_id!r} not found.")
        if item.status in {KnowledgeStatus.INVALID, KnowledgeStatus.DEPRECATED}:
            raise ValueError(
                f"Cannot generate skill from {item.status.value} item {item_id!r}."
            )

        body_hash = compute_body_hash(item.summary, item.content)
        for existing_md in self.draft_skills_dir.glob("*/SKILL.md"):
            text = existing_md.read_text(encoding="utf-8")
            ref_match = re.search(r"Source Item:\s*`([^`]+)`", text)
            hash_match = re.search(r"Body Hash:\s*`([^`]+)`", text)
            if ref_match and ref_match.group(1) != item.item_id:
                if hash_match and hash_match.group(1) == body_hash:
                    raise ValueError(
                        f"Cannot generate duplicate draft skill: matches existing skill {existing_md.parent.name}."
                    )
                other_item = self.get_knowledge(ref_match.group(1))
                if other_item is not None and compute_body_hash(other_item.summary, other_item.content) == body_hash:
                    raise ValueError(
                        f"Cannot generate duplicate draft skill: matches existing item {other_item.item_id}."
                    )

        slug = _sanitize_slug(skill_name or item.title)
        skill_dir = self.draft_skills_dir / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_file = skill_dir / "SKILL.md"
        tech = ", ".join(item.tech_context) if item.tech_context else "General"
        evidence = item.verification_evidence or "Pending independent verification."
        limitations = item.known_limitations or "None recorded yet."

        content = (
            f"---\n"
            f"name: {slug}\n"
            f"description: >-\n"
            f"  {item.summary} (Status: {item.status.value}, Version: {item.version})\n"
            f"---\n\n"
            f"# {item.title}\n\n"
            f"## Objective\n{item.summary}\n\n"
            f"## Applicable Scenarios\n- Technology Context: {tech}\n"
            f"- Tags: {', '.join(item.tags) if item.tags else 'none'}\n\n"
            f"## Preconditions & Required Inputs\n"
            f"Verify applicability to target versions before executing.\n\n"
            f"## Procedure\n{item.content}\n\n"
            f"## Expected Outputs & Validation Steps\n{evidence}\n\n"
            f"## Failure Handling & Limitations\n{limitations}\n\n"
            f"## Version Information\n"
            f"- Source Item: `{item.item_id}`\n"
            f"- Body Hash: `{body_hash}`\n"
            f"- Version: `{item.version}`\n"
            f"- Status: `{item.status.value}`\n"
        )
        skill_file.write_text(redact_text(content), encoding="utf-8")
        logger.info("Generated draft skill at %s from item %s", skill_file, item.item_id)
        return skill_file

    def run_maintenance(self) -> MaintenanceReport:
        """Audit the knowledge store for duplicates, stale entries, and broken links."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM knowledge_items").fetchall()
            proposals_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM improvement_proposals WHERE status = 'proposed'"
                ).fetchone()[0]
            )

        by_hash: dict[str, list[str]] = {}
        stale_raw: list[str] = []
        stale_verified: list[str] = []
        invalid_refs: list[str] = []
        verified = 0
        raw_count = 0
        now = datetime.now(timezone.utc)

        for row in rows:
            item = self._row_to_knowledge(row)
            status = item.status.value
            item_id = item.item_id
            if status == KnowledgeStatus.VERIFIED.value:
                verified += 1
                if self.is_item_stale(item, now=now):
                    stale_verified.append(item_id)
            if status == KnowledgeStatus.RAW.value:
                raw_count += 1
                stale_raw.append(item_id)
            if status not in {
                KnowledgeStatus.INVALID.value,
                KnowledgeStatus.SUPERSEDED.value,
                KnowledgeStatus.DEPRECATED.value,
            }:
                by_hash.setdefault(item.content_hash, []).append(item_id)

        duplicate_groups = [ids for ids in by_hash.values() if len(ids) > 1]
        for skill_md in self.draft_skills_dir.glob("*/SKILL.md"):
            text = skill_md.read_text(encoding="utf-8")
            match = re.search(r"Source Item:\s*`([^`]+)`", text)
            if match:
                ref_id = match.group(1)
                ref_item = self.get_knowledge(ref_id)
                if ref_item is None or ref_item.status == KnowledgeStatus.INVALID:
                    invalid_refs.append(f"{skill_md.parent.name}:{ref_id}")

        return MaintenanceReport(
            total_items=len(rows),
            verified_items=verified,
            raw_items=raw_count,
            duplicate_groups=duplicate_groups,
            stale_raw_ids=stale_raw,
            stale_verified_ids=stale_verified,
            invalid_references=invalid_refs,
            active_proposals=proposals_count,
        )

    # ------------------------------------------------------------------
    # Evolution 2.0: Team Blueprints, Skill Registry, Runtime DAG,
    # Verification Runs, and Cost Ledger
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_blueprint(row: sqlite3.Row) -> TeamBlueprint:
        """Convert a SQLite team_blueprints row into TeamBlueprint."""
        return TeamBlueprint(
            blueprint_id=row["blueprint_id"],
            name=row["name"],
            domain=row["domain"],
            complexity=TaskComplexity(row["complexity"]),
            coordination_pattern=CoordinationPattern(row["coordination_pattern"]),
            roles=json.loads(row["roles_json"]),
            assignments=[AgentAssignment.model_validate(a) for a in json.loads(row["assignments_json"])],
            skills=json.loads(row["skills_json"]),
            verification_mode=row["verification_mode"],
            rationale=row["rationale"],
            verified=bool(row["verified"]),
            version=int(row["version"]),
            success_count=int(row["success_count"] or 0),
            failure_count=int(row["failure_count"] or 0),
            avg_tokens=row["avg_tokens"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _record_rollback_audit(self, record: RollbackAuditRecord) -> RollbackAuditRecord:
        """Persist an immutable RollbackAuditRecord."""
        sanitized = RollbackAuditRecord.model_validate(redact_data(record.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO rollback_audit (
                    rollback_id, target_type, target_id, previous_version, new_version,
                    previous_state, current_state, reason, verified, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.rollback_id,
                    sanitized.target_type,
                    sanitized.target_id,
                    sanitized.previous_version,
                    sanitized.new_version,
                    sanitized.previous_state,
                    sanitized.current_state,
                    sanitized.reason,
                    1 if sanitized.verified else 0,
                    sanitized.created_at,
                ),
            )
        return sanitized

    def list_rollback_audits(self) -> list[RollbackAuditRecord]:
        """Return recorded rollback audits newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM rollback_audit ORDER BY created_at DESC").fetchall()
        return [
            RollbackAuditRecord(
                rollback_id=r["rollback_id"],
                target_type=r["target_type"],
                target_id=r["target_id"],
                previous_version=int(r["previous_version"]),
                new_version=int(r["new_version"]),
                previous_state=r["previous_state"],
                current_state=r["current_state"],
                reason=r["reason"],
                verified=bool(r["verified"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def save_team_blueprint(self, blueprint: TeamBlueprint) -> TeamBlueprint:
        """Persist or update a versioned TeamBlueprint with snapshot history."""
        sanitized = TeamBlueprint.model_validate(redact_data(blueprint.model_dump()))
        now = utc_now_iso()
        with closing(self._connect()) as conn, conn:
            existing = conn.execute(
                "SELECT version, created_at FROM team_blueprints WHERE blueprint_id = ?",
                (sanitized.blueprint_id,),
            ).fetchone()
            if existing is not None:
                sanitized.version = int(existing["version"]) + 1
                sanitized.created_at = existing["created_at"]
            sanitized.updated_at = now
            snapshot_json = sanitized.model_dump_json(indent=2)
            conn.execute(
                """
                INSERT OR REPLACE INTO team_blueprints (
                    blueprint_id, name, domain, complexity, coordination_pattern,
                    roles_json, assignments_json, skills_json, verification_mode,
                    rationale, verified, version, success_count, failure_count,
                    avg_tokens, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.blueprint_id,
                    sanitized.name,
                    sanitized.domain,
                    sanitized.complexity.value,
                    sanitized.coordination_pattern.value,
                    json.dumps(sanitized.roles),
                    json.dumps([a.model_dump() for a in sanitized.assignments]),
                    json.dumps(sanitized.skills),
                    sanitized.verification_mode,
                    sanitized.rationale,
                    1 if sanitized.verified else 0,
                    sanitized.version,
                    sanitized.success_count,
                    sanitized.failure_count,
                    sanitized.avg_tokens,
                    sanitized.created_at,
                    sanitized.updated_at,
                ),
            )
            conn.execute(
                """
                INSERT INTO team_blueprint_versions (blueprint_id, version, snapshot_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (sanitized.blueprint_id, sanitized.version, snapshot_json, now),
            )
        return sanitized

    def rollback_team_blueprint(
        self, blueprint_id: str, target_version: int, reason: str = "Blueprint rollback"
    ) -> TeamBlueprint:
        """Restore a TeamBlueprint to an earlier verified snapshot with audit trail."""
        current = self.get_team_blueprint(blueprint_id)
        if current is None:
            raise KeyError(f"Blueprint {blueprint_id!r} not found.")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT snapshot_json FROM team_blueprint_versions WHERE blueprint_id = ? AND version = ?",
                (blueprint_id, target_version),
            ).fetchone()
        if row is None:
            raise KeyError(f"Version {target_version} for blueprint {blueprint_id!r} not found.")
        restored = TeamBlueprint.model_validate_json(row["snapshot_json"])
        saved = self.save_team_blueprint(restored)
        self._record_rollback_audit(
            RollbackAuditRecord(
                rollback_id=f"rb-{uuid.uuid4().hex[:8]}",
                target_type="team_blueprint",
                target_id=blueprint_id,
                previous_version=current.version,
                new_version=saved.version,
                previous_state=f"pattern={current.coordination_pattern.value},verified={current.verified}",
                current_state=f"pattern={saved.coordination_pattern.value},verified={saved.verified}",
                reason=reason,
                verified=True,
            )
        )
        return saved

    def get_team_blueprint(self, blueprint_id: str) -> TeamBlueprint | None:
        """Return a TeamBlueprint by ID."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM team_blueprints WHERE blueprint_id = ?",
                (blueprint_id,),
            ).fetchone()
        return self._row_to_blueprint(row) if row is not None else None

    def find_team_blueprints(
        self,
        domain: str = "",
        verified_only: bool = True,
        limit: int = 10,
    ) -> list[TeamBlueprint]:
        """Search reusable TeamBlueprints filtered by domain and verification status."""
        sql = "SELECT * FROM team_blueprints WHERE 1=1"
        params: list[Any] = []
        if verified_only:
            sql += " AND verified = 1"
        if domain.strip():
            sql += " AND lower(domain) = ?"
            params.append(domain.strip().lower())
        sql += " ORDER BY success_count DESC, updated_at DESC LIMIT ?"
        params.append(max(1, limit))
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_blueprint(r) for r in rows]

    def record_blueprint_outcome(
        self,
        blueprint_id: str,
        succeeded: bool,
        tokens_used: int | None = None,
    ) -> TeamBlueprint | None:
        """Update execution counters and average token telemetry for a TeamBlueprint."""
        bp = self.get_team_blueprint(blueprint_id)
        if bp is None:
            return None
        if succeeded:
            bp.success_count += 1
        else:
            bp.failure_count += 1
        if tokens_used is not None:
            total_runs = bp.success_count + bp.failure_count
            if bp.avg_tokens is None or total_runs <= 1:
                bp.avg_tokens = tokens_used
            else:
                bp.avg_tokens = int(
                    ((bp.avg_tokens * (total_runs - 1)) + tokens_used) / total_runs
                )
        return self.save_team_blueprint(bp)

    def save_skill_spec(
        self,
        spec: SkillSpec,
        change_reason: str = "Skill update",
    ) -> SkillSpec:
        """Save or update a versioned SkillSpec with immutable version snapshot."""
        sanitized = SkillSpec.model_validate(redact_data(spec.model_dump()))
        sanitized.body_hash = compute_body_hash(
            sanitized.purpose,
            " ".join([*sanitized.procedure, *sanitized.completion_criteria]),
        )
        now = utc_now_iso()
        with closing(self._connect()) as conn, conn:
            existing = conn.execute(
                "SELECT version, created_at FROM skill_registry WHERE skill_id = ?",
                (sanitized.skill_id,),
            ).fetchone()
            max_ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM skill_versions WHERE skill_id = ?",
                (sanitized.skill_id,),
            ).fetchone()
            max_hist_ver = int(max_ver_row["max_ver"]) if max_ver_row is not None else 0
            if existing is not None:
                sanitized.version = max(int(existing["version"]), max_hist_ver) + 1
                sanitized.created_at = existing["created_at"]
            else:
                sanitized.version = max_hist_ver + 1
            sanitized.updated_at = now
            snapshot_json = sanitized.model_dump_json(indent=2)
            conn.execute(
                """
                INSERT OR REPLACE INTO skill_registry (
                    skill_id, name, domain, status, version, body_hash,
                    spec_json, skill_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.skill_id,
                    sanitized.name,
                    sanitized.domain,
                    sanitized.status.value,
                    sanitized.version,
                    sanitized.body_hash,
                    snapshot_json,
                    sanitized.skill_path,
                    sanitized.created_at,
                    sanitized.updated_at,
                ),
            )
            conn.execute(
                """
                INSERT INTO skill_versions (
                    skill_id, version, status, change_reason, snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.skill_id,
                    sanitized.version,
                    sanitized.status.value,
                    redact_text(change_reason),
                    snapshot_json,
                    now,
                ),
            )
        return sanitized

    def get_skill_spec(self, skill_id: str) -> SkillSpec | None:
        """Retrieve a SkillSpec by skill_id."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT spec_json FROM skill_registry WHERE skill_id = ?",
                (skill_id,),
            ).fetchone()
        return SkillSpec.model_validate_json(row["spec_json"]) if row is not None else None

    def list_skill_specs(self, status: SkillLifecycleStatus | None = None) -> list[SkillSpec]:
        """List registered skills optionally filtered by lifecycle status."""
        with closing(self._connect()) as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT spec_json FROM skill_registry WHERE status = ? ORDER BY updated_at DESC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT spec_json FROM skill_registry ORDER BY updated_at DESC"
                ).fetchall()
        return [SkillSpec.model_validate_json(r["spec_json"]) for r in rows]

    def get_skill_versions(self, skill_id: str) -> list[dict[str, Any]]:
        """List version history entries for a registered skill."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT skill_id, version, status, change_reason, created_at FROM skill_versions WHERE skill_id = ? ORDER BY version ASC",
                (skill_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def rollback_skill_spec(
        self, skill_id: str, target_version: int, reason: str = "Skill rollback"
    ) -> SkillSpec:
        """Restore a SkillSpec to a prior recorded version snapshot."""
        current = self.get_skill_spec(skill_id)
        prev_ver = current.version if current is not None else 0
        prev_state = current.status.value if current is not None else "UNKNOWN"
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT snapshot_json FROM skill_versions WHERE skill_id = ? AND version = ?",
                (skill_id, target_version),
            ).fetchone()
        if row is None:
            raise KeyError(f"Version {target_version} for skill {skill_id!r} not found.")
        restored = SkillSpec.model_validate_json(row["snapshot_json"])
        restored.changelog = [*restored.changelog, f"Rolled back to v{target_version}: {reason}"]
        saved = self.save_skill_spec(restored, change_reason=f"Rollback to v{target_version}: {reason}")
        self._record_rollback_audit(
            RollbackAuditRecord(
                rollback_id=f"rb-{uuid.uuid4().hex[:8]}",
                target_type="skill",
                target_id=skill_id,
                previous_version=prev_ver,
                new_version=saved.version,
                previous_state=prev_state,
                current_state=saved.status.value,
                reason=reason,
                verified=True,
            )
        )
        return saved

    def save_runtime_task(self, node: RuntimeTaskNode) -> RuntimeTaskNode:
        """Persist or update a Multi-Agent Runtime DAG task node."""
        sanitized = RuntimeTaskNode.model_validate(redact_data(node.model_dump()))
        sanitized.updated_at = utc_now_iso()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runtime_tasks (
                    task_id, conversation_id, parent_task_id, title, agent_role,
                    status, task_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.task_id,
                    sanitized.conversation_id,
                    sanitized.parent_task_id,
                    sanitized.title,
                    sanitized.agent_role,
                    sanitized.status.value,
                    sanitized.model_dump_json(),
                    sanitized.created_at,
                    sanitized.updated_at,
                ),
            )
        return sanitized

    def get_runtime_task(self, task_id: str) -> RuntimeTaskNode | None:
        """Fetch a single RuntimeTaskNode by task_id."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT task_json FROM runtime_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return RuntimeTaskNode.model_validate_json(row["task_json"]) if row is not None else None

    def list_runtime_tasks(self, conversation_id: str = "") -> list[RuntimeTaskNode]:
        """List runtime DAG task nodes, optionally filtered by conversation_id."""
        with closing(self._connect()) as conn:
            if conversation_id:
                rows = conn.execute(
                    "SELECT task_json FROM runtime_tasks WHERE conversation_id = ? ORDER BY created_at ASC",
                    (conversation_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT task_json FROM runtime_tasks ORDER BY created_at ASC"
                ).fetchall()
        return [RuntimeTaskNode.model_validate_json(r["task_json"]) for r in rows]

    def save_verification_run(self, result: CompletionGateResult) -> CompletionGateResult:
        """Persist a redacted Verification Engine CompletionGateResult."""
        sanitized = CompletionGateResult.model_validate(redact_data(result.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO verification_runs (
                    run_id, conversation_id, domain, passed, verification_level,
                    result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.run_id,
                    sanitized.conversation_id,
                    sanitized.domain,
                    1 if sanitized.passed else 0,
                    sanitized.verification_level.value,
                    sanitized.model_dump_json(),
                    sanitized.created_at,
                ),
            )
        return sanitized

    def list_verification_runs(self, conversation_id: str = "") -> list[CompletionGateResult]:
        """Return stored CompletionGateResult entries newest first."""
        with closing(self._connect()) as conn:
            if conversation_id:
                rows = conn.execute(
                    "SELECT result_json FROM verification_runs WHERE conversation_id = ? ORDER BY created_at DESC",
                    (conversation_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT result_json FROM verification_runs ORDER BY created_at DESC"
                ).fetchall()
        return [CompletionGateResult.model_validate_json(r["result_json"]) for r in rows]

    def record_cost_entry(self, entry: CostLedgerEntry) -> CostLedgerEntry:
        """Idempotently record a redacted CostLedgerEntry."""
        sanitized = CostLedgerEntry.model_validate(redact_data(entry.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cost_ledger (
                    entry_id, conversation_id, task_id, agent_name, model,
                    requested_model, resolved_model, actual_execution_model,
                    skill_name, workflow_phase, input_tokens, output_tokens,
                    cache_read_tokens, cache_write_tokens, token_source, model_calls,
                    subagent_calls, duration_seconds, retry_count, error_count,
                    succeeded, estimated_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.entry_id,
                    sanitized.conversation_id,
                    sanitized.task_id,
                    sanitized.agent_name,
                    sanitized.model,
                    sanitized.requested_model,
                    sanitized.resolved_model,
                    sanitized.actual_execution_model,
                    sanitized.skill_name,
                    sanitized.workflow_phase,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.cache_write_tokens,
                    sanitized.token_source.value,
                    sanitized.model_calls,
                    sanitized.subagent_calls,
                    sanitized.duration_seconds,
                    sanitized.retry_count,
                    sanitized.error_count,
                    1 if sanitized.succeeded else 0,
                    sanitized.estimated_cost_usd,
                    sanitized.created_at,
                ),
            )
        return sanitized

    def list_cost_entries(self, conversation_id: str = "") -> list[CostLedgerEntry]:
        """List CostLedgerEntry records ordered newest first."""
        with closing(self._connect()) as conn:
            if conversation_id:
                rows = conn.execute(
                    "SELECT * FROM cost_ledger WHERE conversation_id = ? ORDER BY created_at DESC",
                    (conversation_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM cost_ledger ORDER BY created_at DESC"
                ).fetchall()
        results: list[CostLedgerEntry] = []
        for r in rows:
            keys = set(r.keys())
            results.append(
                CostLedgerEntry(
                    entry_id=r["entry_id"],
                    conversation_id=r["conversation_id"],
                    task_id=r["task_id"],
                    agent_name=r["agent_name"],
                    model=r["model"],
                    requested_model=r["requested_model"] if "requested_model" in keys else "UNKNOWN",
                    resolved_model=r["resolved_model"] if "resolved_model" in keys else "UNKNOWN",
                    actual_execution_model=r["actual_execution_model"] if "actual_execution_model" in keys else "UNKNOWN",
                    skill_name=r["skill_name"],
                    workflow_phase=r["workflow_phase"],
                    input_tokens=r["input_tokens"],
                    output_tokens=r["output_tokens"],
                    cache_read_tokens=r["cache_read_tokens"],
                    cache_write_tokens=r["cache_write_tokens"],
                    token_source=UsageSource(r["token_source"]),
                    model_calls=int(r["model_calls"] or 0),
                    subagent_calls=int(r["subagent_calls"] or 0),
                    duration_seconds=r["duration_seconds"],
                    retry_count=int(r["retry_count"] or 0),
                    error_count=int(r["error_count"] or 0),
                    succeeded=bool(r["succeeded"]),
                    estimated_cost_usd=r["estimated_cost_usd"],
                    created_at=r["created_at"],
                )
            )
        return results
