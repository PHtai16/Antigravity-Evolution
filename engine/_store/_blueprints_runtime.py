"""Internal EvolutionStore domain mixin (_blueprints_runtime)."""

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


class _BlueprintsRuntimeMixin:
    """Responsibility-scoped EvolutionStore methods (_blueprints_runtime)."""

    @staticmethod
    def _row_to_blueprint(row: sqlite3.Row) -> TeamBlueprint:
        """Convert a SQLite team_blueprints row into TeamBlueprint."""
        from engine.models import AgentAssignment, TeamBlueprint  # noqa: PLC0415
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

    def save_team_blueprint(self, blueprint: TeamBlueprint) -> TeamBlueprint:
        """Persist or update a versioned TeamBlueprint with snapshot history."""
        from engine.models import TeamBlueprint  # noqa: PLC0415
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
        from engine.models import RollbackAuditRecord, TeamBlueprint  # noqa: PLC0415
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
        from engine.models import SkillSpec  # noqa: PLC0415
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
        from engine.models import SkillSpec  # noqa: PLC0415
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT spec_json FROM skill_registry WHERE skill_id = ?",
                (skill_id,),
            ).fetchone()
        return SkillSpec.model_validate_json(row["spec_json"]) if row is not None else None

    def list_skill_specs(self, status: SkillLifecycleStatus | None = None) -> list[SkillSpec]:
        """List registered skills optionally filtered by lifecycle status."""
        from engine.models import SkillSpec  # noqa: PLC0415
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
        from engine.models import RollbackAuditRecord, SkillSpec  # noqa: PLC0415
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
        from engine.models import RuntimeTaskNode  # noqa: PLC0415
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
        from engine.models import RuntimeTaskNode  # noqa: PLC0415
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT task_json FROM runtime_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return RuntimeTaskNode.model_validate_json(row["task_json"]) if row is not None else None

    def list_runtime_tasks(self, conversation_id: str = "") -> list[RuntimeTaskNode]:
        """List runtime DAG task nodes, optionally filtered by conversation_id."""
        from engine.models import RuntimeTaskNode  # noqa: PLC0415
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
        from engine.models import CompletionGateResult  # noqa: PLC0415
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
        from engine.models import CompletionGateResult  # noqa: PLC0415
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
