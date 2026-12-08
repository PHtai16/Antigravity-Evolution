"""Internal EvolutionStore domain mixin (_telemetry_sessions)."""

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


class _TelemetrySessionsMixin:
    """Responsibility-scoped EvolutionStore methods (_telemetry_sessions)."""

    def record_agent_metric(self, metric: AgentMetricRecord) -> AgentMetricRecord:
        """Persist an observed AgentMetricRecord."""
        from engine.models import AgentMetricRecord  # noqa: PLC0415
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
        from engine.models import UsageRecord  # noqa: PLC0415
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
        from engine.models import UsageRecord  # noqa: PLC0415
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
        from engine.models import SessionState  # noqa: PLC0415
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

    def record_cost_entry(self, entry: CostLedgerEntry) -> CostLedgerEntry:
        """Idempotently record a redacted CostLedgerEntry."""
        from engine.models import CostLedgerEntry  # noqa: PLC0415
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
        from engine.models import CostLedgerEntry  # noqa: PLC0415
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
