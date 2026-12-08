"""Internal EvolutionStore domain mixin (_failures_events)."""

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


class _FailuresEventsMixin:
    """Responsibility-scoped EvolutionStore methods (_failures_events)."""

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
        from engine.causal_learning import sanitize_instruction_text
        from engine.models import FailurePattern

        raw_dump = redact_data(pattern.model_dump())
        for field_name in (
            "symptoms",
            "root_cause",
            "resolution",
            "applicability_conditions",
            "known_limitations",
        ):
            if isinstance(raw_dump.get(field_name), str):
                raw_dump[field_name] = sanitize_instruction_text(raw_dump[field_name])
        if isinstance(raw_dump.get("failed_approaches"), list):
            raw_dump["failed_approaches"] = [
                sanitize_instruction_text(str(v)) for v in raw_dump["failed_approaches"]
            ]
        sanitized = FailurePattern.model_validate(raw_dump)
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
        from engine.models import FailurePattern  # noqa: PLC0415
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
        has_explicit_query = bool((keywords or "").strip())
        terms = _extract_search_terms(keywords) if has_explicit_query else []
        if has_explicit_query and not terms:
            return []
        term_patterns = [
            (term, re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])", re.UNICODE))
            for term in terms
        ]
        scored_failures: list[tuple[tuple[int, int], FailurePattern]] = []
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
            if not term_patterns:
                scored_failures.append(((1, pattern.occurrence_count), pattern))
                continue
            blob = f"{pattern.technology} {pattern.symptoms} {pattern.root_cause} {pattern.resolution}".lower()
            matched_terms = [t for t, pat in term_patterns if pat.search(blob)]
            specific_matches = [t for t in matched_terms if t not in _GENERIC_META_TERMS]
            if len(matched_terms) >= 2 or len(specific_matches) >= 1:
                scored_failures.append(
                    ((len(specific_matches) * 2 + len(matched_terms), pattern.occurrence_count), pattern)
                )

        scored_failures.sort(key=lambda pair: pair[0], reverse=True)
        return [pat for _, pat in scored_failures[: max(1, limit)]]

    def save_experience(self, record: ExperienceRecord) -> ExperienceRecord:
        """Persist a redacted ExperienceRecord."""
        from engine.models import ExperienceRecord  # noqa: PLC0415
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

    def enqueue_learning_event(
        self,
        conversation_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> LearningEvent:
        """Record a local learning event without triggering any AI call."""
        from engine.models import LearningEvent  # noqa: PLC0415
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
        from engine.models import LearningEvent  # noqa: PLC0415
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
