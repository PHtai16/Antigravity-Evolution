"""Internal EvolutionStore domain mixin (_knowledge)."""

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


class _KnowledgeStoreMixin:
    """Responsibility-scoped EvolutionStore methods (_knowledge)."""

    @staticmethod
    def _sanitize_knowledge(item: KnowledgeItem) -> KnowledgeItem:
        """Return a redacted, UUID-stripped, truncation-checked copy of a KnowledgeItem."""
        from engine.models import KnowledgeItem
        from engine.causal_learning import (
            extract_embedded_recovery_command,
            infer_workspace_scope,
            inspect_command_integrity,
            sanitize_instruction_text,
        )
        from engine.guards_core import detect_untrusted_override
        preserved_session_id = item.source_session_id
        if not preserved_session_id:
            ev_uuid = re.search(
                r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
                f"{item.title} {item.verification_evidence}",
                re.IGNORECASE,
            )
            if ev_uuid:
                preserved_session_id = ev_uuid.group(0)

        payload = redact_data(item.model_dump())
        for text_field in ("title", "summary", "content", "known_limitations"):
            if isinstance(payload.get(text_field), str):
                cleaned_val = sanitize_instruction_text(payload[text_field])
                if text_field == "title":
                    cleaned_val = cleaned_val[:200]
                payload[text_field] = cleaned_val
        payload["source_session_id"] = redact_text(preserved_session_id)

        sanitized = KnowledgeItem.model_validate(payload)

        override_scan = detect_untrusted_override(
            f"{sanitized.title}\n{sanitized.summary}\n{sanitized.content}"
        )
        if override_scan["suspicious"] and sanitized.status not in {
            KnowledgeStatus.REVOKED,
            KnowledgeStatus.REJECTED,
            KnowledgeStatus.INVALID,
        }:
            sanitized.status = KnowledgeStatus.QUARANTINED
            inj_note = (
                "Auto-quarantined due to untrusted policy-override pattern: "
                + ",".join(override_scan["matched_patterns"])
            )
            sanitized.known_limitations = f"{sanitized.known_limitations}; {inj_note}".strip("; ")

        embedded_cmd = extract_embedded_recovery_command(sanitized.summary, sanitized.content)
        if embedded_cmd:
            integrity = inspect_command_integrity(embedded_cmd)
            if not integrity.is_complete and sanitized.status in {
                KnowledgeStatus.ACTIVE,
                KnowledgeStatus.VERIFIED,
                KnowledgeStatus.VALIDATED,
            }:
                sanitized.status = KnowledgeStatus.QUARANTINED
                note = f"Auto-quarantined due to truncated recovery command: {','.join(integrity.reasons)}"
                sanitized.known_limitations = (
                    f"{sanitized.known_limitations}; {note}".strip("; ")
                )

        if sanitized.source in {"transcript_analyzer", "workflow_evolver"} and sanitized.environment_scope.strip().lower() in {
            "",
            "global",
            "windows",
            "linux",
            "macos",
            "darwin",
        }:
            inferred_scope = infer_workspace_scope(
                f"{sanitized.title}\n{sanitized.summary}\n{sanitized.content}"
            )
            if inferred_scope.startswith("repo:"):
                sanitized.environment_scope = inferred_scope

        sanitized.content_hash = compute_content_hash(sanitized.title, sanitized.content)
        return sanitized

    @staticmethod
    def _row_to_knowledge(row: sqlite3.Row) -> KnowledgeItem:
        """Convert a SQLite row into a validated KnowledgeItem."""
        from engine.models import KnowledgeItem
        keys = set(row.keys())
        raw_kind = row["artifact_kind"] if "artifact_kind" in keys and row["artifact_kind"] else "KNOWLEDGE"
        try:
            kind = ArtifactKind(raw_kind)
        except ValueError:
            kind = ArtifactKind.KNOWLEDGE
        return KnowledgeItem(
            item_id=row["item_id"],
            title=row["title"],
            category=KnowledgeCategory(row["category"]),
            artifact_kind=kind,
            failure_category=row["failure_category"] if "failure_category" in keys and row["failure_category"] else "",
            causal_signature=row["causal_signature"] if "causal_signature" in keys and row["causal_signature"] else "",
            source_session_id=row["source_session_id"] if "source_session_id" in keys and row["source_session_id"] else "",
            status=KnowledgeStatus(row["status"]),
            summary=row["summary"],
            content=row["content"],
            source=row["source"],
            tech_context=json.loads(row["tech_context_json"]),
            tags=json.loads(row["tags_json"]),
            confidence=float(row["confidence"]),
            verification_score=(
                float(row["verification_score"])
                if "verification_score" in keys and row["verification_score"] is not None
                else 0.5
            ),
            environment_fit=(
                float(row["environment_fit"])
                if "environment_fit" in keys and row["environment_fit"] is not None
                else 1.0
            ),
            environment_scope=(
                row["environment_scope"]
                if "environment_scope" in keys and row["environment_scope"]
                else "windows"
            ),
            related_item_ids=(
                json.loads(row["related_item_ids_json"])
                if "related_item_ids_json" in keys and row["related_item_ids_json"]
                else []
            ),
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
        from engine.models import KnowledgeVersion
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
                    item_id, title, category, artifact_kind, failure_category,
                    causal_signature, source_session_id, status, summary, content, source,
                    tech_context_json, tags_json, confidence, verification_score,
                    environment_fit, environment_scope, related_item_ids_json, certainty,
                    verification_evidence, known_limitations, usage_count,
                    helpful_count, ineffective_count, version,
                    content_hash, source_commit, file_hashes_json, ttl_hours,
                    staleness_checked_at, created_at, last_verified_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    title = excluded.title,
                    category = excluded.category,
                    artifact_kind = excluded.artifact_kind,
                    failure_category = excluded.failure_category,
                    causal_signature = excluded.causal_signature,
                    source_session_id = excluded.source_session_id,
                    status = excluded.status,
                    summary = excluded.summary,
                    content = excluded.content,
                    source = excluded.source,
                    tech_context_json = excluded.tech_context_json,
                    tags_json = excluded.tags_json,
                    confidence = excluded.confidence,
                    verification_score = excluded.verification_score,
                    environment_fit = excluded.environment_fit,
                    environment_scope = excluded.environment_scope,
                    related_item_ids_json = excluded.related_item_ids_json,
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
                    sanitized.artifact_kind.value,
                    sanitized.failure_category,
                    sanitized.causal_signature,
                    sanitized.source_session_id,
                    sanitized.status.value,
                    sanitized.summary,
                    sanitized.content,
                    sanitized.source,
                    json.dumps(sanitized.tech_context),
                    json.dumps(sanitized.tags),
                    sanitized.confidence,
                    sanitized.verification_score,
                    sanitized.environment_fit,
                    sanitized.environment_scope,
                    json.dumps(sanitized.related_item_ids),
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
            KnowledgeStatus.REVOKED,
            KnowledgeStatus.QUARANTINED,
            KnowledgeStatus.STALE,
            KnowledgeStatus.REJECTED,
            KnowledgeStatus.CONFLICTED,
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

    def activate_knowledge(
        self,
        item_id: str,
        reason: str = "Activated for runtime context injection",
    ) -> KnowledgeItem:
        """Promote a VERIFIED item to ACTIVE after checking truncation, staleness, and conflicts.

        Args:
            item_id: Identifier of the VERIFIED knowledge item.
            reason: Rationale for activation.

        Returns:
            Updated KnowledgeItem at status ACTIVE.

        Raises:
            KeyError: If item_id does not exist.
            ValueError: If item is not VERIFIED/ACTIVE, is stale, is conflicted, or is truncated.
        """
        from engine.causal_learning import extract_embedded_recovery_command, inspect_command_integrity
        existing = self.get_knowledge(item_id)
        if existing is None:
            raise KeyError(f"Knowledge item {item_id!r} not found.")
        if existing.status not in {KnowledgeStatus.VERIFIED, KnowledgeStatus.ACTIVE}:
            raise ValueError(
                f"Cannot activate item {item_id!r} from status {existing.status.value}; must be VERIFIED first."
            )
        if self.is_item_stale(existing):
            raise ValueError(f"Cannot activate stale item {item_id!r}.")
        embedded_cmd = extract_embedded_recovery_command(existing.summary, existing.content)
        if embedded_cmd:
            integrity = inspect_command_integrity(embedded_cmd)
            if not integrity.is_complete:
                raise ValueError(
                    f"Cannot activate truncated recovery item {item_id!r}: {integrity.reasons}"
                )
        existing.status = KnowledgeStatus.ACTIVE
        existing.verification_score = max(existing.verification_score, 0.80)
        return self.upsert_knowledge(
            existing,
            change_description="Promoted VERIFIED -> ACTIVE",
            reason=reason,
        )

    def detect_and_mark_conflicts(self) -> list[tuple[str, str]]:
        """Identify active/verified recovery rules sharing a failure signature with contradictory fixes.

        Returns:
            List of conflicting (item_id_a, item_id_b) pairs transitioned to CONFLICTED.
        """
        from engine.models import KnowledgeItem
        from engine.causal_learning import extract_embedded_recovery_command
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_items WHERE status IN (?, ?)",
                (KnowledgeStatus.ACTIVE.value, KnowledgeStatus.VERIFIED.value),
            ).fetchall()

        items = [self._row_to_knowledge(r) for r in rows]
        by_sig: dict[str, list[KnowledgeItem]] = {}
        when_re = re.compile(r"^When\s+`([^`]+)`\s+fails\s+with\s+`([^`]+)`", re.IGNORECASE)

        for item in items:
            sig = item.causal_signature.strip().lower()
            if not sig:
                m_when = when_re.search(item.summary.strip())
                if m_when:
                    sig = f"{m_when.group(1).strip().lower()}::{m_when.group(2).strip().lower()}"
            if sig:
                by_sig.setdefault(sig, []).append(item)

        conflict_pairs: list[tuple[str, str]] = []
        for _, group in by_sig.items():
            if len(group) < 2:
                continue
            fixes = {
                it.item_id: (
                    extract_embedded_recovery_command(it.summary, it.content) or it.summary
                ).strip().lower()
                for it in group
            }
            if len(set(fixes.values())) <= 1:
                continue

            group_ids = [it.item_id for it in group]
            for idx, item_a in enumerate(group):
                for item_b in group[idx + 1 :]:
                    if fixes[item_a.item_id] != fixes[item_b.item_id]:
                        conflict_pairs.append((item_a.item_id, item_b.item_id))

            for it in group:
                peers = [gid for gid in group_ids if gid != it.item_id]
                it.related_item_ids = sorted(set([*it.related_item_ids, *peers]))
                it.status = KnowledgeStatus.CONFLICTED
                self.upsert_knowledge(
                    it,
                    change_description="Marked CONFLICTED",
                    reason=f"Contradictory recovery instruction against {','.join(peers)}",
                )
        return conflict_pairs

    def revoke_knowledge(
        self,
        item_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """Revoke a verified/active knowledge item and cascade quarantine to dependent skills/failures.

        Args:
            item_id: Identifier of the item to revoke.
            reason: Audit rationale for revocation.

        Returns:
            Dictionary reporting revoked_item_id, affected_skills, and affected_failure_patterns.
        """
        from engine.models import RollbackAuditRecord
        if not reason.strip():
            raise ValueError("A non-empty reason is required to revoke knowledge.")
        existing = self.get_knowledge(item_id)
        if existing is None:
            raise KeyError(f"Knowledge item {item_id!r} not found.")
        prev_ver = existing.version
        prev_state = existing.status.value
        existing.status = KnowledgeStatus.REVOKED
        saved = self.upsert_knowledge(
            existing,
            change_description="Marked REVOKED",
            reason=reason,
        )

        affected_skills: list[str] = []
        for spec in self.list_skill_specs():
            if spec.status in {SkillLifecycleStatus.DEPRECATED, SkillLifecycleStatus.ROLLED_BACK}:
                continue
            blob = " ".join([spec.source_item_id, *spec.procedure, *spec.test_cases])
            if spec.source_item_id == item_id or item_id in blob:
                spec.status = SkillLifecycleStatus.DEPRECATED
                spec.changelog = [*spec.changelog, f"Deprecated due to revoked source knowledge {item_id}: {reason}"]
                updated_sk = self.save_skill_spec(
                    spec,
                    change_reason=f"Source knowledge {item_id} revoked",
                )
                if updated_sk.skill_path and Path(updated_sk.skill_path).exists():
                    from engine.skill_factory import render_skill_markdown

                    Path(updated_sk.skill_path).write_text(
                        render_skill_markdown(updated_sk),
                        encoding="utf-8",
                    )
                affected_skills.append(spec.skill_id)

        affected_failures: list[str] = []
        derived_fail_id = f"fail-{item_id[-8:]}"
        with closing(self._connect()) as conn, conn:
            f_rows = conn.execute("SELECT failure_id, related_items_json FROM failure_patterns").fetchall()
            for f_row in f_rows:
                fid = str(f_row["failure_id"])
                rel = json.loads(f_row["related_items_json"] or "[]")
                if fid == derived_fail_id or item_id in rel:
                    conn.execute(
                        "UPDATE failure_patterns SET certainty = ?, resolution = '' WHERE failure_id = ?",
                        (CauseCertainty.UNVERIFIED.value, fid),
                    )
                    affected_failures.append(fid)

        self._record_rollback_audit(
            RollbackAuditRecord(
                rollback_id=f"rev-{uuid.uuid4().hex[:8]}",
                target_type="knowledge_revocation",
                target_id=item_id,
                previous_version=prev_ver,
                new_version=saved.version,
                previous_state=prev_state,
                current_state=saved.status.value,
                reason=reason,
                verified=True,
            )
        )
        return {
            "revoked_item_id": item_id,
            "new_version": saved.version,
            "affected_skills": affected_skills,
            "affected_failure_patterns": affected_failures,
        }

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
        from engine.models import KnowledgeItem, RollbackAuditRecord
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
        from engine.models import KnowledgeVersion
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
            KnowledgeStatus.ACTIVE.value,
            KnowledgeStatus.VERIFIED.value,
            KnowledgeStatus.VALIDATED.value,
            KnowledgeStatus.CANDIDATE.value,
            KnowledgeStatus.UNDER_REVIEW.value,
        )
        placeholders_st = ",".join("?" for _ in active_statuses)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM knowledge_items WHERE status IN ({placeholders_st})",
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
        workspace_paths: list[str] | None = None,
        domain: str | None = None,
    ) -> list[KnowledgeItem]:
        """Retrieve relevant knowledge prioritizing VERIFIED items and optional workspace/domain isolation.

        Args:
            keywords: Space-separated search terms.
            category: Optional KnowledgeCategory filter.
            include_unverified: Whether RAW and UNDER_REVIEW items may be returned.
            tech_context: Optional technology/version token to boost matching entries.
            limit: Maximum number of records to return.
            increment_usage: Whether to increment usage_count on returned items.
            workspace_paths: Optional active workspace paths for hard two-tier scope isolation.
            domain: Optional active domain name for hard domain-tier isolation.

        Returns:
            Ranked list of matching KnowledgeItem objects.
        """
        from engine.causal_learning import is_workspace_compatible
        from engine.models import KnowledgeItem
        allowed_statuses = (
            [
                KnowledgeStatus.ACTIVE.value,
                KnowledgeStatus.VERIFIED.value,
                KnowledgeStatus.VALIDATED.value,
                KnowledgeStatus.CANDIDATE.value,
                KnowledgeStatus.NORMALIZED.value,
                KnowledgeStatus.COLLECTED.value,
                KnowledgeStatus.UNDER_REVIEW.value,
                KnowledgeStatus.RAW.value,
            ]
            if include_unverified
            else [KnowledgeStatus.ACTIVE.value, KnowledgeStatus.VERIFIED.value]
        )
        placeholders = ",".join("?" for _ in allowed_statuses)
        has_explicit_query = bool((keywords or "").strip())
        extracted_terms = _extract_search_terms(keywords)
        fts_expr = _build_fts5_or_query(keywords)
        if has_explicit_query and not fts_expr:
            return []
        all_generic_only = (
            has_explicit_query
            and bool(extracted_terms)
            and all(t in _GENERIC_META_TERMS for t in extracted_terms)
        )
        enforce_scope = workspace_paths is not None or domain is not None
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
                    if enforce_scope and not is_workspace_compatible(
                        item.environment_scope,
                        f"{item.title}\n{item.summary}\n{item.content}",
                        workspace_paths=workspace_paths,
                        active_domain=domain,
                    ):
                        continue
                    if all_generic_only:
                        header_blob = f"{item.title} {' '.join(item.tags)}".lower()
                        if not any(
                            re.search(rf"(?<![a-z0-9_]){re.escape(gt)}(?![a-z0-9_])", header_blob)
                            for gt in extracted_terms
                        ):
                            continue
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
                    if enforce_scope and not is_workspace_compatible(
                        item.environment_scope,
                        f"{item.title}\n{item.summary}\n{item.content}",
                        workspace_paths=workspace_paths,
                        active_domain=domain,
                    ):
                        continue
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

    def promote_knowledge_contrastive(
        self,
        baseline_id: str,
        challenger_item: KnowledgeItem,
        target_status: KnowledgeStatus = KnowledgeStatus.VERIFIED,
        min_margin: float = 0.03,
        conversation_id: str = "",
    ) -> dict[str, Any]:
        """Run anonymized contrastive evaluation before promoting a challenger knowledge item."""
        from engine.contrastive_evaluator import evaluate_knowledge_contrastive
        from engine.models import EvolutionBudgetEntry

        baseline = self.get_knowledge(baseline_id)
        if baseline is None:
            raise KeyError(f"Baseline knowledge item {baseline_id!r} not found.")
        if target_status not in {KnowledgeStatus.VERIFIED, KnowledgeStatus.ACTIVE}:
            raise ValueError(f"Unsupported contrastive promotion status: {target_status.value}")

        eval_result = evaluate_knowledge_contrastive(
            baseline=baseline,
            challenger=challenger_item,
            min_margin=min_margin,
        )
        self.record_contrastive_evaluation(eval_result)

        promoted_item: KnowledgeItem | None = None
        if eval_result.promote_challenger:
            candidate_copy = challenger_item.model_copy(
                update={
                    "status": target_status,
                    "last_verified_at": utc_now_iso(),
                    "verification_evidence": (
                        f"{challenger_item.verification_evidence}; contrastive={eval_result.evaluation_id}"
                    ).strip("; "),
                }
            )
            promoted_item = self.upsert_knowledge(
                candidate_copy,
                change_description=f"Promoted via anonymized contrastive evaluation {eval_result.evaluation_id}",
                reason=eval_result.why,
            )
            if baseline_id != challenger_item.item_id and baseline.status not in {
                KnowledgeStatus.SUPERSEDED,
                KnowledgeStatus.REVOKED,
                KnowledgeStatus.DEPRECATED,
            }:
                baseline.status = KnowledgeStatus.SUPERSEDED
                self.upsert_knowledge(
                    baseline,
                    change_description=f"Superseded by {challenger_item.item_id}",
                    reason=eval_result.why,
                )

        self.record_evolution_budget(
            EvolutionBudgetEntry(
                budget_id=f"eb-{uuid.uuid4().hex[:10]}",
                conversation_id=conversation_id,
                operation_kind="knowledge_promotion",
                scope=eval_result.scope,
                rollouts=0,
                improvement_stages=1,
                retries=0,
                llm_calls=0,
                items_evaluated=2,
                items_promoted=1 if eval_result.promote_challenger else 0,
                items_rejected=0 if eval_result.promote_challenger else 1,
                notes=eval_result.why[:240],
            )
        )
        return {
            "promoted": eval_result.promote_challenger,
            "evaluation": eval_result.model_dump(),
            "promoted_item": promoted_item.model_dump() if promoted_item is not None else None,
        }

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
        from engine.models import KnowledgeItem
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
                    and item.status in {KnowledgeStatus.VERIFIED, KnowledgeStatus.ACTIVE}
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
        from engine.causal_learning import sanitize_instruction_text
        item = self.get_knowledge(item_id)
        if item is None:
            raise KeyError(f"Knowledge item {item_id!r} not found.")
        if item.status.value in _RETIRED_OR_BLOCKED_STATUSES:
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
        skill_file.write_text(sanitize_instruction_text(content), encoding="utf-8")
        logger.info("Generated draft skill at %s from item %s", skill_file, item.item_id)
        return skill_file

    def run_maintenance(self) -> MaintenanceReport:
        """Audit the knowledge store for duplicates, stale entries, and broken links."""
        from engine.models import MaintenanceReport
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

    def get_learning_effectiveness_report(self) -> LearningEffectivenessReport:
        """Compute Section 3.9 Causal Learning quality, false-positive, and reuse metrics."""
        from engine.models import LearningEffectivenessReport
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM knowledge_items").fetchall()
            f_rows = conn.execute(
                "SELECT occurrence_count, certainty, resolution FROM failure_patterns"
            ).fetchall()

        items = [self._row_to_knowledge(r) for r in rows]
        total = len(items)
        if total == 0:
            return LearningEffectivenessReport()

        active = sum(1 for i in items if i.status == KnowledgeStatus.ACTIVE)
        verified = sum(1 for i in items if i.status == KnowledgeStatus.VERIFIED)
        cand_val = sum(
            1
            for i in items
            if i.status
            in {
                KnowledgeStatus.CANDIDATE,
                KnowledgeStatus.VALIDATED,
                KnowledgeStatus.NORMALIZED,
                KnowledgeStatus.COLLECTED,
                KnowledgeStatus.UNDER_REVIEW,
                KnowledgeStatus.RAW,
            }
        )
        quar_rej = sum(
            1
            for i in items
            if i.status
            in {KnowledgeStatus.QUARANTINED, KnowledgeStatus.REJECTED, KnowledgeStatus.INVALID}
        )
        revoked = sum(1 for i in items if i.status == KnowledgeStatus.REVOKED)
        stale = sum(
            1 for i in items if i.status in {KnowledgeStatus.STALE, KnowledgeStatus.DEPRECATED}
        )
        conflicted = sum(1 for i in items if i.status == KnowledgeStatus.CONFLICTED)
        superseded = sum(1 for i in items if i.status == KnowledgeStatus.SUPERSEDED)

        helpful_total = sum(i.helpful_count for i in items)
        ineff_total = sum(i.ineffective_count for i in items)
        outcomes_total = helpful_total + ineff_total
        rec_success_rate = (
            round(helpful_total / outcomes_total, 4) if outcomes_total > 0 else None
        )

        auto_captured = [i for i in items if i.source == "transcript_analyzer"]
        auto_bad = sum(
            1
            for i in auto_captured
            if i.status
            in {
                KnowledgeStatus.QUARANTINED,
                KnowledgeStatus.REJECTED,
                KnowledgeStatus.REVOKED,
                KnowledgeStatus.INVALID,
                KnowledgeStatus.CONFLICTED,
            }
        )
        fp_rate = round(auto_bad / len(auto_captured), 4) if auto_captured else 0.0

        trusted_pool = [i for i in items if i.status in {KnowledgeStatus.ACTIVE, KnowledgeStatus.VERIFIED}]
        reused_trusted = sum(1 for i in trusted_pool if i.usage_count > 0)
        reuse_rate = round(reused_trusted / len(trusted_pool), 4) if trusted_pool else 0.0

        by_hash: dict[str, int] = {}
        for i in items:
            if i.status.value not in _RETIRED_OR_BLOCKED_STATUSES:
                by_hash[i.content_hash] = by_hash.get(i.content_hash, 0) + 1
        dup_extra = sum(cnt - 1 for cnt in by_hash.values() if cnt > 1) + superseded
        dup_rate = round(dup_extra / total, 4)

        avg_ctx_bytes = (
            int(
                round(
                    sum(len(f"{i.title}: {i.summary}".encode("utf-8")) for i in trusted_pool[:3])
                )
            )
            if trusted_pool
            else 0
        )

        repeated_after_learn = sum(
            1
            for fr in f_rows
            if int(fr["occurrence_count"] or 1) > 1
            and str(fr["certainty"] or "") == CauseCertainty.CONFIRMED.value
            and str(fr["resolution"] or "").strip()
        )
        recovery_rules = [
            i
            for i in trusted_pool
            if i.artifact_kind == ArtifactKind.RECOVERY_RULE or "causal_recovery" in i.tags
        ]
        test_backed = sum(
            1
            for i in recovery_rules
            if "test" in i.verification_evidence.lower() or i.verification_score >= 0.80
        )
        test_ratio = round(test_backed / len(recovery_rules), 4) if recovery_rules else 0.0

        return LearningEffectivenessReport(
            total_knowledge_items=total,
            active_items=active,
            verified_items=verified,
            candidate_or_validated_items=cand_val,
            quarantined_or_rejected_items=quar_rej,
            revoked_items=revoked,
            stale_items=stale,
            conflicted_items=conflicted,
            recovery_success_rate=rec_success_rate,
            false_positive_learning_rate=fp_rate,
            knowledge_reuse_rate=reuse_rate,
            knowledge_rejection_rate=round((quar_rej + revoked) / total, 4),
            stale_knowledge_rate=round(stale / total, 4),
            duplicate_knowledge_rate=dup_rate,
            context_token_overhead_avg_bytes=avg_ctx_bytes,
            misapplied_recovery_count=ineff_total,
            repeated_error_after_learning_count=repeated_after_learn,
            test_verified_recovery_ratio=test_ratio,
        )
