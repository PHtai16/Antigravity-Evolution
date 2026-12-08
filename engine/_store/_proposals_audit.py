"""Internal EvolutionStore domain mixin (_proposals_audit)."""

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


class _ProposalsAuditMixin:
    """Responsibility-scoped EvolutionStore methods (_proposals_audit)."""

    @staticmethod
    def _proposal_content_hash(
        proposal: ImprovementProposal,
        audit_notes: set[str] | None = None,
    ) -> str:
        """Compute canonical hash over proposal body (excluding immutable audit notes) to detect tampering."""
        ignored_notes = audit_notes or set()
        canonical_changes = [c for c in proposal.required_changes if c not in ignored_notes]
        norm = json.dumps(
            {
                "title": proposal.title,
                "proposed_improvement": proposal.proposed_improvement,
                "potential_risks": proposal.potential_risks,
                "required_changes": canonical_changes,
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
        from engine.models import ImprovementProposal  # noqa: PLC0415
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
        from engine.models import ImprovementProposal  # noqa: PLC0415
        sanitized = ImprovementProposal.model_validate(redact_data(proposal.model_dump()))
        with closing(self._connect()) as conn:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            try:
                audit_rows = conn.execute(
                    "SELECT reason FROM approval_audit WHERE proposal_id = ? AND reason != ''",
                    (sanitized.proposal_id,),
                ).fetchall()
                audit_notes = {str(r["reason"]) for r in audit_rows}
                content_hash = self._proposal_content_hash(sanitized, audit_notes=audit_notes)
                existing = conn.execute(
                    "SELECT status, approved_content_hash, approved_by, approved_at FROM improvement_proposals WHERE proposal_id = ?",
                    (sanitized.proposal_id,),
                ).fetchone()
                if existing is None:
                    # Brand-new proposals cannot bypass update_proposal_status with pre-approved status
                    sanitized.status = "proposed"
                    sanitized.approved_content_hash = ""
                    sanitized.approved_by = ""
                    sanitized.approved_at = None
                else:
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
        from engine.models import ApprovalAuditRecord  # noqa: PLC0415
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
                audit_rows = conn.execute(
                    "SELECT reason FROM approval_audit WHERE proposal_id = ? AND reason != ''",
                    (proposal_id,),
                ).fetchall()
                audit_notes = {str(r["reason"]) for r in audit_rows}
                clean_note = redact_text(note.strip()) if note.strip() else ""
                if clean_note:
                    audit_notes.add(clean_note)
                current_hash = self._proposal_content_hash(prop, audit_notes=audit_notes)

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
                if clean_note:
                    prop.required_changes = [*prop.required_changes, clean_note]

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
        from engine.models import ApprovalAuditRecord  # noqa: PLC0415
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

    def _record_rollback_audit(self, record: RollbackAuditRecord) -> RollbackAuditRecord:
        """Persist an immutable RollbackAuditRecord."""
        from engine.models import RollbackAuditRecord  # noqa: PLC0415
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
        from engine.models import RollbackAuditRecord  # noqa: PLC0415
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
