"""Internal EvolutionStore domain mixin (lazy-loaded historical one-off migrations)."""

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


def migrate_legacy_knowledge_v3(
    self,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Audit and non-destructively migrate pre-v3 knowledge, failure patterns, and draft skills.

    Classifies every stored KnowledgeItem without deleting rows:
    - Truncated recovery commands -> QUARANTINED
    - False post-hoc causal pairs -> QUARANTINED
    - Ephemeral scratch/session observations -> CANDIDATE (OBSERVATION)
    - Single-session unverified notes -> CANDIDATE (OBSERVATION)
    - Duplicate normalized causal pairs -> SUPERSEDED
    - Contradictory recovery pairs -> CONFLICTED
    - Stale file-bound items -> STALE
    - Valid evidenced items -> sanitized UUIDs/PII, dynamic multi-axis confidence, VERIFIED/ACTIVE

    Args:
        dry_run: When True, returns classification preview without modifying SQLite.

    Returns:
        Migration report dictionary with counts and categorized item IDs.
    """
    from engine.causal_learning import compute_environment_fit, evaluate_causal_link, inspect_command_integrity, sanitize_instruction_text  # noqa: PLC0415
    with closing(self._connect()) as conn:
        rows = conn.execute("SELECT * FROM knowledge_items ORDER BY created_at ASC").fetchall()
        f_rows = conn.execute("SELECT * FROM failure_patterns").fetchall()

    counts: dict[str, int] = {
        "valid_retained": 0,
        "quarantined_truncated": 0,
        "quarantined_mispaired": 0,
        "downgraded_ephemeral_or_insufficient": 0,
        "superseded_duplicate": 0,
        "marked_stale": 0,
        "already_retired": 0,
        "uuid_or_pii_sanitized": 0,
        "failure_patterns_demoted": 0,
        "truncated_draft_skills_deprecated": 0,
    }
    details: dict[str, list[str]] = {k: [] for k in counts}

    failed_re = re.compile(r"^Failed\s+\(([^)]+)\):\s*(.+)$", re.MULTILINE)
    err_re = re.compile(r"^Observed Error:\s*(.+)$", re.MULTILINE)
    rec_re = re.compile(r"^Verified Recovery:\s*(.+)$", re.MULTILINE | re.DOTALL)
    when_re = re.compile(
        r"When\s+`([^`]+)`\s+fails\s+with\s+`([^`]+)`,\s+use\s+`([^`]*)`",
        re.DOTALL,
    )
    uuid_re = re.compile(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
        re.IGNORECASE,
    )

    seen_norm_sigs: dict[str, str] = {}
    now = datetime.now(timezone.utc)

    for row in rows:
        item = self._row_to_knowledge(row)
        if item.status.value in _RETIRED_OR_BLOCKED_STATUSES:
            counts["already_retired"] += 1
            details["already_retired"].append(item.item_id)
            continue

        raw_blob = f"{item.title}\n{item.summary}\n{item.content}"
        had_uuid_or_pii = bool(uuid_re.search(raw_blob)) or (
            sanitize_instruction_text(raw_blob) != raw_blob
        )
        if had_uuid_or_pii:
            counts["uuid_or_pii_sanitized"] += 1
            details["uuid_or_pii_sanitized"].append(item.item_id)

        if self.is_item_stale(item, now=now):
            counts["marked_stale"] += 1
            details["marked_stale"].append(item.item_id)
            if not dry_run:
                item.status = KnowledgeStatus.STALE
                self.upsert_knowledge(
                    item,
                    change_description="v3.0 migration: marked STALE",
                    reason="File hash mismatch or expired TTL during v3.0 audit",
                )
            continue

        m_fail = failed_re.search(item.content)
        m_err = err_re.search(item.content)
        m_rec = rec_re.search(item.content)
        m_when = when_re.search(item.summary)

        is_causal_entry = (
            item.item_id.startswith("know-causal-")
            or "causal_recovery" in item.tags
            or item.artifact_kind == ArtifactKind.RECOVERY_RULE
            or (m_fail is not None and m_rec is not None)
            or m_when is not None
        )

        if not is_causal_entry:
            if item.status in {KnowledgeStatus.RAW, KnowledgeStatus.UNDER_REVIEW, KnowledgeStatus.CANDIDATE} or item.item_id.startswith("know-session-"):
                counts["downgraded_ephemeral_or_insufficient"] += 1
                details["downgraded_ephemeral_or_insufficient"].append(item.item_id)
                if not dry_run:
                    item.artifact_kind = ArtifactKind.OBSERVATION
                    item.status = KnowledgeStatus.CANDIDATE
                    item.verification_score = min(item.verification_score, 0.35)
                    self.upsert_knowledge(
                        item,
                        change_description="v3.0 migration: normalized single-session workflow note to CANDIDATE",
                        reason="Single-session observation lacks independent causal proof",
                    )
            else:
                counts["valid_retained"] += 1
                details["valid_retained"].append(item.item_id)
                if not dry_run and had_uuid_or_pii:
                    self.upsert_knowledge(
                        item,
                        change_description="v3.0 migration: sanitized metadata/UUIDs",
                        reason="Strip raw session identifiers from display fields",
                    )
            continue

        tool_name = (
            m_fail.group(1).strip()
            if m_fail
            else next(
                (
                    t
                    for t in item.tags
                    if t in {"run_command", "read_file", "write_file", "edit_file", "invoke_subagent"}
                ),
                "run_command",
            )
        )
        failed_act = (
            m_fail.group(2).strip()
            if m_fail
            else (m_when.group(1).strip() if m_when else "")
        )
        err_symp = (
            m_err.group(1).strip()
            if m_err
            else (m_when.group(2).strip() if m_when else item.title)
        )
        full_rec = m_rec.group(1).strip() if m_rec else ""
        sum_rec = m_when.group(3).strip() if m_when else ""
        candidate_rec = full_rec or sum_rec

        # Check truncation on BOTH content recovery and summary recovery
        rec_integrity = inspect_command_integrity(candidate_rec)
        sum_integrity = inspect_command_integrity(sum_rec) if sum_rec else rec_integrity
        summary_sliced_content = bool(
            full_rec and sum_rec and full_rec != sum_rec and len(sum_rec) >= 105
        )
        legacy_200_slice = bool(
            item.source == "transcript_analyzer"
            and len(full_rec) in {199, 200}
            and re.search(r"[A-Za-z0-9_\\/-]$", full_rec)
        )

        # If full_rec in content is itself truncated (>=199 legacy slice or integrity failure), quarantine!
        if legacy_200_slice or not rec_integrity.is_complete or (not full_rec and not sum_integrity.is_complete):
            counts["quarantined_truncated"] += 1
            details["quarantined_truncated"].append(item.item_id)
            if not dry_run:
                item.artifact_kind = ArtifactKind.RECOVERY_RULE
                item.status = KnowledgeStatus.QUARANTINED
                reasons_list = list(rec_integrity.reasons or sum_integrity.reasons)
                if legacy_200_slice and "legacy_200_char_slice" not in reasons_list:
                    reasons_list.append("legacy_200_char_slice")
                reasons_str = ",".join(reasons_list)
                item.known_limitations = f"Quarantined in v3.0 audit (truncated command: {reasons_str})"
                self.upsert_knowledge(
                    item,
                    change_description="v3.0 migration: QUARANTINED truncated recovery rule",
                    reason=f"Incomplete or truncated recovery instruction ({reasons_str})",
                )
            continue

        # Evaluate genuine causal evidence using v3.0 engine
        has_tests = "automated tests passing" in item.verification_evidence.lower()
        assessment = evaluate_causal_link(
            tool_name=tool_name,
            failed_action=failed_act,
            error_symptom=err_symp,
            recovery_tool_name=tool_name,
            recovery_action=candidate_rec,
            step_distance=1,
            intervening_user_input=False,
            tests_executed=has_tests,
            environment_info=item.environment_scope or "windows",
        )

        if not assessment.is_causal:
            if assessment.target_status == KnowledgeStatus.CANDIDATE and "ephemeral_session_scratch" in assessment.rejection_reason:
                counts["downgraded_ephemeral_or_insufficient"] += 1
                details["downgraded_ephemeral_or_insufficient"].append(item.item_id)
                if not dry_run:
                    item.artifact_kind = ArtifactKind.OBSERVATION
                    item.failure_category = assessment.failure_category.value
                    item.status = KnowledgeStatus.CANDIDATE
                    item.confidence = assessment.pattern_confidence
                    item.verification_score = assessment.verification_score
                    self.upsert_knowledge(
                        item,
                        change_description="v3.0 migration: downgraded ephemeral scratch recovery to CANDIDATE",
                        reason=assessment.rejection_reason,
                    )
            else:
                counts["quarantined_mispaired"] += 1
                details["quarantined_mispaired"].append(item.item_id)
                if not dry_run:
                    item.artifact_kind = ArtifactKind.OBSERVATION
                    item.failure_category = assessment.failure_category.value
                    item.status = KnowledgeStatus.QUARANTINED
                    item.confidence = min(item.confidence, 0.35)
                    item.verification_score = 0.15
                    item.known_limitations = f"Quarantined in v3.0 audit ({assessment.rejection_reason})"
                    self.upsert_knowledge(
                        item,
                        change_description="v3.0 migration: QUARANTINED false post-hoc causal pair",
                        reason=assessment.rejection_reason,
                    )
            continue

        # Deduplicate normalized causal signatures
        from engine.transcript_analyzer import normalize_causal_pattern  # noqa: PLC0415

        norm_sig = (
            f"{tool_name}::{normalize_causal_pattern(failed_act)[:120]}::"
            f"{normalize_causal_pattern(err_symp)[:120]}"
        )
        norm_fix = normalize_causal_pattern(candidate_rec)[:160]
        dedup_key = f"{norm_sig}::{norm_fix}"
        if dedup_key in seen_norm_sigs:
            canonical_id = seen_norm_sigs[dedup_key]
            counts["superseded_duplicate"] += 1
            details["superseded_duplicate"].append(item.item_id)
            if not dry_run:
                item.status = KnowledgeStatus.SUPERSEDED
                item.related_item_ids = sorted(set([*item.related_item_ids, canonical_id]))
                self.upsert_knowledge(
                    item,
                    change_description=f"v3.0 migration: SUPERSEDED duplicate of {canonical_id}",
                    reason="Normalized causal signature matches existing verified rule",
                )
            continue

        seen_norm_sigs[dedup_key] = item.item_id
        counts["valid_retained"] += 1
        details["valid_retained"].append(item.item_id)
        if not dry_run:
            item.artifact_kind = ArtifactKind.RECOVERY_RULE
            item.failure_category = assessment.failure_category.value
            item.causal_signature = norm_sig
            item.confidence = assessment.pattern_confidence
            item.verification_score = assessment.verification_score
            item.environment_fit = compute_environment_fit(item.tech_context)
            # If summary had sliced [:110] off an untruncated content recovery (<198 chars), restore exact recorded full_rec without guessing
            if summary_sliced_content and full_rec and len(full_rec) < 198:
                item.summary = (
                    f"When `{failed_act}` fails with `{err_symp}`, use `{full_rec}`."
                )
            if item.helpful_count > 0 and item.ineffective_count == 0:
                item.status = KnowledgeStatus.ACTIVE
            else:
                item.status = assessment.target_status
            self.upsert_knowledge(
                item,
                change_description="v3.0 migration: validated causal recovery rule",
                reason="; ".join(assessment.evidence_reasons),
            )

    # Audit failure_patterns for generic non-diagnostic symptoms (e.g. `Command exited with code 1 -> uvicorn`)
    generic_exit_re = re.compile(r"^(?:Command exited with code \d+\.?|Exit \d+:\s*)$", re.IGNORECASE)
    demoted_fids: list[str] = []
    for f_row in f_rows:
        fid = str(f_row["failure_id"])
        symp = str(f_row["symptoms"] or "").strip()
        res = str(f_row["resolution"] or "").strip()
        cert = str(f_row["certainty"] or "")
        res_cmd = re.sub(r"^Use\s+[A-Za-z0-9_]+:\s*", "", res).strip()
        bad_res = bool(res_cmd) and not inspect_command_integrity(res_cmd).is_complete
        derived_kid = next(
            (kid for kid in [*details["quarantined_truncated"], *details["quarantined_mispaired"]] if fid == f"fail-{kid[-8:]}"),
            None,
        )
        if cert != CauseCertainty.UNVERIFIED.value and (
            generic_exit_re.match(symp) or bad_res or derived_kid is not None
        ):
            demoted_fids.append(fid)

    counts["failure_patterns_demoted"] = len(demoted_fids)
    details["failure_patterns_demoted"] = demoted_fids
    if not dry_run and demoted_fids:
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "UPDATE failure_patterns SET certainty = ?, resolution = '' WHERE failure_id = ?",
                [(CauseCertainty.UNVERIFIED.value, fid) for fid in demoted_fids],
            )

    # Audit draft skills in skill_registry for truncated procedure steps (`use Ge`, `use $b`, `use py`)
    for spec in self.list_skill_specs():
        if spec.status in {SkillLifecycleStatus.DEPRECATED, SkillLifecycleStatus.ROLLED_BACK}:
            continue
        has_trunc_step = False
        for step_txt in spec.procedure:
            m_u = re.search(r"\buse\s+`?([^`]+?)`?\.?\s*$", step_txt)
            if m_u and not inspect_command_integrity(m_u.group(1)).is_complete:
                has_trunc_step = True
                break
        if has_trunc_step:
            counts["truncated_draft_skills_deprecated"] += 1
            details["truncated_draft_skills_deprecated"].append(spec.skill_id)
            if not dry_run:
                spec.status = SkillLifecycleStatus.DEPRECATED
                spec.changelog = [
                    *spec.changelog,
                    "v3.0 migration: Deprecated draft skill containing truncated recovery commands",
                ]
                updated_sk = self.save_skill_spec(
                    spec,
                    change_reason="v3.0 audit quarantined truncated procedure commands",
                )
                if updated_sk.skill_path and Path(updated_sk.skill_path).exists():
                    from engine.skill_factory import render_skill_markdown  # noqa: PLC0415

                    Path(updated_sk.skill_path).write_text(
                        render_skill_markdown(updated_sk),
                        encoding="utf-8",
                    )

    conflicts_marked: list[tuple[str, str]] = []
    if not dry_run:
        conflicts_marked = self.detect_and_mark_conflicts()

    return {
        "dry_run": dry_run,
        "total_inspected": len(rows),
        "counts": counts,
        "conflicts_marked": conflicts_marked,
        "sample_ids": {k: v[:10] for k, v in details.items() if v},
    }


def optimize_knowledge_and_failures_v3_1(
    self,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generalize multi-repo environment rules, lock workspace scopes, and deduplicate failures.

    Non-destructively upgrades active/verified items and confirmed failure patterns:
    1. Consolidates >=2 repo-hardcoded Windows `rg` missing-binary rules into one clean
       OS-level `KNOWLEDGE` rule (`know-env-win-powershell-no-rg`) and marks clones `SUPERSEDED`.
    2. Locks repo-specific items and failure patterns to `repo:<slug>` so they never leak
       into workspaceless chats or unrelated projects.
    3. Deduplicates near-identical `confirmed`/`probable` failure patterns and replaces
       repo-hardcoded `rg` failure hints with a clean workspace-agnostic resolution.
    """
    from engine.models import FailurePattern, KnowledgeItem  # noqa: PLC0415
    from engine.causal_learning import infer_workspace_scope, sanitize_instruction_text  # noqa: PLC0415
    with closing(self._connect()) as conn:
        k_rows = conn.execute(
            "SELECT * FROM knowledge_items WHERE status IN (?, ?, ?)",
            (
                KnowledgeStatus.ACTIVE.value,
                KnowledgeStatus.VERIFIED.value,
                KnowledgeStatus.VALIDATED.value,
            ),
        ).fetchall()
        f_rows = conn.execute(
            "SELECT * FROM failure_patterns WHERE certainty != ? ORDER BY occurrence_count DESC, created_at ASC",
            (CauseCertainty.UNVERIFIED.value,),
        ).fetchall()

    rg_re = re.compile(r"the term ['\"]?rg['\"]? is not recognized", re.IGNORECASE)
    rel_project_test_re = re.compile(
        r"\btests[\\/](?:quality|runtime|stage_a|e2e|unit|integration)[\\/]",
        re.IGNORECASE,
    )

    items = [self._row_to_knowledge(r) for r in k_rows]
    rg_clones = [
        it
        for it in items
        if it.item_id != "know-env-win-powershell-no-rg"
        and rg_re.search(f"{it.title} {it.summary} {it.content}")
    ]

    generalized_created = False
    superseded_ids: list[str] = []
    scoped_item_ids: list[str] = []

    if len(rg_clones) >= 2:
        generalized_created = True
        superseded_ids = [it.item_id for it in rg_clones]
        if not dry_run:
            total_uses = sum(it.usage_count for it in rg_clones)
            canonical_rg = KnowledgeItem(
                item_id="know-env-win-powershell-no-rg",
                title="Windows PowerShell missing ripgrep (rg) binary",
                category=KnowledgeCategory.TECHNICAL,
                artifact_kind=ArtifactKind.KNOWLEDGE,
                failure_category=FailureCategory.MISSING_DEPENDENCY.value,
                causal_signature="run_command::rg::command_not_found_windows",
                status=KnowledgeStatus.VERIFIED,
                summary=(
                    "On Windows PowerShell where `rg` is not installed, use "
                    "`Get-ChildItem -Recurse -File | Select-String -Pattern \"<regex>\"` "
                    "or built-in search tools instead of `rg`."
                ),
                content=(
                    f"Generalized from {len(rg_clones)} verified Windows PowerShell sessions "
                    "where `rg` failed with CommandNotFoundException across multiple workspaces."
                ),
                source="causal_generalizer_v3_1",
                tech_context=["windows", "powershell", "run_command", "ripgrep"],
                tags=["windows", "powershell", "rg", "environment_rule"],
                confidence=0.91,
                verification_score=0.90,
                environment_fit=1.0,
                environment_scope="windows",
                certainty=CauseCertainty.CONFIRMED,
                verification_evidence=(
                    f"Corroborated across {len(rg_clones)} independent sessions: "
                    + ",".join(superseded_ids[:6])
                ),
                related_item_ids=superseded_ids,
                usage_count=total_uses,
                last_verified_at=utc_now_iso(),
            )
            self.upsert_knowledge(
                canonical_rg,
                change_description="v3.1 generalization: synthesized multi-repo Windows rg rule",
                reason="Consolidated repo-hardcoded rg recovery rules into canonical OS knowledge",
            )
            for clone in rg_clones:
                clone.status = KnowledgeStatus.SUPERSEDED
                clone.related_item_ids = sorted(
                    set([*clone.related_item_ids, "know-env-win-powershell-no-rg"])
                )
                self.upsert_knowledge(
                    clone,
                    change_description="v3.1 generalization: superseded by know-env-win-powershell-no-rg",
                    reason="Generalized repeated OS binary rule",
                )

    for it in items:
        if it.item_id in superseded_ids or it.item_id == "know-env-win-powershell-no-rg":
            continue
        blob = f"{it.title} {it.summary} {it.content}"
        inferred_scope = infer_workspace_scope(blob)
        if not inferred_scope.startswith("repo:") and rel_project_test_re.search(blob):
            inferred_scope = "repo:project-specific-tests"
        if inferred_scope.startswith("repo:") and it.environment_scope != inferred_scope:
            scoped_item_ids.append(it.item_id)
            if not dry_run:
                it.environment_scope = inferred_scope
                self.upsert_knowledge(
                    it,
                    change_description=f"v3.1 workspace isolation: scoped to {inferred_scope}",
                    reason="Prevent repo-specific path/test rules from leaking across workspaces",
                )

    rg_failures_demoted = 0
    duplicate_failures_demoted = 0
    scoped_failures = 0
    seen_fail_keys: set[str] = set()
    rg_occurrence_sum = 0

    with closing(self._connect()) as conn, conn:
        for f_row in f_rows:
            fid = str(f_row["failure_id"])
            tech = str(f_row["technology"] or "")
            symp = str(f_row["symptoms"] or "")
            rc = str(f_row["root_cause"] or "")
            res = str(f_row["resolution"] or "")
            env = str(f_row["environment"] or "windows")
            occ = int(f_row["occurrence_count"] or 1)

            if fid != "fail-env-win-no-rg" and rg_re.search(symp):
                rg_failures_demoted += 1
                rg_occurrence_sum += occ
                if not dry_run:
                    conn.execute(
                        "UPDATE failure_patterns SET certainty = ? WHERE failure_id = ?",
                        (CauseCertainty.UNVERIFIED.value, fid),
                    )
                continue

            inferred_f_scope = infer_workspace_scope(f"{tech} {symp} {rc} {res}")
            if not inferred_f_scope.startswith("repo:"):
                tech_parts = [p.strip().lower() for p in tech.split(",") if p.strip()]
                if (
                    len(tech_parts) >= 2
                    and tech_parts[1] not in {"windows", "linux", "macos", "darwin", "global", "unknown"}
                ):
                    inferred_f_scope = f"repo:{tech_parts[1]}"
            target_env = inferred_f_scope if inferred_f_scope.startswith("repo:") else env

            clean_symp = sanitize_instruction_text(symp)
            clean_rc = sanitize_instruction_text(rc)
            clean_res = sanitize_instruction_text(res)
            tool_prefix = tech.split(",")[0].strip().lower()
            norm_symp = re.sub(r"\s+", " ", clean_symp.lower()).strip()[:60]
            f_key = f"{target_env}::{tool_prefix}::{norm_symp}"
            if f_key in seen_fail_keys:
                duplicate_failures_demoted += 1
                if not dry_run:
                    conn.execute(
                        "UPDATE failure_patterns SET certainty = ? WHERE failure_id = ?",
                        (CauseCertainty.UNVERIFIED.value, fid),
                    )
                continue
            seen_fail_keys.add(f_key)

            needs_scrub = (clean_symp != symp) or (clean_rc != rc) or (clean_res != res)
            if target_env != env or needs_scrub:
                if target_env != env:
                    scoped_failures += 1
                if not dry_run:
                    conn.execute(
                        """
                        UPDATE failure_patterns
                        SET environment = ?, symptoms = ?, root_cause = ?, resolution = ?
                        WHERE failure_id = ?
                        """,
                        (target_env, clean_symp, clean_rc, clean_res, fid),
                    )

    if rg_failures_demoted > 0 and not dry_run:
        self.save_failure_pattern(
            FailurePattern(
                failure_id="fail-env-win-no-rg",
                environment="windows",
                technology="run_command,windows",
                symptoms=(
                    "Exit 1: rg : The term 'rg' is not recognized as the name of a cmdlet, "
                    "function, script file, or operable program."
                ),
                root_cause="ripgrep (`rg`) is not installed in the Windows PowerShell PATH.",
                certainty=CauseCertainty.CONFIRMED,
                resolution=(
                    "Use PowerShell: Get-ChildItem -Recurse -File | Select-String -Pattern \"<regex>\""
                ),
                verification_method="Generalized from verified multi-session Windows recoveries",
                applicability_conditions="Windows PowerShell without ripgrep installed",
                related_items=["know-env-win-powershell-no-rg"],
                occurrence_count=max(rg_occurrence_sum, 3),
            )
        )

    return {
        "dry_run": dry_run,
        "generalized_rg_rule_created": generalized_created,
        "superseded_rg_clones": len(superseded_ids),
        "workspace_scoped_knowledge": len(scoped_item_ids),
        "rg_failure_clones_consolidated": rg_failures_demoted,
        "duplicate_failures_demoted": duplicate_failures_demoted,
        "workspace_scoped_failures": scoped_failures,
    }
