"""Autonomous workflow optimization and recurring task skill crystallization (zero AI calls)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any
import uuid

from engine._models._primitives import (
    ArtifactKind,
    CauseCertainty,
    KnowledgeCategory,
    KnowledgeStatus,
    SkillLifecycleStatus,
    utc_now_iso,
)
from engine._store._helpers import (
    _GENERIC_META_TERMS,
    _RETIRED_OR_BLOCKED_STATUSES,
    _extract_search_terms,
    _sanitize_slug,
)
from engine.causal_learning import infer_workspace_scope, sanitize_instruction_text
from engine.contrastive_evaluator import evaluate_workflow_contrastive
from engine.routing import classify_domain
from engine.skill_factory import (
    build_default_skill_spec,
    create_skill_draft,
    detect_skill_gap,
)
from engine.store import EvolutionStore

_EPHEMERAL_INTENT_TOKENS: frozenset[str] = frozenset(
    {
        "session",
        "user",
        "conv",
        "tmp",
        "temp",
        "scratch",
        "please",
        "implement",
        "create",
        "build",
        "make",
        "write",
    }
)
_METRICS_LINE_RE = re.compile(r"Metrics:\s*steps=(\d+),\s*retries=(\d+)", re.IGNORECASE)
_SESSIONS_LINE_RE = re.compile(r"Sessions:\s*([A-Za-z0-9_,.:-]+)", re.IGNORECASE)
_PROCEDURE_BLOCK_RE = re.compile(r"Procedure:\n([\s\S]+?)(?:\nOptimizationHistory:|\Z)")


def compute_workflow_intent_signature(
    objective: str,
    domain: str = "",
) -> tuple[str, list[str]]:
    """Derive a stable normalized intent signature and keyword list from a task objective."""
    clean_obj = sanitize_instruction_text((objective or "").strip())
    if not clean_obj:
        return ("", [])
    resolved_domain = (domain or classify_domain(clean_obj) or "general").strip().lower()
    raw_terms = _extract_search_terms(clean_obj)
    specific_terms = [
        tok
        for tok in raw_terms
        if tok not in _GENERIC_META_TERMS
        and tok not in _EPHEMERAL_INTENT_TOKENS
        and not tok.startswith("session")
    ]
    chosen = specific_terms if len(specific_terms) >= 2 else [
        tok for tok in raw_terms if tok not in _EPHEMERAL_INTENT_TOKENS
    ]
    if len(chosen) < 2:
        return ("", [])
    sig_tokens = sorted(chosen[:5])
    signature = f"wf::{resolved_domain}::{'+'.join(sig_tokens)}"
    return (signature, chosen[:6])


def _parse_workflow_metadata(content: str) -> tuple[int, int, list[str], list[str]]:
    """Extract (steps, retries, session_tokens, procedure_lines) from stored workflow content."""
    steps = 9999
    retries = 9999
    sessions: list[str] = []
    proc_lines: list[str] = []

    m_met = _METRICS_LINE_RE.search(content or "")
    if m_met:
        steps = int(m_met.group(1))
        retries = int(m_met.group(2))

    m_sess = _SESSIONS_LINE_RE.search(content or "")
    if m_sess:
        sessions = [s.strip() for s in m_sess.group(1).split(",") if s.strip()]

    m_proc = _PROCEDURE_BLOCK_RE.search(content or "")
    if m_proc:
        for line in m_proc.group(1).splitlines():
            cleaned = re.sub(r"^\d+\.\s*", "", line.strip()).strip()
            if cleaned:
                proc_lines.append(cleaned)

    return (steps, retries, sessions, proc_lines)


def _session_fingerprint(conversation_id: str) -> str:
    """Hash a raw conversationId into a short non-PII 10-char corroboration token."""
    raw = (conversation_id or "default").strip()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def _build_workflow_procedure(
    domain: str,
    intent_terms: list[str],
    tools_used: list[str],
    subagents_used: list[str],
    edited_code_files: list[str],
    error_count: int,
    conflict_count: int,
) -> list[str]:
    """Build complete, untruncated step-by-step execution instructions for a verified workflow."""
    basenames = sorted({Path(p).name for p in edited_code_files if p and Path(p).name})[:4]
    scope_target = ", ".join(basenames) if basenames else f"{domain} modules ({', '.join(intent_terms[:3])})"
    ordered_tools = list(dict.fromkeys(t for t in tools_used if t))[:5]
    ordered_subs = list(dict.fromkeys(s for s in subagents_used if s))[:4]

    steps: list[str] = [
        f"Inspect target scope ({scope_target}) read-only and confirm acceptance criteria before editing."
    ]

    if ordered_subs:
        sub_list = ", ".join(ordered_subs)
        steps.append(
            f"Delegate independent workstreams via active subagents ({sub_list}) with disjoint file ownership or shared workspace isolation."
        )
    else:
        tool_list = ", ".join(ordered_tools) if ordered_tools else "edit_file, run_command"
        steps.append(
            f"Apply focused modular changes across {scope_target} using {tool_list} with explicit type contracts."
        )

    if conflict_count > 0:
        steps.append(
            "Avoid concurrent write-lease contention by assigning disjoint file paths per subagent or passing Workspace share mode."
        )
    elif error_count > 0:
        steps.append(
            "Validate command syntax and file path existence upfront to eliminate intermediate tool retries."
        )

    steps.append(
        "Execute automated unit and regression tests locally and confirm zero failures before reporting completion."
    )
    return steps


def evolve_completed_workflow(
    store: EvolutionStore,
    conversation_id: str,
    objective: str,
    step_count: int,
    error_count: int,
    tests_executed: bool,
    final_step_error: bool,
    tools_used: list[str],
    subagents_used: list[str],
    edited_code_files: list[str],
    workspace_paths: list[str] | None = None,
    is_child_subagent: bool = False,
    extra_skill_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Capture, optimize, and crystallize verified multi-step workflows across sessions."""
    from engine.models import EvolutionBudgetEntry, ImprovementProposal, KnowledgeItem

    if final_step_error or not tests_executed or is_child_subagent:
        return {"action": "skipped_unverified_or_child", "item_id": None, "skill_id": None}

    if step_count < 3 or not (edited_code_files or subagents_used):
        return {"action": "skipped_trivial_turn", "item_id": None, "skill_id": None}

    clean_obj = sanitize_instruction_text((objective or "").strip())
    domain = classify_domain(clean_obj)
    wf_sig, intent_terms = compute_workflow_intent_signature(clean_obj, domain=domain)
    if not wf_sig:
        return {"action": "skipped_low_signal_objective", "item_id": None, "skill_id": None}

    sig_hash = hashlib.sha256(wf_sig.encode("utf-8")).hexdigest()[:10]
    item_id = f"know-wf-{sig_hash}"
    sess_tok = _session_fingerprint(conversation_id)
    conflicts = store.list_resource_conflicts(parent_conversation_id=conversation_id)
    conflict_count = len(conflicts)

    wf_scope = infer_workspace_scope(
        f"{clean_obj} {' '.join(edited_code_files[:4])}",
        workspace_paths=workspace_paths,
    )
    procedure_steps = _build_workflow_procedure(
        domain=domain,
        intent_terms=intent_terms,
        tools_used=tools_used,
        subagents_used=subagents_used,
        edited_code_files=edited_code_files,
        error_count=error_count,
        conflict_count=conflict_count,
    )

    existing = store.get_knowledge(item_id)
    now_iso = utc_now_iso()
    topic_label = " ".join(intent_terms[:4])
    title = sanitize_instruction_text(f"Verified {domain} workflow: {topic_label}")[:195]

    if existing is None:
        summary = sanitize_instruction_text(
            f"Proven {step_count}-step {domain} plan for {topic_label} "
            f"(retries={error_count}): " + " -> ".join(procedure_steps)
        )[:460]
        numbered_proc = "\n".join(f"{i}. {s}" for i, s in enumerate(procedure_steps, start=1))
        content = sanitize_instruction_text(
            f"Signature: {wf_sig}\n"
            f"Metrics: steps={step_count}, retries={error_count}\n"
            f"Sessions: {sess_tok}\n"
            f"Procedure:\n{numbered_proc}"
        )
        new_item = KnowledgeItem(
            item_id=item_id,
            title=title,
            category=KnowledgeCategory.WORKFLOW,
            artifact_kind=ArtifactKind.KNOWLEDGE,
            causal_signature=wf_sig,
            source_session_id=sess_tok,
            status=KnowledgeStatus.VERIFIED,
            summary=summary,
            content=content,
            source="workflow_evolver",
            tech_context=sorted({domain, *tools_used[:4]}),
            tags=sorted({"workflow_playbook", domain, *intent_terms[:4]}),
            confidence=0.82,
            verification_score=0.80,
            environment_fit=1.0,
            environment_scope=wf_scope,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence=f"Verified workflow completed with passing tests (steps={step_count}, retries={error_count})",
            last_verified_at=now_iso,
        )
        store.upsert_knowledge(
            new_item,
            change_description="Captured initial VERIFIED multi-step workflow playbook",
            reason="Multi-step task succeeded with passing automated tests",
        )
        store.record_evolution_budget(
            EvolutionBudgetEntry(
                budget_id=f"eb-wf-{uuid.uuid4().hex[:10]}",
                conversation_id=conversation_id,
                operation_kind="workflow_evolution",
                scope=wf_scope,
                rollouts=1,
                improvement_stages=1,
                retries=error_count,
                llm_calls=0,
                items_evaluated=1,
                items_promoted=1,
                items_rejected=0,
                notes=f"Initial VERIFIED workflow {item_id}",
            )
        )
        return {
            "action": "created_workflow",
            "item_id": item_id,
            "skill_id": None,
            "optimized": False,
            "sessions_count": 1,
        }

    if existing.status.value in _RETIRED_OR_BLOCKED_STATUSES:
        return {
            "action": "skipped_retired_workflow",
            "item_id": item_id,
            "skill_id": None,
            "optimized": False,
            "sessions_count": 0,
        }

    prev_steps, prev_retries, prev_sessions, prev_proc = _parse_workflow_metadata(existing.content)
    all_sessions = list(dict.fromkeys([*prev_sessions, sess_tok]))
    is_new_session = sess_tok not in prev_sessions
    numbered_cand = "\n".join(f"{i}. {s}" for i, s in enumerate(procedure_steps, start=1))
    cand_summary = sanitize_instruction_text(
        f"Candidate {step_count}-step {domain} plan for {topic_label}: " + " -> ".join(procedure_steps)
    )[:460]
    cand_content = sanitize_instruction_text(
        f"Signature: {wf_sig}\n"
        f"Metrics: steps={step_count}, retries={error_count}\n"
        f"Procedure:\n{numbered_cand}"
    )
    eval_result = evaluate_workflow_contrastive(
        target_id=item_id,
        scope=wf_scope,
        prev_steps=prev_steps,
        prev_retries=prev_retries,
        prev_summary=existing.summary,
        prev_content=existing.content,
        new_steps=step_count,
        new_retries=error_count,
        new_summary=cand_summary,
        new_content=cand_content,
        tests_passed=tests_executed,
    )
    store.record_contrastive_evaluation(eval_result)
    metric_improved = (error_count, step_count) < (prev_retries, prev_steps)
    optimized = bool(eval_result.promote_challenger and metric_improved)

    best_steps = step_count if optimized else prev_steps
    best_retries = error_count if optimized else prev_retries
    best_proc = procedure_steps if (optimized or not prev_proc) else prev_proc

    opt_note = (
        f"Optimized from {prev_steps} steps/{prev_retries} retries to {step_count} steps/{error_count} retries"
        if optimized
        else f"Corroborated across {len(all_sessions)} verified sessions (best={best_steps} steps/{best_retries} retries)"
    )

    target_status = (
        KnowledgeStatus.ACTIVE if len(all_sessions) >= 2 else existing.status
    )
    target_conf = min(
        0.96,
        round(max(existing.confidence, 0.88 if len(all_sessions) >= 2 else 0.82) + (0.03 if optimized else 0.01), 4),
    )
    target_verif = min(0.96, round(max(existing.verification_score, 0.88), 4))

    updated_summary = sanitize_instruction_text(
        f"Optimized {best_steps}-step {domain} plan for {topic_label} "
        f"({opt_note}): " + " -> ".join(best_proc)
    )[:460]
    numbered_best = "\n".join(f"{i}. {s}" for i, s in enumerate(best_proc, start=1))
    updated_content = sanitize_instruction_text(
        f"Signature: {wf_sig}\n"
        f"Metrics: steps={best_steps}, retries={best_retries}\n"
        f"Sessions: {','.join(all_sessions)}\n"
        f"Procedure:\n{numbered_best}\n"
        f"OptimizationHistory: {opt_note}"
    )

    if optimized or is_new_session or target_status != existing.status:
        upgraded = existing.model_copy(
            update={
                "title": title,
                "status": target_status,
                "summary": updated_summary,
                "content": updated_content,
                "confidence": target_conf,
                "verification_score": target_verif,
                "tags": sorted(set([*existing.tags, "workflow_playbook", domain, *intent_terms[:4]])),
                "verification_evidence": f"{opt_note} with passing automated tests",
                "last_verified_at": now_iso,
            }
        )
        store.upsert_knowledge(
            upgraded,
            change_description=opt_note,
            reason="Autonomous workflow evolution across verified sessions",
        )

    created_skill_id: str | None = None
    if len(all_sessions) >= 2:
        candidate_slug = _sanitize_slug(f"{domain}-{'-'.join(intent_terms[:3])}-workflow")
        already_drafted = any(
            (
                spec.source_item_id == item_id
                or _sanitize_slug(spec.name) == candidate_slug
            )
            and spec.status not in {SkillLifecycleStatus.DEPRECATED, SkillLifecycleStatus.ROLLED_BACK}
            for spec in store.list_skill_specs()
        )
        if not already_drafted:
            gap = detect_skill_gap(
                task_description=f"{domain} {' '.join(intent_terms[:4])}",
                domain=domain,
                store=store,
                occurrence_count=len(all_sessions),
                extra_skill_roots=extra_skill_roots,
            )
            if gap.gap_detected:
                purpose = (
                    f"Execute recurring {domain} workflow for {topic_label} distilled from "
                    f"{len(all_sessions)} test-verified sessions ({best_steps} steps, {best_retries} retries)."
                )
                test_cases = [
                    f"Verify {domain} workflow completes all target edits for {topic_label} with zero unhandled errors.",
                    "Verify automated test suite exits with code 0 before completion.",
                ]
                spec = build_default_skill_spec(
                    name=candidate_slug,
                    purpose=purpose,
                    domain=domain,
                    procedure=best_proc,
                    test_cases=test_cases,
                    source_item_id=item_id,
                )
                spec.triggers = [
                    f"When executing recurring {domain} tasks involving {topic_label}",
                    f"When decomposing a user prompt matching {', '.join(intent_terms[:3])} into a verified plan",
                ]
                try:
                    saved_skill = create_skill_draft(store, spec)
                    created_skill_id = saved_skill.skill_id
                    proposal = ImprovementProposal(
                        proposal_id=f"prop-{saved_skill.skill_id}",
                        title=f"Review recurring workflow skill draft '{saved_skill.name}' ({len(all_sessions)} sessions)",
                        current_behavior=(
                            f"Recurring {domain} workflow ({topic_label}) succeeded across "
                            f"{len(all_sessions)} independent sessions without a dedicated skill."
                        ),
                        observed_limitation="Repeated multi-step planning from scratch on recurring tasks.",
                        proposed_improvement=(
                            f"Approve and promote crystallized workflow skill '{saved_skill.name}' "
                            f"({saved_skill.skill_id}) in the Evolution Side Pane."
                        ),
                        expected_benefit=(
                            f"Immediate reuse of the optimized {best_steps}-step verified playbook on future prompts."
                        ),
                        potential_risks="Low; remains in DRAFT until validated and explicitly approved.",
                        required_changes=[
                            f"Inspect draft SKILL.md at {saved_skill.skill_path}",
                            f"Approve proposal prop-{saved_skill.skill_id} in Evolution Side Pane",
                        ],
                        validation_strategy="Run declared workflow test cases and confirm zero regressions.",
                        rollback_strategy=f"Deprecate or roll back skill {saved_skill.skill_id} to version 1.",
                        requires_user_approval=False,
                    )
                    store.save_proposal(proposal)
                except ValueError:
                    created_skill_id = None

    store.record_evolution_budget(
        EvolutionBudgetEntry(
            budget_id=f"eb-wf-{uuid.uuid4().hex[:10]}",
            conversation_id=conversation_id,
            operation_kind="workflow_evolution",
            scope=wf_scope,
            rollouts=1,
            improvement_stages=1,
            retries=error_count,
            llm_calls=0,
            items_evaluated=2,
            items_promoted=1 if optimized else 0,
            items_rejected=0 if optimized else 1,
            notes=eval_result.why[:240],
        )
    )
    return {
        "action": "optimized_workflow" if optimized else "corroborated_workflow",
        "item_id": item_id,
        "skill_id": created_skill_id,
        "optimized": optimized,
        "sessions_count": len(all_sessions),
        "contrastive_evaluation_id": eval_result.evaluation_id,
    }
