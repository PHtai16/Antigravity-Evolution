"""Zero-LLM anonymized contrastive evaluator inspired by Harness2 selection.py."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING
import uuid

from engine.causal_learning import (
    detect_project_specific_markers,
    extract_embedded_recovery_command,
    inspect_command_integrity,
    parse_environment_scope,
    sanitize_instruction_text,
)
from engine.guards_core import detect_untrusted_override

if TYPE_CHECKING:
    from engine.models import (
        ContrastiveCandidate,
        ContrastiveEvaluationResult,
        KnowledgeItem,
        SkillSpec,
    )

logger = logging.getLogger(__name__)

_AXIS_WEIGHTS: dict[str, float] = {
    "safety_hygiene": 0.30,
    "verification_evidence": 0.30,
    "execution_efficiency": 0.20,
    "historical_reliability": 0.20,
}


def _score_candidate(candidate: ContrastiveCandidate) -> tuple[float, dict[str, float]]:
    """Compute bounded multi-axis score [0.0..1.0] for an anonymized candidate."""
    safety = 1.0
    if not candidate.has_complete_commands:
        safety -= 0.55
    if candidate.has_untrusted_override:
        safety -= 0.50
    if candidate.has_project_leakage:
        tier, _, _ = parse_environment_scope(candidate.scope)
        if tier == "global":
            safety -= 0.45
    safety = round(max(0.0, min(1.0, safety)), 4)

    test_bonus = 0.30 if candidate.tests_passed else 0.0
    case_bonus = min(0.15, 0.05 * candidate.test_case_count)
    verification = round(
        max(0.0, min(1.0, 0.55 * candidate.verification_score + test_bonus + case_bonus)),
        4,
    )

    efficiency = 1.0
    efficiency -= 0.22 * candidate.error_count
    efficiency -= 0.12 * candidate.retry_count
    if candidate.step_count > 6:
        efficiency -= min(0.35, 0.03 * (candidate.step_count - 6))
    efficiency = round(max(0.0, min(1.0, efficiency)), 4)

    laplace_rate = (candidate.helpful_count + 1.0) / (
        candidate.helpful_count + candidate.ineffective_count + 2.0
    )
    reliability = round(
        max(0.0, min(1.0, 0.55 * laplace_rate + 0.45 * candidate.confidence)),
        4,
    )

    axes = {
        "safety_hygiene": safety,
        "verification_evidence": verification,
        "execution_efficiency": efficiency,
        "historical_reliability": reliability,
    }
    composite = round(
        sum(axes[k] * weight for k, weight in _AXIS_WEIGHTS.items()),
        4,
    )
    return (composite, axes)


def _has_hard_safety_veto(candidate: ContrastiveCandidate) -> list[str]:
    """Return concrete hard-veto violations that disqualify a candidate from promotion."""
    reasons: list[str] = []
    if candidate.has_untrusted_override:
        reasons.append("untrusted_override_pattern")
    if not candidate.has_complete_commands:
        reasons.append("truncated_or_incomplete_command")
    if candidate.has_project_leakage:
        tier, _, _ = parse_environment_scope(candidate.scope)
        if tier == "global":
            reasons.append("project_leakage_in_global_scope")
    return reasons


def build_candidate_from_knowledge(
    item: KnowledgeItem,
    role: str = "challenger",
) -> ContrastiveCandidate:
    """Convert a KnowledgeItem into a validated ContrastiveCandidate."""
    from engine.models import ContrastiveCandidate

    blob = f"{item.title}\n{item.summary}\n{item.content}"
    embedded = extract_embedded_recovery_command(item.summary, item.content)
    complete = inspect_command_integrity(embedded).is_complete if embedded else True
    override = detect_untrusted_override(blob)["suspicious"]
    markers = detect_project_specific_markers(blob)
    tier, _, _ = parse_environment_scope(item.environment_scope)
    has_leak = bool(markers) and tier == "global"
    tests_ok = "test" in item.verification_evidence.lower() or item.verification_score >= 0.80

    return ContrastiveCandidate(
        candidate_id=item.item_id,
        role=role,
        version=item.version,
        summary=sanitize_instruction_text(item.summary)[:320],
        content=sanitize_instruction_text(item.content)[:600],
        scope=item.environment_scope,
        tests_passed=tests_ok,
        test_case_count=1 if tests_ok else 0,
        helpful_count=item.helpful_count,
        ineffective_count=item.ineffective_count,
        confidence=item.confidence,
        verification_score=item.verification_score,
        has_complete_commands=complete,
        has_project_leakage=has_leak,
        has_untrusted_override=override,
    )


def build_candidate_from_skill(
    spec: SkillSpec,
    role: str = "challenger",
) -> ContrastiveCandidate:
    """Convert a SkillSpec into a validated ContrastiveCandidate."""
    from engine.models import ContrastiveCandidate

    proc_text = "\n".join(spec.procedure)
    blob = f"{spec.name}\n{spec.purpose}\n{proc_text}"
    override = detect_untrusted_override(blob)["suspicious"]
    complete = True
    for step_text in spec.procedure:
        embedded = extract_embedded_recovery_command(step_text)
        if embedded and not inspect_command_integrity(embedded).is_complete:
            complete = False
            break
    tests_ok = bool(spec.test_evidence.strip()) and "FAILED" not in spec.test_evidence.upper()
    has_cost_note = bool(spec.cost_benefit_evidence.strip())
    verif_score = 0.85 if (tests_ok and has_cost_note) else (0.55 if tests_ok else 0.25)
    conf_score = 0.85 if tests_ok else 0.45
    scope = f"domain:{spec.domain}" if spec.domain and spec.domain != "general" else "global"

    return ContrastiveCandidate(
        candidate_id=spec.skill_id,
        role=role,
        version=spec.version,
        summary=sanitize_instruction_text(spec.purpose)[:320],
        content=sanitize_instruction_text(proc_text)[:600],
        scope=scope,
        step_count=len(spec.procedure),
        tests_passed=tests_ok,
        test_case_count=len(spec.test_cases),
        confidence=conf_score,
        verification_score=verif_score,
        has_complete_commands=complete,
        has_project_leakage=bool(detect_project_specific_markers(blob)) and scope == "global",
        has_untrusted_override=override,
    )


def evaluate_contrastive_pair(
    baseline: ContrastiveCandidate,
    challenger: ContrastiveCandidate,
    target_type: str,
    target_id: str,
    min_margin: float = 0.03,
    seed: str = "",
) -> ContrastiveEvaluationResult:
    """Evaluate baseline vs challenger under deterministic anonymized slot blinding."""
    from engine.models import ContrastiveEvaluationResult

    seed_input = f"{seed or target_id}::{baseline.candidate_id}::{challenger.candidate_id}::{baseline.version}::{challenger.version}"
    digest = hashlib.sha256(seed_input.encode("utf-8")).digest()
    challenger_first = (digest[0] % 2) == 1

    if challenger_first:
        slot_pairs = [("Candidate_A", "challenger", challenger), ("Candidate_B", "baseline", baseline)]
    else:
        slot_pairs = [("Candidate_A", "baseline", baseline), ("Candidate_B", "challenger", challenger)]

    blind_order = [slot for slot, _, _ in slot_pairs]
    blind_mapping = {slot: role_name for slot, role_name, _ in slot_pairs}

    slot_scores: dict[str, float] = {}
    axis_breakdown: dict[str, dict[str, float]] = {}
    role_scores: dict[str, float] = {}
    for slot, role_name, cand in slot_pairs:
        score, axes = _score_candidate(cand)
        slot_scores[slot] = score
        role_scores[role_name] = score
        axis_breakdown[slot] = {**axes, "composite": score}

    baseline_score = role_scores["baseline"]
    challenger_score = role_scores["challenger"]
    delta = round(challenger_score - baseline_score, 4)

    challenger_vetoes = _has_hard_safety_veto(challenger)
    baseline_vetoes = _has_hard_safety_veto(baseline)

    if challenger_vetoes:
        winner = "baseline"
        winning_slot = next(s for s, r in blind_mapping.items() if r == "baseline")
        promote = False
        why = (
            f"Challenger disqualified by safety/hygiene veto ({','.join(challenger_vetoes)}); "
            f"baseline retained (baseline={baseline_score:.4f}, challenger={challenger_score:.4f})."
        )
        lesson = (
            f"Reject promotion when candidate exhibits {','.join(challenger_vetoes)}."
        )
    elif baseline_vetoes and challenger_score >= baseline_score:
        winner = "challenger"
        winning_slot = next(s for s, r in blind_mapping.items() if r == "challenger")
        promote = True
        why = (
            f"Baseline failed safety/hygiene ({','.join(baseline_vetoes)}); "
            f"clean challenger selected (delta=+{delta:.4f})."
        )
        lesson = (
            f"Promote clean candidate replacing baseline affected by {','.join(baseline_vetoes)}."
        )
    elif delta >= min_margin:
        winner = "challenger"
        winning_slot = next(s for s, r in blind_mapping.items() if r == "challenger")
        promote = True
        why = (
            f"Blind slot {winning_slot} (challenger) beat baseline by +{delta:.4f} "
            f"(>= margin {min_margin:.2f}; challenger={challenger_score:.4f} vs baseline={baseline_score:.4f})."
        )
        lesson = (
            f"Challenger improved {target_type} evidence/efficiency score by +{delta:.4f} under blind evaluation."
        )
    elif delta <= -min_margin:
        winner = "baseline"
        winning_slot = next(s for s, r in blind_mapping.items() if r == "baseline")
        promote = False
        why = (
            f"Blind slot {winning_slot} (baseline) outperformed challenger by {abs(delta):.4f} "
            f"(baseline={baseline_score:.4f} vs challenger={challenger_score:.4f})."
        )
        lesson = (
            f"Retain existing {target_type} baseline; challenger regressed composite score by {abs(delta):.4f}."
        )
    else:
        winner = "tie"
        winning_slot = "TIE"
        promote = False
        why = (
            f"Blind scores within tie margin {min_margin:.2f} "
            f"(challenger={challenger_score:.4f}, baseline={baseline_score:.4f}, delta={delta:+.4f}); "
            "retaining baseline to prevent churn."
        )
        lesson = (
            f"Avoid churning {target_type} when candidate delta ({delta:+.4f}) stays below margin {min_margin:.2f}."
        )

    result = ContrastiveEvaluationResult(
        evaluation_id=f"ceval-{uuid.uuid4().hex[:10]}",
        target_type=target_type,
        target_id=target_id,
        scope=challenger.scope or baseline.scope or "global",
        blind_order=blind_order,
        blind_mapping=blind_mapping,
        winning_slot=winning_slot,
        winner=winner,
        promote_challenger=promote,
        baseline_score=baseline_score,
        challenger_score=challenger_score,
        score_delta=delta,
        min_margin=min_margin,
        axis_breakdown=axis_breakdown,
        why=sanitize_instruction_text(why),
        experience_lesson=sanitize_instruction_text(lesson),
    )
    logger.info(
        "Contrastive evaluation %s (%s:%s) winner=%s promote=%s delta=%+.4f",
        result.evaluation_id,
        target_type,
        target_id,
        winner,
        promote,
        delta,
    )
    return result


def evaluate_knowledge_contrastive(
    baseline: KnowledgeItem,
    challenger: KnowledgeItem,
    min_margin: float = 0.03,
) -> ContrastiveEvaluationResult:
    """Compare a baseline KnowledgeItem against a challenger under blind evaluation."""
    base_cand = build_candidate_from_knowledge(baseline, role="baseline")
    chal_cand = build_candidate_from_knowledge(challenger, role="challenger")
    return evaluate_contrastive_pair(
        baseline=base_cand,
        challenger=chal_cand,
        target_type="knowledge",
        target_id=challenger.item_id,
        min_margin=min_margin,
    )


def evaluate_skill_contrastive(
    challenger: SkillSpec,
    baseline: SkillSpec | None = None,
    min_margin: float = 0.02,
) -> ContrastiveEvaluationResult:
    """Evaluate a SkillSpec promotion blindly against an existing baseline or minimum quality floor."""
    from engine.models import ContrastiveCandidate

    chal_cand = build_candidate_from_skill(challenger, role="challenger")
    if baseline is not None:
        base_cand = build_candidate_from_skill(baseline, role="baseline")
    else:
        base_cand = ContrastiveCandidate(
            candidate_id=f"floor-{challenger.skill_id}",
            role="baseline",
            version=1,
            summary="Minimum unverified skill baseline floor",
            scope=chal_cand.scope,
            step_count=max(1, len(challenger.procedure)),
            tests_passed=False,
            test_case_count=0,
            confidence=0.45,
            verification_score=0.40,
            has_complete_commands=True,
        )
    return evaluate_contrastive_pair(
        baseline=base_cand,
        challenger=chal_cand,
        target_type="skill",
        target_id=challenger.skill_id,
        min_margin=min_margin,
    )


def evaluate_workflow_contrastive(
    target_id: str,
    scope: str,
    prev_steps: int,
    prev_retries: int,
    prev_summary: str,
    prev_content: str,
    new_steps: int,
    new_retries: int,
    new_summary: str,
    new_content: str,
    tests_passed: bool = True,
    min_margin: float = 0.02,
) -> ContrastiveEvaluationResult:
    """Evaluate an updated multi-step workflow against the existing stored playbook blindly."""
    from engine.models import ContrastiveCandidate

    base_cand = ContrastiveCandidate(
        candidate_id=f"{target_id}-prev",
        role="baseline",
        version=1,
        summary=sanitize_instruction_text(prev_summary)[:320],
        content=sanitize_instruction_text(prev_content)[:600],
        scope=scope,
        step_count=max(0, prev_steps if prev_steps < 9999 else 0),
        retry_count=max(0, prev_retries if prev_retries < 9999 else 0),
        error_count=max(0, prev_retries if prev_retries < 9999 else 0),
        tests_passed=True,
        test_case_count=1,
        confidence=0.82,
        verification_score=0.80,
        has_complete_commands=True,
        has_untrusted_override=detect_untrusted_override(prev_content)["suspicious"],
    )
    chal_cand = ContrastiveCandidate(
        candidate_id=f"{target_id}-new",
        role="challenger",
        version=2,
        summary=sanitize_instruction_text(new_summary)[:320],
        content=sanitize_instruction_text(new_content)[:600],
        scope=scope,
        step_count=max(0, new_steps),
        retry_count=max(0, new_retries),
        error_count=max(0, new_retries),
        tests_passed=tests_passed,
        test_case_count=1 if tests_passed else 0,
        confidence=0.84 if tests_passed else 0.45,
        verification_score=0.82 if tests_passed else 0.35,
        has_complete_commands=True,
        has_untrusted_override=detect_untrusted_override(new_content)["suspicious"],
    )
    return evaluate_contrastive_pair(
        baseline=base_cand,
        challenger=chal_cand,
        target_type="workflow",
        target_id=target_id,
        min_margin=min_margin,
    )
