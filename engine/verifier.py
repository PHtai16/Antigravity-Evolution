"""Verification Engine: domain criteria, adversarial review, disagreement resolution, and completion gates."""

from typing import Any
import uuid

from engine.models import (
    CompletionGateResult,
    DisagreementRecord,
    VerificationCriterion,
    VerificationLevel,
)
from engine.redactor import redact_text
from engine.store import EvolutionStore

_DOMAIN_REQUIRED_CHECKS: dict[str, tuple[str, ...]] = {
    "code": ("tests_passed", "static_or_lint_checked", "regression_safe"),
    "research": ("sources_checked", "consistency_verified", "conclusions_evidenced"),
    "network": ("config_syntax_checked", "risk_and_blast_radius_checked", "failure_cases_checked"),
    "documentation": ("completeness_checked", "accuracy_verified_against_code", "links_verified"),
    "security": ("secrets_redacted", "boundaries_checked", "tests_or_audit_evidenced"),
    "general": ("requirements_addressed", "evidence_observed"),
}


def evaluate_domain_criteria(
    domain: str,
    observed_evidence: dict[str, tuple[bool, str]],
) -> list[VerificationCriterion]:
    """Evaluate required acceptance criteria for the target domain without fabricating results."""
    required_names = _DOMAIN_REQUIRED_CHECKS.get(domain, _DOMAIN_REQUIRED_CHECKS["general"])
    criteria: list[VerificationCriterion] = []
    for name in required_names:
        if name in observed_evidence:
            ok, ev = observed_evidence[name]
            criteria.append(
                VerificationCriterion(
                    name=name,
                    required=True,
                    passed=bool(ok),
                    evidence=redact_text(ev.strip()),
                    notes="" if ev.strip() else "Missing supporting evidence string.",
                )
            )
        else:
            criteria.append(
                VerificationCriterion(
                    name=name,
                    required=True,
                    passed=False,
                    evidence="",
                    notes="Required check not executed or no evidence supplied.",
                )
            )
    # Include any extra domain checks reported by caller
    for extra_name, (ok, ev) in observed_evidence.items():
        if extra_name not in required_names:
            criteria.append(
                VerificationCriterion(
                    name=extra_name,
                    required=False,
                    passed=bool(ok),
                    evidence=redact_text(ev.strip()),
                )
            )
    return criteria


def run_adversarial_check(
    producer_summary: str,
    requirements: list[str],
    reviewer_findings: list[str] | None = None,
    observed_evidence: dict[str, tuple[bool, str]] | None = None,
) -> list[str]:
    """Identify missing requirements, weak evidence, or unresolved risk without rubber-stamping."""
    findings: list[str] = [redact_text(f.strip()) for f in (reviewer_findings or []) if f.strip()]
    summary_lower = producer_summary.lower()
    for req in requirements:
        tokens = [tok for tok in req.lower().split() if len(tok) >= 4]
        if tokens and not any(tok in summary_lower for tok in tokens):
            findings.append(f"Requirement coverage gap suspected for: {req[:120]}")

    for name, (ok, ev) in (observed_evidence or {}).items():
        if ok and not ev.strip():
            findings.append(f"Claimed PASS on '{name}' lacks reproducible evidence.")
        elif not ok:
            findings.append(f"Check '{name}' failed: {ev[:160] or 'no detail'}")
    return findings


def resolve_disagreements(
    disagreements: list[dict[str, Any]],
) -> list[DisagreementRecord]:
    """Arbitrate disagreements strictly by evidence quality rather than naive majority vote."""
    records: list[DisagreementRecord] = []
    for raw in disagreements:
        topic = str(raw.get("topic", "Unspecified conflict"))
        positions = {str(k): str(v) for k, v in (raw.get("positions") or {}).items()}
        ev_map = {str(k): str(v).strip() for k, v in (raw.get("evidence_by_agent") or {}).items()}

        scored: list[tuple[int, str, str]] = []
        for agent, pos in positions.items():
            ev = ev_map.get(agent, "")
            # Evidence score rewards concrete observed command/test/file references, not assertion length
            score = 0
            if ev:
                score += 1
            if any(tok in ev.lower() for tok in ("passed", "exit code", "line ", "http", "pragma", "sha256", "traceback")):
                score += 2
            scored.append((score, agent, pos))

        scored.sort(key=lambda item: item[0], reverse=True)
        unresolved: list[str] = []
        winning = ""
        resolved = False

        if not scored:
            unresolved.append("No agent positions provided.")
        elif len(scored) == 1:
            winning = f"{scored[0][1]}: {scored[0][2]}"
            resolved = scored[0][0] > 0
            if not resolved:
                unresolved.append("Single position lacks verifiable evidence.")
        elif scored[0][0] == 0:
            unresolved.append("Neither side supplied verifiable evidence; cannot arbitrate safely.")
        elif scored[0][0] == scored[1][0]:
            unresolved.append(
                f"Equal evidence strength between {scored[0][1]} and {scored[1][1]}; requires targeted test or human review."
            )
        else:
            winning = f"{scored[0][1]}: {scored[0][2]}"
            resolved = True

        records.append(
            DisagreementRecord(
                topic=topic,
                positions=positions,
                evidence_by_agent=ev_map,
                resolution_method="evidence_weighted_arbitration",
                winning_position=winning,
                unresolved_gaps=unresolved,
                resolved=resolved,
            )
        )
    return records


def verify_completion(
    store: EvolutionStore,
    conversation_id: str,
    domain: str,
    observed_evidence: dict[str, tuple[bool, str]],
    verification_level: VerificationLevel = VerificationLevel.OFFLINE_VERIFIED,
    producer_summary: str = "",
    requirements: list[str] | None = None,
    reviewer_findings: list[str] | None = None,
    disagreements: list[dict[str, Any]] | None = None,
) -> CompletionGateResult:
    """Run full Completion Gate and persist VerificationResult; refuses fake PASS."""
    criteria = evaluate_domain_criteria(domain, observed_evidence)
    adv_findings = run_adversarial_check(
        producer_summary=producer_summary,
        requirements=requirements or [],
        reviewer_findings=reviewer_findings,
        observed_evidence=observed_evidence,
    )
    resolved_disagreements = resolve_disagreements(disagreements or [])

    unresolved_lims: list[str] = []
    for c in criteria:
        if c.required and (not c.passed or not c.evidence):
            unresolved_lims.append(f"Criterion '{c.name}' incomplete/failed: {c.notes or c.evidence}")
    for d in resolved_disagreements:
        if not d.resolved:
            unresolved_lims.extend(d.unresolved_gaps)
    for finding in adv_findings:
        if finding not in unresolved_lims:
            unresolved_lims.append(finding)

    all_required_ok = all(
        (c.passed is True and bool(c.evidence.strip()))
        for c in criteria
        if c.required
    )
    all_disagreements_resolved = all(d.resolved for d in resolved_disagreements)
    has_blocking_findings = any(
        "failed" in f.lower() or "critical" in f.lower() or "security" in f.lower() or "lacks reproducible evidence" in f.lower()
        for f in adv_findings
    )

    gate_passed = all_required_ok and all_disagreements_resolved and not has_blocking_findings
    final_level = (
        verification_level
        if gate_passed
        else (
            VerificationLevel.BLOCKED
            if unresolved_lims and not all_required_ok
            else verification_level
        )
    )
    summary = (
        f"Completion Gate PASSED ({final_level.value}) for domain '{domain}'."
        if gate_passed
        else f"Completion Gate REJECTED for domain '{domain}': {len(unresolved_lims)} unresolved issue(s)."
    )

    result = CompletionGateResult(
        run_id=f"ver-{uuid.uuid4().hex[:8]}",
        conversation_id=conversation_id or "default",
        domain=domain,
        passed=gate_passed,
        verification_level=final_level,
        criteria=criteria,
        adversarial_findings=adv_findings,
        disagreements=resolved_disagreements,
        unresolved_limitations=unresolved_lims,
        summary=summary,
    )
    return store.save_verification_run(result)
