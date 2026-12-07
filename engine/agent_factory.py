"""Agent Architecture Factory: dynamic team composition, pattern selection, and blueprint reuse."""

import re
import uuid

from engine.models import (
    AdaptiveRoutePlan,
    AgentAssignment,
    BudgetConfig,
    CoordinationPattern,
    ExecutionPath,
    ModelTier,
    TaskComplexity,
    TeamBlueprint,
)
from engine.routing import (
    assess_risk,
    classify_complexity,
    classify_domain,
    route_agent_task,
)
from engine.store import EvolutionStore

_SPECIALTY_DETECTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("planner-architect", re.compile(r"\b(architect|architecture|design|spec|dependency|plan|thiết\s*kế|kiến\s*trúc)\b", re.IGNORECASE)),
    ("researcher", re.compile(r"\b(research|investigate|survey|docs|benchmark|compare|nghiên\s*cứu|tra\s*cứu)\b", re.IGNORECASE)),
    ("network-engineer", re.compile(r"\b(network|cisco|mikrotik|fortigate|vlan|bgp|ospf|router|switch|firewall|snmp|mạng)\b", re.IGNORECASE)),
    ("software-developer", re.compile(r"\b(implement|build|code|refactor|fix|api|database|module|script|xây\s*dựng|lập\s*trình)\b", re.IGNORECASE)),
    ("security-reviewer", re.compile(r"\b(security|audit|threat|auth|secret|vulnerability|bảo\s*mật|kiểm\s*toán)\b", re.IGNORECASE)),
    ("qa-engineer", re.compile(r"\b(test|qa|verify|regression|acceptance|validation|kiểm\s*thử|nghiệm\s*thu)\b", re.IGNORECASE)),
    ("knowledge-engineer", re.compile(r"\b(learn|knowledge|skill|postmortem|curate|tri\s*thức)\b", re.IGNORECASE)),
)


def detect_required_roles(task_description: str, domain: str) -> list[str]:
    """Identify distinct specialist roles genuinely warranted by the task."""
    roles: list[str] = []
    for role, pattern in _SPECIALTY_DETECTORS:
        if pattern.search(task_description):
            roles.append(role)

    if domain == "network" and "network-engineer" not in roles:
        roles.append("network-engineer")
    if domain == "code" and "software-developer" not in roles and "planner-architect" not in roles:
        roles.append("software-developer")
    if domain == "security" and "security-reviewer" not in roles:
        roles.append("security-reviewer")

    # Producer tasks with medium/high risk or multi-role scope warrant independent QA
    has_producer = any(r in roles for r in ("software-developer", "network-engineer"))
    if has_producer and len(roles) >= 2 and "qa-engineer" not in roles:
        roles.append("qa-engineer")

    if not roles:
        roles.append("researcher")
    return roles


def select_coordination_pattern(
    roles: list[str],
    task_description: str,
    complexity: TaskComplexity,
    workspace_files: list[str] | None = None,
) -> tuple[CoordinationPattern, str]:
    """Choose an appropriate multi-agent coordination topology with clear rationale."""
    text = task_description.lower()
    if len(roles) <= 1:
        return (CoordinationPattern.DIRECT, "Single specialist role requires no multi-agent topology.")

    if len(roles) >= 5 or complexity == TaskComplexity.TIER_3_ADVANCED:
        return (
            CoordinationPattern.HIERARCHICAL,
            "High complexity and >=5 specialties benefit from supervisor + phase sub-teams.",
        )
    if re.search(r"\b(parallel|independent|fan-?out|batch|concurrent|song\s*song)\b", text) or len(workspace_files or []) >= 4:
        return (
            CoordinationPattern.FAN_OUT_FAN_IN,
            "Independent targets allow bounded parallel workers followed by single-point synthesis.",
        )
    if set(roles) <= {"software-developer", "qa-engineer"} or set(roles) <= {"network-engineer", "qa-engineer"} or set(roles) <= {"software-developer", "security-reviewer"}:
        return (
            CoordinationPattern.PRODUCER_REVIEWER,
            "Producer paired directly with an independent verifier/reviewer.",
        )
    if "researcher" in roles and len(roles) >= 3 and "planner-architect" not in roles:
        return (
            CoordinationPattern.EXPERT_POOL,
            "Distinct domain experts consulted selectively under coordinator synthesis.",
        )
    if "planner-architect" in roles or "researcher" in roles:
        return (
            CoordinationPattern.PIPELINE,
            "Sequential dependency chain from architecture/research to build and verification.",
        )
    return (
        CoordinationPattern.SUPERVISOR,
        "Coordinator delegates scoped tasks and retains integration authority.",
    )


def can_reuse_blueprint(
    blueprint: TeamBlueprint,
    domain: str,
    required_roles: list[str],
    complexity: TaskComplexity,
) -> tuple[bool, str]:
    """Check whether a verified TeamBlueprint fits without blind rigid reuse."""
    if not blueprint.verified:
        return (False, "Blueprint is not verified.")
    if blueprint.domain != domain:
        return (False, f"Domain mismatch ({blueprint.domain} != {domain}).")
    missing_roles = set(required_roles) - set(blueprint.roles)
    if missing_roles:
        return (False, f"Missing required roles for new task: {sorted(missing_roles)}.")
    if complexity == TaskComplexity.TIER_3_ADVANCED and blueprint.complexity != TaskComplexity.TIER_3_ADVANCED:
        return (False, "Task requires TIER_3_ADVANCED rigor beyond stored blueprint.")
    return (True, "Verified blueprint matches domain, complexity, and required specialties.")


def design_team_architecture(
    task_description: str,
    store: EvolutionStore | None = None,
    active_sessions: dict[str, str] | None = None,
    domain_hint: str = "",
    workspace_files: list[str] | None = None,
    budget: BudgetConfig | None = None,
) -> AdaptiveRoutePlan:
    """Dynamically compose a right-sized Agent team or downgrade to Single-Agent if cheaper.

    Args:
        task_description: Natural-language task goal.
        store: Optional EvolutionStore to search reusable verified TeamBlueprints.
        active_sessions: Map of active subagent role -> conversationId for session reuse.
        domain_hint: Optional precomputed domain string.
        workspace_files: Optional target files for scope/parallelism assessment.
        budget: BudgetConfig constraints.

    Returns:
        AdaptiveRoutePlan describing team roles, models, pattern, and cost rationale.
    """
    cfg = budget or BudgetConfig()
    domain = domain_hint or classify_domain(task_description)
    complexity = classify_complexity(task_description)
    risk_level, requires_approval = assess_risk(task_description)
    required_roles = detect_required_roles(task_description, domain)

    # Cost-aware downgrade: avoid spinning up a team when 1 role suffices at low risk
    if len(required_roles) == 1 and risk_level == "low":
        role = required_roles[0]
        dec = route_agent_task(role=role, task_description=task_description, active_sessions=active_sessions)
        assignment = AgentAssignment(
            agent_role=role,
            instance_id=f"{role}-1",
            model_tier=dec.recommended_model,
            session_id=dec.reuse_session_id,
            rationale=dec.reason,
        )
        return AdaptiveRoutePlan(
            execution_path=ExecutionPath.SINGLE_AGENT,
            task_tier=TaskComplexity.TIER_1_SINGLE,
            domain=domain,
            risk_level=risk_level,
            requires_approval=requires_approval,
            coordination_pattern=CoordinationPattern.DIRECT,
            recommended_agents=[assignment],
            recommended_skills=[],
            verification_mode="standard" if role in {"software-developer", "network-engineer"} else "evidence_check",
            estimated_subagent_budget=1,
            rationale="Cost-aware downgrade: single specialist role sufficient without multi-agent overhead.",
            cost_benefit_note="Saved orchestration and multi-agent context initialization tokens.",
        )

    # Check verified TeamBlueprints for safe reuse
    if store is not None:
        for bp in store.find_team_blueprints(domain=domain, verified_only=True, limit=5):
            ok, why = can_reuse_blueprint(bp, domain=domain, required_roles=required_roles, complexity=complexity)
            if ok:
                reused_assignments: list[AgentAssignment] = []
                for idx, a in enumerate(bp.assignments, start=1):
                    updated = a.model_copy(
                        update={
                            "session_id": (active_sessions or {}).get(a.agent_role, a.session_id),
                            "instance_id": a.instance_id or f"{a.agent_role}-{idx}",
                        }
                    )
                    reused_assignments.append(updated)
                return AdaptiveRoutePlan(
                    execution_path=ExecutionPath.MULTI_AGENT,
                    task_tier=complexity,
                    domain=domain,
                    risk_level=risk_level,
                    requires_approval=requires_approval,
                    coordination_pattern=bp.coordination_pattern,
                    recommended_agents=reused_assignments,
                    recommended_skills=list(bp.skills),
                    verification_mode=bp.verification_mode,
                    reuse_blueprint_id=bp.blueprint_id,
                    estimated_subagent_budget=min(len(reused_assignments), cfg.max_subagent_calls),
                    rationale=f"Reused verified blueprint {bp.blueprint_id} ({why})",
                    cost_benefit_note=f"Blueprint success_count={bp.success_count}, avg_tokens={bp.avg_tokens}.",
                )

    # Cap team size within BudgetConfig.max_subagent_calls
    capped_roles = required_roles[: max(1, cfg.max_subagent_calls)]
    pattern, pattern_reason = select_coordination_pattern(
        capped_roles, task_description, complexity, workspace_files
    )

    assignments: list[AgentAssignment] = []
    previous_instance: str | None = None
    files = list(workspace_files or [])

    for idx, role in enumerate(capped_roles, start=1):
        dec = route_agent_task(
            role=role,
            task_description=task_description,
            active_sessions=active_sessions,
        )
        instance_id = f"{role}-1"
        depends_on: list[str] = []
        ws_mode = "inherit"

        if pattern == CoordinationPattern.PIPELINE and previous_instance is not None:
            depends_on = [previous_instance]
        elif pattern in {CoordinationPattern.PRODUCER_REVIEWER, CoordinationPattern.HIERARCHICAL}:
            if role in {"qa-engineer", "security-reviewer"}:
                producers = [a.instance_id for a in assignments if a.agent_role in {"software-developer", "network-engineer"}]
                depends_on = producers or ([previous_instance] if previous_instance else [])
            elif role in {"software-developer", "network-engineer"}:
                planners = [a.instance_id for a in assignments if a.agent_role in {"planner-architect", "researcher"}]
                depends_on = planners

        if role in {"software-developer", "network-engineer"} and pattern == CoordinationPattern.FAN_OUT_FAN_IN:
            ws_mode = "share"

        owned = [files[idx - 1]] if idx - 1 < len(files) and role in {"software-developer", "network-engineer"} else []
        skills_for_role = ["test-first-governance"] if role in {"software-developer", "qa-engineer"} else []
        if role in {"network-engineer", "security-reviewer"} and "human-approval-gate" not in skills_for_role:
            skills_for_role.append("human-approval-gate")

        assignments.append(
            AgentAssignment(
                agent_role=role,
                instance_id=instance_id,
                model_tier=dec.recommended_model,
                configuration_notes=f"pattern={pattern.value}; workspace={ws_mode}",
                session_id=dec.reuse_session_id,
                skills=skills_for_role,
                owned_paths=owned,
                workspace_mode=ws_mode,
                depends_on=depends_on,
                rationale=dec.reason,
            )
        )
        previous_instance = instance_id

    verif_mode = "adversarial" if (risk_level == "high" or "security-reviewer" in capped_roles or complexity == TaskComplexity.TIER_3_ADVANCED) else "standard"
    return AdaptiveRoutePlan(
        execution_path=ExecutionPath.MULTI_AGENT,
        task_tier=complexity if complexity in {TaskComplexity.TIER_2_COORDINATED, TaskComplexity.TIER_3_ADVANCED} else TaskComplexity.TIER_2_COORDINATED,
        domain=domain,
        risk_level=risk_level,
        requires_approval=requires_approval,
        coordination_pattern=pattern,
        recommended_agents=assignments,
        recommended_skills=["orchestrate-task", "test-first-governance"],
        verification_mode=verif_mode,
        estimated_subagent_budget=min(len(assignments), cfg.max_subagent_calls),
        rationale=f"Composed {len(assignments)}-role {pattern.value} team. {pattern_reason}",
        cost_benefit_note=f"Bounded to <= {cfg.max_subagent_calls} subagents, max {cfg.max_concurrent_subagents} concurrent.",
    )


def save_verified_team_blueprint(
    store: EvolutionStore,
    name: str,
    plan: AdaptiveRoutePlan,
    evidence: str,
) -> TeamBlueprint:
    """Persist an execution-verified TeamBlueprint for future reuse."""
    if not evidence.strip():
        raise ValueError("Verified team blueprint requires non-empty verification evidence.")
    bp = TeamBlueprint(
        blueprint_id=f"bp-{uuid.uuid4().hex[:8]}",
        name=name,
        domain=plan.domain,
        complexity=plan.task_tier,
        coordination_pattern=plan.coordination_pattern,
        roles=[a.agent_role for a in plan.recommended_agents],
        assignments=plan.recommended_agents,
        skills=plan.recommended_skills,
        verification_mode=plan.verification_mode,
        rationale=f"{plan.rationale} | Evidence: {evidence.strip()}",
        verified=True,
        success_count=1,
    )
    return store.save_team_blueprint(bp)
