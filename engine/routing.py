"""Capability-aware Agent Intelligence Routing and bounded Context Selection."""

from __future__ import annotations

from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from engine._models._primitives import (
    CauseCertainty,
    CoordinationPattern,
    EngineeringLevel,
    ExecutionPath,
    IntakeClarityStatus,
    KnowledgeStatus,
    ModelTier,
    TaskComplexity,
)
from engine._models._core import (
    AdaptiveRoutePlan,
    AgentAssignment,
    ContextPack,
    IntakeClarityAssessment,
    RoutingDecision,
)
from engine.causal_learning import (
    compute_environment_fit,
    extract_embedded_recovery_command,
    inspect_command_integrity,
    is_workspace_compatible,
    sanitize_instruction_text,
)
from engine.redactor import redact_text
from engine.store import EvolutionStore, _file_sha256

if TYPE_CHECKING:
    from engine.models import (
        HandoffEfficiencyReport,
        ImprovementProposal,
        KnowledgeItem,
        ScopedContextBundle,
    )

_FAST_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:what|why|how|who|when|where|which|explain|define|describe|mô\s*tả|giải\s*thích|cho\s*hỏi|tại\s*sao|làm\s*sao|là\s*gì)\b", re.IGNORECASE),
    re.compile(r"^(?:hi|hello|chào|xin\s*chào|status|help)\b", re.IGNORECASE),
    re.compile(r"\b(quick\s+question|difference\s+between|là\s+gì|khác\s+nhau\s+thế\s+nào|giải\s+thích\s+ngắn|in\s+\w+,\s*(?:why|how|what))\b", re.IGNORECASE),
)

_ACTION_OR_BUILD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(implement|build|create|fix|refactor|design|architect|deploy|migrate|audit|test|configure|write|edit|upgrade|tạo|viết|sửa|xây\s*dựng|thiết\s*kế|triển\s*khai|nâng\s*cấp|kiểm\s*thử|cấu\s*hình)\b", re.IGNORECASE),
)

_DOMAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("network", re.compile(r"\b(cisco|mikrotik|fortigate|vlan|bgp|ospf|router|switch|firewall|snmp|netmiko|napalm|mạng)\b", re.IGNORECASE)),
    ("security", re.compile(r"\b(security|audit|vulnerability|threat|auth|secret|rbac|penetration|bảo\s*mật)\b", re.IGNORECASE)),
    ("research", re.compile(r"\b(research|compare|benchmark|survey|documentation\s+lookup|tìm\s*hiểu|nghiên\s*cứu|so\s*sánh)\b", re.IGNORECASE)),
    ("documentation", re.compile(r"\b(readme|rfc|prd|docs|document|report|báo\s*cáo|tài\s*liệu)\b", re.IGNORECASE)),
    ("code", re.compile(r"\b(python|pytest|typescript|javascript|api|database|sqlite|bug|refactor|function|module|class|code|mã\s*nguồn)\b", re.IGNORECASE)),
)

_HIGH_RISK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(production|live\s+router|live\s+network|delete|drop\s+table|force\s+push|security\s+policy|approval\s+gate|publish|migration|xóa\s*dữ\s*liệu|sản\s*xuất)\b", re.IGNORECASE),
)

_MULTI_DOMAIN_INDICATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(and\s+also|end-to-end|full-stack|multi-agent|team|orchestrate|architecture\s+and\s+implementation|design,\s*build,\s*and\s*test|nghiên\s*cứu,\s*xây\s*dựng|bảo\s*mật,\s*giám\s*sát)\b", re.IGNORECASE),
)

_TIER_0_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(git\s+status|git\s+diff|pytest|unittest|ruff|flake8|mypy)\b", re.IGNORECASE),
    re.compile(r"\b(validate|check|lint|parse)\b.*\b(json|yaml|schema|csv|hash)\b", re.IGNORECASE),
    re.compile(r"\b(list\s+files|directory\s+scan|file\s+metadata|sha-?256)\b", re.IGNORECASE),
)

_TIER_3_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(distributed|multi-service|migration|architecture\s+redesign|system-wide)\b", re.IGNORECASE),
    re.compile(r"\b(security\s+audit|penetration|threat\s+model|zero-trust)\b", re.IGNORECASE),
    re.compile(r"\b(deadlock|race\s+condition|consensus|high-risk)\b", re.IGNORECASE),
)

_TIER_2_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(refactor|multi-file|across\s+\d+\s+files|multiple\s+modules|integration)\b", re.IGNORECASE),
    re.compile(r"\b(with\s+qa|independent\s+qa|parallel|schema\s+and\s+api)\b", re.IGNORECASE),
)

_STRONG_TASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(architect|architecture|design\s+system|threat|security|auth\s+bypass|sql\s+injection)\b", re.IGNORECASE),
    re.compile(r"\b(race\s+condition|deadlock|memory\s+leak|root\s+cause|complex|multi-file|concurrency)\b", re.IGNORECASE),
    re.compile(r"\b(final\s+acceptance|arbitrat|synthesis|conflict\s+resolution)\b", re.IGNORECASE),
)

_CLASSIFY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(classify|categorize|tag|metadata|extract\s+fields|triage|sort)\b", re.IGNORECASE),
)

_READ_SUMMARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(read|summarize|summary|lookup|search|inspect|preliminary|scan|list)\b", re.IGNORECASE),
)

_BROAD_MUTATION_VERB_RE = re.compile(
    r"\b(implement|build|create|fix|refactor|design|architect|deploy|migrate|optimize|redesign|upgrade|add|"
    r"tạo|làm|viết|sửa|xây|xây\s*dựng|thiết\s*kế|triển\s*khai|nâng\s*cấp|tối\s*ưu|thêm|cấu\s*hình\s*lại)\b",
    re.IGNORECASE,
)
_EXPLICIT_PROCEED_RE = re.compile(
    r"\b(proceed|approved|apply|go\s+ahead|use\s+default|recommended|"
    r"cứ\s*làm|làm\s*luôn|tự\s*quyết|đồng\s*ý|duyệt|theo\s*kế\s*hoạch|theo\s*phương\s*án|triển\s*khai\s*luôn)\b",
    re.IGNORECASE,
)
_CONCRETE_TARGET_ANCHOR_RE = re.compile(
    r"(?:`[^`]{2,}`|"
    r"\b[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|json|md|yaml|yml|toml|sql|html|css|sh|ps1)\b|"
    r"(?:[A-Za-z]:[\\/]|~[\\/]|[A-Za-z0-9_.-]+[\\/][A-Za-z0-9_.-]+)|"
    r"https?://\S+|"
    r"\b(?:Traceback|Exception|Error:|Exit\s+[1-9]|CVE-\d+|commit\s+[0-9a-f]{7,})\b)",
    re.IGNORECASE,
)
_RISKY_ASSUMPTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(skip\s+test|without\s+test|no\s+test|không\s*cần\s*test|bỏ\s*qua\s*test|khỏi\s*test)\b", re.IGNORECASE),
        "Skipping verification tests violates ENG-TEST-001 and risks silent regressions.",
    ),
    (
        re.compile(r"\b(no\s+backup|skip\s+backup|without\s+backup|không\s*cần\s*backup|bỏ\s*qua\s*backup|sửa\s*thẳng\s*production)\b", re.IGNORECASE),
        "Mutating live/global state without backup or rollback path risks irreversible data loss.",
    ),
    (
        re.compile(r"\b(hardcode\s+(?:password|token|key|secret)|lưu\s*thẳng\s*mật\s*khẩu|nhúng\s*token)\b", re.IGNORECASE),
        "Hardcoding secrets in source or config files violates security redaction policy.",
    ),
)


def evaluate_intake_clarity(
    prompt_text: str,
    prompt_turn_count: int = 0,
    intake_clarified: bool = False,
) -> IntakeClarityAssessment:
    """Assess whether an incoming user prompt requires Socratic challenge and clarification first.

    Only flags broad, unanchored initial mutation prompts or prompts carrying risky assumptions,
    avoiding false positives on follow-up turns in an active conversation (e.g. 'sửa lỗi số 2 đi').
    """
    cleaned = (prompt_text or "").strip()
    if not cleaned:
        return IntakeClarityAssessment(status=IntakeClarityStatus.CLEAR_TO_EXECUTE)

    challenges = [
        note for pat, note in _RISKY_ASSUMPTION_PATTERNS if pat.search(cleaned)
    ]
    if challenges:
        return IntakeClarityAssessment(
            status=IntakeClarityStatus.RISKY_ASSUMPTION_NEEDS_CHALLENGE,
            should_pause_before_mutation=True,
            allow_readonly_recon_limit=3,
            missing_dimensions=["risk_mitigation_confirmation"],
            challenge_points=challenges,
            guidance_hint=(
                "[Clarification & Challenge Gate] Risky assumption detected ("
                + "; ".join(challenges)
                + "). Read at most 2-3 files for context, push back with concrete engineering trade-offs, "
                "and align with the user before mutating files or running destructive commands."
            ),
        )

    if _EXPLICIT_PROCEED_RE.search(cleaned):
        return IntakeClarityAssessment(status=IntakeClarityStatus.CLEAR_TO_EXECUTE)

    if any(p.search(cleaned) for p in _FAST_PATH_PATTERNS) or any(p.search(cleaned) for p in _TIER_0_PATTERNS):
        return IntakeClarityAssessment(status=IntakeClarityStatus.CLEAR_TO_EXECUTE)

    if intake_clarified or prompt_turn_count >= 1:
        return IntakeClarityAssessment(status=IntakeClarityStatus.CLEAR_TO_EXECUTE)

    has_mutation_verb = bool(_BROAD_MUTATION_VERB_RE.search(cleaned))
    if not has_mutation_verb:
        return IntakeClarityAssessment(status=IntakeClarityStatus.CLEAR_TO_EXECUTE)

    words = cleaned.split()
    has_concrete_anchor = bool(_CONCRETE_TARGET_ANCHOR_RE.search(cleaned))
    has_structured_spec = ("\n-" in cleaned or "\n1." in cleaned or len(words) >= 32)

    if not has_concrete_anchor and not has_structured_spec:
        missing = ["target_files_or_scope", "acceptance_criteria", "design_constraints"]
        return IntakeClarityAssessment(
            status=IntakeClarityStatus.AMBIGUOUS_NEEDS_CLARIFICATION,
            should_pause_before_mutation=True,
            allow_readonly_recon_limit=3,
            missing_dimensions=missing,
            guidance_hint=(
                "[Clarification & Challenge Gate] Initial request lacks concrete scope/acceptance criteria. "
                "Inspect at most 2-3 relevant files read-only, challenge ambiguous assumptions or trade-offs, "
                "and ask focused clarifying questions (via ask_question or concise text) BEFORE editing files "
                "or spawning implementation subagents."
            ),
        )

    return IntakeClarityAssessment(status=IntakeClarityStatus.CLEAR_TO_EXECUTE)

_ROLE_DEFAULT_TIER: dict[str, ModelTier] = {
    "master-orchestrator": ModelTier.STRONG,
    "planner-architect": ModelTier.STRONG,
    "security-reviewer": ModelTier.STRONG,
    "software-developer": ModelTier.STRONG,
    "network-engineer": ModelTier.STRONG,
    "qa-engineer": ModelTier.FLASH,
    "researcher": ModelTier.FLASH,
    "knowledge-engineer": ModelTier.FLASH,
    "browser": ModelTier.FLASH,
}

_STRONG_ONLY_ROLES: frozenset[str] = frozenset({
    "master-orchestrator",
    "planner-architect",
    "security-reviewer",
})

_MODEL_RANK: dict[ModelTier, int] = {
    ModelTier.LOCAL: 0,
    ModelTier.FLASH_LITE: 1,
    ModelTier.FLASH: 2,
    ModelTier.STRONG: 3,
}


def file_sha256(path: Path) -> str | None:
    """Return SHA-256 hex digest for a local file, or None if unavailable."""
    return _file_sha256(path)


def is_knowledge_stale(item: KnowledgeItem) -> bool:
    """Determine whether a KnowledgeItem is stale based on file hashes or TTL."""
    return EvolutionStore.is_item_stale(item)


def classify_complexity(task_description: str) -> TaskComplexity:
    """Deterministically classify a task into Tier 0..Tier 3 without calling an AI model.

    Args:
        task_description: Natural-language objective or command description.

    Returns:
        TaskComplexity tier guiding agent activation and budget.
    """
    text = task_description.strip()
    if not text:
        return TaskComplexity.TIER_1_SINGLE
    if any(p.search(text) for p in _TIER_3_PATTERNS):
        return TaskComplexity.TIER_3_ADVANCED
    if any(p.search(text) for p in _TIER_2_PATTERNS):
        return TaskComplexity.TIER_2_COORDINATED
    if any(p.search(text) for p in _TIER_0_PATTERNS):
        return TaskComplexity.TIER_0_LOCAL
    return TaskComplexity.TIER_1_SINGLE


def _required_capability_floor(role: str, task_description: str) -> ModelTier:
    """Determine the minimum safe ModelTier required by the role and task difficulty."""
    normalized_role = role.strip().lower()
    if normalized_role in _STRONG_ONLY_ROLES:
        return ModelTier.STRONG
    if any(p.search(task_description) for p in _STRONG_TASK_PATTERNS):
        return ModelTier.STRONG
    if normalized_role in {"software-developer", "network-engineer"}:
        if any(p.search(task_description) for p in _CLASSIFY_PATTERNS):
            return ModelTier.FLASH
        return ModelTier.STRONG
    if normalized_role not in _ROLE_DEFAULT_TIER:
        return ModelTier.STRONG
    if any(p.search(task_description) for p in _CLASSIFY_PATTERNS):
        return ModelTier.FLASH_LITE
    if any(p.search(task_description) for p in _READ_SUMMARY_PATTERNS):
        return ModelTier.FLASH
    return _ROLE_DEFAULT_TIER[normalized_role]


def route_agent_task(
    role: str,
    task_description: str,
    requested_model: ModelTier | None = None,
    active_sessions: dict[str, str] | None = None,
) -> RoutingDecision:
    """Route a task by capability requirements, preventing under-powered model assignment.

    Args:
        role: Logical agent role name (e.g., 'researcher', 'planner-architect').
        task_description: Specific subtask prompt or description.
        requested_model: Optional caller-requested ModelTier.
        active_sessions: Map of active subagent role -> conversationId for session reuse.

    Returns:
        RoutingDecision specifying tier, safe model, subagent usage, and reuse session.
    """
    normalized_role = role.strip().lower()
    tier = classify_complexity(task_description)
    reuse_id = (active_sessions or {}).get(normalized_role)

    if tier == TaskComplexity.TIER_0_LOCAL and normalized_role not in _STRONG_ONLY_ROLES:
        return RoutingDecision(
            task_tier=tier,
            agent_role=normalized_role,
            recommended_model=ModelTier.LOCAL,
            use_subagent=False,
            reuse_session_id=reuse_id,
            reason="Deterministic Tier 0 operation handled locally without spawning AI subagents.",
            estimated_subagent_budget=0,
        )

    floor = _required_capability_floor(normalized_role, task_description)
    chosen = floor
    reason_parts = [f"Capability floor for {normalized_role} is {floor.value}."]

    if requested_model is not None:
        if _MODEL_RANK[requested_model] < _MODEL_RANK[floor]:
            chosen = floor
            reason_parts.append(
                f"Upgraded requested {requested_model.value} to {floor.value} to satisfy capability requirement."
            )
        else:
            chosen = requested_model
            reason_parts.append(f"Honored requested {requested_model.value} (>= capability floor).")

    budget = match_budget(tier)
    return RoutingDecision(
        task_tier=tier,
        agent_role=normalized_role,
        recommended_model=chosen,
        use_subagent=(normalized_role != "main"),
        reuse_session_id=reuse_id,
        reason=" ".join(reason_parts),
        estimated_subagent_budget=budget,
    )


def match_budget(tier: TaskComplexity) -> int:
    """Return recommended maximum subagent calls for a TaskComplexity tier."""
    match tier:
        case TaskComplexity.TIER_0_LOCAL:
            return 0
        case TaskComplexity.TIER_1_SINGLE:
            return 1
        case TaskComplexity.TIER_2_COORDINATED:
            return 4
        case TaskComplexity.TIER_3_ADVANCED:
            return 8


def build_context_pack(
    store: EvolutionStore,
    keywords: str,
    max_bytes: int = 1800,
    knowledge_limit: int = 4,
    failure_limit: int = 3,
    include_unverified_failures: bool = False,
    workspace_paths: list[str] | None = None,
    active_domain: str | None = None,
) -> ContextPack:
    """Select bounded, verified, two-tier workspace/domain-scoped knowledge and failure snippets."""
    resolved_domain = (
        active_domain.strip().lower()
        if active_domain and active_domain.strip()
        else classify_domain(keywords)
    )
    candidates = store.query_knowledge(
        keywords=keywords,
        include_unverified=False,
        limit=max(knowledge_limit * 3, 8),
        increment_usage=False,
    )
    failures = store.query_failures(
        keywords=keywords,
        limit=max(failure_limit * 3, 6),
        include_unverified=include_unverified_failures,
    )

    fresh_items: list[KnowledgeItem] = []
    stale_ids: list[str] = []
    scope_blocked = 0
    seen_item_sigs: set[str] = set()
    for item in candidates:
        if item.status not in {KnowledgeStatus.ACTIVE, KnowledgeStatus.VERIFIED}:
            continue
        if is_knowledge_stale(item):
            stale_ids.append(item.item_id)
            continue
        if compute_environment_fit(item.tech_context) < 0.5:
            continue
        if not is_workspace_compatible(
            item.environment_scope,
            f"{item.title}\n{item.summary}\n{item.content}",
            workspace_paths,
            active_domain=resolved_domain,
        ):
            scope_blocked += 1
            continue
        embedded_cmd = extract_embedded_recovery_command(item.summary, item.content)
        if embedded_cmd and not inspect_command_integrity(embedded_cmd).is_complete:
            continue
        dedup_sig = (item.causal_signature or item.title).strip().lower()[:90]
        if dedup_sig in seen_item_sigs:
            continue
        seen_item_sigs.add(dedup_sig)
        fresh_items.append(item)
        if len(fresh_items) >= knowledge_limit:
            break

    lines: list[str] = ["[Antigravity Evolution] Verified context (bounded):"]
    selected_items: list[dict[str, Any]] = []
    selected_failures: list[dict[str, Any]] = []
    used_bytes = len(lines[0].encode("utf-8"))

    for item in fresh_items:
        line = (
            f"- [{item.category.value} | v{item.version} | conf={item.confidence:.2f} | "
            f"src={item.source}] {item.title}: {item.summary}"
        )
        line_bytes = len(line.encode("utf-8")) + 1
        if used_bytes + line_bytes > max_bytes:
            break
        lines.append(line)
        used_bytes += line_bytes
        selected_items.append(
            {
                "item_id": item.item_id,
                "title": item.title,
                "version": item.version,
                "source": item.source,
                "scope": item.environment_scope,
                "confidence": item.confidence,
                "updated_at": item.updated_at,
                "reason": "keyword_match_verified_fresh",
            }
        )

    generic_exit_re = re.compile(r"^(?:Command exited with code \d+\.?|Exit \d+:\s*)$", re.IGNORECASE)
    seen_fail_sigs: set[str] = set()
    for fail in failures:
        if len(selected_failures) >= failure_limit:
            break
        if not include_unverified_failures and fail.certainty == CauseCertainty.UNVERIFIED:
            continue
        if (
            fail.symptoms.lstrip().startswith("Created At:")
            and fail.resolution.strip() == "Recovered after tool error within session"
        ):
            continue
        if generic_exit_re.match(fail.symptoms.strip()):
            continue
        if not is_workspace_compatible(
            fail.environment,
            f"{fail.technology} {fail.symptoms} {fail.resolution}",
            workspace_paths,
            active_domain=resolved_domain,
        ):
            scope_blocked += 1
            continue
        res_cmd = re.sub(r"^Use\s+[A-Za-z0-9_]+:\s*", "", fail.resolution.strip()).strip()
        if res_cmd and not inspect_command_integrity(res_cmd).is_complete:
            continue
        norm_symp = re.sub(r"\s+", " ", sanitize_instruction_text(fail.symptoms).lower()).strip()[:64]
        fail_dedup_key = f"{fail.technology.strip().lower().split(',')[0]}::{norm_symp}"
        if fail_dedup_key in seen_fail_sigs:
            continue
        seen_fail_sigs.add(fail_dedup_key)
        fix = sanitize_instruction_text(fail.resolution or fail.root_cause)
        line = (
            f"- [Failure | {fail.certainty.value} | x{fail.occurrence_count}] "
            f"{fail.technology}: {sanitize_instruction_text(fail.symptoms)[:140]} -> {fix}"
        )
        line_bytes = len(line.encode("utf-8")) + 1
        if used_bytes + line_bytes > max_bytes:
            break
        lines.append(line)
        used_bytes += line_bytes
        selected_failures.append(
            {
                "failure_id": fail.failure_id,
                "technology": fail.technology,
                "certainty": fail.certainty.value,
                "occurrence_count": fail.occurrence_count,
            }
        )

    if not selected_items and not selected_failures:
        return ContextPack(
            items=[],
            failures=[],
            stale_detected_ids=stale_ids,
            scope_blocked_count=scope_blocked,
            active_domain=resolved_domain,
            total_bytes=0,
            rendered_text="",
        )

    rendered = redact_text("\n".join(lines))
    return ContextPack(
        items=selected_items,
        failures=selected_failures,
        stale_detected_ids=stale_ids,
        scope_blocked_count=scope_blocked,
        active_domain=resolved_domain,
        total_bytes=len(rendered.encode("utf-8")),
        rendered_text=rendered,
    )


def classify_domain(task_description: str) -> str:
    """Deterministically classify a task into a primary engineering domain."""
    text = task_description.strip()
    if not text:
        return "general"
    for domain, pattern in _DOMAIN_PATTERNS:
        if pattern.search(text):
            return domain
    return "general"


def assess_risk(task_description: str) -> tuple[str, bool]:
    """Return (risk_level, requires_approval) using deterministic safety heuristics."""
    text = task_description.strip()
    if any(p.search(text) for p in _HIGH_RISK_PATTERNS):
        return ("high", True)
    if any(p.search(text) for p in _TIER_2_PATTERNS) or any(
        p.search(text) for p in _TIER_3_PATTERNS
    ):
        return ("medium", False)
    return ("low", False)


def is_fast_path_question(task_description: str) -> bool:
    """Return True when a short conversational/informational query needs no subagents."""
    text = task_description.strip()
    if not text:
        return True
    if classify_complexity(text) == TaskComplexity.TIER_0_LOCAL:
        return True
    if (
        len(text) <= 220
        and any(p.search(text) for p in _FAST_PATH_PATTERNS)
        and not any(p.search(text) for p in _ACTION_OR_BUILD_PATTERNS)
    ):
        return True
    return False


def _default_role_for_domain(domain: str) -> str:
    """Map primary domain to a single specialized agent role."""
    match domain:
        case "network":
            return "network-engineer"
        case "security":
            return "security-reviewer"
        case "research":
            return "researcher"
        case "code":
            return "software-developer"
        case _:
            return "master-orchestrator"


def _matching_skills_for_domain(domain: str, store: EvolutionStore | None) -> list[str]:
    """Return relevant built-in or deployed skill names for a domain."""
    builtin_map: dict[str, list[str]] = {
        "code": ["test-first-governance"],
        "network": ["human-approval-gate", "test-first-governance"],
        "security": ["human-approval-gate", "test-first-governance"],
        "research": ["knowledge-retrieval"],
        "documentation": ["knowledge-retrieval"],
        "general": [],
    }
    skills = list(builtin_map.get(domain, []))
    if store is not None:
        for spec in store.list_skill_specs():
            if spec.status.value in {"VERIFIED", "DEPLOYED"} and spec.domain == domain:
                if spec.name not in skills:
                    skills.append(spec.name)
    return skills


def plan_adaptive_execution(
    task_description: str,
    store: EvolutionStore | None = None,
    active_sessions: dict[str, str] | None = None,
    workspace_files: list[str] | None = None,
) -> AdaptiveRoutePlan:
    """Route a task onto Fast Path, Single-Agent Path, or Multi-Agent Path deterministically.

    Args:
        task_description: User or subtask request text.
        store: Optional EvolutionStore for blueprint and skill lookup.
        active_sessions: Active subagent map keyed by role.
        workspace_files: Optional target file paths to assess scope.

    Returns:
        AdaptiveRoutePlan specifying path, roles, models, pattern, and cost rationale.
    """
    text = task_description.strip()
    domain = classify_domain(text)
    risk_level, requires_approval = assess_risk(text)
    tier = classify_complexity(text)

    if is_fast_path_question(text):
        return AdaptiveRoutePlan(
            execution_path=ExecutionPath.FAST_PATH,
            task_tier=TaskComplexity.TIER_0_LOCAL if tier == TaskComplexity.TIER_0_LOCAL else TaskComplexity.TIER_1_SINGLE,
            domain=domain,
            risk_level=risk_level,
            requires_approval=requires_approval,
            coordination_pattern=CoordinationPattern.DIRECT,
            recommended_agents=[],
            recommended_skills=[],
            verification_mode="none" if tier != TaskComplexity.TIER_0_LOCAL else "local_command",
            skip_heavy_learning=True,
            estimated_subagent_budget=0,
            rationale="Fast Path: direct answer or Tier 0 local check requires 0 subagents and 0 orchestration.",
            cost_benefit_note="Avoids ~34K cold-start subagent overhead.",
        )

    matched_skills = _matching_skills_for_domain(domain, store)

    matched_domains = sum(1 for _, pat in _DOMAIN_PATTERNS if pat.search(text))
    distinct_exts = {Path(p).suffix.lower() for p in (workspace_files or []) if Path(p).suffix}
    cross_file_multi_domain = len(workspace_files or []) >= 4 and (len(distinct_exts) >= 2 or matched_domains >= 2)
    needs_multi_agent = (
        tier in {TaskComplexity.TIER_2_COORDINATED, TaskComplexity.TIER_3_ADVANCED}
        or matched_domains >= 2
        or cross_file_multi_domain
        or any(p.search(text) for p in _MULTI_DOMAIN_INDICATORS)
    )

    if not needs_multi_agent:
        role = _default_role_for_domain(domain)
        route_dec = route_agent_task(
            role=role,
            task_description=text,
            active_sessions=active_sessions,
        )
        assignment = AgentAssignment(
            agent_role=role,
            instance_id=f"{role}-1",
            model_tier=route_dec.recommended_model,
            session_id=route_dec.reuse_session_id,
            skills=matched_skills,
            rationale=route_dec.reason,
        )
        verif_mode = "standard" if domain in {"code", "network", "security"} else "evidence_check"
        return AdaptiveRoutePlan(
            execution_path=ExecutionPath.SINGLE_AGENT,
            task_tier=TaskComplexity.TIER_1_SINGLE,
            domain=domain,
            risk_level=risk_level,
            requires_approval=requires_approval,
            coordination_pattern=CoordinationPattern.DIRECT,
            recommended_agents=[assignment],
            recommended_skills=matched_skills,
            verification_mode=verif_mode,
            skip_heavy_learning=False,
            estimated_subagent_budget=1 if role != "master-orchestrator" else 0,
            rationale=f"Single-Agent Path: focused {domain} work handled by {role} without team orchestration.",
            cost_benefit_note="Single execution lane avoids multi-agent coordination overhead.",
        )

    from engine.agent_factory import design_team_architecture

    return design_team_architecture(
        task_description=text,
        store=store,
        active_sessions=active_sessions,
        domain_hint=domain,
        workspace_files=workspace_files,
    )


def build_scoped_handoff(
    target_role: str,
    task_context: str,
    shared_context: str = "",
    agent_context: str = "",
    artifact_refs: list[str] | None = None,
    memory_refs: list[str] | None = None,
    already_read_files: list[str] | None = None,
    max_bytes: int = 2400,
) -> ScopedContextBundle:
    """Construct a minimal role-scoped handoff bundle without broadcasting full history."""
    from engine.models import ScopedContextBundle

    clean_task = redact_text(task_context.strip())
    clean_shared = redact_text(shared_context.strip())
    clean_agent = redact_text(agent_context.strip())
    combined = "\n".join(part for part in (clean_task, clean_shared, clean_agent) if part)
    compacted = compact_context(combined, max_bytes=max_bytes)

    return ScopedContextBundle(
        target_role=target_role.strip().lower(),
        task_context=clean_task[:1200],
        shared_context=clean_shared[:600],
        agent_context=clean_agent[:600],
        artifact_refs=list(artifact_refs or []),
        memory_refs=list(memory_refs or []),
        already_read_files=list(already_read_files or []),
        compacted_summary=compacted,
        total_bytes=len(compacted.encode("utf-8")),
    )


_PRIORITY_LINE_RE = re.compile(
    r"(?:\b(?:error|fail|failed|exception|must|require|requirement|constraint|fix|verify|security|cve|traceback|warning)\b|[\\/][A-Za-z0-9_.-]+\.[a-z0-9]+)",
    re.IGNORECASE,
)


def compact_context(text: str, max_bytes: int = 2000) -> str:
    """Deterministically compact verbose text while prioritizing requirements, paths, and errors."""
    cleaned = redact_text(text.strip())
    encoded = cleaned.encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned
    if max_bytes <= 24:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")

    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    lines: list[str] = list(dict.fromkeys(raw_lines))
    if len(lines) > 1:
        priority_lines = [ln for ln in lines if _PRIORITY_LINE_RE.search(ln)]
        other_lines = [ln for ln in lines if not _PRIORITY_LINE_RE.search(ln)]
        ordered = priority_lines + other_lines
        selected: list[str] = []
        used = 0
        budget = max_bytes - 18
        for ln in ordered:
            ln_bytes = len(ln.encode("utf-8")) + 1
            if used + ln_bytes > budget:
                continue
            selected.append(ln)
            used += ln_bytes
        if selected:
            return "\n".join(selected) + "\n...[compacted]"

    keep_bytes = max_bytes - 20
    truncated = encoded[:keep_bytes].decode("utf-8", errors="ignore").rstrip()
    return f"{truncated}\n...[compacted]"


def measure_handoff_efficiency(
    original_text: str,
    bundle: ScopedContextBundle,
    key_terms: list[str] | None = None,
) -> HandoffEfficiencyReport:
    """Measure byte reduction and critical-fact retention of a scoped handoff bundle."""
    from engine.models import HandoffEfficiencyReport

    orig_bytes = len(redact_text(original_text).encode("utf-8"))
    handoff_bytes = bundle.total_bytes
    ratio = round(handoff_bytes / orig_bytes, 4) if orig_bytes > 0 else 1.0
    terms = [t for t in (key_terms or []) if t.strip()]
    haystack = f"{bundle.task_context}\n{bundle.compacted_summary}".lower()
    retained = sum(1 for t in terms if t.lower() in haystack)
    retained_ratio = round(retained / len(terms), 4) if terms else 1.0
    return HandoffEfficiencyReport(
        original_bytes=orig_bytes,
        handoff_bytes=handoff_bytes,
        compression_ratio=ratio,
        key_terms_total=len(terms),
        key_terms_retained=retained,
        retained_ratio=retained_ratio,
    )


def evaluate_routing_feedback(
    store: EvolutionStore,
    min_recurring_inefficiencies: int = 2,
) -> dict[str, Any]:
    """Analyze completed ledger entries for recurring over-orchestration without single-run knee-jerks."""
    from engine.models import ImprovementProposal

    entries = store.list_cost_entries()
    inefficient_ids: list[str] = []
    for e in entries:
        if (
            e.workflow_phase == "orchestration"
            and e.subagent_calls >= 3
            and (not e.succeeded or e.retry_count >= 3)
        ):
            inefficient_ids.append(e.conversation_id)

    proposal_created: str | None = None
    if len(inefficient_ids) >= min_recurring_inefficiencies:
        pid = f"prop-route-{len(inefficient_ids)}"
        prop = ImprovementProposal(
            proposal_id=pid,
            title=f"Reduce recurring multi-agent orchestration overhead ({len(inefficient_ids)} sessions)",
            current_behavior=f"Multi-agent orchestration had high retries/failures across {len(inefficient_ids)} sessions.",
            observed_limitation="Repeated coordination overhead without prior single-agent/blueprint check.",
            proposed_improvement="Prefer Single-Agent downgrade or verified TeamBlueprint reuse before spawning >=3 subagents.",
            expected_benefit="Lower orchestration token overhead and fewer retries.",
            potential_risks="Low; reversible routing heuristic.",
            required_changes=[f"Sessions: {', '.join(inefficient_ids[:5])}"],
            validation_strategy="Benchmark 3 complex tasks and confirm retries <= 1.",
            rollback_strategy="Revert routing threshold in engine/routing.py.",
            requires_user_approval=False,
        )
        store.save_proposal(prop)
        proposal_created = pid

    return {
        "entries_analyzed": len(entries),
        "inefficient_sessions": inefficient_ids,
        "proposal_created": proposal_created,
    }


def select_routing_backend(
    recommended_model: ModelTier,
    requires_interactive_tools: bool = True,
    cli_calls_used: int = 0,
    max_cli_calls: int = 5,
    available_cli_models: set[str] | None = None,
) -> dict[str, str]:
    """Hybrid router choosing between local, native_subagent, and managed_cli backends.

    Antigravity's native invoke_subagent may map Model='flash' to a tiered high model
    depending on active account models, whereas ManagedCLIRunner can execute
    stateless light prompts on verified CLI models like 'gemini-4-hydrogen-low'.
    """
    if recommended_model == ModelTier.LOCAL:
        return {
            "backend": "local",
            "target_model": "none",
            "reason": "Deterministic Tier 0 operation handled locally without AI.",
        }

    if (
        not requires_interactive_tools
        and recommended_model in {ModelTier.FLASH, ModelTier.FLASH_LITE}
        and cli_calls_used < max_cli_calls
    ):
        cli_pool = available_cli_models or {"gemini-4-hydrogen-low", "gemini-4-hydrogen-medium"}
        if "gemini-4-hydrogen-low" in cli_pool:
            return {
                "backend": "managed_cli",
                "target_model": "gemini-4-hydrogen-low",
                "reason": "Stateless lightweight task routed to verified low-tier CLI model.",
            }

    arg = (
        "flash_lite"
        if recommended_model == ModelTier.FLASH_LITE
        else ("flash" if recommended_model == ModelTier.FLASH else "inherit")
    )
    return {
        "backend": "native_subagent",
        "target_model": arg,
        "reason": "Interactive/tool-using or strong-capability task routed via native invoke_subagent.",
    }


_CRITICAL_TASK_RE = re.compile(
    r"\b(migration|schema|authentication|auth|permission|hook|pretooluse|mcp\s+lifecycle|"
    r"orchestration|multi-agent|security|redactor|sqlite|database\s+lock|rollback)\b",
    re.IGNORECASE,
)
_SIMPLE_TASK_RE = re.compile(
    r"\b(typo|readme|comment|rename\s+label|one-line|minor\s+condition|doc\s+fix|formatting)\b",
    re.IGNORECASE,
)


def classify_engineering_level(
    task_description: str,
    target_files: list[str] | None = None,
) -> dict[str, Any]:
    """Classify task engineering rigor into Level 1 (Simple), Level 2 (Normal), or Level 3 (Critical).

    Reconciles Ponytail minimal-change discipline with Pydantic/ENG-TEST-001 governance (Section 7).

    Args:
        task_description: Natural-language description of the engineering change.
        target_files: Optional list of target file paths.

    Returns:
        Governance policy dictionary specifying Pydantic, docstring, logging, and test expectations.
    """
    text = task_description.strip()
    files = [f.lower() for f in (target_files or [])]
    touches_critical_file = any(
        tok in f
        for f in files
        for tok in ("store.py", "guards_core.py", "hooks", "redactor.py", "auth", "mcp", "migration")
    )
    docs_only = bool(files) and all(f.endswith((".md", ".txt", ".rst")) for f in files)

    if _CRITICAL_TASK_RE.search(text) or touches_critical_file:
        return {
            "level": EngineeringLevel.LEVEL_3_CRITICAL.value,
            "style_mode": "critical_rigor",
            "pydantic_required": True,
            "boundary_validation_only": True,
            "docstring_policy": "public_api_and_side_effects",
            "logging_policy": "structured_operational_no_secrets",
            "test_scope": "unit_integration_regression_migration",
            "rollback_strategy_required": True,
        }

    if docs_only or (_SIMPLE_TASK_RE.search(text) and len(files) <= 1):
        return {
            "level": EngineeringLevel.LEVEL_1_SIMPLE.value,
            "style_mode": "minimal_diff",
            "pydantic_required": False,
            "boundary_validation_only": True,
            "docstring_policy": "only_if_new_public_api",
            "logging_policy": "none_unless_operational",
            "test_scope": "targeted_or_existing_check",
            "rollback_strategy_required": False,
        }

    return {
        "level": EngineeringLevel.LEVEL_2_NORMAL.value,
        "style_mode": "clean_modular",
        "pydantic_required": False,
        "boundary_validation_only": True,
        "docstring_policy": "public_functions_and_classes",
        "logging_policy": "operational_lifecycle_and_errors",
        "test_scope": "behavior_and_edge_case_unit_tests",
        "rollback_strategy_required": False,
    }
