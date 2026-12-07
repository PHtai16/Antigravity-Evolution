"""Pydantic v2 data models for Antigravity Evolution."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


class KnowledgeCategory(str, Enum):
    """Classification buckets for extracted engineering knowledge."""

    EXPERIENCE = "experience"
    FAILURE_PATTERN = "failure_pattern"
    TECHNICAL = "technical"
    WORKFLOW = "workflow"
    SKILL_CANDIDATE = "skill_candidate"
    RULE_CANDIDATE = "rule_candidate"
    USER_PREFERENCE = "user_preference"


class KnowledgeStatus(str, Enum):
    """Lifecycle verification states for stored knowledge items."""

    RAW = "RAW"
    UNDER_REVIEW = "UNDER_REVIEW"
    VERIFIED = "VERIFIED"
    DEPRECATED = "DEPRECATED"
    INVALID = "INVALID"
    SUPERSEDED = "SUPERSEDED"


class CauseCertainty(str, Enum):
    """Certainty classification for root-cause analysis."""

    CONFIRMED = "confirmed"
    PROBABLE = "probable"
    UNVERIFIED = "unverified"


class ModelTier(str, Enum):
    """Execution capability tiers mapped to local logic or Antigravity model profiles."""

    LOCAL = "local"
    FLASH_LITE = "flash_lite"
    FLASH = "flash"
    STRONG = "strong"


class TaskComplexity(str, Enum):
    """Dynamic activation tiers from deterministic local work to multi-agent coordination."""

    TIER_0_LOCAL = "tier_0_local"
    TIER_1_SINGLE = "tier_1_single"
    TIER_2_COORDINATED = "tier_2_coordinated"
    TIER_3_ADVANCED = "tier_3_advanced"


class UsageSource(str, Enum):
    """Provenance of token and cost figures so missing telemetry is never fabricated."""

    MEASURED = "measured"
    PROVIDER_REPORTED = "provider_reported"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


class KnowledgeItem(BaseModel):
    """Persistent, versioned knowledge item stored in the evolution database."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    title: str = Field(min_length=1, max_length=200)
    category: KnowledgeCategory
    status: KnowledgeStatus = KnowledgeStatus.RAW
    summary: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = Field(default="transcript_analyzer")
    tech_context: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    certainty: CauseCertainty = CauseCertainty.UNVERIFIED
    verification_evidence: str = ""
    known_limitations: str = ""
    usage_count: int = Field(default=0, ge=0)
    helpful_count: int = Field(default=0, ge=0)
    ineffective_count: int = Field(default=0, ge=0)
    version: int = Field(default=1, ge=1)
    content_hash: str = ""
    source_commit: str = ""
    file_hashes: dict[str, str] = Field(default_factory=dict)
    ttl_hours: int | None = Field(default=None, ge=1)
    staleness_checked_at: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    last_verified_at: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class KnowledgeVersion(BaseModel):
    """Historical snapshot of a knowledge item for audit and rollback."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    version: int = Field(ge=1)
    title: str
    status: KnowledgeStatus
    summary: str
    content: str
    change_description: str
    reason: str
    validation_result: str = ""
    snapshot_json: str
    created_at: str = Field(default_factory=utc_now_iso)


class FailurePattern(BaseModel):
    """Structured failure intelligence entry preventing repeated mistakes."""

    model_config = ConfigDict(extra="forbid")

    failure_id: str
    environment: str = "windows"
    technology: str
    symptoms: str
    root_cause: str
    certainty: CauseCertainty = CauseCertainty.UNVERIFIED
    failed_approaches: list[str] = Field(default_factory=list)
    resolution: str = ""
    verification_method: str = ""
    applicability_conditions: str = ""
    known_limitations: str = ""
    related_items: list[str] = Field(default_factory=list)
    occurrence_count: int = Field(default=1, ge=1)
    created_at: str = Field(default_factory=utc_now_iso)


class ExperienceRecord(BaseModel):
    """Selective execution experience extracted from a session transcript."""

    model_config = ConfigDict(extra="forbid")

    experience_id: str
    conversation_id: str
    objective: str
    category: str = "general"
    tools_used: list[str] = Field(default_factory=list)
    subagents_used: list[str] = Field(default_factory=list)
    errors_encountered: list[str] = Field(default_factory=list)
    recoveries: list[str] = Field(default_factory=list)
    tests_executed: bool = False
    outcome: str = "unknown"
    verification_evidence: str = ""
    environment_info: str = ""
    meaningful_learning: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class ImprovementProposal(BaseModel):
    """Structured workflow or reliability improvement proposal."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    title: str
    current_behavior: str
    observed_limitation: str
    proposed_improvement: str
    expected_benefit: str
    potential_risks: str
    required_changes: list[str] = Field(default_factory=list)
    validation_strategy: str
    rollback_strategy: str
    requires_user_approval: bool = False
    status: str = "proposed"
    approved_content_hash: str = ""
    approved_by: str = ""
    approved_at: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class AgentMetricRecord(BaseModel):
    """Observed execution metrics for a specialized agent role."""

    model_config = ConfigDict(extra="forbid")

    metric_id: str
    agent_name: str
    conversation_id: str
    task_category: str = "general"
    model_name: str = ""
    succeeded: bool
    test_passed: bool | None = None
    qa_rejected: bool = False
    retry_count: int = Field(default=0, ge=0)
    step_count: int = Field(default=0, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cache_read_tokens: int | None = Field(default=None, ge=0)
    subagent_calls: int = Field(default=0, ge=0)
    duplicate_reads: int = Field(default=0, ge=0)
    loop_count: int = Field(default=0, ge=0)
    knowledge_reused: int = Field(default=0, ge=0)
    context_bytes: int = Field(default=0, ge=0)
    local_ops: int = Field(default=0, ge=0)
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class MaintenanceReport(BaseModel):
    """Audit summary produced by store maintenance checks."""

    model_config = ConfigDict(extra="forbid")

    total_items: int
    verified_items: int
    raw_items: int
    duplicate_groups: list[list[str]] = Field(default_factory=list)
    stale_raw_ids: list[str] = Field(default_factory=list)
    stale_verified_ids: list[str] = Field(default_factory=list)
    invalid_references: list[str] = Field(default_factory=list)
    active_proposals: int = 0
    checked_at: str = Field(default_factory=utc_now_iso)


class RoutingDecision(BaseModel):
    """Deterministic routing decision balancing capability requirements and quota cost."""

    model_config = ConfigDict(extra="forbid")

    task_tier: TaskComplexity
    agent_role: str
    recommended_model: ModelTier
    use_subagent: bool
    reuse_session_id: str | None = None
    reason: str
    estimated_subagent_budget: int = Field(default=0, ge=0)


class ContextPack(BaseModel):
    """Bounded, freshness-verified context selection bundle for SessionStart or briefs."""

    model_config = ConfigDict(extra="forbid")

    items: list[dict[str, Any]] = Field(default_factory=list)
    failures: list[dict[str, Any]] = Field(default_factory=list)
    stale_detected_ids: list[str] = Field(default_factory=list)
    total_bytes: int = Field(default=0, ge=0)
    rendered_text: str = ""


class UsageRecord(BaseModel):
    """Per-call or per-session usage telemetry record for Global AI Usage Governance."""

    model_config = ConfigDict(extra="forbid")

    record_id: str
    provider: str = "antigravity"
    model: str = ""
    agent_name: str = "master-orchestrator"
    task_id: str = ""
    session_id: str = ""
    start_time: str = Field(default_factory=utc_now_iso)
    end_time: str = Field(default_factory=utc_now_iso)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_read_tokens: int | None = Field(default=None, ge=0)
    token_source: UsageSource = UsageSource.UNAVAILABLE
    requested_model: str = "UNKNOWN"
    resolved_model: str = "UNKNOWN"
    actual_execution_model: str = "UNKNOWN"
    estimated_cost: float | None = Field(default=None, ge=0.0)
    actual_cost: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    status: str = "completed"


class BudgetConfig(BaseModel):
    """Configurable budget and circuit-breaker thresholds for execution governance."""

    model_config = ConfigDict(extra="forbid")

    max_subagent_calls: int = Field(default=6, ge=0)
    max_concurrent_subagents: int = Field(default=3, ge=1)
    max_invocations_per_turn: int = Field(default=60, ge=1)
    max_consecutive_errors: int = Field(default=4, ge=1)
    max_same_tool_retries: int = Field(default=3, ge=1)
    max_duplicate_reads: int = Field(default=2, ge=1)
    max_routing_denies: int = Field(default=2, ge=1)
    max_cli_calls_per_session: int = Field(default=5, ge=0)
    max_cli_retries: int = Field(default=2, ge=0)
    max_learning_ai_calls: int = Field(default=0, ge=0)
    available_subagent_models: list[str] = Field(
        default_factory=lambda: ["inherit", "flash_lite", "flash", "pro"]
    )


class SessionState(BaseModel):
    """Persistent per-conversation execution guard state."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    subagent_calls: int = Field(default=0, ge=0)
    cli_calls: int = Field(default=0, ge=0)
    active_subagents: dict[str, str] = Field(default_factory=dict)
    seen_file_reads: dict[str, int] = Field(default_factory=dict)
    consecutive_errors: int = Field(default=0, ge=0)
    routing_denies: int = Field(default=0, ge=0)
    last_tool_signature: str = ""
    repeat_signature_count: int = Field(default=0, ge=0)
    circuit_open: bool = False
    halt_reason: str = ""
    knowledge_reused_ids: list[str] = Field(default_factory=list)
    execution_path: str = "single_agent"
    active_team_blueprint_id: str = ""
    active_task_ids: list[str] = Field(default_factory=list)
    skill_loaded_ids: list[str] = Field(default_factory=list)
    compacted_turns: int = Field(default=0, ge=0)
    verification_pending: bool = False
    updated_at: str = Field(default_factory=utc_now_iso)


class LearningEvent(BaseModel):
    """Local event queued on task/tool milestones for batch learning."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    conversation_id: str
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    processed: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class BatchLearningReport(BaseModel):
    """Summary of a local or escalated batch-learning pass."""

    model_config = ConfigDict(extra="forbid")

    processed_events: int = 0
    experiences_saved: int = 0
    knowledge_captured: int = 0
    failures_recorded: int = 0
    proposals_created: int = 0
    stale_deprecated: int = 0
    ai_calls_used: int = 0
    skipped_reason: str = ""


class UsageReport(BaseModel):
    """Aggregated usage and efficiency report without fabricated quota claims."""

    model_config = ConfigDict(extra="forbid")

    total_usage_records: int = 0
    total_runs: int = 0
    total_subagent_calls: int = 0
    total_steps: int = 0
    total_retries: int = 0
    total_duplicate_reads: int = 0
    total_loops: int = 0
    total_local_ops: int = 0
    total_knowledge_reused: int = 0
    measured_input_tokens: int = 0
    measured_output_tokens: int = 0
    measured_cache_read_tokens: int = 0
    cache_hit_ratio: float | None = None
    local_vs_ai_ratio: float | None = None
    by_agent: list[dict[str, Any]] = Field(default_factory=list)
    account_quota_remaining: str = "UNAVAILABLE"
    telemetry_note: str = (
        "Antigravity runtime does not expose account 5h/weekly quota percentages via local CLI or hooks."
    )


class CLIRunOutcome(BaseModel):
    """Result returned by ManagedCLIRunner for controlled agy execution."""

    model_config = ConfigDict(extra="forbid")

    succeeded: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    retry_count: int = 0
    error_class: str = ""
    session_id: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None


class HookToolCall(BaseModel):
    """Tool call payload nested inside PreToolUse / PostToolUse hook input."""

    model_config = ConfigDict(extra="allow")

    id: str = ""
    name: str = ""
    args: dict[str, Any] = Field(default_factory=dict)


class HookInput(BaseModel):
    """Standard camelCase stdin JSON payload passed by Antigravity lifecycle hooks."""

    model_config = ConfigDict(extra="allow")

    conversationId: str = ""
    workspacePaths: list[str] = Field(default_factory=list)
    transcriptPath: str = ""
    artifactDirectoryPath: str = ""
    modelName: str = ""
    lastUserInput: str = ""
    hookEventName: str = ""
    cwd: str = ""
    stepIdx: int = 0
    invocationNum: int = 0
    initialNumSteps: int = 0
    toolCall: HookToolCall | None = None
    error: str = ""
    executionNum: int = 0
    terminationReason: str = ""
    fullyIdle: bool = True
    continuationActive: bool = False


class ExecutionPath(str, Enum):
    """Adaptive execution path chosen before invoking agents."""

    FAST_PATH = "fast_path"
    SINGLE_AGENT = "single_agent"
    MULTI_AGENT = "multi_agent"


class CoordinationPattern(str, Enum):
    """Supported multi-agent team coordination topologies."""

    DIRECT = "direct"
    PIPELINE = "pipeline"
    FAN_OUT_FAN_IN = "fan_out_fan_in"
    EXPERT_POOL = "expert_pool"
    PRODUCER_REVIEWER = "producer_reviewer"
    SUPERVISOR = "supervisor"
    HIERARCHICAL = "hierarchical"


class VerificationLevel(str, Enum):
    """Honest verification status distinguishing offline, live, and blocked outcomes."""

    UNIT_VERIFIED = "UNIT_VERIFIED"
    INTEGRATION_VERIFIED = "INTEGRATION_VERIFIED"
    OFFLINE_VERIFIED = "OFFLINE_VERIFIED"
    LIVE_VERIFIED = "LIVE_VERIFIED"
    LIVE_ACCEPTANCE_PASSED = "LIVE_ACCEPTANCE_PASSED"
    BLOCKED = "BLOCKED"
    NOT_TESTED = "NOT_TESTED"


class SkillLifecycleStatus(str, Enum):
    """Gated lifecycle states for Skill Factory artifacts."""

    CANDIDATE = "CANDIDATE"
    DRAFT = "DRAFT"
    TESTED = "TESTED"
    VERIFIED = "VERIFIED"
    DEPLOYED = "DEPLOYED"
    DEPRECATED = "DEPRECATED"
    ROLLED_BACK = "ROLLED_BACK"


class RuntimeTaskStatus(str, Enum):
    """Execution states for DAG task nodes managed by RuntimeCoordinator."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELED = "canceled"


class AgentAssignment(BaseModel):
    """Role, instance, configuration, session, and skill assignment for one agent slot."""

    model_config = ConfigDict(extra="forbid")

    agent_role: str
    instance_id: str
    model_tier: ModelTier
    configuration_notes: str = ""
    session_id: str | None = None
    memory_refs: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    owned_paths: list[str] = Field(default_factory=list)
    workspace_mode: str = "inherit"
    depends_on: list[str] = Field(default_factory=list)
    rationale: str = ""


class TeamBlueprint(BaseModel):
    """Reusable, versioned multi-agent team configuration stored in evolution.db."""

    model_config = ConfigDict(extra="forbid")

    blueprint_id: str
    name: str
    domain: str
    complexity: TaskComplexity
    coordination_pattern: CoordinationPattern
    roles: list[str] = Field(default_factory=list)
    assignments: list[AgentAssignment] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    verification_mode: str = "standard"
    rationale: str = ""
    verified: bool = False
    version: int = Field(default=1, ge=1)
    success_count: int = Field(default=0, ge=0)
    failure_count: int = Field(default=0, ge=0)
    avg_tokens: int | None = Field(default=None, ge=0)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class AdaptiveRoutePlan(BaseModel):
    """Full adaptive routing decision choosing Fast Path, Single-Agent, or Multi-Agent."""

    model_config = ConfigDict(extra="forbid")

    execution_path: ExecutionPath
    task_tier: TaskComplexity
    domain: str = "general"
    risk_level: str = "low"
    requires_approval: bool = False
    coordination_pattern: CoordinationPattern = CoordinationPattern.DIRECT
    recommended_agents: list[AgentAssignment] = Field(default_factory=list)
    recommended_skills: list[str] = Field(default_factory=list)
    verification_mode: str = "none"
    reuse_blueprint_id: str | None = None
    skip_heavy_learning: bool = False
    estimated_subagent_budget: int = Field(default=0, ge=0)
    routing_backend: str = "native_subagent"
    rationale: str = ""
    cost_benefit_note: str = ""


class ScopedContextBundle(BaseModel):
    """Minimal role-scoped context avoiding broadcasting full history to every agent."""

    model_config = ConfigDict(extra="forbid")

    target_role: str
    task_context: str
    shared_context: str = ""
    agent_context: str = ""
    artifact_refs: list[str] = Field(default_factory=list)
    memory_refs: list[str] = Field(default_factory=list)
    already_read_files: list[str] = Field(default_factory=list)
    compacted_summary: str = ""
    total_bytes: int = Field(default=0, ge=0)


class SkillSpec(BaseModel):
    """Complete 12-section versioned skill specification managed by Skill Factory."""

    model_config = ConfigDict(extra="forbid")

    skill_id: str
    name: str
    purpose: str
    scope: str
    triggers: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    procedure: list[str] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)
    anti_patterns: list[str] = Field(default_factory=list)
    error_handling: list[str] = Field(default_factory=list)
    test_cases: list[str] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)
    changelog: list[str] = Field(default_factory=list)
    status: SkillLifecycleStatus = SkillLifecycleStatus.DRAFT
    domain: str = "general"
    source_item_id: str = ""
    body_hash: str = ""
    cost_benefit_evidence: str = ""
    test_evidence: str = ""
    skill_path: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class SkillGapReport(BaseModel):
    """Result of checking whether a task requires creating a new skill."""

    model_config = ConfigDict(extra="forbid")

    gap_detected: bool
    domain: str
    matched_existing_skills: list[str] = Field(default_factory=list)
    recommended_action: str
    reason: str
    estimated_reuse_value: str = "low"


class RuntimeTaskNode(BaseModel):
    """Single task node inside a Multi-Agent Runtime DAG."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    conversation_id: str
    parent_task_id: str = ""
    title: str
    agent_role: str
    instance_id: str = ""
    model_tier: ModelTier = ModelTier.FLASH
    dependencies: list[str] = Field(default_factory=list)
    status: RuntimeTaskStatus = RuntimeTaskStatus.PENDING
    workspace_mode: str = "inherit"
    runtime_layer: str = "plugin_managed"
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=2, ge=0)
    checkpoint_data: dict[str, Any] = Field(default_factory=dict)
    artifact_refs: list[str] = Field(default_factory=list)
    result_summary: str = ""
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class VerificationCriterion(BaseModel):
    """Single verifiable acceptance check for a domain task."""

    model_config = ConfigDict(extra="forbid")

    name: str
    required: bool = True
    passed: bool | None = None
    evidence: str = ""
    notes: str = ""


class DisagreementRecord(BaseModel):
    """Structured resolution record when two or more agents disagree."""

    model_config = ConfigDict(extra="forbid")

    topic: str
    positions: dict[str, str] = Field(default_factory=dict)
    evidence_by_agent: dict[str, str] = Field(default_factory=dict)
    resolution_method: str = "evidence_weighted_arbitration"
    winning_position: str = ""
    unresolved_gaps: list[str] = Field(default_factory=list)
    resolved: bool = False


class CompletionGateResult(BaseModel):
    """Final Verification Engine gate decision preventing fake PASS claims."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    conversation_id: str
    domain: str
    passed: bool
    verification_level: VerificationLevel
    criteria: list[VerificationCriterion] = Field(default_factory=list)
    adversarial_findings: list[str] = Field(default_factory=list)
    disagreements: list[DisagreementRecord] = Field(default_factory=list)
    unresolved_limitations: list[str] = Field(default_factory=list)
    summary: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class CostLedgerEntry(BaseModel):
    """Non-double-counted cost and usage record broken down by phase, agent, and skill."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str
    conversation_id: str
    task_id: str = ""
    agent_name: str = "master-orchestrator"
    model: str = "unknown"
    requested_model: str = "UNKNOWN"
    resolved_model: str = "UNKNOWN"
    actual_execution_model: str = "UNKNOWN"
    skill_name: str = ""
    workflow_phase: str = "execution"
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cache_read_tokens: int | None = Field(default=None, ge=0)
    cache_write_tokens: int | None = Field(default=None, ge=0)
    token_source: UsageSource = UsageSource.UNAVAILABLE
    model_calls: int = Field(default=0, ge=0)
    subagent_calls: int = Field(default=0, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    succeeded: bool = True
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    created_at: str = Field(default_factory=utc_now_iso)


class ApprovalAuditRecord(BaseModel):
    """Immutable audit log entry for every approval or rejection decision."""

    model_config = ConfigDict(extra="forbid")

    audit_id: str
    proposal_id: str
    content_hash: str
    actor: str
    session_id: str = ""
    decision: str
    reason: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class RollbackAuditRecord(BaseModel):
    """Structured audit record for any component or schema rollback."""

    model_config = ConfigDict(extra="forbid")

    rollback_id: str
    target_type: str
    target_id: str
    previous_version: int
    new_version: int
    previous_state: str
    current_state: str
    reason: str
    verified: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class HandoffEfficiencyReport(BaseModel):
    """Measured compression and critical-fact retention for context handoff."""

    model_config = ConfigDict(extra="forbid")

    original_bytes: int = Field(ge=0)
    handoff_bytes: int = Field(ge=0)
    compression_ratio: float = Field(ge=0.0)
    key_terms_total: int = Field(ge=0)
    key_terms_retained: int = Field(ge=0)
    retained_ratio: float = Field(ge=0.0, le=1.0)


class CausalRecoveryLesson(BaseModel):
    """Structured causal error-and-recovery lesson extracted from a session transcript."""

    model_config = ConfigDict(extra="forbid")

    lesson_id: str
    tool_name: str
    workspace_tag: str = "windows"
    failed_action: str
    error_symptom: str
    recovery_action: str
    verified_by_tests: bool = False


