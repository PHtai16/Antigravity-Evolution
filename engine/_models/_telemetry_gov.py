"""Domain Pydantic v2 models loaded lazily on demand via engine.models."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from engine._models._core import AgentAssignment
from engine._models._primitives import (
    _SAFE_RECORD_ID_RE,
    utc_now_iso,
    AgentLifecycleState,
    ArtifactKind,
    CauseCertainty,
    CoordinationPattern,
    EngineeringLevel,
    ExecutionPath,
    FailureCategory,
    GitDeliveryState,
    IntakeClarityStatus,
    KnowledgeCategory,
    KnowledgeStatus,
    LeaseMode,
    LeaseStatus,
    ModelTier,
    RuntimeTaskStatus,
    SkillLifecycleStatus,
    TaskComplexity,
    TaskLifecycleStage,
    TelemetryRecordKind,
    UsageSource,
    VerificationLevel,
)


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

    @field_validator("skill_id")
    @classmethod
    def _validate_safe_skill_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _SAFE_RECORD_ID_RE.match(cleaned):
            raise ValueError(f"Invalid skill_id {value!r}: must match ^[A-Za-z0-9_.:-]+$")
        return cleaned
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
    child_conversation_id: str = ""
    owned_paths: list[str] = Field(default_factory=list)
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


class ResourceLease(BaseModel):
    """Dynamic file or resource lock acquired atomically by an active conversation."""

    model_config = ConfigDict(extra="forbid")

    lease_id: str
    resource_path: str
    conversation_id: str
    parent_conversation_id: str = ""
    agent_role: str = ""
    lease_mode: LeaseMode = LeaseMode.WRITE
    status: LeaseStatus = LeaseStatus.ACTIVE
    ttl_seconds: int = Field(default=900, ge=1)
    acquired_at: str = Field(default_factory=utc_now_iso)
    released_at: str | None = None


class ResourceConflict(BaseModel):
    """Audit record created whenever concurrent subagents contend for a locked resource."""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    resource_path: str
    holder_conversation_id: str
    requester_conversation_id: str
    parent_conversation_id: str = ""
    resolution_action: str = "deny_serialize"
    created_at: str = Field(default_factory=utc_now_iso)


class LeaseAcquisitionOutcome(BaseModel):
    """Result returned by EvolutionStore.acquire_resource_lease."""

    model_config = ConfigDict(extra="forbid")

    granted: bool
    lease: ResourceLease | None = None
    conflict: ResourceConflict | None = None
    reason: str = ""


class TelemetryLedgerEntry(BaseModel):
    """Unified non-destructive event-typed telemetry row preserving all 3 legacy event semantics."""

    model_config = ConfigDict(extra="forbid")

    ledger_id: str
    record_kind: TelemetryRecordKind
    legacy_source_table: str
    legacy_source_id: str
    conversation_id: str
    task_id: str = ""
    agent_name: str
    model_name: str = ""
    requested_model: str = "UNKNOWN"
    resolved_model: str = "UNKNOWN"
    actual_execution_model: str = "UNKNOWN"
    provider: str = "antigravity"
    skill_name: str = ""
    workflow_phase: str = ""
    task_category: str = ""
    token_source: UsageSource = UsageSource.UNAVAILABLE
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_read_tokens: int | None = Field(default=None, ge=0)
    cache_write_tokens: int | None = Field(default=None, ge=0)
    model_calls: int = Field(default=0, ge=0)
    subagent_calls: int = Field(default=0, ge=0)
    step_count: int = Field(default=0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    duplicate_reads: int = Field(default=0, ge=0)
    loop_count: int = Field(default=0, ge=0)
    local_ops: int = Field(default=0, ge=0)
    knowledge_reused: int = Field(default=0, ge=0)
    context_bytes: int = Field(default=0, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    succeeded: bool | None = None
    test_passed: bool | None = None
    qa_rejected: bool = False
    status: str = ""
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    actual_cost: float | None = Field(default=None, ge=0.0)
    notes: str = ""
    start_time: str = ""
    end_time: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class EvolutionBudgetEntry(BaseModel):
    """Per-operation self-evolution budget and scope-isolation ledger record."""

    model_config = ConfigDict(extra="forbid")

    budget_id: str
    conversation_id: str = ""
    operation_kind: str
    scope: str = "global"
    rollouts: int = Field(default=0, ge=0)
    improvement_stages: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    items_evaluated: int = Field(default=0, ge=0)
    items_promoted: int = Field(default=0, ge=0)
    items_rejected: int = Field(default=0, ge=0)
    items_blocked_by_scope: int = Field(default=0, ge=0)
    context_bytes_injected: int = Field(default=0, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class EvolutionBudgetSummary(BaseModel):
    """Aggregated budget ledger summary across self-improvement and retrieval passes."""

    model_config = ConfigDict(extra="forbid")

    total_entries: int = 0
    total_rollouts: int = 0
    total_improvement_stages: int = 0
    total_retries: int = 0
    total_llm_calls: int = 0
    total_items_evaluated: int = 0
    total_items_promoted: int = 0
    total_items_rejected: int = 0
    total_scope_blocks: int = 0
    total_context_bytes_injected: int = 0
    promotion_acceptance_rate: float | None = None
    zero_llm_ratio: float | None = None
    by_operation: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_scope: dict[str, dict[str, int]] = Field(default_factory=dict)



