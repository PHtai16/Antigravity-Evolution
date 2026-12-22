"""Domain Pydantic v2 models loaded lazily on demand via engine.models."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    ModelTier,
    RuntimeTaskStatus,
    SkillLifecycleStatus,
    TaskComplexity,
    TaskLifecycleStage,
    UsageSource,
    VerificationLevel,
)


class KnowledgeItem(BaseModel):
    """Persistent, versioned knowledge item stored in the evolution database."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    title: str = Field(min_length=1, max_length=200)

    @field_validator("item_id")
    @classmethod
    def _validate_safe_item_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _SAFE_RECORD_ID_RE.match(cleaned):
            raise ValueError(f"Invalid item_id {value!r}: must match ^[A-Za-z0-9_.:-]+$")
        return cleaned
    category: KnowledgeCategory
    artifact_kind: ArtifactKind = ArtifactKind.KNOWLEDGE
    failure_category: str = ""
    causal_signature: str = ""
    source_session_id: str = ""
    status: KnowledgeStatus = KnowledgeStatus.RAW
    summary: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = Field(default="transcript_analyzer")
    tech_context: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    verification_score: float = Field(default=0.5, ge=0.0, le=1.0)
    environment_fit: float = Field(default=1.0, ge=0.0, le=1.0)
    environment_scope: str = "windows"
    related_item_ids: list[str] = Field(default_factory=list)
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
    scope_blocked_count: int = Field(default=0, ge=0)
    active_domain: str = ""
    total_bytes: int = Field(default=0, ge=0)
    rendered_text: str = ""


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
    parent_conversation_id: str = ""
    child_conversation_ids: list[str] = Field(default_factory=list)
    subagent_owned_paths: dict[str, list[str]] = Field(default_factory=dict)
    last_transcript_line: int = Field(default=0, ge=0)
    last_transcript_byte_offset: int = Field(default=0, ge=0)
    prompt_turn_count: int = Field(default=0, ge=0)
    intake_clarified: bool = False
    updated_at: str = Field(default_factory=utc_now_iso)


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
    toolResponse: Any = None
    executionNum: int = 0
    terminationReason: str = ""
    fullyIdle: bool = True
    continuationActive: bool = False


class IntakeClarityAssessment(BaseModel):
    """Deterministic assessment of whether a new task prompt needs Socratic clarification first."""

    model_config = ConfigDict(extra="forbid")

    status: IntakeClarityStatus
    should_pause_before_mutation: bool = False
    allow_readonly_recon_limit: int = Field(default=3, ge=0)
    missing_dimensions: list[str] = Field(default_factory=list)
    challenge_points: list[str] = Field(default_factory=list)
    guidance_hint: str = ""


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

