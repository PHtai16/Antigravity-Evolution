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

    @field_validator("proposal_id")
    @classmethod
    def _validate_safe_proposal_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _SAFE_RECORD_ID_RE.match(cleaned):
            raise ValueError(f"Invalid proposal_id {value!r}: must match ^[A-Za-z0-9_.:-]+$")
        return cleaned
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
    failure_category: str = FailureCategory.UNKNOWN_FAILURE.value
    artifact_kind: ArtifactKind = ArtifactKind.RECOVERY_RULE
    target_status: KnowledgeStatus = KnowledgeStatus.VERIFIED
    pattern_confidence: float = Field(default=0.78, ge=0.0, le=1.0)
    verification_score: float = Field(default=0.70, ge=0.0, le=1.0)
    environment_fit: float = Field(default=1.0, ge=0.0, le=1.0)
    causal_signature: str = ""
    evidence_summary: str = ""


class CommandIntegrityResult(BaseModel):
    """Deterministic validation result checking whether a command/instruction is untruncated."""

    model_config = ConfigDict(extra="forbid")

    is_complete: bool
    reasons: list[str] = Field(default_factory=list)
    has_session_uuid: bool = False
    has_ephemeral_scratch: bool = False


class CausalLinkAssessment(BaseModel):
    """Evidence-based assessment deciding whether step B actually fixed failed step A."""

    model_config = ConfigDict(extra="forbid")

    is_causal: bool
    failure_category: FailureCategory
    artifact_kind: ArtifactKind = ArtifactKind.OBSERVATION
    target_status: KnowledgeStatus = KnowledgeStatus.CANDIDATE
    pattern_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    verification_score: float = Field(default=0.2, ge=0.0, le=1.0)
    environment_fit: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_reasons: list[str] = Field(default_factory=list)
    rejection_reason: str = ""


class LearningEffectivenessReport(BaseModel):
    """Honest quality and reuse metrics for the Causal Learning Engine (Section 3.9)."""

    model_config = ConfigDict(extra="forbid")

    total_knowledge_items: int = 0
    active_items: int = 0
    verified_items: int = 0
    candidate_or_validated_items: int = 0
    quarantined_or_rejected_items: int = 0
    revoked_items: int = 0
    stale_items: int = 0
    conflicted_items: int = 0
    recovery_success_rate: float | None = None
    false_positive_learning_rate: float = 0.0
    knowledge_reuse_rate: float = 0.0
    knowledge_rejection_rate: float = 0.0
    stale_knowledge_rate: float = 0.0
    duplicate_knowledge_rate: float = 0.0
    context_token_overhead_avg_bytes: int = 0
    misapplied_recovery_count: int = 0
    repeated_error_after_learning_count: int = 0
    test_verified_recovery_ratio: float = 0.0


class ContrastiveCandidate(BaseModel):
    """Structured candidate snapshot compared blindly during contrastive promotion evaluation."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    role: str = "challenger"
    version: int = Field(default=1, ge=1)
    summary: str = ""
    content: str = ""
    scope: str = "global"
    step_count: int = Field(default=0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    tests_passed: bool = False
    test_case_count: int = Field(default=0, ge=0)
    helpful_count: int = Field(default=0, ge=0)
    ineffective_count: int = Field(default=0, ge=0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    verification_score: float = Field(default=0.5, ge=0.0, le=1.0)
    has_complete_commands: bool = True
    has_project_leakage: bool = False
    has_untrusted_override: bool = False


class ContrastiveEvaluationResult(BaseModel):
    """Auditable outcome of an anonymized baseline-vs-challenger contrastive evaluation."""

    model_config = ConfigDict(extra="forbid")

    evaluation_id: str
    target_type: str
    target_id: str
    scope: str = "global"
    blind_order: list[str] = Field(default_factory=list)
    blind_mapping: dict[str, str] = Field(default_factory=dict)
    winning_slot: str = "TIE"
    winner: str = "tie"
    promote_challenger: bool = False
    baseline_score: float = Field(default=0.0, ge=0.0, le=1.0)
    challenger_score: float = Field(default=0.0, ge=0.0, le=1.0)
    score_delta: float = 0.0
    min_margin: float = Field(default=0.03, ge=0.0, le=1.0)
    axis_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    why: str = ""
    experience_lesson: str = ""
    created_at: str = Field(default_factory=utc_now_iso)

