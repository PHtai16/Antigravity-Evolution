"""Zero-Pydantic primitive enums and timestamp helpers for Antigravity Evolution."""

from datetime import datetime, timezone
from enum import Enum
import re

_SAFE_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")


def utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


class ArtifactKind(str, Enum):
    """Distinct v3.0 learning data types preventing conflation of events with rules."""

    EXPERIENCE = "EXPERIENCE"
    OBSERVATION = "OBSERVATION"
    KNOWLEDGE = "KNOWLEDGE"
    RECOVERY_RULE = "RECOVERY_RULE"
    SKILL = "SKILL"
    GLOBAL_RULE = "GLOBAL_RULE"


class FailureCategory(str, Enum):
    """Fine-grained failure taxonomy for evidence-based causal recovery matching."""

    TOOL_INVOCATION_REJECTED = "tool_invocation_rejected"
    AGENT_ALREADY_RUNNING = "agent_already_running"
    MISSING_DEPENDENCY = "missing_dependency"
    INVALID_ARGUMENT = "invalid_argument"
    SYNTAX_ERROR = "syntax_error"
    PATH_ERROR = "path_error"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    NETWORK_FAILURE = "network_failure"
    TEST_FAILURE = "test_failure"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    CONFIGURATION_MISMATCH = "configuration_mismatch"
    CONTEXT_MISMATCH = "context_mismatch"
    UNKNOWN_FAILURE = "unknown_failure"


class KnowledgeCategory(str, Enum):
    """Classification buckets for extracted engineering knowledge."""

    EXPERIENCE = "experience"
    OBSERVATION = "observation"
    FAILURE_PATTERN = "failure_pattern"
    TECHNICAL = "technical"
    RECOVERY_RULE = "recovery_rule"
    WORKFLOW = "workflow"
    SKILL_CANDIDATE = "skill_candidate"
    RULE_CANDIDATE = "rule_candidate"
    USER_PREFERENCE = "user_preference"


class KnowledgeStatus(str, Enum):
    """Lifecycle verification states for stored knowledge items (v3.0 + v2 compatible)."""

    COLLECTED = "COLLECTED"
    NORMALIZED = "NORMALIZED"
    CANDIDATE = "CANDIDATE"
    VALIDATED = "VALIDATED"
    VERIFIED = "VERIFIED"
    ACTIVE = "ACTIVE"
    REJECTED = "REJECTED"
    STALE = "STALE"
    CONFLICTED = "CONFLICTED"
    QUARANTINED = "QUARANTINED"
    REVOKED = "REVOKED"
    RAW = "RAW"
    UNDER_REVIEW = "UNDER_REVIEW"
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


class AgentLifecycleState(str, Enum):
    """Managed lifecycle states for subagent workers (Section 5.3)."""

    CREATED = "CREATED"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TaskLifecycleStage(str, Enum):
    """Standardized end-to-end task execution workflow stages (Section 9.1)."""

    INTAKE = "INTAKE"
    CLASSIFICATION = "CLASSIFICATION"
    PLANNING = "PLANNING"
    EXECUTION = "EXECUTION"
    INTEGRATION = "INTEGRATION"
    VERIFICATION = "VERIFICATION"
    COMPLETION = "COMPLETION"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    NEEDS_HUMAN_APPROVAL = "NEEDS_HUMAN_APPROVAL"
    CANCELLED = "CANCELLED"


class EngineeringLevel(str, Enum):
    """Proportional engineering rigor tiers reconciling Ponytail and Pydantic/ENG-TEST-001 (Section 7.2)."""

    LEVEL_1_SIMPLE = "level_1_simple"
    LEVEL_2_NORMAL = "level_2_normal"
    LEVEL_3_CRITICAL = "level_3_critical"


class GitDeliveryState(str, Enum):
    """Explicit Git delivery milestones never conflated into generic 'completed' (Section 9.4)."""

    LOCAL_IMPLEMENTED = "LOCAL_IMPLEMENTED"
    LOCAL_TESTED = "LOCAL_TESTED"
    COMMITTED = "COMMITTED"
    PUSHED = "PUSHED"
    REMOTE_VERIFIED = "REMOTE_VERIFIED"


class IntakeClarityStatus(str, Enum):
    """Requirement clarity classification before mutation execution (v3.1 Intake Gate)."""

    CLEAR_TO_EXECUTE = "clear_to_execute"
    AMBIGUOUS_NEEDS_CLARIFICATION = "ambiguous_needs_clarification"
    RISKY_ASSUMPTION_NEEDS_CHALLENGE = "risky_assumption_needs_challenge"


class LeaseMode(str, Enum):
    """Access lock mode for dynamic file/resource leases across parallel subagents."""

    READ = "READ"
    WRITE = "WRITE"


class LeaseStatus(str, Enum):
    """Lifecycle states for dynamic subagent resource leases."""

    ACTIVE = "ACTIVE"
    RELEASED = "RELEASED"
    EXPIRED = "EXPIRED"


class TelemetryRecordKind(str, Enum):
    """Distinct semantic event types stored inside the unified telemetry_ledger."""

    AGENT_PERFORMANCE = "AGENT_PERFORMANCE"
    RESOURCE_CONSUMPTION = "RESOURCE_CONSUMPTION"
    PHASE_COST_ATTRIBUTION = "PHASE_COST_ATTRIBUTION"



