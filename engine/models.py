"""Pydantic v2 data models for Antigravity Evolution with PEP 562 lazy schema loading."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from engine._models._primitives import (
    _SAFE_RECORD_ID_RE,
    utc_now_iso,
    AgentLifecycleState, ArtifactKind, CauseCertainty, CoordinationPattern, EngineeringLevel, ExecutionPath, FailureCategory, GitDeliveryState, IntakeClarityStatus, KnowledgeCategory, KnowledgeStatus, ModelTier, RuntimeTaskStatus, SkillLifecycleStatus, TaskComplexity, TaskLifecycleStage, UsageSource, VerificationLevel,
)

if TYPE_CHECKING:
    from engine._models._core import AdaptiveRoutePlan, AgentAssignment, BudgetConfig, ContextPack, FailurePattern, HookInput, HookToolCall, IntakeClarityAssessment, KnowledgeItem, RoutingDecision, SessionState
    from engine._models._learning import BatchLearningReport, CausalLinkAssessment, CausalRecoveryLesson, CommandIntegrityResult, ExperienceRecord, ImprovementProposal, KnowledgeVersion, LearningEffectivenessReport, LearningEvent, MaintenanceReport
    from engine._models._telemetry_gov import AgentMetricRecord, ApprovalAuditRecord, CLIRunOutcome, CompletionGateResult, CostLedgerEntry, DisagreementRecord, HandoffEfficiencyReport, RollbackAuditRecord, RuntimeTaskNode, ScopedContextBundle, SkillGapReport, SkillSpec, TeamBlueprint, UsageRecord, UsageReport, VerificationCriterion

_LAZY_MODEL_MODULES: dict[str, str] = {'AdaptiveRoutePlan': '_core', 'AgentAssignment': '_core', 'BudgetConfig': '_core', 'ContextPack': '_core', 'FailurePattern': '_core', 'HookInput': '_core', 'HookToolCall': '_core', 'IntakeClarityAssessment': '_core', 'KnowledgeItem': '_core', 'RoutingDecision': '_core', 'SessionState': '_core', 'BatchLearningReport': '_learning', 'CausalLinkAssessment': '_learning', 'CausalRecoveryLesson': '_learning', 'CommandIntegrityResult': '_learning', 'ExperienceRecord': '_learning', 'ImprovementProposal': '_learning', 'KnowledgeVersion': '_learning', 'LearningEffectivenessReport': '_learning', 'LearningEvent': '_learning', 'MaintenanceReport': '_learning', 'AgentMetricRecord': '_telemetry_gov', 'ApprovalAuditRecord': '_telemetry_gov', 'CLIRunOutcome': '_telemetry_gov', 'CompletionGateResult': '_telemetry_gov', 'CostLedgerEntry': '_telemetry_gov', 'DisagreementRecord': '_telemetry_gov', 'HandoffEfficiencyReport': '_telemetry_gov', 'RollbackAuditRecord': '_telemetry_gov', 'RuntimeTaskNode': '_telemetry_gov', 'ScopedContextBundle': '_telemetry_gov', 'SkillGapReport': '_telemetry_gov', 'SkillSpec': '_telemetry_gov', 'TeamBlueprint': '_telemetry_gov', 'UsageRecord': '_telemetry_gov', 'UsageReport': '_telemetry_gov', 'VerificationCriterion': '_telemetry_gov'}

__all__ = ['AdaptiveRoutePlan', 'AgentAssignment', 'AgentLifecycleState', 'AgentMetricRecord', 'ApprovalAuditRecord', 'ArtifactKind', 'BatchLearningReport', 'BudgetConfig', 'CLIRunOutcome', 'CausalLinkAssessment', 'CausalRecoveryLesson', 'CauseCertainty', 'CommandIntegrityResult', 'CompletionGateResult', 'ContextPack', 'CoordinationPattern', 'CostLedgerEntry', 'DisagreementRecord', 'EngineeringLevel', 'ExecutionPath', 'ExperienceRecord', 'FailureCategory', 'FailurePattern', 'GitDeliveryState', 'HandoffEfficiencyReport', 'HookInput', 'HookToolCall', 'ImprovementProposal', 'IntakeClarityAssessment', 'IntakeClarityStatus', 'KnowledgeCategory', 'KnowledgeItem', 'KnowledgeStatus', 'KnowledgeVersion', 'LearningEffectivenessReport', 'LearningEvent', 'MaintenanceReport', 'ModelTier', 'RollbackAuditRecord', 'RoutingDecision', 'RuntimeTaskNode', 'RuntimeTaskStatus', 'ScopedContextBundle', 'SessionState', 'SkillGapReport', 'SkillLifecycleStatus', 'SkillSpec', 'TaskComplexity', 'TaskLifecycleStage', 'TeamBlueprint', 'UsageRecord', 'UsageReport', 'UsageSource', 'VerificationCriterion', 'VerificationLevel', '_SAFE_RECORD_ID_RE', 'utc_now_iso']


def __getattr__(name: str) -> Any:
    """Lazily load domain Pydantic model classes on first access without upfront compilation."""
    submod_name = _LAZY_MODEL_MODULES.get(name)
    if submod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f"engine._models.{submod_name}")
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return full list of public enums, helpers, and lazy model classes."""
    return list(__all__)
