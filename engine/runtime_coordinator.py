"""Advanced Multi-Agent Runtime coordinator and honest Antigravity capability registry."""

from typing import Any
import uuid

from engine.models import (
    AdaptiveRoutePlan,
    AgentAssignment,
    BudgetConfig,
    RuntimeTaskNode,
    RuntimeTaskStatus,
)
from engine.redactor import redact_text
from engine.store import EvolutionStore


def get_runtime_capabilities() -> dict[str, dict[str, str]]:
    """Return an explicit, honest map of Antigravity runtime vs plugin capabilities."""
    return {
        "native": {
            "invoke_subagent": "Spawn subagent with TypeName, Role, Prompt, Model(inherit|flash_lite|flash|pro), Workspace(inherit|branch|share)",
            "send_message": "Reuse an active subagent conversationId without cold start",
            "manage_subagents": "List or terminate active direct subagents (list|kill|kill_all)",
            "define_subagent": "Register dynamic per-conversation subagent types",
            "run_workflow": "Execute Python orchestration scripts with parallel/pipeline/phase primitives",
            "swarm": "Shared board multi-agent workers with share/branch workspaces",
            "lifecycle_hooks": "SessionStart, PreInvocation, PreToolUse, PostToolUse, Stop via hooks.json",
            "cli": "agy.exe with --model, --effort, --conversation/--resume, --output-format json|stream-json, conversations compact",
        },
        "hook_enforced": {
            "fast_path_guard": "SessionStart & Stop skip heavy context/learning on Fast Path queries",
            "model_routing_deny": "PreToolUse denies omitted/inherit Model on lightweight tasks so caller passes flash/flash_lite",
            "capability_floor": "PreToolUse denies downgrading planner-architect/security-reviewer/complex tasks below STRONG",
            "duplicate_read_block": "PreToolUse denies >2 identical read_file ranges without intervening edits",
            "concurrency_and_budget": "PreToolUse enforces max_subagent_calls, max_concurrent_subagents, and active role reuse",
            "circuit_breaker": "PreInvocation terminates turn on consecutive errors, repeated signatures, or turn cap",
            "eng_test_001_stop": "Stop returns continue reminder if code files edited without test execution",
            "human_approval_001": "PreToolUse enforces ask/force_ask on destructive or protected config/infra actions",
        },
        "plugin_managed": {
            "adaptive_router": "Deterministic Fast Path / Single-Agent / Multi-Agent classification",
            "agent_factory": "Dynamic team composition, 6 coordination patterns, and verified blueprint reuse",
            "skill_factory": "Gap detection, 12-section draft generation, independent testing, and version rollback",
            "runtime_dag": "Persistent DAG task nodes, dependency tracking, checkpoints, resume, and cancel",
            "verification_engine": "Domain criteria, adversarial review, disagreement arbitration, Completion Gate",
            "cost_ledger": "Phase/agent/skill cost tracking without double-counting",
        },
        "unsupported": {
            "pretooluse_model_overwrite": "Antigravity binds subagent Model prior to PreToolUse overwrite (must use deny + explicit Model)",
            "account_quota_api": "5h/weekly account quota percentages are UNAVAILABLE locally",
            "cache_write_telemetry": "Not exposed in local transcript.jsonl steps unless runtime adds it",
            "isolated_subagent_inner_hooks": "Subagent-internal tool calls in isolated processes may not update parent state",
        },
    }


def validate_file_ownership(assignments: list[AgentAssignment]) -> list[str]:
    """Detect overlapping write ownership across concurrent producer subagents (Section 5.1).

    Args:
        assignments: Planned AgentAssignment entries in a multi-agent team.

    Returns:
        List of human-readable conflict descriptions; empty when file ownership is disjoint.
    """
    owners_by_path: dict[str, list[str]] = {}
    for assign in assignments:
        for raw_path in assign.owned_paths:
            norm = raw_path.strip().replace("\\", "/").lower()
            if norm:
                owners_by_path.setdefault(norm, []).append(assign.instance_id or assign.agent_role)

    conflicts: list[str] = []
    for path_key, owners in sorted(owners_by_path.items()):
        unique_owners = sorted(set(owners))
        if len(unique_owners) > 1:
            conflicts.append(
                f"Overlapping file ownership on '{path_key}' across agents: {', '.join(unique_owners)}"
            )
    return conflicts


def create_execution_plan(
    store: EvolutionStore,
    conversation_id: str,
    plan: AdaptiveRoutePlan,
    parent_task_id: str = "",
) -> list[RuntimeTaskNode]:
    """Materialize an AdaptiveRoutePlan into persistent DAG RuntimeTaskNode entries."""
    ownership_conflicts = validate_file_ownership(plan.recommended_agents)
    if ownership_conflicts:
        raise ValueError(f"Cannot materialize plan with file ownership conflicts: {ownership_conflicts}")
    cid = conversation_id or "default"
    role_to_task_id: dict[str, str] = {}
    nodes: list[RuntimeTaskNode] = []

    for idx, assignment in enumerate(plan.recommended_agents, start=1):
        task_id = f"task-{cid[:8]}-{idx}-{uuid.uuid4().hex[:6]}"
        role_to_task_id[assignment.instance_id] = task_id

    for idx, assignment in enumerate(plan.recommended_agents, start=1):
        task_id = role_to_task_id[assignment.instance_id]
        deps = [
            role_to_task_id[dep]
            for dep in assignment.depends_on
            if dep in role_to_task_id
        ]
        node = RuntimeTaskNode(
            task_id=task_id,
            conversation_id=cid,
            parent_task_id=parent_task_id,
            title=f"{assignment.agent_role} ({plan.coordination_pattern.value})",
            agent_role=assignment.agent_role,
            instance_id=assignment.instance_id,
            model_tier=assignment.model_tier,
            dependencies=deps,
            status=RuntimeTaskStatus.PENDING,
            workspace_mode=assignment.workspace_mode,
            runtime_layer="native" if assignment.agent_role != "master-orchestrator" else "plugin_managed",
            checkpoint_data={
                "skills": assignment.skills,
                "owned_paths": assignment.owned_paths,
                "session_id": assignment.session_id or "",
            },
        )
        nodes.append(store.save_runtime_task(node))
    return nodes


def get_ready_tasks(
    store: EvolutionStore,
    conversation_id: str,
    budget: BudgetConfig | None = None,
) -> list[RuntimeTaskNode]:
    """Return PENDING tasks whose dependencies are COMPLETED, bounded by concurrency cap."""
    cfg = budget or BudgetConfig()
    tasks = store.list_runtime_tasks(conversation_id)
    by_id = {t.task_id: t for t in tasks}
    running_count = sum(1 for t in tasks if t.status == RuntimeTaskStatus.RUNNING)
    slots = max(0, cfg.max_concurrent_subagents - running_count)
    if slots == 0:
        return []

    ready: list[RuntimeTaskNode] = []
    for task in tasks:
        if task.status != RuntimeTaskStatus.PENDING:
            continue
        deps_satisfied = all(
            dep_id in by_id and by_id[dep_id].status == RuntimeTaskStatus.COMPLETED
            for dep_id in task.dependencies
        )
        if deps_satisfied:
            ready.append(task)
            if len(ready) >= slots:
                break
    return ready


def transition_task(
    store: EvolutionStore,
    task_id: str,
    status: RuntimeTaskStatus,
    result_summary: str = "",
    artifact_refs: list[str] | None = None,
    checkpoint_update: dict[str, Any] | None = None,
) -> RuntimeTaskNode:
    """Transition a RuntimeTaskNode state safely and persist artifacts/checkpoints."""
    task = store.get_runtime_task(task_id)
    if task is None:
        raise KeyError(f"Runtime task {task_id!r} not found.")
    task.status = status
    if result_summary:
        task.result_summary = redact_text(result_summary[:1000])
    if artifact_refs:
        task.artifact_refs = sorted(set([*task.artifact_refs, *artifact_refs]))
    if checkpoint_update:
        task.checkpoint_data = {**task.checkpoint_data, **checkpoint_update}
    return store.save_runtime_task(task)


def record_retry_or_fail(
    store: EvolutionStore,
    task_id: str,
    error_message: str,
) -> RuntimeTaskNode:
    """Apply controlled retry up to max_retries, otherwise mark FAILED and block dependents."""
    task = store.get_runtime_task(task_id)
    if task is None:
        raise KeyError(f"Runtime task {task_id!r} not found.")
    task.error_message = redact_text(error_message[:500])
    if task.retry_count < task.max_retries:
        task.retry_count += 1
        task.status = RuntimeTaskStatus.PENDING
        task.checkpoint_data = {**task.checkpoint_data, "last_error": task.error_message}
        return store.save_runtime_task(task)

    task.status = RuntimeTaskStatus.FAILED
    saved = store.save_runtime_task(task)
    # Block downstream tasks waiting on this failed node
    for candidate in store.list_runtime_tasks(task.conversation_id):
        if task.task_id in candidate.dependencies and candidate.status == RuntimeTaskStatus.PENDING:
            candidate.status = RuntimeTaskStatus.BLOCKED
            candidate.error_message = f"Upstream dependency {task.task_id} failed."
            store.save_runtime_task(candidate)
    return saved


def cancel_obsolete_tasks(
    store: EvolutionStore,
    conversation_id: str,
    reason: str = "Canceled by coordinator",
) -> list[RuntimeTaskNode]:
    """Cancel any PENDING or BLOCKED tasks in a conversation without touching completed work."""
    canceled: list[RuntimeTaskNode] = []
    for task in store.list_runtime_tasks(conversation_id):
        if task.status in {RuntimeTaskStatus.PENDING, RuntimeTaskStatus.BLOCKED}:
            task.status = RuntimeTaskStatus.CANCELED
            task.error_message = redact_text(reason)
            canceled.append(store.save_runtime_task(task))
    return canceled


def resume_plan(
    store: EvolutionStore,
    conversation_id: str,
    budget: BudgetConfig | None = None,
) -> dict[str, Any]:
    """Recover an interrupted DAG by returning completed artifacts and next ready tasks."""
    tasks = store.list_runtime_tasks(conversation_id)
    # Reset interrupted RUNNING tasks back to PENDING if retries remain
    for task in tasks:
        if task.status == RuntimeTaskStatus.RUNNING:
            task.status = RuntimeTaskStatus.PENDING
            task.checkpoint_data = {**task.checkpoint_data, "resumed": True}
            store.save_runtime_task(task)

    refreshed = store.list_runtime_tasks(conversation_id)
    ready = get_ready_tasks(store, conversation_id, budget=budget)
    completed = [t for t in refreshed if t.status == RuntimeTaskStatus.COMPLETED]
    failed = [t for t in refreshed if t.status == RuntimeTaskStatus.FAILED]
    return {
        "conversation_id": conversation_id,
        "total_tasks": len(refreshed),
        "completed_task_ids": [t.task_id for t in completed],
        "failed_task_ids": [t.task_id for t in failed],
        "ready_task_ids": [t.task_id for t in ready],
        "artifacts": sorted({ref for t in completed for ref in t.artifact_refs}),
    }
