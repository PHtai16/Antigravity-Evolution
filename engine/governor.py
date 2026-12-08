"""Global AI Usage Governor, PreToolUse/PreInvocation guards, and managed CLI runner."""

from collections.abc import Callable
import json
import logging
from pathlib import Path
import re
import subprocess
import time
from typing import Any
import uuid

from engine.guards_core import (
    AGY_CLI_RE as _AGY_CLI_RE,
    PROTECTED_DELEGATION_PROMPT_RE as _PROTECTED_DELEGATION_PROMPT_RE,
    check_safety_gates as _shared_check_safety_gates,
    classify_cli_error,
)
from engine.models import (
    BudgetConfig,
    CLIRunOutcome,
    CostLedgerEntry,
    HookInput,
    ModelTier,
    RuntimeTaskNode,
    RuntimeTaskStatus,
    SessionState,
    TaskComplexity,
    UsageRecord,
    UsageReport,
    UsageSource,
    utc_now_iso,
)
from engine.redactor import redact_text
from engine.routing import route_agent_task
from engine.store import EvolutionStore

logger = logging.getLogger(__name__)

_PARALLEL_SHARDABLE_ROLES: frozenset[str] = frozenset({
    "software-developer",
    "network-engineer",
})

_SUBAGENT_UUID_RE = re.compile(
    r'"conversationId"\s*:\s*"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"',
    re.IGNORECASE,
)
_PROMPT_OWNED_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s\"'`,;()]+?\.(?:py|ts|tsx|js|jsx|json|md|yaml|yml|toml|sql|html|css|go|rs)\b|"
    r"\b[A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)+\.(?:py|ts|tsx|js|jsx|json|md|yaml|yml|toml|sql|html|css|go|rs)\b)"
)


def extract_owned_paths_from_prompt(prompt_text: str) -> list[str]:
    """Extract normalized candidate target file paths referenced in a subagent delegation prompt."""
    if not prompt_text:
        return []
    found: list[str] = []
    for raw in _PROMPT_OWNED_PATH_RE.findall(prompt_text):
        norm = raw.strip().replace("\\", "/").lower()
        if norm and norm not in found:
            found.append(norm)
    return found


def _extract_latest_subagent_id(hook_input: HookInput) -> str:
    """Resolve the spawned child conversationId from toolResponse or transcript tail."""
    if isinstance(hook_input.toolResponse, dict):
        cid = str(hook_input.toolResponse.get("conversationId", "")).strip()
        if cid:
            return cid
    elif isinstance(hook_input.toolResponse, str):
        m_resp = _SUBAGENT_UUID_RE.search(hook_input.toolResponse)
        if m_resp:
            return m_resp.group(1)

    if hook_input.transcriptPath:
        tpath = Path(hook_input.transcriptPath)
        if tpath.exists():
            try:
                size = tpath.stat().st_size
                with tpath.open("rb") as handle:
                    handle.seek(max(0, size - 6144))
                    tail_text = handle.read().decode("utf-8", errors="replace")
                matches = _SUBAGENT_UUID_RE.findall(tail_text)
                for candidate in reversed(matches):
                    if candidate != hook_input.conversationId:
                        return candidate
            except OSError:
                pass
    return f"sub-{uuid.uuid4().hex[:12]}"


def reconcile_running_subagent_tasks(
    store: EvolutionStore,
    conversation_id: str,
    transcript_path: str = "",
) -> int:
    """Transition RUNNING subagent RuntimeTasks to COMPLETED once their reply lands in transcript."""
    if not conversation_id:
        return 0
    running = [
        t
        for t in store.list_runtime_tasks(conversation_id)
        if t.status == RuntimeTaskStatus.RUNNING
    ]
    if not running or not transcript_path:
        return 0
    tpath = Path(transcript_path)
    if not tpath.exists():
        return 0
    try:
        size = tpath.stat().st_size
        with tpath.open("rb") as handle:
            handle.seek(max(0, size - 16384))
            tail = handle.read().decode("utf-8", errors="replace").lower()
    except OSError:
        return 0

    completed_count = 0
    state = store.get_session_state(conversation_id)
    state_changed = False
    for task in running:
        child_id = (task.child_conversation_id or task.instance_id).strip().lower()
        if not child_id:
            continue
        if f"sender={child_id}" in tail or f'"sender":"{child_id}"' in tail or f'"sender": "{child_id}"' in tail:
            task.status = RuntimeTaskStatus.COMPLETED
            store.save_runtime_task(task)
            completed_count += 1
            for key in list(state.subagent_owned_paths.keys()):
                if key.lower() == child_id:
                    state.subagent_owned_paths.pop(key, None)
                    state_changed = True
    if state_changed:
        store.save_session_state(state)
    return completed_count


_VALID_SUBAGENT_MODELS: frozenset[str] = frozenset({"inherit", "flash_lite", "flash", "pro"})

_MODEL_TIER_RANK: dict[ModelTier, int] = {
    ModelTier.LOCAL: 0,
    ModelTier.FLASH_LITE: 1,
    ModelTier.FLASH: 2,
    ModelTier.STRONG: 3,
}


def _parse_model_tier(raw_model: str | None) -> ModelTier | None:
    """Convert raw subagent Model argument into ModelTier if explicit."""
    if not raw_model:
        return None
    val = raw_model.strip().strip('"').lower()
    match val:
        case "flash_lite":
            return ModelTier.FLASH_LITE
        case "flash":
            return ModelTier.FLASH
        case "pro" | "inherit":
            return ModelTier.STRONG
        case _:
            return None


def _model_tier_to_arg(tier: ModelTier) -> str:
    """Convert ModelTier to Antigravity invoke_subagent Model string."""
    match tier:
        case ModelTier.FLASH_LITE:
            return "flash_lite"
        case ModelTier.FLASH:
            return "flash"
        case _:
            return "inherit"


class UsageGovernor:
    """Enforces budget limits, session reuse, capability routing, and circuit breakers."""

    def __init__(self, store: EvolutionStore, budget: BudgetConfig | None = None) -> None:
        """Initialize UsageGovernor with persistent store and budget thresholds."""
        self.store = store
        self.budget = budget or BudgetConfig()

    def _check_safety_gates(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        """Preserve mandatory HUMAN-APPROVAL-001 safety gates before governance rules."""
        return _shared_check_safety_gates(tool_name, args)

    def _evaluate_read_file(self, state: SessionState, args: dict[str, Any]) -> dict[str, Any]:
        """Prevent excessive repeated reads of identical file ranges without edits."""
        path_key = str(args.get("Path", "")).strip()
        start = args.get("StartLine", "")
        end = args.get("EndLine", "")
        sig = f"{path_key}:{start}:{end}"
        count = state.seen_file_reads.get(sig, 0) + 1
        if count > self.budget.max_duplicate_reads:
            logger.warning("Denied duplicate read_file %s (count=%d) in %s", sig, count, state.conversation_id)
            return {
                "decision": "deny",
                "reason": (
                    f"UsageGovernor: Already read {path_key} (lines {start or 1}-{end or 'EOF'}) "
                    f"{count - 1} times without edits. Reuse prior context instead of re-reading."
                ),
            }
        state.seen_file_reads[sig] = count
        self.store.save_session_state(state)
        return {"decision": "allow"}

    def _evaluate_invoke_subagent(self, state: SessionState, args: dict[str, Any]) -> dict[str, Any]:
        """Enforce subagent budgets, send_message reuse, and capability-aware model routing."""
        if state.circuit_open:
            return {
                "decision": "deny",
                "reason": f"UsageGovernor circuit breaker open: {state.halt_reason}",
            }

        role = str(args.get("TypeName", "")).strip().lower()
        workspace_mode = str(args.get("Workspace", "inherit")).strip().lower()
        prompt_text = f"{args.get('Role', '')} {args.get('Prompt', '')}".strip()

        # Prevent confused-deputy delegation bypassing HUMAN-APPROVAL-001 via subagent
        if (
            _shared_check_safety_gates("run_command", {"CommandLine": prompt_text}) is not None
            or _PROTECTED_DELEGATION_PROMPT_RE.search(prompt_text)
        ):
            return {
                "decision": "ask",
                "reason": "HUMAN-APPROVAL-001: Subagent delegation references protected configs, approval bypass, or destructive commands.",
            }

        if (
            role in state.active_subagents
            and not (role in _PARALLEL_SHARDABLE_ROLES and workspace_mode in {"share", "branch"})
        ):
            existing_id = state.active_subagents[role]
            return {
                "decision": "deny",
                "reason": (
                    f"UsageGovernor: Subagent role '{role}' is already active ({existing_id}). "
                    "Reuse it via send_message instead of spawning a new cold-start subagent."
                ),
            }

        if state.subagent_calls >= self.budget.max_subagent_calls:
            return {
                "decision": "deny",
                "reason": (
                    f"UsageGovernor: Per-task subagent budget exhausted "
                    f"({state.subagent_calls}/{self.budget.max_subagent_calls}). Complete locally or consolidate."
                ),
            }

        running_tasks = [
            t
            for t in self.store.list_runtime_tasks(state.conversation_id)
            if t.status == RuntimeTaskStatus.RUNNING
        ]
        if len(running_tasks) >= self.budget.max_concurrent_subagents:
            return {
                "decision": "deny",
                "reason": (
                    f"UsageGovernor: Concurrent subagent limit reached "
                    f"({len(running_tasks)}/{self.budget.max_concurrent_subagents}). Wait for an active worker to complete."
                ),
            }

        # Enforce disjoint file ownership across concurrent writer subagents sharing parent workspace
        if role in _PARALLEL_SHARDABLE_ROLES and workspace_mode == "inherit" and state.subagent_owned_paths:
            candidate_paths = set(extract_owned_paths_from_prompt(prompt_text))
            if candidate_paths:
                running_ids = {
                    (t.child_conversation_id or t.instance_id)
                    for t in running_tasks
                }
                for owner_id, locked_paths in state.subagent_owned_paths.items():
                    if running_ids and owner_id not in running_ids:
                        continue
                    overlap = sorted(candidate_paths & set(locked_paths))
                    if overlap:
                        return {
                            "decision": "deny",
                            "reason": (
                                f"UsageGovernor file ownership conflict: Active subagent '{owner_id}' "
                                f"already owns {overlap[:3]} in shared 'inherit' workspace. "
                                "Assign disjoint files or use Workspace='share'/'branch'."
                            ),
                        }

        raw_model = args.get("Model")
        cleaned_raw_model = str(raw_model).strip().strip('"').lower() if raw_model is not None else ""
        if raw_model is not None and cleaned_raw_model not in _VALID_SUBAGENT_MODELS:
            logger.warning("Denied invoke_subagent for %s: invalid Model=%r", role, raw_model)
            return {
                "decision": "deny",
                "reason": (
                    f"UsageGovernor: Invalid Model {raw_model!r}. "
                    f"Allowed values: {sorted(_VALID_SUBAGENT_MODELS)}."
                ),
            }

        requested_tier = _parse_model_tier(cleaned_raw_model) if cleaned_raw_model else None
        decision = route_agent_task(
            role=role or "researcher",
            task_description=prompt_text,
            requested_model=requested_tier,
            active_sessions=state.active_subagents,
        )
        logger.info(
            "Routing evaluation role=%s tier=%s recommended=%s requested=%s",
            role,
            decision.task_tier.value,
            decision.recommended_model.value,
            cleaned_raw_model or "omitted",
        )

        # Lightweight tasks requiring flash/flash_lite MUST pass explicit Model directly
        # because Antigravity binds subagent model from the original call (not PreToolUse overwrite).
        if (
            (not cleaned_raw_model or cleaned_raw_model == "inherit")
            and decision.recommended_model in {ModelTier.FLASH, ModelTier.FLASH_LITE}
            and role not in {"browser"}
        ):
            target_arg = _model_tier_to_arg(decision.recommended_model)
            allowed_models = {m.strip().lower() for m in self.budget.available_subagent_models}
            if target_arg not in allowed_models and "flash" not in allowed_models:
                logger.warning(
                    "Configured subagent models %s lack %s; falling back to allow for role=%s",
                    sorted(allowed_models),
                    target_arg,
                    role,
                )
            else:
                state.routing_denies += 1
                if state.routing_denies >= self.budget.max_routing_denies:
                    state.circuit_open = True
                    state.halt_reason = (
                        f"Repeated routing deny for role '{role}' without passing Model='{target_arg}'."
                    )
                self.store.save_session_state(state)
                logger.warning(
                    "Denied invoke_subagent role=%s (omitted/inherit Model on lightweight task); require %s",
                    role,
                    target_arg,
                )
                return {
                    "decision": "deny",
                    "reason": (
                        f"UsageGovernor model routing: Task for '{role}' is lightweight ({decision.task_tier.value}); "
                        f"re-call invoke_subagent with explicit Model='{target_arg}' (hook overwrite is not applied by runtime)."
                    ),
                }

        # Reject explicit downgrade below capability floor (never allow weak model on complex/security/arch tasks)
        if (
            requested_tier is not None
            and _MODEL_TIER_RANK[requested_tier] < _MODEL_TIER_RANK[decision.recommended_model]
        ):
            logger.warning(
                "Denied capability downgrade role=%s requested=%s required=%s",
                role,
                requested_tier.value,
                decision.recommended_model.value,
            )
            return {
                "decision": "deny",
                "reason": (
                    f"UsageGovernor capability guard: Role '{role}' / task complexity requires "
                    f"'{_model_tier_to_arg(decision.recommended_model)}' (not {requested_tier.value}). {decision.reason}"
                ),
            }

        state.routing_denies = 0
        state.subagent_calls += 1
        self.store.save_session_state(state)
        return {"decision": "allow"}

    def evaluate_pre_tool_use(self, hook_input: HookInput) -> dict[str, Any]:
        """Evaluate tool call against safety gates, duplicate read guards, and subagent budgets."""
        if hook_input.toolCall is None:
            return {"decision": "allow"}

        tool_name = hook_input.toolCall.name
        args = hook_input.toolCall.args

        safety_res = self._check_safety_gates(tool_name, args)
        if safety_res is not None:
            return safety_res

        state = self.store.get_session_state(hook_input.conversationId)
        if state.circuit_open:
            return {
                "decision": "deny",
                "reason": f"UsageGovernor circuit breaker open: {redact_text(state.halt_reason)}",
            }

        if tool_name in {"write_file", "edit_file"}:
            edited_path = str(args.get("Path", "")).strip()
            if edited_path and state.seen_file_reads:
                filtered = {
                    k: v
                    for k, v in state.seen_file_reads.items()
                    if not k.startswith(f"{edited_path}:")
                }
                if len(filtered) != len(state.seen_file_reads):
                    state.seen_file_reads = filtered
                    self.store.save_session_state(state)
            return {"decision": "allow"}

        if tool_name == "read_file":
            return self._evaluate_read_file(state, args)

        if tool_name == "invoke_subagent":
            return self._evaluate_invoke_subagent(state, args)

        if tool_name == "run_command":
            cmd = str(args.get("CommandLine", ""))
            if _AGY_CLI_RE.search(cmd):
                if state.cli_calls >= self.budget.max_cli_calls_per_session:
                    return {
                        "decision": "deny",
                        "reason": (
                            f"UsageGovernor: Antigravity CLI call budget exhausted "
                            f"({state.cli_calls}/{self.budget.max_cli_calls_per_session})."
                        ),
                    }
                state.cli_calls += 1
                self.store.save_session_state(state)

        return {"decision": "allow"}

    def record_post_tool_use(self, hook_input: HookInput) -> dict[str, Any]:
        """Update consecutive error counts, read cache invalidation, and active subagents."""
        if hook_input.toolCall is None:
            return {}

        state = self.store.get_session_state(hook_input.conversationId)
        tool_name = hook_input.toolCall.name
        args = hook_input.toolCall.args

        if hook_input.error:
            state.consecutive_errors += 1
            sig = f"{tool_name}:{json.dumps(args, sort_keys=True)[:120]}"
            if sig == state.last_tool_signature:
                state.repeat_signature_count += 1
            else:
                state.last_tool_signature = sig
                state.repeat_signature_count = 1

            if (
                state.consecutive_errors >= self.budget.max_consecutive_errors
                or state.repeat_signature_count >= self.budget.max_same_tool_retries
            ):
                state.circuit_open = True
                state.halt_reason = (
                    f"Repeated tool failure circuit breaker tripped "
                    f"(consecutive_errors={state.consecutive_errors}, repeats={state.repeat_signature_count})."
                )
        else:
            state.consecutive_errors = 0
            state.repeat_signature_count = 0
            if tool_name in {"write_file", "edit_file"}:
                edited_path = str(args.get("Path", "")).strip()
                if edited_path:
                    state.seen_file_reads = {
                        k: v
                        for k, v in state.seen_file_reads.items()
                        if not k.startswith(f"{edited_path}:")
                    }
            elif tool_name == "invoke_subagent":
                role = str(args.get("TypeName", "")).strip().lower()
                ws_mode = str(args.get("Workspace", "inherit")).strip().lower() or "inherit"
                prompt_text = f"{args.get('Role', '')} {args.get('Prompt', '')}".strip()
                child_cid = _extract_latest_subagent_id(hook_input)
                owned = extract_owned_paths_from_prompt(prompt_text) if role in _PARALLEL_SHARDABLE_ROLES else []
                if role:
                    slot_key = (
                        f"{role}#{len(state.child_conversation_ids) + 1}"
                        if (role in _PARALLEL_SHARDABLE_ROLES and ws_mode in {"share", "branch"} and role in state.active_subagents)
                        else role
                    )
                    state.active_subagents[slot_key] = child_cid
                if child_cid not in state.child_conversation_ids:
                    state.child_conversation_ids.append(child_cid)
                if owned and ws_mode == "inherit":
                    state.subagent_owned_paths[child_cid] = owned

                req_tier = _parse_model_tier(str(args.get("Model", ""))) or ModelTier.STRONG
                self.store.save_runtime_task(
                    RuntimeTaskNode(
                        task_id=f"rt-{child_cid[:16]}",
                        conversation_id=state.conversation_id,
                        title=str(args.get("Role") or role or "subagent")[:120],
                        agent_role=role or "subagent",
                        instance_id=child_cid,
                        model_tier=req_tier,
                        status=RuntimeTaskStatus.RUNNING,
                        workspace_mode=ws_mode,
                        child_conversation_id=child_cid,
                        owned_paths=owned,
                    )
                )
                if not child_cid.startswith("sub-"):
                    child_state = self.store.get_session_state(child_cid)
                    if not child_state.parent_conversation_id:
                        child_state.parent_conversation_id = state.conversation_id
                        self.store.save_session_state(child_state)
            elif tool_name == "manage_subagents":
                action = str(args.get("Action", "")).strip().lower()
                if action == "kill_all":
                    state.active_subagents.clear()
                    state.subagent_owned_paths.clear()
                    for rtask in self.store.list_runtime_tasks(state.conversation_id):
                        if rtask.status == RuntimeTaskStatus.RUNNING:
                            rtask.status = RuntimeTaskStatus.CANCELED
                            self.store.save_runtime_task(rtask)
                elif action == "kill":
                    raw_ids = args.get("ConversationIds")
                    kill_ids = {str(x).strip() for x in raw_ids} if isinstance(raw_ids, list) else set()
                    if kill_ids:
                        state.active_subagents = {
                            k: v for k, v in state.active_subagents.items() if v not in kill_ids and k not in kill_ids
                        }
                        for kid in kill_ids:
                            state.subagent_owned_paths.pop(kid, None)
                        for rtask in self.store.list_runtime_tasks(state.conversation_id):
                            if (
                                rtask.status == RuntimeTaskStatus.RUNNING
                                and (rtask.child_conversation_id in kill_ids or rtask.instance_id in kill_ids)
                            ):
                                rtask.status = RuntimeTaskStatus.CANCELED
                                self.store.save_runtime_task(rtask)

        self.store.save_session_state(state)
        return {}

    def evaluate_pre_invocation(self, hook_input: HookInput) -> dict[str, Any]:
        """Stop execution cleanly before calling the model if circuit breaker or turn cap hit."""
        state = self.store.get_session_state(hook_input.conversationId)
        if state.circuit_open:
            msg = f"UsageGovernor circuit breaker stopped execution: {state.halt_reason}"
            return {
                "injectSteps": [{"errorMessage": {"userMessage": redact_text(msg)}}],
                "terminationBehavior": "terminate",
            }
        if hook_input.invocationNum >= self.budget.max_invocations_per_turn:
            msg = (
                f"UsageGovernor turn budget reached "
                f"({hook_input.invocationNum}/{self.budget.max_invocations_per_turn} invocations). "
                "Pausing to prevent runaway loop."
            )
            return {
                "injectSteps": [{"errorMessage": {"userMessage": msg}}],
                "terminationBehavior": "terminate",
            }
        return {}

    def generate_usage_report(self) -> UsageReport:
        """Build an honest usage report from recorded UsageRecords and AgentMetricRecords."""
        usage_rows = self.store.list_usage()
        agent_stats = self.store.get_agent_stats()

        measured_in = 0
        measured_out = 0
        measured_cache = 0
        total_retries = 0
        for rec in usage_rows:
            total_retries += rec.retry_count
            if rec.token_source in {UsageSource.MEASURED, UsageSource.PROVIDER_REPORTED}:
                measured_in += rec.input_tokens or 0
                measured_out += rec.output_tokens or 0
                measured_cache += rec.cache_read_tokens or 0

        if not usage_rows:
            for row in agent_stats:
                measured_in += int(row.get("total_input_tokens") or 0)
                measured_out += int(row.get("total_output_tokens") or 0)
                measured_cache += int(row.get("total_cache_read_tokens") or 0)

        total_runs = sum(int(s["runs"]) for s in agent_stats)
        total_steps = sum(int(round(s["avg_steps"] * s["runs"])) for s in agent_stats)
        total_subagents = sum(int(s.get("total_subagent_calls", 0)) for s in agent_stats)
        total_dup_reads = sum(int(s.get("total_duplicate_reads", 0)) for s in agent_stats)
        total_loops = sum(int(s.get("total_loops", 0)) for s in agent_stats)
        total_local = sum(int(s.get("total_local_ops", 0)) for s in agent_stats)
        total_reused = sum(int(s.get("total_knowledge_reused", 0)) for s in agent_stats)
        if not total_retries:
            total_retries = sum(int(round(s["avg_retries"] * s["runs"])) for s in agent_stats)

        denom_tokens = measured_in + measured_cache
        cache_ratio = round(measured_cache / denom_tokens, 4) if denom_tokens > 0 else None
        denom_ops = total_local + total_steps
        local_ratio = round(total_local / denom_ops, 4) if denom_ops > 0 else None

        return UsageReport(
            total_usage_records=len(usage_rows),
            total_runs=total_runs,
            total_subagent_calls=total_subagents,
            total_steps=total_steps,
            total_retries=total_retries,
            total_duplicate_reads=total_dup_reads,
            total_loops=total_loops,
            total_local_ops=total_local,
            total_knowledge_reused=total_reused,
            measured_input_tokens=measured_in,
            measured_output_tokens=measured_out,
            measured_cache_read_tokens=measured_cache,
            cache_hit_ratio=cache_ratio,
            local_vs_ai_ratio=local_ratio,
            by_agent=agent_stats,
            account_quota_remaining="UNAVAILABLE",
        )

    def generate_cost_report(self, conversation_id: str = "") -> dict[str, Any]:
        """Produce a non-double-counted Cost Intelligence breakdown across phases, models, and skills."""
        ledger = self.store.list_cost_entries(conversation_id=conversation_id)
        by_phase: dict[str, dict[str, Any]] = {}
        by_agent: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}
        by_skill: dict[str, dict[str, Any]] = {}

        totals: dict[str, Any] = {
            "entries": len(ledger),
            "measured_input_tokens": 0,
            "measured_output_tokens": 0,
            "measured_cache_read_tokens": 0,
            "estimated_tokens": 0,
            "unavailable_entries": 0,
            "model_calls": 0,
            "subagent_calls": 0,
            "retries": 0,
            "errors": 0,
            "succeeded": 0,
            "total_duration_seconds": 0.0,
        }

        def _accumulate(bucket: dict[str, dict[str, Any]], key: str, entry: Any) -> None:
            grp = bucket.setdefault(
                key or "unspecified",
                {
                    "entries": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 0,
                    "model_calls": 0,
                    "subagent_calls": 0,
                    "retries": 0,
                    "errors": 0,
                    "succeeded": 0,
                },
            )
            grp["entries"] += 1
            grp["model_calls"] += entry.model_calls
            grp["subagent_calls"] += entry.subagent_calls
            grp["retries"] += entry.retry_count
            grp["errors"] += entry.error_count
            if entry.succeeded:
                grp["succeeded"] += 1
            if entry.token_source in {UsageSource.MEASURED, UsageSource.PROVIDER_REPORTED}:
                grp["input_tokens"] += entry.input_tokens or 0
                grp["output_tokens"] += entry.output_tokens or 0
                grp["cache_read_tokens"] += entry.cache_read_tokens or 0

        for entry in ledger:
            totals["model_calls"] += entry.model_calls
            totals["subagent_calls"] += entry.subagent_calls
            totals["retries"] += entry.retry_count
            totals["errors"] += entry.error_count
            if entry.succeeded:
                totals["succeeded"] += 1
            if entry.duration_seconds is not None:
                totals["total_duration_seconds"] = round(
                    totals["total_duration_seconds"] + entry.duration_seconds, 2
                )

            if entry.token_source in {UsageSource.MEASURED, UsageSource.PROVIDER_REPORTED}:
                totals["measured_input_tokens"] += entry.input_tokens or 0
                totals["measured_output_tokens"] += entry.output_tokens or 0
                totals["measured_cache_read_tokens"] += entry.cache_read_tokens or 0
            elif entry.token_source == UsageSource.ESTIMATED:
                totals["estimated_tokens"] += (entry.input_tokens or 0) + (entry.output_tokens or 0)
            else:
                totals["unavailable_entries"] += 1

            _accumulate(by_phase, entry.workflow_phase, entry)
            _accumulate(by_agent, entry.agent_name, entry)
            _accumulate(by_model, entry.model, entry)
            if entry.skill_name:
                _accumulate(by_skill, entry.skill_name, entry)

        orch_tokens = by_phase.get("orchestration", {}).get("input_tokens", 0)
        verif_tokens = by_phase.get("verification", {}).get("input_tokens", 0)
        total_measured = totals["measured_input_tokens"] + totals["measured_output_tokens"]
        orchestration_overhead_ratio = (
            round(orch_tokens / totals["measured_input_tokens"], 4)
            if totals["measured_input_tokens"] > 0
            else None
        )
        verification_overhead_ratio = (
            round(verif_tokens / totals["measured_input_tokens"], 4)
            if totals["measured_input_tokens"] > 0
            else None
        )
        efficiency_per_1k = (
            round((totals["succeeded"] / (total_measured / 1000.0)), 4)
            if total_measured > 0
            else None
        )

        distinct_tasks = {e.task_id or e.conversation_id for e in ledger}
        distinct_sessions = {e.conversation_id for e in ledger}
        succ_entries = [e for e in ledger if e.succeeded and e.token_source in {UsageSource.MEASURED, UsageSource.PROVIDER_REPORTED}]
        fail_entries = [e for e in ledger if not e.succeeded and e.token_source in {UsageSource.MEASURED, UsageSource.PROVIDER_REPORTED}]
        total_retries = totals["retries"]

        def _avg_tok(items: list[CostLedgerEntry]) -> dict[str, Any]:
            if not items:
                return {"count": 0, "avg_input_tokens": None, "avg_output_tokens": None, "avg_cache_read_tokens": None}
            return {
                "count": len(items),
                "avg_input_tokens": round(sum(i.input_tokens or 0 for i in items) / len(items), 1),
                "avg_output_tokens": round(sum(i.output_tokens or 0 for i in items) / len(items), 1),
                "avg_cache_read_tokens": round(sum(i.cache_read_tokens or 0 for i in items) / len(items), 1),
            }

        usage_rows = self.store.list_usage()
        clean_usage_rows = [
            rec for rec in usage_rows if not rec.record_id.startswith("use-")
        ]
        legacy_usage_rows = [
            rec for rec in usage_rows if rec.record_id.startswith("use-")
        ]

        return {
            "conversation_id": conversation_id or "all",
            "currency_pricing_note": "Monetary prices UNAVAILABLE; all cost intelligence metrics reported in separated token units.",
            "totals": totals,
            "by_phase": by_phase,
            "by_agent": by_agent,
            "by_role": by_agent,
            "by_model": by_model,
            "by_skill": by_skill,
            "cost_per_task": (
                {
                    "unique_tasks": len(distinct_tasks),
                    "avg_input_tokens": round(totals["measured_input_tokens"] / len(distinct_tasks), 1),
                    "avg_output_tokens": round(totals["measured_output_tokens"] / len(distinct_tasks), 1),
                    "avg_cache_read_tokens": round(totals["measured_cache_read_tokens"] / len(distinct_tasks), 1),
                }
                if distinct_tasks
                else None
            ),
            "cost_per_session": (
                {
                    "unique_sessions": len(distinct_sessions),
                    "avg_input_tokens": round(totals["measured_input_tokens"] / len(distinct_sessions), 1),
                    "avg_output_tokens": round(totals["measured_output_tokens"] / len(distinct_sessions), 1),
                    "avg_cache_read_tokens": round(totals["measured_cache_read_tokens"] / len(distinct_sessions), 1),
                }
                if distinct_sessions
                else None
            ),
            "cost_per_successful_task": _avg_tok(succ_entries),
            "cost_per_failed_task": _avg_tok(fail_entries),
            "cost_per_retry": (
                round(total_measured / total_retries, 1) if total_retries > 0 else None
            ),
            "orchestration_overhead_tokens": orch_tokens,
            "orchestration_overhead_ratio": orchestration_overhead_ratio,
            "verification_overhead_tokens": verif_tokens,
            "verification_overhead_ratio": verification_overhead_ratio,
            "unknown_token_entries": totals["unavailable_entries"],
            "success_per_1k_tokens": efficiency_per_1k,
            "clean_post_patch2_usage": {
                "records": len(clean_usage_rows),
                "input_tokens": sum(r.input_tokens or 0 for r in clean_usage_rows),
                "output_tokens": sum(r.output_tokens or 0 for r in clean_usage_rows),
                "cache_read_tokens": sum(r.cache_read_tokens or 0 for r in clean_usage_rows),
            },
            "legacy_pre_patch2_usage": {
                "records": len(legacy_usage_rows),
                "note": "Preserved historical rows prior to idempotent upsert (contains pre-patch duplicates).",
                "input_tokens": sum(r.input_tokens or 0 for r in legacy_usage_rows),
                "output_tokens": sum(r.output_tokens or 0 for r in legacy_usage_rows),
            },
            "account_quota_remaining": "UNAVAILABLE",
            "historical_usage_report": self.generate_usage_report().model_dump(),
        }

    @staticmethod
    def get_adaptive_budget(tier: TaskComplexity, risk_level: str = "low") -> BudgetConfig:
        """Allocate proportional budget thresholds based on task complexity and risk."""
        match tier:
            case TaskComplexity.TIER_0_LOCAL:
                return BudgetConfig(max_subagent_calls=0, max_concurrent_subagents=1, max_invocations_per_turn=10)
            case TaskComplexity.TIER_1_SINGLE:
                return BudgetConfig(max_subagent_calls=1, max_concurrent_subagents=1, max_invocations_per_turn=25)
            case TaskComplexity.TIER_2_COORDINATED:
                return BudgetConfig(max_subagent_calls=4, max_concurrent_subagents=2, max_invocations_per_turn=45)
            case _:
                sub_cap = 6 if risk_level != "high" else 6
                return BudgetConfig(max_subagent_calls=sub_cap, max_concurrent_subagents=3, max_invocations_per_turn=60)

    def check_budget_pressure(self, state: SessionState) -> dict[str, Any]:
        """Warn when subagent or CLI budgets approach >=80% capacity and suggest checkpointing."""
        sub_ratio = state.subagent_calls / max(1, self.budget.max_subagent_calls)
        cli_ratio = state.cli_calls / max(1, self.budget.max_cli_calls_per_session)
        near_limit = sub_ratio >= 0.8 or cli_ratio >= 0.8
        return {
            "near_limit": near_limit,
            "subagent_usage": f"{state.subagent_calls}/{self.budget.max_subagent_calls}",
            "cli_usage": f"{state.cli_calls}/{self.budget.max_cli_calls_per_session}",
            "recommendation": (
                "Budget >=80%: checkpoint progress, avoid new subagent spawns, consolidate or downgrade optional roles."
                if near_limit
                else "Within normal budget."
            ),
        }


def _cli_model_tier(model: str) -> ModelTier:
    """Map an agy CLI model identifier to abstract ModelTier for parity checks."""
    low = model.strip().lower()
    if "lite" in low:
        return ModelTier.FLASH_LITE
    if "low" in low or "flash" in low:
        return ModelTier.FLASH
    return ModelTier.STRONG


def _default_cli_executor(cmd: list[str]) -> tuple[int, str, str]:
    """Run an Antigravity CLI command synchronously without shell interpolation."""
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    return (completed.returncode, completed.stdout, completed.stderr)


class ManagedCLIRunner:
    """Budget-checked, session-reusing wrapper around agy.exe CLI invocations."""

    def __init__(
        self,
        governor: UsageGovernor,
        cli_binary: str | None = None,
        executor: Callable[[list[str]], tuple[int, str, str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        available_cli_models: set[str] | None = None,
    ) -> None:
        """Initialize ManagedCLIRunner with UsageGovernor and optional mock executor."""
        self.governor = governor
        self.cli_binary = cli_binary or str(Path.home() / ".gemini" / "bin" / "agy.exe")
        self.executor = executor or _default_cli_executor
        self.sleep_fn = sleep_fn
        self.available_cli_models = available_cli_models

    def run_prompt(
        self,
        prompt: str,
        task_id: str,
        agent_name: str = "master-orchestrator",
        model: str = "gemini-4-hydrogen-low",
        session_id: str | None = None,
        effort: str = "medium",
    ) -> CLIRunOutcome:
        """Execute a single controlled CLI call with safety, budget guard, and retry classification."""
        safety = _shared_check_safety_gates("run_command", {"CommandLine": prompt})
        if safety is not None or _PROTECTED_DELEGATION_PROMPT_RE.search(prompt):
            return CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr="HUMAN-APPROVAL-001: ManagedCLIRunner blocked prompt targeting protected/destructive action.",
                error_class="non_retryable_permission",
                session_id=session_id or "",
            )

        if self.available_cli_models is not None and model not in self.available_cli_models:
            logger.warning("Rejected CLI run_prompt: model %r not in available_cli_models", model)
            return CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr=f"CLI model {model!r} is not configured in available_cli_models.",
                error_class="non_retryable_config",
                session_id=session_id or "",
            )

        state = self.governor.store.get_session_state(session_id or task_id)
        if state.circuit_open:
            return CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr=f"UsageGovernor circuit breaker open: {state.halt_reason}",
                error_class="circuit_open",
                session_id=session_id or "",
            )

        norm_role = agent_name.strip().lower()
        effective_role = "researcher" if norm_role in {"", "master-orchestrator"} else norm_role
        cli_tier = _cli_model_tier(model)
        route_dec = route_agent_task(
            role=effective_role,
            task_description=prompt,
            requested_model=cli_tier,
        )
        if _MODEL_TIER_RANK[cli_tier] < _MODEL_TIER_RANK[route_dec.recommended_model]:
            logger.warning(
                "Blocked CLI capability downgrade role=%s model=%s required=%s",
                norm_role,
                model,
                route_dec.recommended_model.value,
            )
            return CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr=(
                    f"UsageGovernor capability guard: Role '{norm_role}' / task requires "
                    f"'{route_dec.recommended_model.value}' (cannot run on {model!r})."
                ),
                error_class="non_retryable_capability",
                session_id=session_id or "",
            )

        if state.cli_calls >= self.governor.budget.max_cli_calls_per_session:
            return CLIRunOutcome(
                succeeded=False,
                exit_code=1,
                stderr="CLI budget exhausted before execution.",
                error_class="budget_hard_stop",
                session_id=session_id or "",
            )

        cmd = [
            self.cli_binary,
            "-p",
            prompt,
            "--model",
            model,
            "--effort",
            effort,
            "--output-format",
            "json",
        ]
        if session_id:
            cmd.extend(["--conversation", session_id])

        start_ts = utc_now_iso()
        retries = 0
        max_retries = self.governor.budget.max_cli_retries
        exit_code = 1
        stdout = ""
        stderr = ""
        err_class = ""

        while True:
            state.cli_calls += 1
            self.governor.store.save_session_state(state)
            exit_code, stdout, stderr = self.executor(cmd)
            if exit_code == 0:
                err_class = ""
                break
            err_class = classify_cli_error(stderr or stdout)
            if err_class != "retryable" or retries >= max_retries:
                break
            retries += 1
            self.sleep_fn(min(8.0, 0.5 * (2 ** (retries - 1))))

        in_tok: int | None = None
        out_tok: int | None = None
        cache_tok: int | None = None
        actual_model = "UNKNOWN"
        observed_cid = session_id or ""
        token_src = UsageSource.UNAVAILABLE
        if stdout.strip().startswith("{"):
            try:
                parsed = json.loads(stdout)
                if isinstance(parsed, dict):
                    usage_obj = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else parsed
                    if "input_tokens" in usage_obj:
                        in_tok = int(usage_obj["input_tokens"])
                        token_src = UsageSource.PROVIDER_REPORTED
                    if "output_tokens" in usage_obj:
                        out_tok = int(usage_obj["output_tokens"])
                        token_src = UsageSource.PROVIDER_REPORTED
                    if "cache_read_tokens" in usage_obj:
                        cache_tok = int(usage_obj["cache_read_tokens"])
                    if parsed.get("conversation_id"):
                        observed_cid = str(parsed["conversation_id"])
                    if parsed.get("model"):
                        actual_model = str(parsed["model"])
                    elif exit_code == 0:
                        actual_model = model
            except json.JSONDecodeError:
                pass
        elif exit_code == 0:
            actual_model = model

        key_suffix = f"{task_id}-{observed_cid or 'local'}"
        self.governor.store.record_usage(
            UsageRecord(
                record_id=f"cli-use-{key_suffix}",
                provider="antigravity-cli",
                model=model,
                agent_name=agent_name,
                task_id=task_id,
                session_id=observed_cid or task_id,
                start_time=start_ts,
                end_time=utc_now_iso(),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=cache_tok,
                token_source=token_src,
                requested_model=model,
                resolved_model=model,
                actual_execution_model=actual_model,
                retry_count=retries,
                status="completed" if exit_code == 0 else (err_class or "failed"),
            )
        )
        self.governor.store.record_cost_entry(
            CostLedgerEntry(
                entry_id=f"cost-cli-{key_suffix}",
                conversation_id=observed_cid or task_id,
                task_id=task_id,
                agent_name=agent_name,
                model=actual_model if actual_model != "UNKNOWN" else model,
                requested_model=model,
                resolved_model=model,
                actual_execution_model=actual_model,
                workflow_phase="execution",
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=cache_tok,
                token_source=token_src,
                model_calls=1 + retries,
                subagent_calls=0,
                retry_count=retries,
                error_count=retries + (0 if exit_code == 0 else 1),
                succeeded=(exit_code == 0),
            )
        )

        return CLIRunOutcome(
            succeeded=(exit_code == 0),
            exit_code=exit_code,
            stdout=stdout,
            stderr=redact_text(stderr),
            retry_count=retries,
            error_class=err_class,
            session_id=observed_cid,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
