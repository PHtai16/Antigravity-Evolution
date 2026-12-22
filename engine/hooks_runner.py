"""Antigravity lifecycle hook handlers for SessionStart, PreInvocation, PreToolUse, PostToolUse, and Stop."""

import json
from pathlib import Path
import sys
from typing import Any

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.guards_core import (
    compute_prompt_fingerprint,
    detect_untrusted_override,
    has_subagents_active_flag,
    pop_last_error_flag,
    read_prompt_fingerprint,
    try_post_tool_use_fast,
    try_pre_invocation_fast,
    try_pre_tool_use_fast,
    write_last_error_flag,
    write_prompt_fingerprint,
)


def _inject_verified_context_for_query(
    hook_input: Any,
    store: Any,
    query_text: str,
) -> dict[str, Any]:
    """Build Clarification Gate, Canonical Skill hint, workspace-scoped context, and route plan."""
    from engine.governor import reconcile_running_subagent_tasks
    from engine.models import ExecutionPath
    from engine.routing import (
        build_context_pack,
        evaluate_intake_clarity,
        plan_adaptive_execution,
    )
    from engine.skill_registry import resolve_canonical_skill_hint

    raw_user_text = (hook_input.lastUserInput or query_text).strip()
    state = None
    if hook_input.conversationId:
        reconcile_running_subagent_tasks(
            store=store,
            conversation_id=hook_input.conversationId,
            transcript_path=hook_input.transcriptPath,
        )
        state = store.get_session_state(hook_input.conversationId)

    clarity = evaluate_intake_clarity(
        prompt_text=raw_user_text,
        prompt_turn_count=state.prompt_turn_count if state is not None else 0,
        intake_clarified=state.intake_clarified if state is not None else False,
    )
    plan = plan_adaptive_execution(
        raw_user_text,
        store=store,
        workspace_files=hook_input.workspacePaths,
    )

    if state is not None:
        state.execution_path = plan.execution_path.value
        state.active_team_blueprint_id = plan.reuse_blueprint_id or ""
        if state.prompt_turn_count >= 1 and not clarity.should_pause_before_mutation:
            state.intake_clarified = True
        state.prompt_turn_count += 1
        store.save_session_state(state)

    if plan.execution_path == ExecutionPath.FAST_PATH and not clarity.should_pause_before_mutation:
        return {}

    msg_parts: list[str] = []
    if clarity.should_pause_before_mutation and clarity.guidance_hint:
        msg_parts.append(clarity.guidance_hint)

    pack = None
    if plan.execution_path != ExecutionPath.FAST_PATH:
        pack = build_context_pack(
            store=store,
            keywords=query_text,
            max_bytes=1350,
            knowledge_limit=3,
            failure_limit=2,
            include_unverified_failures=False,
            workspace_paths=hook_input.workspacePaths,
            active_domain=plan.domain,
        )
        if pack.items or pack.failures or pack.scope_blocked_count > 0:
            import uuid
            from engine.models import EvolutionBudgetEntry

            active_scope = (
                f"repo:{Path(hook_input.workspacePaths[0]).name.strip().lower()}"
                if hook_input.workspacePaths
                else (f"domain:{plan.domain}" if plan.domain and plan.domain != "general" else "global")
            )
            store.record_evolution_budget(
                EvolutionBudgetEntry(
                    budget_id=f"eb-ctx-{uuid.uuid4().hex[:10]}",
                    conversation_id=hook_input.conversationId or "",
                    operation_kind="context_injection",
                    scope=active_scope,
                    rollouts=0,
                    improvement_stages=0,
                    retries=0,
                    llm_calls=0,
                    items_evaluated=len(pack.items) + len(pack.failures) + pack.scope_blocked_count,
                    items_promoted=len(pack.items),
                    items_rejected=0,
                    items_blocked_by_scope=pack.scope_blocked_count,
                    context_bytes_injected=pack.total_bytes,
                    notes=f"domain={plan.domain}",
                )
            )
        if pack.rendered_text:
            msg_parts.append(pack.rendered_text)

        skill_hint = resolve_canonical_skill_hint(raw_user_text, cache_dir=store.root_dir)
        if skill_hint:
            cur_bytes = len("\n".join(msg_parts).encode("utf-8"))
            if cur_bytes + len(skill_hint.encode("utf-8")) + 1 <= 1650:
                msg_parts.append(skill_hint)

    if plan.domain == "network":
        from engine.agent_registry import get_context_profile_status

        profile_status = get_context_profile_status()
        if not profile_status.get("nea_network_enabled", True):
            net_hint = (
                "[Plugin Context Hint] Network task detected while 'nea-network' is disabled "
                "(Coding profile); re-enable Network or Full profile in the Evolution Side Pane "
                "if live NEA MCP tools are needed."
            )
            cur_net_bytes = len("\n".join(msg_parts).encode("utf-8"))
            if cur_net_bytes + len(net_hint.encode("utf-8")) + 1 <= 1650:
                msg_parts.append(net_hint)

    if plan.execution_path == ExecutionPath.MULTI_AGENT and plan.recommended_agents:
        from engine.agent_registry import resolve_active_router_roles

        active_pairs = resolve_active_router_roles(plan.recommended_agents)
        if active_pairs:
            roles = ", ".join(f"{r}({t})" for r, t in active_pairs)
            bp_note = f" blueprint={plan.reuse_blueprint_id}" if plan.reuse_blueprint_id else ""
            shard_note = (
                " sharding=Workspace:share|disjoint_leases"
                if any(r == "software-developer" for r, _ in active_pairs)
                else ""
            )
            route_hint = (
                f"[Evolution 3.2 Router] path=multi_agent pattern={plan.coordination_pattern.value}"
                f"{bp_note}{shard_note} roles=[{roles}]"
            )
            current_bytes = len("\n".join(msg_parts).encode("utf-8"))
            if current_bytes + len(route_hint.encode("utf-8")) + 1 <= 1650:
                msg_parts.append(route_hint)

    if not msg_parts:
        return {}

    reused_ids = [item["item_id"] for item in pack.items] if pack is not None else []
    if reused_ids:
        store.increment_knowledge_usage(reused_ids)
        if hook_input.conversationId:
            latest_state = store.get_session_state(hook_input.conversationId)
            latest_state.knowledge_reused_ids = sorted(
                set(latest_state.knowledge_reused_ids + reused_ids)
            )
            store.save_session_state(latest_state)

    return {"injectSteps": [{"systemMessage": {"systemMessage": "\n".join(msg_parts)}}]}


def handle_session_start(hook_input: Any, store: Any) -> dict[str, Any]:
    """Inject bounded, fresh VERIFIED context and skip overhead on Fast Path queries.

    Args:
        hook_input: Parsed SessionStart stdin payload.
        store: EvolutionStore instance.

    Returns:
        Hook response dict matching Antigravity SessionStart contract.
    """
    workspace_terms = " ".join(Path(p).name for p in hook_input.workspacePaths if p)
    raw_prompt = (hook_input.lastUserInput or "").strip()
    if raw_prompt:
        write_prompt_fingerprint(
            store.root_dir,
            hook_input.conversationId or "default",
            raw_prompt,
        )
    query_text = f"{workspace_terms} {raw_prompt}".strip()
    if not query_text:
        return {}
    return _inject_verified_context_for_query(hook_input, store, query_text)


def handle_pre_invocation(hook_input: Any, store: Any) -> dict[str, Any]:
    """Check circuit breaker, inject one-shot JIT error recovery, or recall on new prompt."""
    from engine.governor import UsageGovernor

    gov_out = UsageGovernor(store=store).evaluate_pre_invocation(hook_input)
    if gov_out.get("terminationBehavior") == "terminate":
        return gov_out

    cid = hook_input.conversationId or "default"
    raw_prompt = (hook_input.lastUserInput or "").strip()

    last_err = pop_last_error_flag(store.root_dir, cid)
    if last_err is not None:
        if raw_prompt and not read_prompt_fingerprint(store.root_dir, cid):
            write_prompt_fingerprint(store.root_dir, cid, raw_prompt)
        err_query = f"{last_err.get('tool', '')} {last_err.get('error', '')}".strip()
        if not detect_untrusted_override(err_query)["suspicious"]:
            from engine.causal_learning import is_workspace_compatible

            raw_matches = store.query_knowledge(
                keywords=err_query,
                include_unverified=False,
                limit=4,
                increment_usage=False,
            )
            matches = [
                m
                for m in raw_matches
                if is_workspace_compatible(
                    m.environment_scope,
                    f"{m.title}\n{m.summary}\n{m.content}",
                    hook_input.workspacePaths,
                )
            ][:2]
            if matches:
                store.increment_knowledge_usage([m.item_id for m in matches])
        else:
            matches = []
        if matches:
            reused_ids = [m.item_id for m in matches]
            if hook_input.conversationId:
                state = store.get_session_state(hook_input.conversationId)
                state.knowledge_reused_ids = sorted(set(state.knowledge_reused_ids + reused_ids))
                store.save_session_state(state)
            lines = ["[Antigravity Evolution JIT Recovery] Verified fix for recent tool error:"]
            for m in matches:
                lines.append(f"- {m.title}: {m.summary}")
            return {"injectSteps": [{"systemMessage": {"systemMessage": "\n".join(lines)}}]}

    if raw_prompt:
        fp = compute_prompt_fingerprint(raw_prompt)
        if read_prompt_fingerprint(store.root_dir, cid) != fp:
            write_prompt_fingerprint(store.root_dir, cid, raw_prompt)
            workspace_terms = " ".join(Path(p).name for p in hook_input.workspacePaths if p)
            query_text = f"{workspace_terms} {raw_prompt}".strip()
            return _inject_verified_context_for_query(hook_input, store, query_text)

    return gov_out


def handle_pre_tool_use(
    hook_input: Any, store: Any | None = None
) -> dict[str, Any]:
    """Evaluate tool calls against DestructiveGuard safety and UsageGovernor guards.

    Args:
        hook_input: Parsed PreToolUse stdin payload.
        store: Optional EvolutionStore for stateful duplicate/budget guards.

    Returns:
        Hook response dict with decision ('allow', 'deny', 'ask', or 'force_ask').
    """
    from engine.governor import UsageGovernor
    from engine.store import EvolutionStore

    active_store = store
    if active_store is None:
        gov = UsageGovernor(store=EvolutionStore())
        if hook_input.toolCall is None:
            return {"decision": "allow"}
        safety = gov._check_safety_gates(hook_input.toolCall.name, hook_input.toolCall.args)
        return safety if safety is not None else {"decision": "allow"}
    return UsageGovernor(store=active_store).evaluate_pre_tool_use(hook_input)


def handle_post_tool_use(hook_input: Any, store: Any) -> dict[str, Any]:
    """Update governor state and queue local learning events for errors or test runs."""
    from engine.governor import UsageGovernor
    from engine.transcript_analyzer import _TEST_COMMAND_RE

    UsageGovernor(store=store).record_post_tool_use(hook_input)
    if hook_input.toolCall is not None:
        name = hook_input.toolCall.name
        args = hook_input.toolCall.args
        if hook_input.error:
            write_last_error_flag(
                store.root_dir,
                hook_input.conversationId or "default",
                name,
                hook_input.error,
            )
            store.enqueue_learning_event(
                conversation_id=hook_input.conversationId or "unknown",
                event_type="tool_failed",
                payload={"tool": name, "error": hook_input.error[:240]},
            )
        elif name == "run_command" and _TEST_COMMAND_RE.search(str(args.get("CommandLine", ""))):
            store.enqueue_learning_event(
                conversation_id=hook_input.conversationId or "unknown",
                event_type="tests_executed",
                payload={"command": str(args.get("CommandLine", ""))[:160]},
            )
    return {}


def _filter_attributed_lesson_ids(
    store: Any,
    reused_ids: list[str],
    tools_used: list[str],
) -> list[str]:
    """Return only injected lesson IDs whose tool/technology domain was actually exercised in this turn."""
    if not reused_ids or not tools_used:
        return []
    used_low = {t.strip().lower() for t in tools_used if t and t.strip()}
    if not used_low:
        return []
    known_tools = {"run_command", "read_file", "write_file", "edit_file", "invoke_subagent", "call_mcp_tool"}
    attributed: list[str] = []
    for item_id in reused_ids:
        item = store.get_knowledge(item_id)
        if item is None:
            continue
        item_tags = {t.strip().lower() for t in [*item.tech_context, *item.tags] if t}
        item_tools = item_tags & known_tools
        if item_tools:
            if item_tools & used_low:
                attributed.append(item_id)
        elif used_low & known_tools:
            attributed.append(item_id)
    return attributed


def _maybe_run_periodic_stop_maintenance(store: Any, interval: int = 15) -> bool:
    """Increment Stop counter and run staleness + conflict hygiene every `interval` stops."""
    flags_dir = Path(store.root_dir) / ".guard_flags"
    counter_path = flags_dir / "stop_maint_counter"
    count = 0
    try:
        flags_dir.mkdir(parents=True, exist_ok=True)
        if counter_path.exists():
            raw = counter_path.read_text(encoding="utf-8").strip()
            count = int(raw) if raw.isdigit() else 0
    except OSError:
        count = 0

    count += 1
    ran_maintenance = False
    if interval > 0 and count >= interval:
        store.refresh_staleness()
        store.detect_and_mark_conflicts()
        count = 0
        ran_maintenance = True

    try:
        counter_path.write_text(str(count), encoding="utf-8")
    except OSError:
        pass
    return ran_maintenance


def _release_idle_leases_on_stop(
    hook_input: Any,
    store: Any,
    state: Any,
) -> None:
    """Release dynamic resource leases held by an idle session or completed child subagent."""
    if not hook_input.conversationId or not has_subagents_active_flag(store.root_dir):
        return
    from engine._models._primitives import RuntimeTaskStatus

    resolved_state = state if state is not None else store.get_session_state(hook_input.conversationId)
    is_child = bool(resolved_state.parent_conversation_id)
    if hook_input.fullyIdle or is_child:
        store.release_session_leases(hook_input.conversationId)
    if is_child and hook_input.fullyIdle:
        for p_task in store.list_runtime_tasks(resolved_state.parent_conversation_id):
            if (
                p_task.status == RuntimeTaskStatus.RUNNING
                and (
                    p_task.child_conversation_id == hook_input.conversationId
                    or p_task.instance_id == hook_input.conversationId
                )
            ):
                p_task.status = RuntimeTaskStatus.COMPLETED
                store.save_runtime_task(p_task)
        store.sync_subagents_active_flag()


def handle_stop(hook_input: Any, store: Any) -> dict[str, Any]:
    """Run O(1) incremental transcript analysis, verified outcome attribution, and ENG-TEST-001 guard."""
    from engine.governor import reconcile_running_subagent_tasks
    from engine.models import ExecutionPath
    from engine.skill_factory import auto_crystallize_skill_drafts
    from engine.transcript_analyzer import (
        _inspect_steps,
        analyze_and_record,
        parse_transcript_steps_incremental,
    )
    from engine.workflow_evolver import evolve_completed_workflow

    if hook_input.terminationReason and hook_input.terminationReason != "NO_TOOL_CALL":
        _release_idle_leases_on_stop(hook_input, store, None)
        return {}

    state = store.get_session_state(hook_input.conversationId) if hook_input.conversationId else None
    transcript_path = Path(hook_input.transcriptPath) if hook_input.transcriptPath else None
    if transcript_path is None or not transcript_path.exists():
        _release_idle_leases_on_stop(hook_input, store, state)
        return {}

    cid = hook_input.conversationId or "unknown"
    if hook_input.conversationId:
        reconcile_running_subagent_tasks(
            store=store,
            conversation_id=hook_input.conversationId,
            transcript_path=str(transcript_path),
        )

    steps, next_line, next_offset = parse_transcript_steps_incremental(
        transcript_path,
        last_line=state.last_transcript_line if state is not None else 0,
        last_byte_offset=state.last_transcript_byte_offset if state is not None else 0,
    )
    if not steps:
        _release_idle_leases_on_stop(hook_input, store, state)
        return {}

    info = _inspect_steps(steps, transcript_path=transcript_path)
    if state is not None:
        state.last_transcript_line = next_line
        state.last_transcript_byte_offset = next_offset
        if state.knowledge_reused_ids:
            attributed_ids = _filter_attributed_lesson_ids(
                store=store,
                reused_ids=state.knowledge_reused_ids,
                tools_used=info["tools_used"],
            )
            if attributed_ids:
                final_err = str(steps[-1].get("status", "")).upper() == "ERROR"
                if info["error_count"] == 0 and not final_err:
                    store.record_lesson_outcomes(attributed_ids, succeeded=True)
                elif final_err or state.consecutive_errors >= 2:
                    store.record_lesson_outcomes(attributed_ids, succeeded=False)
            state.knowledge_reused_ids = []
        store.save_session_state(state)

        if (
            state.execution_path == ExecutionPath.FAST_PATH.value
            and not info["errors"]
            and not info["edited_code_files"]
            and not info["subagents_used"]
        ):
            _release_idle_leases_on_stop(hook_input, store, state)
            return {}

    analyze_and_record(
        store=store,
        transcript_path=transcript_path,
        conversation_id=cid,
        objective=hook_input.lastUserInput[:200],
        preloaded_steps=steps,
    )
    unprocessed = store.list_unprocessed_events(limit=50)
    if unprocessed:
        store.mark_events_processed([ev.event_id for ev in unprocessed if ev.conversation_id == cid])
    evolve_completed_workflow(
        store=store,
        conversation_id=cid,
        objective=hook_input.lastUserInput[:200],
        step_count=len(steps),
        error_count=info["error_count"],
        tests_executed=info["tests_executed"],
        final_step_error=(str(steps[-1].get("status", "")).upper() == "ERROR"),
        tools_used=info["tools_used"],
        subagents_used=[pair[0] for pair in info["subagents_used"]],
        edited_code_files=info["edited_code_files"],
        workspace_paths=hook_input.workspacePaths,
        is_child_subagent=bool(state is not None and state.parent_conversation_id),
    )
    auto_crystallize_skill_drafts(store)
    _maybe_run_periodic_stop_maintenance(store)
    _release_idle_leases_on_stop(hook_input, store, state)

    if (
        not hook_input.continuationActive
        and hook_input.executionNum == 0
        and info["edited_code_files"]
        and not info["tests_executed"]
    ):
        return {
            "decision": "continue",
            "reason": (
                "ENG-TEST-001 reminder: Production code files were edited in this turn "
                "without observed test execution. Run relevant tests or explain why testing "
                "does not apply before finishing."
            ),
        }
    return {}


def _parse_fast_cli_args(argv: list[str]) -> tuple[str, Path | None] | None:
    """Parse common fast-path hook arguments without importing argparse."""
    if not argv:
        return None
    event = argv[0]
    if event not in {"pre-invocation", "pre-tool-use", "post-tool-use"}:
        return None
    if len(argv) == 1:
        return (event, None)
    if len(argv) == 3 and argv[1] == "--store-dir":
        return (event, Path(argv[2]))
    return None


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint invoked by Antigravity hooks.json."""
    raw_argv = sys.argv[1:] if argv is None else argv
    fast_parsed = _parse_fast_cli_args(raw_argv)
    if fast_parsed is not None:
        ev_name, fast_store_dir = fast_parsed
        raw_stdin = sys.stdin.read().strip()
        try:
            payload = json.loads(raw_stdin) if raw_stdin else {}
            if not isinstance(payload, dict):
                raise ValueError("Hook payload must be a JSON object.")
        except (json.JSONDecodeError, ValueError):
            sys.stdout.write(
                json.dumps({"decision": "allow"} if ev_name == "pre-tool-use" else {})
            )
            return 0
        try:
            fast_out: dict[str, Any] | None = None
            if ev_name == "pre-invocation":
                fast_out = try_pre_invocation_fast(payload, fast_store_dir)
            elif ev_name == "pre-tool-use":
                fast_out = try_pre_tool_use_fast(payload, fast_store_dir)
            elif ev_name == "post-tool-use":
                fast_out = try_post_tool_use_fast(payload, fast_store_dir)
            if fast_out is not None:
                sys.stdout.write(json.dumps(fast_out))
                return 0
        except (OSError, ValueError, KeyError):
            pass
    else:
        raw_stdin = sys.stdin.read().strip()

    import argparse
    import logging

    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Antigravity Evolution hook runner")
    parser.add_argument(
        "event",
        choices=["session-start", "pre-invocation", "pre-tool-use", "post-tool-use", "stop"],
    )
    parser.add_argument("--store-dir", type=Path, default=None, help="Optional override store directory")
    args = parser.parse_args(raw_argv)

    try:
        payload = json.loads(raw_stdin) if raw_stdin else {}
        if not isinstance(payload, dict):
            raise ValueError("Hook payload must be a JSON object.")
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Invalid hook input JSON: %s", exc)
        sys.stdout.write(json.dumps({"decision": "allow"} if args.event == "pre-tool-use" else {}))
        return 0

    if fast_parsed is None:
        try:
            fast_result: dict[str, Any] | None = None
            if args.event == "pre-invocation":
                fast_result = try_pre_invocation_fast(payload, args.store_dir)
            elif args.event == "pre-tool-use":
                fast_result = try_pre_tool_use_fast(payload, args.store_dir)
            elif args.event == "post-tool-use":
                fast_result = try_post_tool_use_fast(payload, args.store_dir)
            if fast_result is not None:
                sys.stdout.write(json.dumps(fast_result))
                return 0
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Fast hook path fallback for %s: %s", args.event, exc)

    if "site" not in sys.modules:
        import site

        site.main()

    from pydantic import ValidationError
    import sqlite3
    from engine._models._core import HookInput
    from engine.store import EvolutionStore

    try:
        hook_input = HookInput.model_validate(payload)
    except ValidationError as exc:
        logger.warning("Invalid hook input schema: %s", exc)
        sys.stdout.write(json.dumps({"decision": "allow"} if args.event == "pre-tool-use" else {}))
        return 0

    try:
        store = EvolutionStore(root_dir=args.store_dir)
        match args.event:
            case "session-start":
                result = handle_session_start(hook_input, store)
            case "pre-invocation":
                result = handle_pre_invocation(hook_input, store)
            case "pre-tool-use":
                result = handle_pre_tool_use(hook_input, store)
            case "post-tool-use":
                result = handle_post_tool_use(hook_input, store)
            case "stop":
                result = handle_stop(hook_input, store)
            case _:
                result = {}
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        logger.error("Hook execution error for %s: %s", args.event, exc)
        result = {"decision": "allow"} if args.event == "pre-tool-use" else {}

    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
