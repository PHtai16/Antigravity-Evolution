"""Antigravity lifecycle hook handlers for SessionStart, PreInvocation, PreToolUse, PostToolUse, and Stop."""

import json
from pathlib import Path
import sys
from typing import Any

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.guards_core import (  # noqa: E402
    try_post_tool_use_fast,
    try_pre_invocation_fast,
    try_pre_tool_use_fast,
)


def handle_session_start(hook_input: Any, store: Any) -> dict[str, Any]:
    """Inject bounded, fresh VERIFIED context and skip overhead on Fast Path queries.

    Args:
        hook_input: Parsed SessionStart stdin payload.
        store: EvolutionStore instance.

    Returns:
        Hook response dict matching Antigravity SessionStart contract.
    """
    from engine.models import ExecutionPath
    from engine.routing import build_context_pack, plan_adaptive_execution

    workspace_terms = " ".join(Path(p).name for p in hook_input.workspacePaths if p)
    query_text = f"{workspace_terms} {hook_input.lastUserInput}".strip()
    if not query_text:
        return {}

    plan = plan_adaptive_execution(
        hook_input.lastUserInput or query_text,
        store=store,
        workspace_files=hook_input.workspacePaths,
    )
    if hook_input.conversationId:
        state = store.get_session_state(hook_input.conversationId)
        state.execution_path = plan.execution_path.value
        state.active_team_blueprint_id = plan.reuse_blueprint_id or ""
        store.save_session_state(state)

    if plan.execution_path == ExecutionPath.FAST_PATH:
        return {}

    pack = build_context_pack(
        store=store,
        keywords=query_text,
        max_bytes=1600,
        knowledge_limit=3,
        failure_limit=2,
        include_unverified_failures=False,
    )

    msg_parts: list[str] = []
    if pack.rendered_text:
        msg_parts.append(pack.rendered_text)

    if plan.execution_path == ExecutionPath.MULTI_AGENT and plan.recommended_agents:
        roles = ", ".join(
            f"{a.agent_role}({a.model_tier.value})" for a in plan.recommended_agents
        )
        bp_note = f" blueprint={plan.reuse_blueprint_id}" if plan.reuse_blueprint_id else ""
        route_hint = (
            f"[Evolution 2.0 Router] path=multi_agent pattern={plan.coordination_pattern.value}"
            f"{bp_note} roles=[{roles}]"
        )
        current_bytes = len("\n".join(msg_parts).encode("utf-8"))
        if current_bytes + len(route_hint.encode("utf-8")) + 1 <= 1600:
            msg_parts.append(route_hint)

    if not msg_parts:
        return {}

    reused_ids = [item["item_id"] for item in pack.items]
    if reused_ids:
        store.increment_knowledge_usage(reused_ids)
        if hook_input.conversationId:
            state = store.get_session_state(hook_input.conversationId)
            merged = sorted(set(state.knowledge_reused_ids + reused_ids))
            state.knowledge_reused_ids = merged
            store.save_session_state(state)

    return {"injectSteps": [{"systemMessage": {"systemMessage": "\n".join(msg_parts)}}]}


def handle_pre_invocation(hook_input: Any, store: Any) -> dict[str, Any]:
    """Check circuit breaker and per-turn invocation budget before calling the model."""
    from engine.governor import UsageGovernor

    return UsageGovernor(store=store).evaluate_pre_invocation(hook_input)


def handle_pre_tool_use(
    hook_input: Any, store: Any | None = None
) -> dict[str, Any]:
    """Evaluate tool calls against HUMAN-APPROVAL-001 safety and UsageGovernor guards.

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
        # Stateless fallback checks safety gates only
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


def handle_stop(hook_input: Any, store: Any) -> dict[str, Any]:
    """Queue local stop event, run zero-AI batch learning, and guard untested code edits.

    Args:
        hook_input: Parsed Stop stdin payload.
        store: EvolutionStore instance.

    Returns:
        Hook response dict ({} to allow stop, or {'decision': 'continue', 'reason': ...}).
    """
    from engine.models import ExecutionPath
    from engine.transcript_analyzer import _inspect_steps, batch_learn, parse_transcript_steps

    if hook_input.terminationReason and hook_input.terminationReason != "NO_TOOL_CALL":
        return {}

    transcript_path = Path(hook_input.transcriptPath) if hook_input.transcriptPath else None
    if transcript_path is None or not transcript_path.exists():
        return {}

    steps = parse_transcript_steps(transcript_path)
    if not steps:
        return {}

    info = _inspect_steps(steps)
    cid = hook_input.conversationId or "unknown"
    if hook_input.conversationId:
        state = store.get_session_state(hook_input.conversationId)
        if (
            state.execution_path == ExecutionPath.FAST_PATH.value
            and not info["errors"]
            and not info["edited_code_files"]
            and not info["subagents_used"]
        ):
            return {}

    store.enqueue_learning_event(
        conversation_id=cid,
        event_type="session_stop",
        payload={
            "transcript_path": str(transcript_path),
            "objective": hook_input.lastUserInput[:200],
        },
    )
    batch_learn(store=store, min_events=1, force=True)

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

    import argparse  # noqa: PLC0415
    import logging  # noqa: PLC0415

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

    # Zero-Pydantic stdlib fast path for high-frequency hook events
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

    # Lazy-enable site-packages when launched with `python -S` and falling back to Pydantic
    if "site" not in sys.modules:
        import site  # noqa: PLC0415

        site.main()

    from pydantic import ValidationError
    from engine.models import HookInput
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
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Hook execution error for %s: %s", args.event, exc)
        result = {"decision": "allow"} if args.event == "pre-tool-use" else {}

    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
