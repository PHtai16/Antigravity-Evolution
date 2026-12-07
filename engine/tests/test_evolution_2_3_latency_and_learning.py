"""Specification and regression tests for Evolution v2.3.0 latency fast-path and causal learning."""

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import cli, guards_core, hooks_runner  # noqa: E402
from engine.models import (  # noqa: E402
    CauseCertainty,
    FailurePattern,
    HookInput,
    KnowledgeStatus,
)
from engine.store import EvolutionStore  # noqa: E402
from engine.transcript_analyzer import (  # noqa: E402
    analyze_and_record,
    backfill_causal_lessons,
    extract_causal_recoveries,
    is_ephemeral_tool_noise,
    strip_step_boilerplate,
)


@pytest.fixture
def isolated_store(tmp_path: Path) -> EvolutionStore:
    """Create a fresh isolated v4 EvolutionStore for v2.3.0 tests.

    Args:
        tmp_path: Pytest temporary directory fixture.

    Returns:
        Initialized EvolutionStore instance.
    """
    return EvolutionStore(root_dir=tmp_path / "evo23-store")


def test_hooks_json_removes_pre_invocation_and_uses_no_site_startup() -> None:
    """Verify high-frequency hooks (PreInvocation, PreToolUse, PostToolUse) use python -S."""
    hooks_path = _PLUGIN_ROOT / "hooks.json"
    with hooks_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    lifecycle = data["evolution-lifecycle"]
    assert "python -S -X utf8" in lifecycle["PreInvocation"][0]["command"]

    pre_group = lifecycle["PreToolUse"][0]
    post_group = lifecycle["PostToolUse"][0]
    assert "python -S -X utf8" in pre_group["hooks"][0]["command"]
    assert "python -S -X utf8" in post_group["hooks"][0]["command"]
    assert "write_file" not in post_group["matcher"]
    assert "edit_file" not in post_group["matcher"]
    assert "run_command" in post_group["matcher"]


def test_fast_path_skips_sqlite_on_clean_steps_and_preserves_guards(
    isolated_store: EvolutionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clean tool calls perform zero SQLite opens while guards remain enforced."""
    connect_calls = 0
    original_connect = guards_core._fast_connect

    def counting_connect(store_dir: Path | None) -> Any:
        nonlocal connect_calls
        connect_calls += 1
        return original_connect(store_dir)

    monkeypatch.setattr(guards_core, "_fast_connect", counting_connect)
    sdir = isolated_store.root_dir
    cid = "conv-fast-23"

    # 1. Clean run_command + clean write_file on unread file -> 0 SQLite connections
    pre_cmd = guards_core.try_pre_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}},
        },
        sdir,
    )
    post_cmd = guards_core.try_post_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}},
        },
        sdir,
    )
    pre_write = guards_core.try_pre_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {"name": "write_file", "args": {"Path": "src/new_mod.py"}},
        },
        sdir,
    )
    assert pre_cmd == {"decision": "allow"}
    assert post_cmd == {}
    assert pre_write == {"decision": "allow"}
    assert connect_calls == 0

    # 2. Safety gates still fire in pure memory with 0 SQLite connections
    safety_block = guards_core.try_pre_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "rm -rf /"}},
        },
        sdir,
    )
    protected_cfg = guards_core.try_pre_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {
                "name": "edit_file",
                "args": {"Path": r"C:\Users\demo\.gemini\config\config.json"},
            },
        },
        sdir,
    )
    assert safety_block is not None and safety_block["decision"] == "force_ask"
    assert protected_cfg is not None and protected_cfg["decision"] == "ask"
    assert connect_calls == 0

    # 3. Duplicate read_file blocks on 3rd read, and edit_file in PreToolUse resets it!
    read_payload = {
        "conversationId": cid,
        "toolCall": {
            "name": "read_file",
            "args": {"Path": "src/target.py", "StartLine": 1, "EndLine": 40},
        },
    }
    assert guards_core.try_pre_tool_use_fast(read_payload, sdir) == {"decision": "allow"}
    assert guards_core.try_pre_tool_use_fast(read_payload, sdir) == {"decision": "allow"}
    denied_read = guards_core.try_pre_tool_use_fast(read_payload, sdir)
    assert denied_read is not None and denied_read["decision"] == "deny"

    edit_reset = guards_core.try_pre_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {"name": "edit_file", "args": {"Path": "src/target.py"}},
        },
        sdir,
    )
    assert edit_reset == {"decision": "allow"}
    assert guards_core.try_pre_tool_use_fast(read_payload, sdir) == {"decision": "allow"}

    # 4. Consecutive PostToolUse errors trip circuit breaker enforced in PreToolUse
    for idx in range(guards_core.MAX_CONSECUTIVE_ERRORS):
        guards_core.try_post_tool_use_fast(
            {
                "conversationId": cid,
                "toolCall": {"name": "run_command", "args": {"CommandLine": f"bad_cmd_{idx}"}},
                "error": "Command failed",
            },
            sdir,
        )
    tripped = guards_core.try_pre_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}},
        },
        sdir,
    )
    assert tripped is not None
    assert tripped["decision"] == "deny"
    assert "circuit breaker" in tripped["reason"].lower()


def test_python_no_site_flag_supports_both_fast_and_pydantic_slow_paths(
    isolated_store: EvolutionStore,
) -> None:
    """Verify `python -S -X utf8 hooks_runner.py` works for fast stdlib and Pydantic paths."""
    runner_path = str(_PLUGIN_ROOT / "engine" / "hooks_runner.py")
    sdir = str(isolated_store.root_dir)

    fast_proc = subprocess.run(
        [sys.executable, "-S", "-X", "utf8", runner_path, "pre-tool-use", "--store-dir", sdir],
        input=json.dumps({
            "conversationId": "subproc-fast",
            "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}},
        }),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(fast_proc.stdout) == {"decision": "allow"}

    # Slow path (`invoke_subagent` requires Pydantic + routing) must lazy-init site-packages
    slow_proc = subprocess.run(
        [sys.executable, "-S", "-X", "utf8", runner_path, "pre-tool-use", "--store-dir", sdir],
        input=json.dumps({
            "conversationId": "subproc-slow",
            "toolCall": {
                "name": "invoke_subagent",
                "args": {
                    "TypeName": "researcher",
                    "Role": "Doc Reader",
                    "Model": "flash",
                    "Prompt": "Summarize docs",
                },
            },
        }),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(slow_proc.stdout) == {"decision": "allow"}


def test_causal_learning_extracts_verified_lessons_filters_noise_and_reuses_knowledge(
    isolated_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """Verify causal extraction from transcript_full.jsonl, noise filtering, redaction, and reuse."""
    logs_dir = tmp_path / "conv-causal" / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    short_path = logs_dir / "transcript.jsonl"
    full_path = logs_dir / "transcript_full.jsonl"

    full_steps = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "content": "Inspect installed Antigravity plugins on Windows and run pytest",
            "created_at": "2026-12-07T10:00:00Z",
        },
        # Noise error: StartLine > EndLine -> must be ignored completely
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "read_file", "args": {"Path": "C:/proj/app.py", "StartLine": 300, "EndLine": 100}}
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "ERROR",
            "error": "invalid line range: StartLine 300 is greater than EndLine 100",
            "content": "Created At: 2026-12-07T10:00:02+07:00\nCompleted At: 2026-12-07T10:00:02+07:00\nEncountered error in step execution: invalid line range: StartLine 300 is greater than EndLine 100",
        },
        # Real causal error 1: run_command non-zero exit with secret in command, recovered by lsrpc command
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {"CommandLine": "agy plugin list --token sk-live-1234567890abcdefghijklmnop"},
                }
            ],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "content": (
                "Created At: 2026-12-07T10:00:05+07:00\n"
                "Completed At: 2026-12-07T10:00:06+07:00\n"
                "Command exited with code 1.\n\n"
                "Command output:\n"
                "agy : The term 'agy' is not recognized as the name of a cmdlet, function, script file, or operable program."
            ),
        },
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": "Invoke-RestMethod -Method Post -Uri http://$env:ANTIGRAVITY_LS_ADDRESS/exa.language_server_pb.LanguageServerService/GetAllPlugins"
                    },
                }
            ],
        },
        {
            "step_index": 6,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Created At: 2026-12-07T10:00:08+07:00\nCompleted At: 2026-12-07T10:00:09+07:00\nCommand exited with code 0.\n\nCommand output:\nplugins listed ok",
        },
        # Clean test execution at end of session
        {
            "step_index": 7,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "edit_file", "args": {"Path": "C:/proj/plugin_helper.py"}},
                {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
            ],
            "created_at": "2026-12-07T10:01:00Z",
        },
    ]

    # Compact transcript truncates step 4 content so analyzer MUST consult transcript_full.jsonl
    compact_steps = []
    for st in full_steps:
        copy_st = dict(st)
        if st["step_index"] == 4:
            copy_st["content"] = "Created At: 2026-12-07T10:00:05+07:00\nCompleted At: 2026-12-07T10:00:06+07:00\nCommand exited with code 1."
            copy_st["truncated_fields"] = ["content"]
        compact_steps.append(copy_st)

    short_path.write_text("\n".join(json.dumps(s) for s in compact_steps), encoding="utf-8")
    full_path.write_text("\n".join(json.dumps(s) for s in full_steps), encoding="utf-8")

    res = analyze_and_record(
        store=isolated_store,
        transcript_path=short_path,
        conversation_id="conv-causal-1",
    )
    assert res["recorded"] is True

    # Noise error (`invalid line range`) must NOT pollute failure_patterns
    all_failures = isolated_store.query_failures("", limit=20, include_unverified=True)
    assert all("invalid line range" not in f.symptoms.lower() for f in all_failures)
    assert all(not f.symptoms.startswith("Created At:") for f in all_failures)
    assert any("agy" in f.symptoms.lower() for f in all_failures)
    assert all("sk-live-" not in json.dumps(f.model_dump()) for f in all_failures)

    # Verified causal KnowledgeItem must be created and retrievable via SessionStart!
    verified_items = isolated_store.query_knowledge("agy plugins Windows", include_unverified=False)
    assert len(verified_items) >= 1
    causal_item = verified_items[0]
    assert causal_item.status == KnowledgeStatus.VERIFIED
    assert "GetAllPlugins" in causal_item.content or "GetAllPlugins" in causal_item.summary
    assert "sk-live-" not in causal_item.content

    # Subsequent session on matching topic reuses the VERIFIED item and records knowledge_reused >= 1
    start_out = hooks_runner.handle_session_start(
        HookInput(
            conversationId="conv-reuse-2",
            workspacePaths=["C:/proj"],
            lastUserInput="Design multi-module script to inspect installed Antigravity plugins on Windows",
        ),
        isolated_store,
    )
    assert "injectSteps" in start_out
    injected_msg = start_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert causal_item.title in injected_msg

    # When conv-reuse-2 finishes, knowledge_reused count in AgentMetricRecord is >= 1
    reuse_transcript = tmp_path / "reuse.jsonl"
    reuse_transcript.write_text(
        json.dumps({
            "step_index": 0,
            "type": "USER_INPUT",
            "content": "Inspect installed Antigravity plugins on Windows",
        })
        + "\n"
        + json.dumps({
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pytest -q"}}],
        }),
        encoding="utf-8",
    )
    analyze_and_record(
        store=isolated_store,
        transcript_path=reuse_transcript,
        conversation_id="conv-reuse-2",
    )
    stats = {s["agent_name"]: s for s in isolated_store.get_agent_stats()}
    assert stats["master-orchestrator"]["total_knowledge_reused"] >= 1


def test_cli_prune_noise_removes_legacy_generic_failures_and_preserves_valid_ones(
    isolated_store: EvolutionStore,
) -> None:
    """Verify `cli.py prune-noise` deletes legacy timestamp/generic failure rows safely."""
    isolated_store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-noise-1",
            environment="windows",
            technology="edit_file,read_file",
            symptoms="Created At: 2026-12-04T15:12:32+07:00\nCompleted At: 2026-12-04T15:12:54+07:00\nEncountered error in step execution: tool",
            root_cause="Observed tool failure during execution; verify before promoting.",
            certainty=CauseCertainty.PROBABLE,
            resolution="Recovered after tool error within session",
        )
    )
    isolated_store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-real-1",
            environment="windows",
            technology="powershell",
            symptoms="ParserError: The token '&&' is not a valid statement separator in Windows PowerShell 5.1",
            root_cause="PowerShell 5.1 does not support && chaining",
            certainty=CauseCertainty.CONFIRMED,
            resolution="Use ';' and check $LASTEXITCODE instead of '&&'.",
        )
    )

    rc = cli.main(["--store-dir", str(isolated_store.root_dir), "prune-noise"])
    assert rc == 0

    remaining = isolated_store.query_failures("", limit=20, include_unverified=True)
    assert len(remaining) == 1
    assert remaining[0].failure_id == "fail-real-1"


def test_public_helpers_handle_failure_paths_malformed_jsonl_and_non_matching_reads(
    isolated_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """Verify failure paths: empty/malformed transcripts, unrelated read_file, and missing dirs."""
    assert strip_step_boilerplate("") == ""
    assert is_ephemeral_tool_noise("tool") is True
    assert is_ephemeral_tool_noise("already exists. To overwrite it, retry with Overwrite=true") is True
    assert is_ephemeral_tool_noise("PermissionError: Access denied on serial COM3") is False

    # Empty steps and missing backfill directory return empty safely
    assert extract_causal_recoveries([]) == []
    assert backfill_causal_lessons(isolated_store, tmp_path / "no-such-brain") == {
        "scanned_transcripts": 0,
        "lessons_persisted": 0,
    }

    # Unrelated read_file after missing read_file must NOT pair falsely, while same-basename pairs!
    logs_dir = tmp_path / "conv-edge" / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    short_p = logs_dir / "transcript.jsonl"
    full_p = logs_dir / "transcript_full.jsonl"

    steps = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Check plugin hooks"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [{"name": "read_file", "args": {"Path": "C:/p/missing_a.txt"}}],
        },
        {"step_index": 2, "type": "GENERIC", "status": "ERROR", "error": "file does not exist"},
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [{"name": "read_file", "args": {"Path": "C:/p/unrelated_b.txt"}}],
        },
        {"step_index": 4, "type": "GENERIC", "status": "DONE", "content": "ok"},
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [{"name": "read_file", "args": {"Path": "C:/plugins/demo/hooks/hooks.json"}}],
        },
        {"step_index": 6, "type": "GENERIC", "status": "ERROR", "error": "file does not exist"},
        {
            "step_index": 7,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [{"name": "read_file", "args": {"Path": "C:/plugins/demo/hooks.json"}}],
        },
        {"step_index": 8, "type": "GENERIC", "status": "DONE", "content": "{}"},
    ]
    short_p.write_text("\n".join(json.dumps(s) for s in steps), encoding="utf-8")
    # Write malformed line into transcript_full.jsonl to test fault tolerance
    full_p.write_text("{corrupt-json-line\n" + "\n".join(json.dumps(s) for s in steps), encoding="utf-8")

    lessons = extract_causal_recoveries(steps, transcript_path=short_p, tests_executed=False)
    assert len(lessons) == 1
    assert "hooks.json" in lessons[0].recovery_action
    assert "unrelated_b.txt" not in lessons[0].recovery_action

    # Backfill across brain_dir discovers conv-edge and persists the verified structural lesson
    bf_res = backfill_causal_lessons(isolated_store, tmp_path, max_transcripts=5)
    assert bf_res["scanned_transcripts"] == 1
    assert bf_res["lessons_persisted"] == 1

