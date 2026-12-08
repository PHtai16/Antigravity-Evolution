"""Specification and regression tests for Antigravity Evolution v2.4.0 self-evolving upgrades."""

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import guards_core, hooks_runner  # noqa: E402
from engine.models import (  # noqa: E402
    CauseCertainty,
    HookInput,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    SkillLifecycleStatus,
)
from engine.store import CURRENT_SCHEMA_VERSION, EvolutionStore  # noqa: E402


@pytest.fixture
def store_v24(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore instance for v2.4.0 specification tests.

    Args:
        tmp_path: Pytest temporary directory fixture.

    Returns:
        Fresh EvolutionStore rooted under tmp_path.
    """
    return EvolutionStore(root_dir=tmp_path / "evo24-store")


def test_pre_invocation_prompt_fingerprint_workspaceless_and_zero_sqlite_repeat(
    store_v24: EvolutionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify workspaceless prompt injection runs once per user prompt with zero SQLite repeats."""
    store_v24.upsert_knowledge(
        KnowledgeItem(
            item_id="know-pwsh-quotes",
            title="Verified fix (run_command / powershell): python -c strips inner double quotes",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Pipe multiline Python via @' ... '@ | python -X utf8 - in PowerShell 5.1.",
            content="PowerShell 5.1 strips double quotes inside native python -c arguments.",
            tech_context=["windows", "powershell", "run_command"],
            tags=["powershell", "quotes", "causal_recovery"],
            confidence=0.93,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Observed causal recovery",
        )
    )
    store_v24.upsert_knowledge(
        KnowledgeItem(
            item_id="know-wal-backup",
            title="Verified fix (sqlite3 / backup): verify WAL backup with restore-verify",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Pass --backup-dir to cli.py restore-verify after online SQLite backup.",
            content="Online WAL backup verification requires --backup-dir pointing at store folder.",
            tech_context=["sqlite3", "windows"],
            tags=["sqlite3", "wal", "backup"],
            confidence=0.91,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Observed causal recovery",
        )
    )

    cid = "conv-workspaceless-24"
    sdir = store_v24.root_dir

    # 1. Workspace-less SessionStart with empty lastUserInput returns {}
    start_out = hooks_runner.handle_session_start(
        HookInput(conversationId=cid, workspacePaths=[], lastUserInput=""),
        store_v24,
    )
    assert start_out == {}

    # 2. First PreInvocation with new user prompt delegates from fast path and injects lesson
    payload_turn1 = {
        "conversationId": cid,
        "invocationNum": 1,
        "workspacePaths": [],
        "lastUserInput": "Debug PowerShell 5.1 python -c double quotes SyntaxError across modules",
    }
    assert guards_core.try_pre_invocation_fast(payload_turn1, sdir) is None
    inv1_out = hooks_runner.handle_pre_invocation(
        HookInput.model_validate(payload_turn1),
        store_v24,
    )
    assert "injectSteps" in inv1_out
    msg1 = inv1_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "python -c strips inner double quotes" in msg1

    # 3. Intermediate PreInvocations in same turn exit fast with 0 SQLite connections
    connect_calls = 0
    orig_connect = guards_core._fast_connect

    def counting_connect(target_dir: Path | None) -> Any:
        nonlocal connect_calls
        connect_calls += 1
        return orig_connect(target_dir)

    monkeypatch.setattr(guards_core, "_fast_connect", counting_connect)
    for inv_idx in (2, 3, 4):
        step_payload = dict(payload_turn1, invocationNum=inv_idx)
        assert guards_core.try_pre_invocation_fast(step_payload, sdir) == {}
    assert connect_calls == 0

    # 4. Topic shift on Turn 2 triggers fresh lookup for the new user prompt
    payload_turn2 = {
        "conversationId": cid,
        "invocationNum": 1,
        "workspacePaths": [],
        "lastUserInput": "Run online sqlite3 WAL backup and restore-verify workflow",
    }
    assert guards_core.try_pre_invocation_fast(payload_turn2, sdir) is None
    inv2_out = hooks_runner.handle_pre_invocation(
        HookInput.model_validate(payload_turn2),
        store_v24,
    )
    assert "injectSteps" in inv2_out
    msg2 = inv2_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "restore-verify" in msg2


def test_jit_error_recall_injects_verified_fix_once_after_tool_failure(
    store_v24: EvolutionStore,
) -> None:
    """Verify PostToolUse error flag triggers one-shot JIT recovery hint on next PreInvocation."""
    store_v24.upsert_knowledge(
        KnowledgeItem(
            item_id="know-restore-flag",
            title="Verified fix (run_command / cli): restore-verify requires --backup-dir flag",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Replace --src with --backup-dir when running cli.py restore-verify.",
            content="cli.py restore-verify fails with 'required: --backup-dir' when --src is passed.",
            tech_context=["run_command", "cli"],
            tags=["restore-verify", "backup-dir", "argparse"],
            confidence=0.94,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Observed causal recovery",
        )
    )

    cid = "conv-jit-24"
    sdir = store_v24.root_dir
    prompt = "Verify the local store backup archive"

    # Prime the prompt fingerprint so normal intermediate steps would skip
    init_payload = {"conversationId": cid, "invocationNum": 1, "lastUserInput": prompt}
    hooks_runner.handle_pre_invocation(HookInput.model_validate(init_payload), store_v24)
    assert guards_core.try_pre_invocation_fast(init_payload, sdir) == {}

    # Simulate a failing command in PostToolUse
    guards_core.try_post_tool_use_fast(
        {
            "conversationId": cid,
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "python engine/cli.py restore-verify --src backup_folder"},
            },
            "error": "cli.py: error: the following arguments are required: --backup-dir",
        },
        sdir,
    )
    assert guards_core.has_guard_flag(sdir, cid, "last_err") is True

    # Next PreInvocation must delegate and inject JIT recovery once, then clear flag
    retry_payload = {"conversationId": cid, "invocationNum": 2, "lastUserInput": prompt}
    assert guards_core.try_pre_invocation_fast(retry_payload, sdir) is None
    jit_out = hooks_runner.handle_pre_invocation(HookInput.model_validate(retry_payload), store_v24)
    assert "injectSteps" in jit_out
    jit_text = jit_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "--backup-dir" in jit_text
    assert guards_core.has_guard_flag(sdir, cid, "last_err") is False

    # Subsequent PreInvocation in the same turn returns {} immediately
    assert guards_core.try_pre_invocation_fast(retry_payload, sdir) == {}


def test_causal_normalization_merges_uuid_path_variants_and_extracts_error_tail(
    tmp_path: Path,
) -> None:
    """Verify causal pattern normalization deduplicates UUID/timestamp variants and grabs tail errors."""
    from engine.transcript_analyzer import extract_causal_recoveries, normalize_causal_pattern

    cmd_a = (
        r'python -c "open(r\"C:\Users\demo\.gemini\antigravity\brain'
        r'\11111111-1111-4111-8111-111111111111\out-20300101-120000.txt\")"'
    )
    cmd_b = (
        r'python -c "open(r\"C:\Users\other\.gemini\antigravity\brain'
        r'\22222222-2222-4222-8222-222222222222\out-20300102-120000.txt\")"'
    )
    assert normalize_causal_pattern(cmd_a) == normalize_causal_pattern(cmd_b)

    # Multiline stdout before trailing error line + UUID scratch read_file noise
    steps_session_1 = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Backup and verify store"},
        # Scratch UUID read_file missing -> must be skipped as ephemeral noise
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "read_file",
                    "args": {
                        "Path": "C:/brain/11111111-1111-4111-8111-111111111111/scratch/probe.txt"
                    },
                }
            ],
        },
        {"step_index": 2, "type": "GENERIC", "status": "ERROR", "error": "file does not exist"},
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "read_file",
                    "args": {
                        "Path": "C:/brain/22222222-2222-4222-8222-222222222222/scratch/probe.txt"
                    },
                }
            ],
        },
        {"step_index": 4, "type": "GENERIC", "status": "DONE", "content": "ok"},
        # Real multiline command where line 1 succeeded and line 4 printed argparse error
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": (
                            "python cli.py backup --dest C:/bk/evolution-20300101-120000; "
                            "python cli.py restore-verify --src C:/bk/evolution-20300101-120000"
                        )
                    },
                }
            ],
        },
        {
            "step_index": 6,
            "type": "GENERIC",
            "status": "DONE",
            "content": (
                "Created At: 2026-12-07T14:45:56+07:00\n"
                "Completed At: 2026-12-07T14:45:58+07:00\n"
                "Command exited with code 2.\n\n"
                "Command output:\n"
                "Plugin backup created at: C:/bk/evolution-20300101-120000\n"
                "usage: cli.py restore-verify [-h] --backup-dir BACKUP_DIR\n"
                "cli.py restore-verify: error: the following arguments are required: --backup-dir\n"
            ),
        },
        {
            "step_index": 7,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": (
                            "python cli.py restore-verify --backup-dir C:/bk/evolution-20300101-120000"
                        )
                    },
                }
            ],
        },
        {
            "step_index": 8,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 0.\n\nCommand output:\n{\"valid\": true}",
        },
    ]

    steps_session_2 = json.loads(
        json.dumps(steps_session_1).replace("20300101-120000", "20300103-120000")
    )

    lessons_1 = extract_causal_recoveries(steps_session_1, tests_executed=True)
    lessons_2 = extract_causal_recoveries(steps_session_2, tests_executed=True)

    assert len(lessons_1) == 1
    assert len(lessons_2) == 1
    assert "required: --backup-dir" in lessons_1[0].error_symptom
    assert "Plugin backup created at" not in lessons_1[0].error_symptom
    assert lessons_1[0].lesson_id == lessons_2[0].lesson_id


def test_schema_v5_fts5_bm25_ranks_rare_error_tokens_and_retires_ineffective(
    store_v24: EvolutionStore,
) -> None:
    """Verify Schema v5 FTS5 BM25 ranking and automatic demotion of ineffective lessons."""
    assert CURRENT_SCHEMA_VERSION >= 5
    assert store_v24.get_schema_version() == CURRENT_SCHEMA_VERSION

    for idx in (1, 2):
        store_v24.upsert_knowledge(
            KnowledgeItem(
                item_id=f"know-common-{idx}",
                title=f"General windows python run_command script note {idx}",
                category=KnowledgeCategory.TECHNICAL,
                status=KnowledgeStatus.VERIFIED,
                summary="Windows python run_command file helper for general scripts.",
                content="Run python script on windows via run_command in standard folders.",
                tech_context=["windows", "python", "run_command"],
                tags=["windows", "python", "run_command"],
                confidence=0.90,
                certainty=CauseCertainty.CONFIRMED,
                verification_evidence="Verified",
            )
        )

    store_v24.upsert_knowledge(
        KnowledgeItem(
            item_id="know-rare-sqlite-lock",
            title="Fix sqlite3 OperationalError database table is locked under WAL",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Set busy_timeout=5000 when OperationalError database locked occurs.",
            content="Mitigate sqlite3 OperationalError lock contention on Windows.",
            tech_context=["sqlite3", "windows"],
            tags=["sqlite3", "OperationalError"],
            confidence=0.90,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified",
        )
    )

    ranked = store_v24.query_knowledge(
        "windows python run_command OperationalError",
        include_unverified=False,
        limit=3,
    )
    assert ranked[0].item_id == "know-rare-sqlite-lock"

    # Closed-loop outcome scoring: 3 consecutive ineffective uses demote item to UNDER_REVIEW
    for _ in range(3):
        store_v24.record_lesson_outcomes(["know-common-1"], succeeded=False)

    demoted = store_v24.get_knowledge("know-common-1")
    assert demoted is not None
    assert demoted.ineffective_count == 3
    assert demoted.status == KnowledgeStatus.UNDER_REVIEW
    assert demoted.confidence < 0.90


def test_auto_cluster_causal_lessons_synthesizes_draft_skill_and_actionable_proposal(
    store_v24: EvolutionStore,
    tmp_path: Path,
) -> None:
    """Verify >=3 recurring causal lessons across >=2 sessions auto-crystallize a DRAFT skill."""
    from engine.skill_factory import auto_crystallize_skill_drafts

    empty_skills_dir = tmp_path / "empty-skills"
    empty_skills_dir.mkdir()

    sessions = ["conv-alpha-1", "conv-beta-2", "conv-gamma-3"]
    variants = [
        ("python -c double quotes stripped", "Pipe via @' ... '@ | python -"),
        ("powershell && token separator invalid", "Use ';' and check $LASTEXITCODE"),
        ("curl aliased to Invoke-WebRequest", "Invoke curl.exe explicitly in PowerShell 5.1"),
    ]
    for idx, (cid, (err, fix)) in enumerate(zip(sessions, variants, strict=True), start=1):
        store_v24.upsert_knowledge(
            KnowledgeItem(
                item_id=f"know-causal-pwsh-{idx}",
                title=f"Verified fix (run_command / powershell): {err}",
                category=KnowledgeCategory.TECHNICAL,
                status=KnowledgeStatus.VERIFIED,
                summary=f"When PowerShell command hits `{err}`, `{fix}`.",
                content=(
                    f"Environment: windows\n"
                    f"Failed (run_command): powershell cmd {idx}\n"
                    f"Observed Error: {err}\n"
                    f"Verified Recovery: {fix}"
                ),
                tech_context=["windows", "powershell", "run_command"],
                tags=["causal_recovery", "powershell", "run_command", "windows"],
                confidence=0.92,
                certainty=CauseCertainty.CONFIRMED,
                verification_evidence=f"Observed causal recovery in session {cid}",
            )
        )

    created_drafts = auto_crystallize_skill_drafts(
        store_v24,
        extra_skill_roots=[empty_skills_dir],
    )
    assert len(created_drafts) == 1
    draft = created_drafts[0]
    assert draft.status == SkillLifecycleStatus.DRAFT
    assert Path(draft.skill_path).exists()
    md_text = Path(draft.skill_path).read_text(encoding="utf-8")
    assert "## 6. Procedure" in md_text
    assert "## 12. Improvement Changelog" in md_text

    proposals = store_v24.list_proposals()
    assert any(draft.skill_id in " ".join(p.required_changes) for p in proposals)

    # Idempotency: second run creates 0 duplicate skills
    second_run = auto_crystallize_skill_drafts(
        store_v24,
        extra_skill_roots=[empty_skills_dir],
    )
    assert second_run == []


def test_mcp_app_server_stdio_protocol_ui_resource_and_app_only_actions(
    store_v24: EvolutionStore,
) -> None:
    """Verify MCP App server exposes Side Pane UI resource and app-only management tools."""
    from engine.mcp_server import EvolutionMCPServer

    store_v24.upsert_knowledge(
        KnowledgeItem(
            item_id="know-ui-demo",
            title="Verified fix (demo): sample dashboard lesson",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Sample summary for dashboard UI inspection.",
            content="Sample content body.",
            tech_context=["windows"],
            tags=["demo"],
            confidence=0.88,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified",
        )
    )

    server = EvolutionMCPServer(store=store_v24)

    init_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    assert init_resp is not None
    assert "resources" in init_resp["result"]["capabilities"]
    assert "tools" in init_resp["result"]["capabilities"]

    tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp is not None
    tools_by_name = {t["name"]: t for t in tools_resp["result"]["tools"]}
    assert "evolution_open_dashboard" in tools_by_name
    open_meta = tools_by_name["evolution_open_dashboard"]["_meta"]
    assert open_meta["ui"]["resourceUri"] == "ui://evolution/dashboard.html"
    entrypoints = open_meta["com.google.antigravity/ui"]["entrypoints"]
    assert any(ep["type"] == "aux_pane" for ep in entrypoints)

    # App-only mutation tools must hide from the AI model context (`visibility: ["app"]`)
    assert tools_by_name["evolution_app_retire_item"]["_meta"]["ui"]["visibility"] == ["app"]
    assert tools_by_name["evolution_app_query"]["_meta"]["ui"]["visibility"] == ["app"]

    res_read = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "ui://evolution/dashboard.html"},
        }
    )
    assert res_read is not None
    contents = res_read["result"]["contents"][0]
    assert contents["mimeType"] == "text/html;profile=mcp-app"
    assert "--color-background-primary" in contents["text"]
    assert "ui/initialize" in contents["text"]

    # Retire item via app-only tool and verify failure path on unknown item_id
    retire_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "evolution_app_retire_item",
                "arguments": {"item_id": "know-ui-demo", "reason": "Retired from Side Pane UI"},
            },
        }
    )
    assert retire_resp is not None
    assert retire_resp["result"]["isError"] is False
    retired = store_v24.get_knowledge("know-ui-demo")
    assert retired is not None and retired.status == KnowledgeStatus.DEPRECATED

    bad_retire = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "evolution_app_retire_item",
                "arguments": {"item_id": "missing-id", "reason": "Test error path"},
            },
        }
    )
    assert bad_retire is not None
    assert bad_retire["result"]["isError"] is True

    # Subprocess stdio smoke test
    server_script = str(_PLUGIN_ROOT / "engine" / "mcp_server.py")
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", server_script, "--store-dir", str(store_v24.root_dir)],
        input=json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    line_out = json.loads(proc.stdout.strip().splitlines()[0])
    assert line_out["id"] == 99
    assert any(t["name"] == "evolution_open_dashboard" for t in line_out["result"]["tools"])


def test_consolidate_and_reinsert_never_collides_on_knowledge_versions(
    store_v24: EvolutionStore,
) -> None:
    """Verify re-inserting a pruned or consolidated item_id never raises UNIQUE IntegrityError."""
    item = KnowledgeItem(
        item_id="know-causal-reinsert-check",
        title="Verified fix (run_command / powershell): sample causal fix",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.VERIFIED,
        summary="Sample summary for consolidation re-insert check.",
        content="Sample causal recovery content.",
        tech_context=["windows", "powershell"],
        tags=["causal_recovery", "powershell"],
        confidence=0.90,
        certainty=CauseCertainty.CONFIRMED,
        verification_evidence="Verified in test",
    )
    first = store_v24.upsert_knowledge(item)
    assert first.version == 1

    # Simulate direct deletion from knowledge_items leaving historical snapshot in knowledge_versions
    with store_v24._connect() as conn:
        conn.execute("DELETE FROM knowledge_items WHERE item_id = ?", (item.item_id,))
    reinserted = store_v24.upsert_knowledge(item)
    assert reinserted.version == 2

    # Also verify consolidate_for_v24_upgrade followed by re-insert succeeds cleanly
    summary = store_v24.consolidate_for_v24_upgrade()
    assert summary["cleared_legacy_causal_items"] >= 1
    after_consolidate = store_v24.upsert_knowledge(item)
    assert after_consolidate.version >= 1

