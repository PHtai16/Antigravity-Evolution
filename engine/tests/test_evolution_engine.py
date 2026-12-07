"""Unit and contract tests for the Antigravity Evolution Python engine."""

import io
import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import cli, hooks_runner  # noqa: E402
from engine.models import (  # noqa: E402
    CauseCertainty,
    FailurePattern,
    HookInput,
    HookToolCall,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
)
from engine.redactor import redact_data, redact_text  # noqa: E402
from engine.store import EvolutionStore  # noqa: E402
from engine.transcript_analyzer import analyze_and_record, parse_transcript_steps  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore backed by a temporary directory."""
    return EvolutionStore(root_dir=tmp_path / "evolution-store")


def test_redact_text_masks_tokens_and_network_secrets() -> None:
    """Verify redactor strips API keys, bearer headers, and Cisco/SNMP secrets."""
    raw = (
        "Authorization: Bearer abc123secret\n"
        "API_KEY=sk-1234567890abcdef\n"
        "enable secret 5 $1$xyz$hash\n"
        "username admin privilege 15 secret SuperPass!\n"
        "snmp-server community private RO\n"
    )
    cleaned = redact_text(raw)
    assert "abc123secret" not in cleaned
    assert "sk-1234567890abcdef" not in cleaned
    assert "$1$xyz$hash" not in cleaned
    assert "SuperPass!" not in cleaned
    assert "snmp-server community [REDACTED]" in cleaned

    nested = redact_data({"token": "ghp_1234567890abcdefghij", "items": ["AIzaSyDummyKey1234567890123"]})
    assert "ghp_" not in nested["token"]
    assert "AIzaSy" not in nested["items"][0]


def test_store_verification_requires_evidence_and_confirmed_certainty(store: EvolutionStore) -> None:
    """Verify unverified hypotheses or blank evidence cannot become VERIFIED."""
    item = KnowledgeItem(
        item_id="k-verify-1",
        title="SQLite WAL mode concurrency",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.RAW,
        summary="WAL mode prevents reader/writer lock errors",
        content="Enable PRAGMA journal_mode=WAL; after opening sqlite3 connection.",
        tags=["sqlite", "concurrency"],
        tech_context=["python3.13", "sqlite3"],
    )
    saved = store.upsert_knowledge(item)
    assert saved.version == 1

    with pytest.raises(ValueError):
        store.verify_knowledge("k-verify-1", evidence="   ")

    with pytest.raises(ValueError):
        store.verify_knowledge("k-verify-1", evidence="pytest passed", certainty=CauseCertainty.UNVERIFIED)

    verified = store.verify_knowledge("k-verify-1", evidence="Observed 12/12 pytest cases passing")
    assert verified.status == KnowledgeStatus.VERIFIED
    assert verified.version == 2
    assert verified.last_verified_at is not None


def test_store_versioning_rollback_and_invalidation(store: EvolutionStore) -> None:
    """Verify version history, rollback to prior snapshot, and invalidation exclusion."""
    item = KnowledgeItem(
        item_id="k-rb-1",
        title="Asyncio task cleanup",
        category=KnowledgeCategory.WORKFLOW,
        status=KnowledgeStatus.UNDER_REVIEW,
        summary="Cancel pending tasks on shutdown",
        content="Use asyncio.TaskGroup in Python 3.11+.",
        tags=["asyncio"],
    )
    store.upsert_knowledge(item, change_description="v1 initial")
    store.verify_knowledge("k-rb-1", evidence="Verified in unit test")

    bad = store.get_knowledge("k-rb-1")
    assert bad is not None
    bad.content = "Broken workaround: ignore exceptions"
    store.upsert_knowledge(bad, change_description="v3 bad edit")

    rolled = store.rollback_knowledge("k-rb-1", target_version=2, reason="v3 regressed")
    assert rolled.version == 4
    assert "asyncio.TaskGroup" in rolled.content
    assert rolled.status == KnowledgeStatus.VERIFIED
    assert len(store.get_versions("k-rb-1")) == 4

    store.invalidate_knowledge("k-rb-1", reason="Superseded by newer pattern")
    assert store.query_knowledge("asyncio", include_unverified=True) == []


def test_store_redacts_secrets_before_persistence(store: EvolutionStore) -> None:
    """Ensure credentials passed into knowledge or failures are redacted on disk."""
    item = KnowledgeItem(
        item_id="k-sec-1",
        title="GitHub API auth",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.VERIFIED,
        summary="Use env var instead of inline token=ghp_SecretToken1234567890123",
        content="password=MyPlainPassword!",
        verification_evidence="Verified locally",
        certainty=CauseCertainty.CONFIRMED,
    )
    saved = store.upsert_knowledge(item)
    assert "ghp_SecretToken" not in saved.summary
    assert "MyPlainPassword!" not in saved.content


def test_draft_skill_and_maintenance_detection(store: EvolutionStore) -> None:
    """Verify draft skill generation, duplicate detection, and broken ref detection."""
    k1 = KnowledgeItem(
        item_id="k-dup-1",
        title="Pytest Fixture Pattern",
        category=KnowledgeCategory.WORKFLOW,
        status=KnowledgeStatus.VERIFIED,
        summary="Isolate temp stores with tmp_path",
        content="Pass tmp_path into EvolutionStore(root_dir=tmp_path).",
        verification_evidence="All tests isolated",
        certainty=CauseCertainty.CONFIRMED,
    )
    k2 = KnowledgeItem(
        item_id="k-dup-2",
        title="Pytest Fixture Pattern",
        category=KnowledgeCategory.WORKFLOW,
        status=KnowledgeStatus.RAW,
        summary="Duplicate raw copy",
        content="Pass tmp_path into EvolutionStore(root_dir=tmp_path).",
    )
    store.upsert_knowledge(k1)
    store.upsert_knowledge(k2)

    skill_path = store.generate_draft_skill("k-dup-1")
    assert skill_path.exists()
    assert "name: pytest-fixture-pattern" in skill_path.read_text(encoding="utf-8")

    report = store.run_maintenance()
    assert len(report.duplicate_groups) == 1
    assert "k-dup-2" in report.stale_raw_ids

    store.invalidate_knowledge("k-dup-1", reason="Testing broken link detection")
    report_after = store.run_maintenance()
    assert "pytest-fixture-pattern:k-dup-1" in report_after.invalid_references


def test_transcript_analyzer_extracts_errors_proposals_and_metrics(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Verify selective extraction, malformed JSONL resilience, and proposal generation."""
    transcript = tmp_path / "transcript.jsonl"
    lines = [
        json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Fix network parser", "created_at": "2026-12-01T10:00:00+00:00"}),
        "{malformed json line",
        json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "ERROR", "content": "SyntaxError token=sk-secretkey1234567890", "tool_calls": [{"name": "run_command", "args": {"CommandLine": "python app.py"}}]}),
        json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "status": "ERROR", "content": "ImportError", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "qa-engineer"}}]}),
        json.dumps({"step_index": 3, "type": "PLANNER_RESPONSE", "status": "ERROR", "content": "AssertionError", "tool_calls": [{"name": "edit_file", "args": {"Path": "src/parser.py"}}]}),
        json.dumps({"step_index": 4, "type": "PLANNER_RESPONSE", "status": "DONE", "content": "Fixed", "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pytest -q"}}], "created_at": "2026-12-01T10:01:30+00:00"}),
    ]
    transcript.write_text("\n".join(lines), encoding="utf-8")

    parsed = parse_transcript_steps(transcript)
    assert len(parsed) == 5

    # Also verify UTF-8 BOM transcripts produced by Windows PowerShell are parsed cleanly
    bom_transcript = tmp_path / "transcript_bom.jsonl"
    bom_transcript.write_bytes(b"\xef\xbb\xbf" + "\n".join(lines).encode("utf-8"))
    assert len(parse_transcript_steps(bom_transcript)) == 5

    res = analyze_and_record(store, transcript, conversation_id="conv-test-1")
    assert res["recorded"] is True
    assert res["meaningful"] is True
    assert res["tests_executed"] is True
    assert res["error_count"] == 3

    proposals = store.list_proposals()
    assert len(proposals) == 1
    failures = store.query_failures("SyntaxError")
    assert len(failures) == 1
    assert "sk-secretkey" not in failures[0].symptoms
    stats = store.get_agent_stats()
    assert stats[0]["runs"] == 1
    assert stats[0]["avg_duration_seconds"] == 90.0


def test_hooks_session_start_pre_tool_use_and_stop(store: EvolutionStore, tmp_path: Path) -> None:
    """Verify SessionStart injection, PreToolUse approval gates, and Stop loop guard."""
    item = KnowledgeItem(
        item_id="k-net-1",
        title="Cisco IOS backup redaction",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.VERIFIED,
        summary="Always redact enable secret before archiving router configs",
        content="Run redactor on running-config output.",
        tags=["cisco", "net-project"],
        verification_evidence="Verified by unit test",
        certainty=CauseCertainty.CONFIRMED,
    )
    store.upsert_knowledge(item)
    store.save_failure_pattern(
        FailurePattern(
            failure_id="f-net-1",
            technology="cisco",
            symptoms="Timeout on net-project CLI prompt",
            root_cause="Paging enabled",
            certainty=CauseCertainty.CONFIRMED,
            resolution="Send terminal length 0 before show running-config",
        )
    )

    ss_out = hooks_runner.handle_session_start(
        HookInput(workspacePaths=["C:/work/net-project"], lastUserInput="Check cisco config"),
        store,
    )
    assert "injectSteps" in ss_out
    msg = ss_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Cisco IOS backup redaction" in msg
    assert "terminal length 0" in msg

    # PreToolUse safety gates
    safe = hooks_runner.handle_pre_tool_use(
        HookInput(toolCall=HookToolCall(name="run_command", args={"CommandLine": "pytest -q"}))
    )
    assert safe["decision"] == "allow"

    destructive = hooks_runner.handle_pre_tool_use(
        HookInput(toolCall=HookToolCall(name="run_command", args={"CommandLine": "rm -rf /"}))
    )
    assert destructive["decision"] == "force_ask"

    protected_edit = hooks_runner.handle_pre_tool_use(
        HookInput(toolCall=HookToolCall(name="edit_file", args={"Path": "C:\\Users\\demo\\.gemini\\GEMINI.md"}))
    )
    assert protected_edit["decision"] == "ask"

    # Stop gate: code edited without tests -> continue; with continuationActive=True -> allow stop
    transcript = tmp_path / "stop.jsonl"
    transcript.write_text(
        json.dumps({"step_index": 0, "type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": [{"name": "write_file", "args": {"Path": "app/main.py"}}]}),
        encoding="utf-8",
    )
    stop_block = hooks_runner.handle_stop(
        HookInput(conversationId="c1", transcriptPath=str(transcript), terminationReason="NO_TOOL_CALL", continuationActive=False, executionNum=0),
        store,
    )
    assert stop_block["decision"] == "continue"

    stop_allow = hooks_runner.handle_stop(
        HookInput(conversationId="c1", transcriptPath=str(transcript), terminationReason="NO_TOOL_CALL", continuationActive=True, executionNum=1),
        store,
    )
    assert stop_allow == {}


def test_hooks_runner_handles_malformed_stdin_gracefully(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify hook CLI never crashes on invalid JSON input."""
    monkeypatch.setattr(sys, "stdin", io.StringIO("{not-valid-json"))
    rc = hooks_runner.main(["pre-tool-use", "--store-dir", str(tmp_path)])
    assert rc == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["decision"] == "allow"


def test_cli_end_to_end_cycle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI add -> verify -> query -> maintain round-trip."""
    store_dir = str(tmp_path / "cli-store")
    assert cli.main([
        "--store-dir", store_dir,
        "add", "--id", "k-cli-1", "--title", "CLI Test Lesson",
        "--summary", "Verify CLI works", "--content", "Step 1: run pytest",
        "--tags", "cli,pytest",
    ]) == 0
    capsys.readouterr()

    assert cli.main([
        "--store-dir", store_dir,
        "verify", "k-cli-1", "--evidence", "pytest passed",
    ]) == 0
    capsys.readouterr()

    assert cli.main(["--store-dir", store_dir, "query", "pytest"]) == 0
    query_out = json.loads(capsys.readouterr().out)
    assert len(query_out["knowledge"]) == 1
    assert query_out["knowledge"][0]["status"] == "VERIFIED"
