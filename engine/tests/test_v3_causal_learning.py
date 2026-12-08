"""ENG-TEST-001 specification and regression tests for Antigravity Evolution v3.0 Causal Learning."""

import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.causal_learning import (  # noqa: E402
    classify_failure_category,
    evaluate_causal_link,
    inspect_command_integrity,
    sanitize_instruction_text,
)
from engine.models import (  # noqa: E402
    ArtifactKind,
    CauseCertainty,
    FailureCategory,
    FailurePattern,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    SkillLifecycleStatus,
)
from engine.routing import build_context_pack  # noqa: E402
from engine.skill_factory import auto_crystallize_skill_drafts, create_skill_draft, build_default_skill_spec  # noqa: E402
from engine.store import CURRENT_SCHEMA_VERSION, EvolutionStore  # noqa: E402
from engine.transcript_analyzer import analyze_and_record, extract_causal_recoveries  # noqa: E402


@pytest.fixture
def v3_store(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore initialized at Schema v6 for v3.0 tests.

    Args:
        tmp_path: Pytest temporary directory path.

    Returns:
        Fresh EvolutionStore instance.
    """
    return EvolutionStore(root_dir=tmp_path / "evo-v3-store")


def test_1_unrelated_failure_then_success_never_creates_verified_recovery(
    v3_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """10.1.1: Post-hoc unrelated succeeding command must NOT become a VERIFIED recovery rule."""
    steps = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Check repo and start server"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": "Get-ChildItem C:/nonexistent_xyz"}}
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 1.\n\nCommand output:\nCannot find path 'C:/nonexistent_xyz' because it does not exist.",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": "python -m uvicorn api.app:create_default_app --factory --host 127.0.0.1 --port 8000"
                    },
                }
            ],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 0.\n\nCommand output:\nServer started",
        },
    ]
    tpath = tmp_path / "unrelated.jsonl"
    tpath.write_text("\n".join(json.dumps(s) for s in steps), encoding="utf-8")

    lessons = extract_causal_recoveries(steps, transcript_path=tpath, tests_executed=True)
    assert lessons == []

    analyze_and_record(store=v3_store, transcript_path=tpath, conversation_id="conv-unrel-1")
    trusted = v3_store.query_knowledge("uvicorn nonexistent_xyz", include_unverified=False)
    assert trusted == []


def test_2_related_evidenced_recovery_computes_dynamic_confidence_and_lifecycle(
    v3_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """10.1.2: Genuine flag-fix causal recovery extracts full command and dynamic confidence (not fixed 0.92)."""
    steps = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Verify store backup"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": "python -X utf8 engine/cli.py restore-verify --src C:/backups/evo-snap"
                    },
                }
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "content": (
                "Command exited with code 2.\n\nCommand output:\n"
                "cli.py restore-verify: error: the following arguments are required: --backup-dir"
            ),
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": "python -X utf8 engine/cli.py restore-verify --backup-dir C:/backups/evo-snap"
                    },
                }
            ],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "content": 'Command exited with code 0.\n\nCommand output:\n{"valid": true}',
        },
    ]
    tpath = tmp_path / "related.jsonl"
    tpath.write_text("\n".join(json.dumps(s) for s in steps), encoding="utf-8")

    analyze_and_record(store=v3_store, transcript_path=tpath, conversation_id="conv-rel-1")
    items = v3_store.query_knowledge("restore-verify backup-dir", include_unverified=False)
    assert len(items) == 1
    item = items[0]
    assert item.artifact_kind == ArtifactKind.RECOVERY_RULE
    assert item.failure_category == FailureCategory.INVALID_ARGUMENT.value
    assert item.status in {KnowledgeStatus.VERIFIED, KnowledgeStatus.ACTIVE}
    assert abs(item.confidence - 0.92) > 1e-4
    assert item.verification_score > 0.5
    assert item.environment_fit > 0.5

    # Verify distinct VERIFIED -> ACTIVE promotion lifecycle
    if item.status == KnowledgeStatus.VERIFIED:
        activated = v3_store.activate_knowledge(item.item_id, reason="Corroborated by acceptance check")
        assert activated.status == KnowledgeStatus.ACTIVE


def test_3_subagent_rejected_because_already_running_never_pairs_with_respawn() -> None:
    """10.1.3: Case A - invoke_subagent denied due to active role must never learn respawn with new prompt."""
    cat = classify_failure_category(
        "invoke_subagent",
        'invoke_subagent({"TypeName": "research", "Prompt": "Deep research A"})',
        "tool call denied by pre-tool hook: UsageGovernor: Subagent role 'research' is already active (active-research)",
    )
    assert cat == FailureCategory.AGENT_ALREADY_RUNNING

    steps = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Run research"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "ERROR",
            "error": "tool call denied by pre-tool hook: UsageGovernor: Subagent role 'research' is already active (active-research). Reuse it via send_message.",
            "tool_calls": [
                {
                    "name": "invoke_subagent",
                    "args": {"TypeName": "research", "Role": "Researcher", "Prompt": "Conduct deep research"},
                }
            ],
        },
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "invoke_subagent",
                    "args": {
                        "TypeName": "self",
                        "Role": "Coordinator",
                        "Prompt": "VÒNG 1 — NHIỆM VỤ CỦA SUB-AGENT 1",
                    },
                }
            ],
        },
        {"step_index": 3, "type": "GENERIC", "status": "DONE", "content": "Created subagent"},
    ]
    lessons = extract_causal_recoveries(steps, tests_executed=False)
    assert lessons == []


def test_4_syntax_error_rejects_unrelated_scratch_var_and_accepts_real_syntax_fix() -> None:
    """10.1.4: Case B - SyntaxError must reject unrelated $repo scratch assignment but accept real syntax fix."""
    unrelated_steps = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Inspect plugins"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {"CommandLine": 'node -e "console.log((1+2)"'},
                }
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 1.\n\nCommand output:\nSyntaxError: missing ) after argument list",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": r'$repo = "C:\Users\demo\.gemini\antigravity\brain\d85ea8ed-bf56-4222-985a-b2cc2c501ad2\scratch\plugins-manager"; Get-ChildItem $repo'
                    },
                }
            ],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 0.\n\nCommand output:\nREADME.md",
        },
    ]
    assert extract_causal_recoveries(unrelated_steps) == []

    # Genuine syntax fix on the same command (`&&` -> `;` in PowerShell 5.1)
    real_fix_steps = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Check git and pytest"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": "git status -sb && pytest -q"}}
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "content": (
                "Command exited with code 1.\n\nCommand output:\n"
                "ParserError: The token '&&' is not a valid statement separator in this version."
            ),
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": "git status -sb; if ($?) { pytest -q }"}}
            ],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 0.\n\nCommand output:\n83 passed",
        },
    ]
    valid_lessons = extract_causal_recoveries(real_fix_steps, tests_executed=True)
    assert len(valid_lessons) == 1
    assert "git status -sb; if ($?) { pytest -q }" in valid_lessons[0].recovery_action


@pytest.mark.parametrize(
    "broken_cmd",
    [
        "use Ge",
        "use $b",
        "use py",
        'Get-ChildItem "$env:USERPROFILE\\.gemini\\config\\plugins\\nea-network" -Force | Sel',
        'git ls-remote --heads --tags https://github.com/PHtai16/Antigravity-Evolution.git; Write-Host "---FILES---"; G',
        'python -X utf8 "C:\\Users\\demo\\engine\\cli.py" agent-stats; Write-',
        'python -c "import sqlite3; conn = sqlite3.connect(',
        'Set-Location "C:\\Users\\demo\\project',
    ],
)
def test_5_command_truncation_detector_catches_all_regression_patterns(
    broken_cmd: str,
    v3_store: EvolutionStore,
) -> None:
    """10.1.5: Case C - Truncated or unbalanced commands must be detected and QUARANTINED, never active."""
    integrity = inspect_command_integrity(broken_cmd)
    assert integrity.is_complete is False
    assert integrity.reasons

    # Attempting to activate a truncated knowledge item must quarantine/reject it
    bad_item = KnowledgeItem(
        item_id="know-trunc-test",
        title="Truncated test item",
        category=KnowledgeCategory.TECHNICAL,
        artifact_kind=ArtifactKind.RECOVERY_RULE,
        status=KnowledgeStatus.VERIFIED,
        summary=f"When `cmd` fails with `err`, use `{broken_cmd}`.",
        content=f"Verified Recovery: {broken_cmd}",
        verification_evidence="Legacy import",
        certainty=CauseCertainty.CONFIRMED,
    )
    saved = v3_store.upsert_knowledge(bad_item)
    assert saved.status == KnowledgeStatus.QUARANTINED

    # Quarantined item must NEVER appear in context pack or verified query
    assert v3_store.query_knowledge("Truncated test", include_unverified=False) == []
    pack = build_context_pack(v3_store, keywords="Truncated test")
    assert "know-trunc-test" not in json.dumps(pack.items)

    # Skill Factory must reject creating a draft skill with truncated procedure steps
    spec = build_default_skill_spec(
        name="bad-truncated-skill",
        purpose="Test truncation block in skill generation",
        domain="code",
        procedure=[f"When X fails, {broken_cmd}"],
        test_cases=["Verify X"],
    )
    with pytest.raises(ValueError, match="truncated|incomplete"):
        create_skill_draft(v3_store, spec)


def test_6_and_7_windows_paths_quotes_env_vars_and_multiline_commands_preserved(
    v3_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """10.1.6 & 10.1.7: Long Windows paths with backslashes/env vars, 110/200-char valid commands, and multiline scripts remain intact."""
    assert inspect_command_integrity(r'Set-Location "C:\foo\\"').is_complete is True
    exact_110_valid = "python -X utf8 engine/cli.py restore-verify --backup-dir " + ("a" * 53)
    assert len(exact_110_valid) == 110
    assert inspect_command_integrity(exact_110_valid).is_complete is True
    exact_200_valid = "python -X utf8 engine/cli.py restore-verify --backup-dir " + ("b" * 143)
    assert len(exact_200_valid) == 200
    assert inspect_command_integrity(exact_200_valid).is_complete is True

    multiline_fix = (
        "$target = \"$env:USERPROFILE\\.gemini\\config\\plugins\\antigravity-evolution\"\n"
        "if (Test-Path \"$target\\hooks.json\") {\n"
        "    Get-Content -Raw \"$target\\hooks.json\" | ConvertFrom-Json | Out-Null\n"
        "}"
    )
    integrity = inspect_command_integrity(multiline_fix)
    assert integrity.is_complete is True

    # Verify compact transcript with truncated CommandLine resolves full untruncated multiline CommandLine from transcript_full.jsonl
    logs_dir = tmp_path / "conv-win-multi" / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    short_p = logs_dir / "transcript.jsonl"
    full_p = logs_dir / "transcript_full.jsonl"

    full_steps = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Validate hooks.json syntax"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": 'Get-Content "$env:USERPROFILE\\.gemini\\config\\plugins\\antigravity-evolution\\hooks\\hooks.json" | ConvertFrom-Json'
                    },
                }
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 1.\n\nCommand output:\nGet-Content : Cannot find path 'C:\\Users\\demo\\.gemini\\config\\plugins\\antigravity-evolution\\hooks\\hooks.json' because it does not exist.",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": multiline_fix}}],
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 0.\n\nCommand output:\nOK",
        },
    ]
    compact_steps = json.loads(json.dumps(full_steps))
    compact_steps[3]["tool_calls"][0]["args"]["CommandLine"] = multiline_fix[:45]
    compact_steps[3]["truncated_fields"] = ["tool_calls"]

    short_p.write_text("\n".join(json.dumps(s) for s in compact_steps), encoding="utf-8")
    full_p.write_text("\n".join(json.dumps(s) for s in full_steps), encoding="utf-8")

    analyze_and_record(store=v3_store, transcript_path=short_p, conversation_id="conv-win-multi")
    saved_items = v3_store.query_knowledge("hooks.json ConvertFrom-Json", include_unverified=False)
    assert len(saved_items) == 1
    assert "ConvertFrom-Json | Out-Null" in saved_items[0].content
    assert "ConvertFrom-Json | Out-Null" in saved_items[0].summary


def test_8_and_12_uuid_stripped_from_display_and_secrets_pii_filtered(
    v3_store: EvolutionStore,
) -> None:
    """10.1.8 & 10.1.12: Session UUIDs, secrets, and PII are stripped from prompt-facing text while preserving audit metadata."""
    raw_text = (
        "Session d85ea8ed-bf56-4222-985a-b2cc2c501ad2 by engineer.name@corp.example.com "
        "used api_key=sk-secret9876543210abcdef on C:\\Users\\taine\\project\\app.py"
    )
    cleaned = sanitize_instruction_text(raw_text)
    assert "d85ea8ed-bf56-4222-985a-b2cc2c501ad2" not in cleaned
    assert "engineer.name@corp.example.com" not in cleaned
    assert "sk-secret9876543210abcdef" not in cleaned

    item = KnowledgeItem(
        item_id="know-uuid-pii",
        title="Fix config loader in d85ea8ed-bf56-4222-985a-b2cc2c501ad2",
        category=KnowledgeCategory.TECHNICAL,
        artifact_kind=ArtifactKind.KNOWLEDGE,
        status=KnowledgeStatus.ACTIVE,
        summary=raw_text,
        content=raw_text,
        source_session_id="d85ea8ed-bf56-4222-985a-b2cc2c501ad2",
        verification_evidence="Unit test passed",
        certainty=CauseCertainty.CONFIRMED,
    )
    saved = v3_store.upsert_knowledge(item)
    # Audit ID preserved internally, removed from model-facing text!
    assert saved.source_session_id == "d85ea8ed-bf56-4222-985a-b2cc2c501ad2"
    assert "d85ea8ed-bf56-4222-985a-b2cc2c501ad2" not in saved.title
    assert "d85ea8ed-bf56-4222-985a-b2cc2c501ad2" not in saved.summary
    assert "engineer.name@corp.example.com" not in saved.content
    assert "sk-secret9876543210abcdef" not in saved.content


def test_9_10_11_conflict_detection_staleness_and_revocation_cascade(
    v3_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """10.1.9, 10.1.10 & 10.1.11: Contradictory rules mark CONFLICTED; stale & REVOKED rules never enter context and cascade to skills."""
    rule_a = KnowledgeItem(
        item_id="know-conf-a",
        title="Verified fix (run_command / git): git pull conflict policy A",
        category=KnowledgeCategory.TECHNICAL,
        artifact_kind=ArtifactKind.RECOVERY_RULE,
        failure_category=FailureCategory.CONFIGURATION_MISMATCH.value,
        causal_signature="run_command::git pull origin main::divergent branches",
        status=KnowledgeStatus.ACTIVE,
        summary="When `git pull origin main` fails with `divergent branches`, use `git pull --rebase origin main`.",
        content="Verified Recovery: git pull --rebase origin main",
        confidence=0.88,
        verification_score=0.85,
        certainty=CauseCertainty.CONFIRMED,
        verification_evidence="Verified by test",
    )
    rule_b = KnowledgeItem(
        item_id="know-conf-b",
        title="Verified fix (run_command / git): git pull conflict policy B",
        category=KnowledgeCategory.TECHNICAL,
        artifact_kind=ArtifactKind.RECOVERY_RULE,
        failure_category=FailureCategory.CONFIGURATION_MISMATCH.value,
        causal_signature="run_command::git pull origin main::divergent branches",
        status=KnowledgeStatus.ACTIVE,
        summary="When `git pull origin main` fails with `divergent branches`, use `git pull --no-rebase origin main`.",
        content="Verified Recovery: git pull --no-rebase origin main",
        confidence=0.87,
        verification_score=0.85,
        certainty=CauseCertainty.CONFIRMED,
        verification_evidence="Verified by test",
    )
    v3_store.upsert_knowledge(rule_a)
    v3_store.upsert_knowledge(rule_b)

    conflicts = v3_store.detect_and_mark_conflicts()
    assert len(conflicts) >= 1
    reloaded_a = v3_store.get_knowledge("know-conf-a")
    reloaded_b = v3_store.get_knowledge("know-conf-b")
    assert reloaded_a is not None and reloaded_a.status == KnowledgeStatus.CONFLICTED
    assert reloaded_b is not None and reloaded_b.status == KnowledgeStatus.CONFLICTED
    assert "know-conf-b" in reloaded_a.related_item_ids

    # Conflicted items must not appear in trusted context pack
    pack_conf = build_context_pack(v3_store, keywords="git pull divergent branches")
    assert pack_conf.items == []

    # 10.1.10: Staleness detection excludes file-changed or STALE items from context pack
    tracked_file = tmp_path / "tracked_module.py"
    tracked_file.write_text("VERSION = 1\n", encoding="utf-8")
    stale_item = KnowledgeItem(
        item_id="know-stale-check-1",
        title="Verified fix (run_command / module): tracked module v1 behavior",
        category=KnowledgeCategory.TECHNICAL,
        artifact_kind=ArtifactKind.KNOWLEDGE,
        status=KnowledgeStatus.ACTIVE,
        summary="Applies only while tracked_module.py matches initial SHA-256.",
        content="Tracked module v1 configuration.",
        file_hashes={str(tracked_file): "0" * 64},
        confidence=0.90,
        verification_score=0.88,
        certainty=CauseCertainty.CONFIRMED,
        verification_evidence="Verified against v1 hash",
    )
    v3_store.upsert_knowledge(stale_item)
    pack_stale = build_context_pack(v3_store, keywords="tracked module behavior")
    assert "know-stale-check-1" in pack_stale.stale_detected_ids
    assert all(i["item_id"] != "know-stale-check-1" for i in pack_stale.items)
    with pytest.raises(ValueError, match="stale"):
        v3_store.activate_knowledge("know-stale-check-1")

    # Create a clean verified item + draft skill, then REVOKE it and verify cascade + rollback
    clean_item = KnowledgeItem(
        item_id="know-revokable-1",
        title="Verified fix (run_command / sqlite): set busy_timeout",
        category=KnowledgeCategory.TECHNICAL,
        artifact_kind=ArtifactKind.RECOVERY_RULE,
        status=KnowledgeStatus.ACTIVE,
        summary="When `sqlite3` fails with `database is locked`, use `PRAGMA busy_timeout=5000;`.",
        content="Verified Recovery: PRAGMA busy_timeout=5000;",
        confidence=0.90,
        verification_score=0.90,
        certainty=CauseCertainty.CONFIRMED,
        verification_evidence="Verified by stress test",
    )
    v3_store.upsert_knowledge(clean_item)
    v3_store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-okable-1",
            technology="sqlite3",
            symptoms="database is locked",
            root_cause="Missing busy_timeout",
            certainty=CauseCertainty.CONFIRMED,
            resolution="PRAGMA busy_timeout=5000;",
            related_items=["know-revokable-1"],
        )
    )
    draft_spec = build_default_skill_spec(
        name="sqlite-lock-recovery",
        purpose="Recover sqlite lock",
        domain="code",
        procedure=["Run PRAGMA busy_timeout=5000;"],
        test_cases=["Verify know-revokable-1 lock fix"],
        source_item_id="know-revokable-1",
    )
    saved_skill = create_skill_draft(v3_store, draft_spec)

    impact = v3_store.revoke_knowledge("know-revokable-1", reason="Superseded by WAL connection pool")
    assert impact["revoked_item_id"] == "know-revokable-1"
    assert saved_skill.skill_id in impact["affected_skills"]
    assert "fail-okable-1" in impact["affected_failure_patterns"]
    demoted_failures = v3_store.query_failures("database is locked", include_unverified=True)
    assert any(
        f.failure_id == "fail-okable-1" and f.certainty == CauseCertainty.UNVERIFIED and f.resolution == ""
        for f in demoted_failures
    )

    revoked_item = v3_store.get_knowledge("know-revokable-1")
    assert revoked_item is not None and revoked_item.status == KnowledgeStatus.REVOKED
    assert v3_store.query_knowledge("busy_timeout", include_unverified=False) == []
    pack_rev = build_context_pack(v3_store, keywords="sqlite3 database is locked busy_timeout")
    assert all(i["item_id"] != "know-revokable-1" for i in pack_rev.items)

    # Rollback to v1 restores ACTIVE state cleanly
    restored = v3_store.rollback_knowledge("know-revokable-1", target_version=1, reason="Re-validated")
    assert restored.status == KnowledgeStatus.ACTIVE


def test_13_legacy_audit_migration_quarantines_noise_preserves_valid_and_supports_rollback(
    v3_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """10.1.13: 267+ legacy DB migration quarantines truncated/mispaired items without deleting rows and supports rollback."""
    assert CURRENT_SCHEMA_VERSION >= 6
    assert v3_store.get_schema_version() == CURRENT_SCHEMA_VERSION

    # Bypass v3 upsert auto-quarantine via raw SQL to simulate pre-v3 SQLite rows in evolution.db
    with v3_store._connect() as conn, conn:
        now = "2026-12-07T00:00:00+00:00"
        legacy_rows = [
            (
                "know-causal-trunc1",
                "Verified fix (run_command / nea-network): Cannot remove nea.db",
                "technical",
                "VERIFIED",
                'When `powershell install.ps1` fails with `Cannot remove nea.db`, use `Get-ChildItem "$env:USERPROFILE\\.gemini\\config\\plugins\\nea-network" -Force | Sel`.',
                'Failed (run_command): powershell install.ps1\nObserved Error: Cannot remove nea.db\nVerified Recovery: Get-ChildItem "$env:USERPROFILE\\.gemini\\config\\plugins\\nea-network" -Force | Sel',
                0.92,
            ),
            (
                "know-causal-subagent-bad",
                "Verified fix (invoke_subagent / windows): Subagent role 'research' is already active",
                "technical",
                "VERIFIED",
                'When `invoke_subagent({"TypeName":"research"})` fails with `Subagent role \'research\' is already active`, use `invoke_subagent({"Prompt":"VÒNG 1"})`.',
                "Failed (invoke_subagent): research\nObserved Error: Subagent role 'research' is already active\nVerified Recovery: invoke_subagent({\"Prompt\":\"VÒNG 1\"})",
                0.92,
            ),
            (
                "know-causal-valid1",
                "Verified fix (run_command / cli): restore-verify requires --backup-dir in session d85ea8ed-bf56-4222-985a-b2cc2c501ad2",
                "technical",
                "VERIFIED",
                "When `python engine/cli.py restore-verify --src bk` fails with `the following arguments are required: --backup-dir`, use `python engine/cli.py restore-verify --backup-dir bk`.",
                "Environment: windows\nFailed (run_command): python engine/cli.py restore-verify --src bk\nObserved Error: error: the following arguments are required: --backup-dir\nVerified Recovery: python engine/cli.py restore-verify --backup-dir bk",
                0.92,
            ),
        ]
        for iid, title, cat, st, summ, cont, conf in legacy_rows:
            conn.execute(
                """
                INSERT INTO knowledge_items (
                    item_id, title, category, status, summary, content, source,
                    tech_context_json, tags_json, confidence, certainty,
                    verification_evidence, known_limitations, usage_count,
                    helpful_count, ineffective_count, version, content_hash,
                    created_at, last_verified_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'transcript_analyzer', '["windows"]', '["causal_recovery"]', ?, 'confirmed', 'Observed in session d85ea8ed-bf56-4222-985a-b2cc2c501ad2', '', 0, 0, 0, 1, ?, ?, ?, ?)
                """,
                (iid, title, cat, st, summ, cont, conf, f"hash-{iid}", now, now, now),
            )

    preview = v3_store.migrate_legacy_knowledge_v3(dry_run=True)
    assert preview["dry_run"] is True
    assert preview["total_inspected"] == 3
    assert preview["counts"]["quarantined_truncated"] == 1
    assert preview["counts"]["quarantined_mispaired"] == 1
    assert preview["counts"]["valid_retained"] == 1
    # Dry run must not mutate DB
    assert v3_store.get_knowledge("know-causal-trunc1").status == KnowledgeStatus.VERIFIED

    # Backup before migration, apply migration, verify zero rows deleted, and test rollback
    bk_path = tmp_path / "pre-v3-mig-backup"
    v3_store.backup_store(bk_path)
    assert v3_store.verify_backup(bk_path)["valid"] is True

    applied = v3_store.migrate_legacy_knowledge_v3(dry_run=False)
    assert applied["dry_run"] is False
    assert v3_store.get_knowledge("know-causal-trunc1").status == KnowledgeStatus.QUARANTINED
    assert v3_store.get_knowledge("know-causal-subagent-bad").status == KnowledgeStatus.QUARANTINED

    valid_item = v3_store.get_knowledge("know-causal-valid1")
    assert valid_item is not None
    assert valid_item.status in {KnowledgeStatus.VERIFIED, KnowledgeStatus.ACTIVE}
    assert "d85ea8ed-bf56-4222-985a-b2cc2c501ad2" not in valid_item.title
    assert abs(valid_item.confidence - 0.92) > 1e-4

    # Effectiveness report reflects real ratios without fabricating telemetry
    eff = v3_store.get_learning_effectiveness_report()
    assert eff.total_knowledge_items == 3
    assert eff.quarantined_or_rejected_items == 2
    assert eff.false_positive_learning_rate > 0.5
