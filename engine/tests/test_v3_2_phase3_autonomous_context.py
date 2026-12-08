"""Phase 3 tests: autonomous orchestration playbook, context hygiene, Stop maintenance, and UI controls."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from engine import hooks_runner
from engine.agent_registry import (
    CORE_ACTIVE_SUBAGENTS,
    get_context_profile_status,
    set_context_profile,
)
from engine.causal_learning import infer_workspace_scope, is_workspace_compatible
from engine.mcp_server import EvolutionMCPServer
from engine.models import (
    CauseCertainty,
    FailurePattern,
    HookInput,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
)
from engine.routing import build_context_pack
from engine.skill_registry import resolve_canonical_skill_hint
from engine.store import EvolutionStore


def test_evolution_ops_skill_and_agents_rule_have_zero_manual_cli_instructions() -> None:
    """Verify evolution-ops SKILL.md and rules/AGENTS.md operate autonomously without cli.py commands."""
    plugin_root = Path(__file__).resolve().parents[2]
    skill_text = (plugin_root / "skills" / "evolution-ops" / "SKILL.md").read_text(encoding="utf-8")
    agents_rule_text = (plugin_root / "rules" / "AGENTS.md").read_text(encoding="utf-8")

    assert "cli.py" not in skill_text
    assert "cli.py" not in agents_rule_text
    assert "Socratic Intake Clarification" in skill_text
    assert "Parallel Subagent Workstream Sharding" in skill_text
    assert "Adversarial Verification" in skill_text
    assert "Autonomous Self-Evolution" in skill_text


def test_repo_relative_failure_leaks_and_pii_are_blocked_in_workspaceless_sessions(
    tmp_path: Path,
) -> None:
    """Verify legacy repo-relative paths, commit logs, and user paths do not leak into workspaceless context."""
    store = EvolutionStore(root_dir=tmp_path / "hygiene-store")

    leaking_samples = [
        "git checkout -- agents/roles/ engines/antigravity/specialist_roster_r1.json",
        "Exit 2: docs/PROGRESS.md:1176: new blank line at EOF.",
        "Exit 1: a11a78f docs(progress): record phase 15 commit hashes and audit evidence",
        "Use run_command: Get-ChildItem tests\\skills\\*.py,tests\\orchestration\\*.py",
    ]
    for sample in leaking_samples:
        scope = infer_workspace_scope(sample, workspace_paths=None)
        assert scope == "repo:legacy-project"
        assert is_workspace_compatible("windows", sample, workspace_paths=None) is False

    saved = store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-leak-check",
            environment="windows",
            technology="run_command,windows",
            symptoms="Exit 1: a11a78f docs(progress): record phase 15 commit hashes at C:\\Users\\alice\\repo",
            root_cause="Failed git log inside C:\\Users\\alice\\repo for 123e4567-e89b-12d3-a456-426614174000",
            certainty=CauseCertainty.CONFIRMED,
            resolution="Use run_command: git checkout -- agents/roles/ engines/antigravity/specialist_roster_r1.json",
            occurrence_count=3,
        )
    )
    assert "alice" not in saved.symptoms
    assert "alice" not in saved.root_cause
    assert "<session-id>" in saved.root_cause

    pack = build_context_pack(
        store=store,
        keywords="git phase commit agents",
        workspace_paths=[],
    )
    assert pack.failures == []
    assert "specialist_roster_r1.json" not in pack.rendered_text


def test_skill_router_suppresses_meta_evolution_queries(tmp_path: Path) -> None:
    """Verify meta-governance prompts about Evolution internals do not emit misleading Skill Router hints."""
    cache_dir = tmp_path / "router-cache"
    cache_dir.mkdir(parents=True)
    meta_prompts = [
        "tối ưu plugin antigravity-evolution và kiểm tra cli.py có cần thiết không",
        "inspect evolution.db schema and hooks_runner.py Stop maintenance",
        "cập nhật rules/AGENTS.md và evolution-ops cho subagent",
    ]
    for prompt in meta_prompts:
        assert resolve_canonical_skill_hint(prompt, cache_dir=cache_dir) == ""


def test_periodic_stop_maintenance_runs_every_fifteenth_stop(tmp_path: Path) -> None:
    """Verify handle_stop automatically runs staleness and conflict hygiene on the 15th turn."""
    store = EvolutionStore(root_dir=tmp_path / "stop-maint-store")
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=72)).isoformat()
    store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-ttl-expiring",
            title="Short TTL runtime rule",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Verify short TTL expiration during automatic Stop maintenance.",
            content="Automatic Stop maintenance must refresh stale TTL items.",
            source="unit_test",
            confidence=0.9,
            certainty=CauseCertainty.CONFIRMED,
            ttl_hours=1,
            created_at=old_ts,
            last_verified_at=old_ts,
            updated_at=old_ts,
        )
    )

    flags_dir = store.root_dir / ".guard_flags"
    flags_dir.mkdir(parents=True, exist_ok=True)
    (flags_dir / "stop_maint_counter").write_text("14", encoding="utf-8")

    transcript_file = tmp_path / "transcript.jsonl"
    step_obj = {
        "type": "CORTEX_STEP_TYPE_RUN_COMMAND",
        "status": "DONE",
        "runCommand": {"commandLine": "pytest -q", "exitCode": 0, "combinedOutput": "1 passed"},
    }
    transcript_file.write_text(json.dumps(step_obj) + "\n", encoding="utf-8")

    hooks_runner.handle_stop(
        HookInput(
            conversationId="conv-stop-15",
            transcriptPath=str(transcript_file),
            lastUserInput="Run unit tests for maintenance counter",
            terminationReason="NO_TOOL_CALL",
        ),
        store,
    )

    assert (flags_dir / "stop_maint_counter").read_text(encoding="utf-8").strip() == "0"
    refreshed = store.get_knowledge("know-ttl-expiring")
    assert refreshed is not None
    assert refreshed.status in {KnowledgeStatus.DEPRECATED, KnowledgeStatus.STALE}


def test_network_prompt_injects_context_profile_hint_when_nea_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PreInvocation warns when a network task arrives while Coding profile disabled nea-network."""
    fake_cfg = tmp_path / "config.json"
    fake_bak = tmp_path / "backups"
    set_context_profile("coding", config_path=fake_cfg, backup_dir=fake_bak)
    assert get_context_profile_status(fake_cfg)["nea_network_enabled"] is False

    monkeypatch.setattr(
        "engine.agent_registry.DEFAULT_GLOBAL_CONFIG_PATH",
        fake_cfg,
    )

    store = EvolutionStore(root_dir=tmp_path / "net-hint-store")
    out = hooks_runner.handle_pre_invocation(
        HookInput(
            conversationId="conv-net-profile",
            invocationNum=1,
            lastUserInput=(
                "Troubleshoot VLAN 20 trunk uplink and OSPF adjacency on Cisco Catalyst switch "
                "using show interfaces trunk and show ip ospf neighbor"
            ),
        ),
        store,
    )
    assert "injectSteps" in out
    msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[Plugin Context Hint]" in msg
    assert "nea-network" in msg


def test_mcp_side_pane_app_only_subagent_and_profile_controls(tmp_path: Path) -> None:
    """Verify Side Pane app-only tools toggle subagents and context profiles hermetically with backups."""
    store = EvolutionStore(root_dir=tmp_path / "mcp-p3-store")
    fake_plugin = tmp_path / "plugin"
    (fake_plugin / "agents").mkdir(parents=True)
    (fake_plugin / "agents_archived").mkdir(parents=True)
    for core_slug in CORE_ACTIVE_SUBAGENTS:
        (fake_plugin / "agents" / f"{core_slug}.md").write_text("core\n", encoding="utf-8")
    (fake_plugin / "agents_archived" / "planner-architect.md").write_text("arch\n", encoding="utf-8")

    fake_cfg = tmp_path / "config.json"
    fake_cfg.write_text(
        json.dumps({"plugins": {"nea-network": {"enabled": True}}}, indent=2),
        encoding="utf-8",
    )
    fake_bak = tmp_path / "cfg-backups"

    server = EvolutionMCPServer(
        store=store,
        plugin_root=fake_plugin,
        config_path=fake_cfg,
        config_backup_dir=fake_bak,
    )

    tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert tools_resp is not None
    tools = tools_resp["result"]["tools"]
    model_visible = [
        t["name"]
        for t in tools
        if t.get("_meta", {}).get("ui", {}).get("visibility") != ["app"]
    ]
    assert model_visible == ["evolution_open_dashboard"]

    by_name = {t["name"]: t for t in tools}
    assert by_name["evolution_app_toggle_subagent"]["_meta"]["ui"]["visibility"] == ["app"]
    assert by_name["evolution_app_set_context_profile"]["_meta"]["ui"]["visibility"] == ["app"]

    prof_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "evolution_app_set_context_profile",
                "arguments": {"mode": "coding"},
            },
        }
    )
    assert prof_resp is not None
    assert prof_resp["result"]["isError"] is False
    snap = prof_resp["result"]["structuredContent"]
    assert snap["context_profile"]["mode"] == "coding"
    assert snap["context_profile"]["nea_network_enabled"] is False
    assert list(fake_bak.glob("*.bak")) != []

    rest_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "evolution_app_toggle_subagent",
                "arguments": {"agent_name": "planner-architect", "action": "restore"},
            },
        }
    )
    assert rest_resp is not None
    assert rest_resp["result"]["isError"] is False
    assert rest_resp["result"]["structuredContent"]["subagents"]["active_count"] == 4

    core_err = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "evolution_app_toggle_subagent",
                "arguments": {"agent_name": "qa-engineer", "action": "archive"},
            },
        }
    )
    assert core_err is not None
    assert core_err["result"]["isError"] is True

    html_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "ui://evolution/dashboard.html"},
        }
    )
    assert html_resp is not None
    html_body = html_resp["result"]["contents"][0]["text"]
    assert 'data-tab="controls"' in html_body
    assert "evolution_app_set_context_profile" in html_body
    assert "evolution_app_toggle_subagent" in html_body
    assert "<!--" not in html_body
