"""Phase 2 Architecture Simplification tests: subagent & skill consolidation with lossless restore."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from engine import cli, hooks_runner
from engine.agent_registry import (
    CORE_ACTIVE_SUBAGENTS,
    archive_plugin_agent,
    list_plugin_agents,
    resolve_active_router_roles,
    restore_plugin_agent,
    restore_plugin_skill,
)
from engine.models import AgentAssignment, HookInput, ModelTier
from engine.skill_registry import _check_broken_markdown_refs, _parse_frontmatter
from engine.store import EvolutionStore
from engine.transcript_analyzer import validate_evolution_safety


def test_live_plugin_exposes_three_core_subagents_and_one_operational_skill() -> None:
    """Verify Phase 2 target state: 3 active core subagents, 5 archived subagents, and 1 evolution-ops skill."""
    plugin_root = Path(__file__).resolve().parents[2]
    report = list_plugin_agents(plugin_root=plugin_root)
    active_names = {a["name"] for a in report["active"]}
    archived_names = {a["name"] for a in report["archived"]}

    assert active_names == set(CORE_ACTIVE_SUBAGENTS)
    assert archived_names == {
        "planner-architect",
        "network-engineer",
        "researcher",
        "knowledge-engineer",
        "master-orchestrator",
    }

    active_skills = [
        p.parent.name
        for p in sorted((plugin_root / "skills").glob("*/SKILL.md"))
    ]
    archived_skills = [
        p.parent.name
        for p in sorted((plugin_root / "skills_archived").glob("*/SKILL.md"))
    ]
    assert active_skills == ["evolution-ops"]
    assert set(archived_skills) == {
        "continuous-learning",
        "evolution-maintenance",
        "human-approval-gate",
        "knowledge-retrieval",
        "orchestrate-task",
        "test-first-governance",
    }

    ops_md = plugin_root / "skills" / "evolution-ops" / "SKILL.md"
    ops_text = ops_md.read_text(encoding="utf-8")
    declared, desc, _ = _parse_frontmatter(ops_text, "evolution-ops")
    assert declared == "evolution-ops"
    assert len(desc) >= 40
    assert _check_broken_markdown_refs(ops_md, ops_text) == []

    safe_ok, _ = validate_evolution_safety(["skills/evolution-ops/SKILL.md"], "Modify ops skill")
    assert safe_ok is False


def test_agent_and_skill_archive_restore_roundtrip_on_isolated_plugin_copy(
    tmp_path: Path,
) -> None:
    """Verify non-destructive archive/restore lifecycle and core-role protection."""
    fake_plugin = tmp_path / "plugin"
    (fake_plugin / "agents").mkdir(parents=True)
    (fake_plugin / "agents_archived").mkdir(parents=True)
    (fake_plugin / "skills" / "evolution-ops").mkdir(parents=True)
    (fake_plugin / "skills_archived" / "continuous-learning").mkdir(parents=True)

    for core_name in CORE_ACTIVE_SUBAGENTS:
        (fake_plugin / "agents" / f"{core_name}.md").write_text(f"# {core_name}\n", encoding="utf-8")
    (fake_plugin / "agents_archived" / "planner-architect.md").write_text("# architect\n", encoding="utf-8")
    (fake_plugin / "agents_archived" / "network-engineer.md").write_text("# network\n", encoding="utf-8")
    (fake_plugin / "skills" / "evolution-ops" / "SKILL.md").write_text("# ops\n", encoding="utf-8")
    (fake_plugin / "skills_archived" / "continuous-learning" / "SKILL.md").write_text("# cl\n", encoding="utf-8")

    # Core role cannot be archived without force=True
    with pytest.raises(ValueError, match="core active roles"):
        archive_plugin_agent("qa-engineer", plugin_root=fake_plugin)

    # Path traversal rejected
    with pytest.raises(ValueError, match="Invalid component slug"):
        restore_plugin_agent("../evil", plugin_root=fake_plugin)

    # Restore 1 archived agent -> active count increases to 4, then archive it back -> 3
    res_one = restore_plugin_agent("planner-architect", plugin_root=fake_plugin)
    assert res_one["restored"] == ["planner-architect"]
    assert (fake_plugin / "agents" / "planner-architect.md").exists()

    arch_back = archive_plugin_agent("planner-architect", plugin_root=fake_plugin)
    assert arch_back["archived"] == "planner-architect"
    assert not (fake_plugin / "agents" / "planner-architect.md").exists()
    assert (fake_plugin / "agents_archived" / "planner-architect.md").exists()

    # Restore all agents & skills
    res_all = restore_plugin_agent(restore_all=True, plugin_root=fake_plugin)
    assert set(res_all["restored"]) == {"planner-architect", "network-engineer"}

    sk_rest = restore_plugin_skill("continuous-learning", plugin_root=fake_plugin)
    assert sk_rest["restored_skills"] == ["continuous-learning"]
    assert (fake_plugin / "skills" / "continuous-learning" / "SKILL.md").exists()


def test_router_hint_only_advertises_currently_active_subagents(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify PreInvocation router filters archived roles and remaps researcher -> built-in research."""
    fake_plugin = tmp_path / "router-plugin"
    (fake_plugin / "agents").mkdir(parents=True)
    for core_name in CORE_ACTIVE_SUBAGENTS:
        (fake_plugin / "agents" / f"{core_name}.md").write_text(f"# {core_name}\n", encoding="utf-8")

    logical_assignments = [
        AgentAssignment(agent_role="planner-architect", instance_id="pa-1", model_tier=ModelTier.STRONG),
        AgentAssignment(agent_role="researcher", instance_id="res-1", model_tier=ModelTier.FLASH),
        AgentAssignment(agent_role="network-engineer", instance_id="net-1", model_tier=ModelTier.STRONG),
        AgentAssignment(agent_role="software-developer", instance_id="dev-1", model_tier=ModelTier.STRONG),
        AgentAssignment(agent_role="qa-engineer", instance_id="qa-1", model_tier=ModelTier.FLASH),
        AgentAssignment(agent_role="security-reviewer", instance_id="sec-1", model_tier=ModelTier.STRONG),
    ]

    mapped = resolve_active_router_roles(logical_assignments, plugin_root=fake_plugin)
    assert mapped == [
        ("research", "flash"),
        ("software-developer", "strong"),
        ("qa-engineer", "flash"),
        ("security-reviewer", "strong"),
    ]

    # Live PreInvocation on multi-agent prompt must NOT emit archived 'planner-architect' or 'network-engineer'
    store = EvolutionStore(root_dir=tmp_path / "p2-store")
    out = hooks_runner.handle_pre_invocation(
        HookInput(
            conversationId="conv-p2-route",
            invocationNum=1,
            lastUserInput=(
                "Design, implement, and run security audit + independent QA across engine/store.py "
                "and engine/routing.py distributed modules"
            ),
        ),
        store,
    )
    assert "injectSteps" in out
    msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "planner-architect(" not in msg
    assert "network-engineer(" not in msg
    assert "software-developer(" in msg

    # Verify CLI agent-list command outputs valid JSON
    assert cli.main(["--store-dir", str(tmp_path / "p2-store"), "agent-list"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["active_count"] == 3
    assert cli_out["archived_count"] == 5
