"""ENG-TEST-001 specification tests for Phase 2 (Skill Ecosystem Registry) and Phase 4 (MCP Lifecycle)."""

import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.mcp_lifecycle import (  # noqa: E402
    audit_mcp_lifecycle,
    stage_plugin_mcp_migration,
    validate_plugin_manifest_schema,
    verify_stdio_mcp_process_lifecycle,
)
from engine.skill_registry import (  # noqa: E402
    SkillDisposition,
    audit_skill_ecosystem,
    discover_skills_for_task,
)


@pytest.fixture
def mock_skill_ecosystem(tmp_path: Path) -> dict[str, Path]:
    """Create a realistic multi-root skill ecosystem with overlaps, disabled plugins, and broken refs."""
    agents_dir = tmp_path / ".agents" / "skills"
    gemini_dir = tmp_path / ".gemini" / "config" / "skills"
    plugins_dir = tmp_path / ".gemini" / "config" / "plugins"

    def _write_skill(root: Path, name: str, desc: str, body: str = "## Procedure\n1. Run check.") -> Path:
        sk_dir = root / name
        sk_dir.mkdir(parents=True, exist_ok=True)
        md = sk_dir / "SKILL.md"
        md.write_text(f"---\nname: {name}\ndescription: {desc}\n---\n\n# {name}\n\n{body}\n", encoding="utf-8")
        return md

    # Code review overlap cluster
    _write_skill(agents_dir, "code-review-and-quality", "Conducts multi-axis code review before merging PRs.")
    _write_skill(gemini_dir, "ponytail", "Lazy senior dev minimal change coding rules.")
    _write_skill(gemini_dir, "ponytail-review", "Quality review of a change and code review for PRs.")
    _write_skill(gemini_dir, "ponytail-audit", "Quality audit of a whole repo.")

    # Playwright / Browser cluster
    _write_skill(agents_dir, "playwright-cli", "Automate browser interactions and test web pages with Playwright.")
    _write_skill(gemini_dir, "webapp-testing", "Write and run E2E web tests with Playwright.")

    # Broken reference skill
    _write_skill(
        gemini_dir,
        "broken-ref-skill",
        "Skill referencing a missing markdown manual.",
        body="Read [missing-guide.md](references/missing-guide.md) before proceeding.",
    )

    # Enabled NEA plugin with internal legacy duplicate (`nea-troubleshoot` + `network-troubleshooting`)
    nea_dir = plugins_dir / "nea-network"
    nea_dir.mkdir(parents=True)
    (nea_dir / "plugin.json").write_text('{"name": "nea-network"}', encoding="utf-8")
    _write_skill(
        nea_dir / "skills",
        "nea-troubleshoot",
        "Legacy L1-L4 network troubleshooting.",
        body="> Lưu ý V3.0: chuẩn hóa tại `network-troubleshooting/SKILL.md`. Giữ lại để tương thích ngược.",
    )
    _write_skill(
        nea_dir / "skills",
        "network-troubleshooting",
        "Evidence-based L1-L4 network troubleshooting via Serial Console and SSH.",
    )

    # Disabled Figma plugin (18 skills simulated by 3)
    figma_dir = plugins_dir / "figma"
    figma_dir.mkdir(parents=True)
    (figma_dir / "plugin.json").write_text('{"name": "figma", "disabled": true}', encoding="utf-8")
    for idx in range(3):
        _write_skill(figma_dir / "skills", f"figma-skill-{idx}", f"Figma workflow {idx}.")

    return {
        "agents_dir": agents_dir,
        "gemini_dir": gemini_dir,
        "plugins_dir": plugins_dir,
    }


def test_skill_registry_detects_overlaps_broken_refs_disabled_plugins_and_canonical_routing(
    mock_skill_ecosystem: dict[str, Path],
) -> None:
    """10.2: Verify duplicate/overlap classification, broken references, disabled plugins, and progressive discovery."""
    report = audit_skill_ecosystem(
        agents_skills_dir=mock_skill_ecosystem["agents_dir"],
        gemini_skills_dir=mock_skill_ecosystem["gemini_dir"],
        plugins_dir=mock_skill_ecosystem["plugins_dir"],
        disabled_plugins={"figma"},
        builtin_skill_count=13,
    )
    assert report.total_on_disk == 12
    assert report.disabled_plugin_skills == 3
    assert report.active_user_and_plugin_skills == 9
    assert "broken-ref-skill" in report.broken_reference_skills

    by_name = {e.name: e for e in report.entries}
    # Broken-reference skill is flagged REVIEW_REQUIRED with exact missing link and excluded from discovery
    assert by_name["broken-ref-skill"].disposition == SkillDisposition.REVIEW_REQUIRED
    assert by_name["broken-ref-skill"].broken_references == ["references/missing-guide.md"]
    broken_matches = discover_skills_for_task("Skill referencing a missing markdown manual", report=report)
    assert all(m["name"] != "broken-ref-skill" for m in broken_matches)

    # Even if a MERGE skill redirects to a canonical target that develops a broken reference, discovery blocks it
    by_name["code-review-and-quality"].broken_references = ["references/missing.md"]
    redirected_broken = discover_skills_for_task("Review this pull request diff for code quality", report=report)
    assert all(m["name"] != "code-review-and-quality" for m in redirected_broken)
    by_name["code-review-and-quality"].broken_references = []

    # Disabled plugin skills are marked active_in_runtime=False and DISABLE
    assert by_name["figma-skill-0"].active_in_runtime is False
    assert by_name["figma-skill-0"].disposition == SkillDisposition.DISABLE

    # Legacy `nea-troubleshoot` superseded by `network-troubleshooting`
    assert by_name["nea-troubleshoot"].disposition in {SkillDisposition.REPLACE, SkillDisposition.ARCHIVE}
    assert by_name["nea-troubleshoot"].canonical_target == "network-troubleshooting"
    assert by_name["network-troubleshooting"].disposition == SkillDisposition.KEEP

    # `ponytail-review` merges/defers so small code reviews don't double-trigger
    assert by_name["code-review-and-quality"].disposition == SkillDisposition.KEEP
    assert by_name["ponytail-review"].disposition in {SkillDisposition.MERGE, SkillDisposition.REPLACE}

    # Progressive Discovery returns at most 1 canonical skill per cluster (no double trigger!)
    rev_matches = discover_skills_for_task("Review this pull request diff for code quality", report=report)
    rev_names = [m["name"] for m in rev_matches]
    assert "code-review-and-quality" in rev_names
    assert "ponytail-review" not in rev_names

    net_matches = discover_skills_for_task("Troubleshoot L1-L4 switch VLAN outage via SSH", report=report)
    net_names = [m["name"] for m in net_matches]
    assert "network-troubleshooting" in net_names
    assert "nea-troubleshoot" not in net_names

    pw_matches = discover_skills_for_task("Write E2E Playwright regression test for login page", report=report)
    pw_names = [m["name"] for m in pw_matches]
    assert "webapp-testing" in pw_names
    assert "playwright-cli" not in pw_names


def test_mcp_manifest_schema_guard_and_desktop_commander_lifecycle_audit(
    tmp_path: Path,
) -> None:
    """8.1-8.4: Verify plugin.json rejects illegal mcpServers field, detects decoupled Desktop Commander, and stages safe migration."""
    # 1. Verify plugin.json schema guard catches illegal `mcpServers` field (Section 8.3)
    bad_manifest = {"name": "desktop-commander", "mcpServers": {"desktop-commander": {"command": "npx"}}}
    schema_check = validate_plugin_manifest_schema(bad_manifest)
    assert schema_check["valid"] is False
    assert "mcpServers" in schema_check["unknown_fields"]

    good_manifest = {
        "name": "desktop-commander",
        "displayName": "Desktop Commander",
        "version": "1.0.0",
        "description": "Desktop Commander bundle.",
    }
    assert validate_plugin_manifest_schema(good_manifest)["valid"] is True

    # 2. Simulate current user setup: global mcp_config.json holds desktop-commander while plugin lacks mcp_config.json
    global_mcp = tmp_path / "mcp_config.json"
    global_mcp.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "markitdown": {"command": "uvx", "args": ["markitdown"]},
                    "desktop-commander": {
                        "command": "npx",
                        "args": ["-y", "@wonderwhy-er/desktop-commander"],
                    },
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plugins_root = tmp_path / "plugins"
    dc_plugin = plugins_root / "desktop-commander"
    dc_plugin.mkdir(parents=True)
    (dc_plugin / "plugin.json").write_text(json.dumps(good_manifest, indent=2), encoding="utf-8")

    audit = audit_mcp_lifecycle(global_mcp_path=global_mcp, plugins_root=plugins_root)
    assert "desktop-commander" in audit["decoupled_plugin_servers"]
    assert audit["duplicate_servers"] == []

    # 3. Preview migration (apply=False) does not mutate files
    preview = stage_plugin_mcp_migration(
        server_name="desktop-commander",
        global_mcp_path=global_mcp,
        plugin_dir=dc_plugin,
        backup_dir=tmp_path / "bk",
        apply=False,
    )
    assert preview["applied"] is False
    assert not (dc_plugin / "mcp_config.json").exists()

    # Negative path checks on stage_plugin_mcp_migration
    with pytest.raises(FileNotFoundError):
        stage_plugin_mcp_migration("desktop-commander", tmp_path / "missing.json", dc_plugin, tmp_path / "bk")
    with pytest.raises(KeyError):
        stage_plugin_mcp_migration("no-such-server", global_mcp, dc_plugin, tmp_path / "bk")

    bad_plug = plugins_root / "bad-plugin"
    bad_plug.mkdir(parents=True)
    (bad_plug / "plugin.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid schema"):
        stage_plugin_mcp_migration("desktop-commander", global_mcp, bad_plug, tmp_path / "bk")
    (bad_plug / "plugin.json").unlink()
    bad_plug.rmdir()

    # 4. Apply migration in isolated test dir: creates backup, writes plugin/mcp_config.json, removes duplicate from global_mcp, leaves plugin.json untouched
    applied = stage_plugin_mcp_migration(
        server_name="desktop-commander",
        global_mcp_path=global_mcp,
        plugin_dir=dc_plugin,
        backup_dir=tmp_path / "bk",
        apply=True,
    )
    assert applied["applied"] is True
    assert (tmp_path / "bk" / "mcp_config.json.bak").exists()
    assert (dc_plugin / "mcp_config.json").exists()
    assert validate_plugin_manifest_schema(json.loads((dc_plugin / "plugin.json").read_text(encoding="utf-8")))["valid"] is True

    post_audit = audit_mcp_lifecycle(global_mcp_path=global_mcp, plugins_root=plugins_root)
    assert post_audit["decoupled_plugin_servers"] == []
    assert post_audit["duplicate_servers"] == []

    # Positive duplicate detection: if global_mcp ALSO keeps desktop-commander while plugin owns it, flag duplicate!
    dup_global = tmp_path / "dup_mcp.json"
    dup_global.write_text(
        json.dumps({"mcpServers": {"desktop-commander": {"command": "npx", "args": ["-y", "@wonderwhy-er/desktop-commander"]}}}),
        encoding="utf-8",
    )
    dup_audit = audit_mcp_lifecycle(global_mcp_path=dup_global, plugins_root=plugins_root)
    assert "desktop-commander:desktop-commander" in dup_audit["duplicate_servers"]

    # When plugin is disabled, server is no longer active!
    disabled_audit = audit_mcp_lifecycle(
        global_mcp_path=global_mcp,
        plugins_root=plugins_root,
        disabled_plugins={"desktop-commander"},
    )
    assert "desktop-commander" not in disabled_audit["active_servers"]


def test_stdio_mcp_process_enable_disable_restart_crash_and_zero_orphan_cleanup(
    tmp_path: Path,
) -> None:
    """8.4 & 10.3: Verify real stdio MCP server startup, tool registration, shutdown cleanup, reconnect, and crash cleanup."""
    server_script = str(_PLUGIN_ROOT / "engine" / "mcp_server.py")
    cmd = [sys.executable, "-X", "utf8", server_script, "--store-dir", str(tmp_path / "mcp-test-store")]

    res = verify_stdio_mcp_process_lifecycle(command=cmd, cwd=_PLUGIN_ROOT)
    assert res["startup_ok"] is True
    assert res["tools_registered_count"] >= 1
    assert res["clean_shutdown_no_orphan"] is True
    assert res["reconnect_restart_ok"] is True
    assert res["crash_cleanup_ok"] is True

    # Negative path: server exiting with non-zero code on EOF must report clean_shutdown_no_orphan=False
    bad_server_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\\n{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[]}}\\n'); sys.stdout.flush(); sys.stdin.read(); sys.exit(2)",
    ]
    bad_res = verify_stdio_mcp_process_lifecycle(command=bad_server_cmd, cwd=_PLUGIN_ROOT)
    assert bad_res["startup_ok"] is True
    assert bad_res["clean_shutdown_no_orphan"] is False
