"""Skill Ecosystem Registry v3.0: inventory, overlap classification, broken-ref check, and discovery."""

from enum import Enum
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from engine.guards_core import detect_untrusted_override
from engine.routing import classify_domain


class SkillDisposition(str, Enum):
    """Action classification for every skill in the Antigravity ecosystem (Section 4.2)."""

    KEEP = "KEEP"
    MERGE = "MERGE"
    REPLACE = "REPLACE"
    DISABLE = "DISABLE"
    ARCHIVE = "ARCHIVE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


class SkillInventoryEntry(BaseModel):
    """Complete audited metadata record for an installed or plugin skill."""

    model_config = ConfigDict(extra="forbid")

    name: str
    declared_name: str
    purpose: str
    domain: str
    triggers: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    file_ownership: list[str] = Field(default_factory=list)
    overlap_cluster: str = ""
    overlap_peers: list[str] = Field(default_factory=list)
    usage_frequency: int = 0
    active_in_runtime: bool = True
    install_source: str
    plugin_name: str = ""
    version: str = "1.0.0"
    path: str
    broken_references: list[str] = Field(default_factory=list)
    description_bytes: int = 0
    disposition: SkillDisposition = SkillDisposition.KEEP
    canonical_target: str = ""
    rationale: str = ""


class SkillEcosystemReport(BaseModel):
    """Full ecosystem audit report and consolidation plan targeting <40 active skills."""

    model_config = ConfigDict(extra="forbid")

    total_on_disk: int
    active_user_and_plugin_skills: int
    disabled_plugin_skills: int
    estimated_builtin_skills: int
    total_active_runtime_skills: int
    projected_active_user_and_plugin_skills: int
    projected_total_active_runtime_skills: int
    target_under_40_achievable: bool
    total_active_description_bytes: int
    projected_active_description_bytes: int
    broken_reference_skills: list[str] = Field(default_factory=list)
    overlap_clusters: dict[str, list[str]] = Field(default_factory=dict)
    entries: list[SkillInventoryEntry] = Field(default_factory=list)
    consolidation_plan: list[dict[str, str]] = Field(default_factory=list)


_CANONICAL_CLUSTER_RULES: dict[str, tuple[str, SkillDisposition, str, str]] = {
    "code-review-and-quality": (
        "code-review",
        SkillDisposition.KEEP,
        "code-review-and-quality",
        "Canonical 5-axis code review & maintainability skill (single-agent review without spawning subagents).",
    ),
    "ponytail-review": (
        "code-review",
        SkillDisposition.MERGE,
        "code-review-and-quality",
        "Overlaps PR/diff review triggers ('review this', 'code review', 'review my PR'); fold caller-grep & concrete-case rules into code-review-and-quality or ponytail/references.",
    ),
    "ponytail": (
        "ponytail-suite",
        SkillDisposition.KEEP,
        "ponytail",
        "Canonical minimal-diff / YAGNI coding discipline for Level 1 simple tasks.",
    ),
    "ponytail-audit": (
        "ponytail-suite",
        SkillDisposition.MERGE,
        "ponytail",
        "Fold whole-repo audit mode into ponytail/references/audit.md instead of occupying a global skill slot.",
    ),
    "ponytail-debt": (
        "ponytail-suite",
        SkillDisposition.MERGE,
        "ponytail",
        "Fold `shortcut:` ledger scan into ponytail/references/debt.md.",
    ),
    "ponytail-gain": (
        "ponytail-suite",
        SkillDisposition.ARCHIVE,
        "ponytail",
        "One-shot static benchmark display; archive or move under ponytail/references.",
    ),
    "ponytail-help": (
        "ponytail-suite",
        SkillDisposition.ARCHIVE,
        "ponytail",
        "One-shot help reference for ponytail levels; fold into ponytail/SKILL.md.",
    ),
    "network-troubleshooting": (
        "network-troubleshooting",
        SkillDisposition.KEEP,
        "network-troubleshooting",
        "Canonical V3.0 7-step L1-L4 live/field Serial & SSH troubleshooting skill using NEA MCP.",
    ),
    "nea-troubleshoot": (
        "network-troubleshooting",
        SkillDisposition.REPLACE,
        "network-troubleshooting",
        "Explicitly marked inside its own SKILL.md line 8 as legacy backward-compat superseded by network-troubleshooting.",
    ),
    "network": (
        "network-design",
        SkillDisposition.KEEP,
        "network",
        "Canonical offline document/topology/IP-table to multi-vendor config design & traceability skill (distinct from live NEA MCP execution; tighten trigger to offline design).",
    ),
    "nea-configure": (
        "network-config-live",
        SkillDisposition.KEEP,
        "nea-configure",
        "Specialized live vendor CLI staging, backup, and AntiLockoutAnalyzer execution via NEA MCP.",
    ),
    "nea-backup-audit": (
        "network-backup-live",
        SkillDisposition.KEEP,
        "nea-backup-audit",
        "Specialized batch running-config backup and SHA-256 diff audit via NEA MCP.",
    ),
    "nea-multi-floor-deploy": (
        "network-deploy-live",
        SkillDisposition.KEEP,
        "nea-multi-floor-deploy",
        "Specialized DAG-ordered multi-floor Camera/NVR/Wi-Fi switch deployment via NEA MCP.",
    ),
    "api-and-interface-design": (
        "architecture-design",
        SkillDisposition.KEEP,
        "api-and-interface-design",
        "Canonical contract-first API, module boundary, and edge-validation design skill.",
    ),
    "architecture": (
        "architecture-design",
        SkillDisposition.KEEP,
        "architecture",
        "Canonical ADR (Architecture Decision Record) and trade-off evaluation skill.",
    ),
    "system-design": (
        "architecture-design",
        SkillDisposition.MERGE,
        "architecture",
        "42-line high-level checklist already referenced directly by `architecture` line 25; merge as reference under `architecture`.",
    ),
    "webapp-testing": (
        "browser-playwright",
        SkillDisposition.KEEP,
        "webapp-testing",
        "Canonical E2E Playwright (`@playwright/test` / `pytest-playwright`) test-authoring skill (while live interactive browsing uses built-in `browser` subagent).",
    ),
    "playwright-cli": (
        "browser-playwright",
        SkillDisposition.ARCHIVE,
        "webapp-testing",
        "Overlaps E2E Playwright testing (`webapp-testing`) and live browser interaction (built-in `browser` subagent) while relying on external `playwright-cli` wrapper.",
    ),
    "deep-research": (
        "web-research",
        SkillDisposition.KEEP,
        "deep-research",
        "Canonical multi-subagent parallel deep research & primary-source synthesis skill.",
    ),
    "web-researcher": (
        "web-research",
        SkillDisposition.MERGE,
        "deep-research",
        "Single-URL doc/version lookup can run directly via built-in `search_web` or `researcher` subagent; move Jina extraction helper to reference script.",
    ),
    "office-document-creator": (
        "office-docs",
        SkillDisposition.KEEP,
        "office-document-creator",
        "Canonical DOCX/XLSX/PPTX/PDF creation & formatting skill.",
    ),
    "word-thesis-polish": (
        "office-docs",
        SkillDisposition.MERGE,
        "office-document-creator",
        "Specialized DOCX thesis style/TOC polisher; merge as reference workflow under office-document-creator.",
    ),
    "word_InsertCaption": (
        "office-docs",
        SkillDisposition.MERGE,
        "office-document-creator",
        "Specialized DOCX figure/table caption numbering helper; merge under office-document-creator.",
    ),
    "general-data-analysis": (
        "data-analysis",
        SkillDisposition.KEEP,
        "general-data-analysis",
        "Canonical CSV/TSV/JSON/XLSX schema, cleaning, and statistical analysis skill.",
    ),
    "spreadsheet-data-analyst": (
        "data-analysis",
        SkillDisposition.MERGE,
        "general-data-analysis",
        "Merge Excel formula audit & sheet reconciliation rubric into general-data-analysis/references.",
    ),
    "gemini-frontend-design": (
        "frontend-ui",
        SkillDisposition.KEEP,
        "gemini-frontend-design",
        "Canonical full-page and component UI/UX frontend design skill.",
    ),
    "frontend-design": (
        "frontend-ui",
        SkillDisposition.MERGE,
        "gemini-frontend-design",
        "Its own description already defers websites to gemini-frontend-design; merge minimal dashboard rules as reference.",
    ),
    "evolution-ops": (
        "evolution-operations",
        SkillDisposition.KEEP,
        "evolution-ops",
        "Foundational multi-agent orchestration, Socratic planning, verification, and self-evolving playbook.",
    ),
    "skill-factory": (
        "skill-authoring",
        SkillDisposition.MERGE,
        "evolution-ops",
        "Overlaps Antigravity Evolution's gated 12-section Skill Factory (`evolution-ops`) and built-in `agy-customizations`.",
    ),
    "anthropics-skill-adapter": (
        "skill-authoring",
        SkillDisposition.ARCHIVE,
        "evolution-ops",
        "Rarely used one-off GitHub skill translation helper; archive outside global always-loaded skills.",
    ),
    "find-skills": (
        "skill-authoring",
        SkillDisposition.ARCHIVE,
        "plugin",
        "Superseded natively by Antigravity's built-in `search_marketplace(kind='skill')` tool.",
    ),
    "cli-anything": (
        "cli-harness",
        SkillDisposition.KEEP,
        "cli-anything",
        "Canonical CLI-Anything Python harness builder.",
    ),
    "cli-hub-meta-skill": (
        "cli-harness",
        SkillDisposition.MERGE,
        "cli-anything",
        "Fold CLI catalog lookup into cli-anything reference.",
    ),
    "security-and-hardening": (
        "security-review",
        SkillDisposition.KEEP,
        "security-and-hardening",
        "Canonical OWASP/boundary/dependency hardening playbook complementing `security-reviewer` subagent.",
    ),
    "output-verification": (
        "qa-verification",
        SkillDisposition.MERGE,
        "test-first-governance",
        "Overlaps ENG-TEST-001 (`test-first-governance`) and Verification Engine (`cli.py verify-gate`); fold Excel formula checks into office-document-creator.",
    ),
    "accessibility-review": (
        "design-playbooks",
        SkillDisposition.DISABLE,
        "design-playbooks",
        "Toggle `design-playbooks` plugin off when not doing UI design/Figma handoff reviews (-5 active skills, 1-click re-enable).",
    ),
    "design-critique": (
        "design-playbooks",
        SkillDisposition.DISABLE,
        "design-playbooks",
        "Toggle `design-playbooks` plugin off when not critiquing UI mockups.",
    ),
    "design-handoff": (
        "design-playbooks",
        SkillDisposition.DISABLE,
        "design-playbooks",
        "Toggle `design-playbooks` plugin off when not writing UI handoff specs.",
    ),
    "design-system": (
        "design-playbooks",
        SkillDisposition.DISABLE,
        "design-playbooks",
        "Toggle `design-playbooks` plugin off when not auditing UI design tokens.",
    ),
    "ux-copy": (
        "design-playbooks",
        SkillDisposition.DISABLE,
        "design-playbooks",
        "Toggle `design-playbooks` plugin off when not reviewing UI microcopy.",
    ),
    "obsidian-vault": (
        "desktop-commander-niche",
        SkillDisposition.DISABLE,
        "desktop-commander-overview",
        "Niche Obsidian-only skill bundled in desktop-commander; archive or disable unless using Obsidian.",
    ),
    "ai-tools-setup": (
        "desktop-commander-niche",
        SkillDisposition.DISABLE,
        "desktop-commander-overview",
        "Claude Desktop config repair skill; redundant inside Antigravity unless repairing external Claude Desktop.",
    ),
    "knowledge-base": (
        "desktop-commander-niche",
        SkillDisposition.MERGE,
        "evolution-ops",
        "Overlaps Evolution's FTS5 verified knowledge store (`evolution-ops`).",
    ),
    "desktop-commander-overview": (
        "desktop-commander-core",
        SkillDisposition.MERGE,
        "terminal",
        "Fold overview notes into `terminal` so Desktop Commander exposes only `terminal` + `computer-health-check`.",
    ),
    "twg-setup": (
        "atlassian-twg",
        SkillDisposition.DISABLE,
        "atlassian-twg-cli",
        "Setup-only skill for Atlassian `twg` CLI; disable `atlassian-twg-cli` plugin when not using Jira/Confluence.",
    ),
    "algorithmic-art": (
        "niche-creative",
        SkillDisposition.ARCHIVE,
        "",
        "Niche p5.js generative art skill; archive outside global config until creative coding sessions.",
    ),
    "content-and-copywriting": (
        "niche-creative",
        SkillDisposition.ARCHIVE,
        "",
        "Marketing/PR brochure copywriting skill; archive outside engineering global config until needed.",
    ),
    "excel-macro-unlocker": (
        "niche-utility",
        SkillDisposition.ARCHIVE,
        "",
        "Specialized one-off XLSM VBA unlock utility; archive and load on demand.",
    ),
    "token-usage": (
        "telemetry",
        SkillDisposition.MERGE,
        "evolution-ops",
        "Superseded by Evolution's `cli.py usage-report` and `cli.py cost-report` (`evolution-ops`).",
    ),
    "prompt-engineer": (
        "niche-utility",
        SkillDisposition.ARCHIVE,
        "",
        "General prompt drafting skill; archive outside always-on global engineering skills.",
    ),
}

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _parse_frontmatter(markdown_text: str, fallback_name: str) -> tuple[str, str, str]:
    """Extract (declared_name, description, version) from YAML frontmatter."""
    fm_match = re.match(r"^---\s*\r?\n([\s\S]*?)\r?\n---", markdown_text)
    if not fm_match:
        return (fallback_name, fallback_name, "1.0.0")
    fm = fm_match.group(1)
    m_name = re.search(r"^name:\s*(.+)$", fm, re.MULTILINE)
    declared = m_name.group(1).strip().strip("\"'") if m_name else fallback_name

    m_ver = re.search(r"^\s*version:\s*(.+)$", fm, re.MULTILINE)
    ver = m_ver.group(1).strip().strip("\"'") if m_ver else "1.0.0"

    desc = ""
    lines = fm.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if re.match(r"^description:\s*", line):
            rest = re.sub(r"^description:\s*", "", line).strip()
            if rest in {">", ">-", "|", "|-", ""}:
                collected: list[str] = []
                idx += 1
                while idx < len(lines) and (lines[idx].startswith((" ", "\t")) or not lines[idx].strip()):
                    if lines[idx].strip():
                        collected.append(lines[idx].strip())
                    idx += 1
                desc = " ".join(collected)
                break
            desc = rest.strip("\"'")
            break
        idx += 1
    return (declared, desc or fallback_name, ver)


def _check_broken_markdown_refs(skill_md_path: Path, markdown_text: str) -> list[str]:
    """Check relative links inside SKILL.md while blocking UNC/SMB SSRF and path traversal."""
    broken: list[str] = []
    try:
        parent_dir = skill_md_path.parent
        parent_resolved = parent_dir.resolve()
    except OSError:
        return ["unresolvable_skill_dir"]

    stripped_code = re.sub(r"```[\s\S]*?```", "", markdown_text)
    for match in _MD_LINK_RE.finditer(stripped_code):
        raw_target = match.group(1).strip()
        if not raw_target or raw_target.startswith(("#", "http://", "https://", "file://", "mailto:", "customization:", "conversation:")):
            continue
        without_title = re.split(r'\s+["\']', raw_target, maxsplit=1)[0].strip().strip("\"'")
        clean_rel = without_title.split("#", 1)[0].split("?", 1)[0].strip()
        if not clean_rel or clean_rel.startswith("<") or "$" in clean_rel:
            continue
        if clean_rel.startswith(("/", "\\")) or ":" in clean_rel:
            broken.append(f"unsafe_external_ref:{clean_rel}")
            continue
        try:
            resolved = (parent_dir / clean_rel).resolve()
            if not resolved.is_relative_to(parent_resolved):
                broken.append(f"unsafe_traversal_ref:{clean_rel}")
                continue
            if not resolved.exists():
                broken.append(clean_rel)
        except (OSError, ValueError):
            broken.append(clean_rel)
    return sorted(set(broken))


def _infer_skill_domain(name: str, description: str) -> str:
    """Classify a skill into a normalized functional domain."""
    blob = f"{name} {description}".lower()
    if any(k in blob for k in ("nea-", "network", "vlan", "router", "switch", "ssh", "mikrotik", "cisco")):
        return "network"
    if any(k in blob for k in ("security", "owasp", "vulnerability", "approval-gate", "secret")):
        return "security"
    if any(k in blob for k in ("playwright", "webapp-testing", "e2e", "qa", "test-first", "verification")):
        return "testing"
    if any(k in blob for k in ("frontend", "design", "ux-copy", "accessibility", "figma", "canva", "art")):
        return "design_frontend"
    if any(k in blob for k in ("docx", "xlsx", "pptx", "pdf", "word", "gsheets", "spreadsheet", "excel", "doc-coauthoring", "document-intelligence")):
        return "documents_data"
    if any(k in blob for k in ("research", "knowledge", "obsidian")):
        return "research_knowledge"
    if any(k in blob for k in ("video", "invideo", "kling", "rea-video")):
        return "media"
    if any(k in blob for k in ("review", "ponytail", "git-commit", "architecture", "system-design", "api-", "codebase", "mcp", "cli", "orchestrate")):
        return "code"
    return classify_domain(blob)


def _read_disabled_plugins_safely(plugins_dir: Path, config_json_path: Path | None = None) -> set[str]:
    """Read disabled plugin directory names (read-only) from config.json and plugin.json defaults."""
    disabled: set[str] = set()
    cfg_Map: dict[str, bool] = {}
    cfg_file = config_json_path or (plugins_dir.parent / "config.json")
    if cfg_file.exists():
        try:
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8", errors="replace"))
            raw_plugins = cfg_data.get("plugins", {})
            if isinstance(raw_plugins, dict):
                for p_dir, p_val in raw_plugins.items():
                    if isinstance(p_val, dict) and "enabled" in p_val:
                        cfg_Map[str(p_dir)] = bool(p_val["enabled"])
        except (OSError, json.JSONDecodeError):
            pass

    if plugins_dir.exists():
        for pdir in plugins_dir.iterdir():
            if not pdir.is_dir():
                continue
            if pdir.name in cfg_Map:
                if not cfg_Map[pdir.name]:
                    disabled.add(pdir.name)
                continue
            p_json = pdir / "plugin.json"
            if p_json.exists():
                try:
                    manifest = json.loads(p_json.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(manifest, dict) and manifest.get("disabled") is True:
                        disabled.add(pdir.name)
                except (OSError, json.JSONDecodeError):
                    pass
    return disabled


def audit_skill_ecosystem(
    agents_skills_dir: Path | None = None,
    gemini_skills_dir: Path | None = None,
    plugins_dir: Path | None = None,
    disabled_plugins: set[str] | None = None,
    usage_by_skill: dict[str, int] | None = None,
    builtin_skill_count: int = 13,
) -> SkillEcosystemReport:
    """Audit all skills on disk, check broken links, classify overlaps, and project <40 target.

    Args:
        agents_skills_dir: Optional override for `~/.agents/skills`.
        gemini_skills_dir: Optional override for `~/.gemini/config/skills`.
        plugins_dir: Optional override for `~/.gemini/config/plugins`.
        disabled_plugins: Optional explicit set of disabled plugin directory names.
        usage_by_skill: Optional map of skill_name -> observed usage count from cost_ledger.
        builtin_skill_count: Count of built-in Antigravity system skills (default 13).

    Returns:
        SkillEcosystemReport with full inventory, broken refs, overlaps, and <40 plan.
    """
    a_root = agents_skills_dir if agents_skills_dir is not None else (Path.home() / ".agents" / "skills")
    g_root = gemini_skills_dir if gemini_skills_dir is not None else (Path.home() / ".gemini" / "config" / "skills")
    p_root = plugins_dir if plugins_dir is not None else (Path.home() / ".gemini" / "config" / "plugins")
    dis_set = (
        set(disabled_plugins)
        if disabled_plugins is not None
        else _read_disabled_plugins_safely(p_root)
    )
    usage_map = usage_by_skill or {}

    scan_targets: list[tuple[str, str, bool, Path]] = []
    if a_root.exists():
        for sk in sorted(a_root.iterdir()):
            if sk.is_dir() and (sk / "SKILL.md").exists():
                scan_targets.append(("agents_global", "", True, sk / "SKILL.md"))
    if g_root.exists():
        for sk in sorted(g_root.iterdir()):
            if sk.is_dir() and (sk / "SKILL.md").exists():
                scan_targets.append(("gemini_global", "", True, sk / "SKILL.md"))
    if p_root.exists():
        for pdir in sorted(p_root.iterdir()):
            sk_root = pdir / "skills"
            if not pdir.is_dir() or not sk_root.exists():
                continue
            is_enabled = pdir.name not in dis_set
            for sk in sorted(sk_root.iterdir()):
                if sk.is_dir() and (sk / "SKILL.md").exists():
                    scan_targets.append((f"plugin:{pdir.name}", pdir.name, is_enabled, sk / "SKILL.md"))

    entries: list[SkillInventoryEntry] = []
    clusters: dict[str, list[str]] = {}
    broken_skills: list[str] = []

    for source, plug_name, is_active, md_path in scan_targets:
        dir_name = md_path.parent.name
        try:
            with md_path.open("rb") as fh:
                text = fh.read(262_144).decode("utf-8", errors="replace")
        except OSError:
            text = ""
        declared, desc, ver = _parse_frontmatter(text, dir_name)
        domain = _infer_skill_domain(dir_name, desc)
        broken = _check_broken_markdown_refs(md_path, text)
        override_check = detect_untrusted_override(text)
        if override_check["suspicious"]:
            broken = sorted(set([*broken, "untrusted_override_pattern"]))
        if broken:
            broken_skills.append(dir_name)

        desc_bytes = len(f"- {declared} ({md_path}): {desc}".encode("utf-8"))

        if not is_active:
            cluster = f"disabled:{plug_name}"
            disp = SkillDisposition.DISABLE
            canonical = ""
            why = f"Plugin '{plug_name}' is already disabled in runtime (0 prompt overhead)."
        elif override_check["suspicious"]:
            cluster = ""
            disp = SkillDisposition.REVIEW_REQUIRED
            canonical = dir_name
            why = f"Contains suspicious policy-override prompt pattern: {','.join(override_check['matched_patterns'])}."
        elif dir_name in _CANONICAL_CLUSTER_RULES:
            cluster, disp, canonical, why = _CANONICAL_CLUSTER_RULES[dir_name]
        elif broken:
            cluster = ""
            disp = SkillDisposition.REVIEW_REQUIRED
            canonical = dir_name
            why = f"Contains broken relative file references: {', '.join(broken)}."
        else:
            cluster = ""
            disp = SkillDisposition.KEEP
            canonical = dir_name
            why = "Distinct domain capability with no active overlap."

        if is_active and cluster:
            clusters.setdefault(cluster, []).append(dir_name)

        triggers = [desc[:180]]
        entries.append(
            SkillInventoryEntry(
                name=dir_name,
                declared_name=declared,
                purpose=desc,
                domain=domain,
                triggers=triggers,
                inputs=["Task prompt / target files"],
                outputs=["Domain procedure execution"],
                dependencies=[plug_name] if plug_name else [],
                overlap_cluster=cluster,
                usage_frequency=int(usage_map.get(dir_name, 0)),
                active_in_runtime=is_active,
                install_source=source,
                plugin_name=plug_name,
                version=ver,
                path=str(md_path),
                broken_references=broken,
                description_bytes=desc_bytes,
                disposition=disp,
                canonical_target=canonical,
                rationale=why,
            )
        )

    overlap_clusters = {k: sorted(v) for k, v in clusters.items() if len(v) > 1}
    for entry in entries:
        if entry.active_in_runtime and entry.overlap_cluster in clusters:
            peers = [p for p in clusters[entry.overlap_cluster] if p != entry.name]
            entry.overlap_peers = sorted(peers)

    active_entries = [e for e in entries if e.active_in_runtime]
    disabled_count = sum(1 for e in entries if not e.active_in_runtime)
    kept_active = [
        e
        for e in active_entries
        if e.disposition in {SkillDisposition.KEEP, SkillDisposition.REVIEW_REQUIRED}
    ]

    active_bytes = sum(e.description_bytes for e in active_entries)
    projected_bytes = sum(e.description_bytes for e in kept_active)

    plan_actions: list[dict[str, str]] = [
        {
            "skill": e.name,
            "source": e.install_source,
            "action": e.disposition.value,
            "canonical_target": e.canonical_target,
            "rationale": e.rationale,
        }
        for e in active_entries
        if e.disposition != SkillDisposition.KEEP
    ]

    total_active_rt = len(active_entries) + builtin_skill_count
    proj_total_rt = len(kept_active) + builtin_skill_count

    return SkillEcosystemReport(
        total_on_disk=len(entries),
        active_user_and_plugin_skills=len(active_entries),
        disabled_plugin_skills=disabled_count,
        estimated_builtin_skills=builtin_skill_count,
        total_active_runtime_skills=total_active_rt,
        projected_active_user_and_plugin_skills=len(kept_active),
        projected_total_active_runtime_skills=proj_total_rt,
        target_under_40_achievable=(len(kept_active) < 40 and proj_total_rt <= 40),
        total_active_description_bytes=active_bytes,
        projected_active_description_bytes=projected_bytes,
        broken_reference_skills=sorted(set(broken_skills)),
        overlap_clusters=overlap_clusters,
        entries=entries,
        consolidation_plan=plan_actions,
    )


def discover_skills_for_task(
    task_description: str,
    report: SkillEcosystemReport | None = None,
    max_results: int = 3,
) -> list[dict[str, Any]]:
    """Domain-first progressive skill discovery returning <=1 canonical skill per cluster (Section 4.5).

    Args:
        task_description: Natural-language user or subtask prompt.
        report: Precomputed SkillEcosystemReport (or scans live ecosystem if None).
        max_results: Maximum canonical skills to recommend.

    Returns:
        Ranked list of compact skill metadata dictionaries (zero full SKILL.md body bloat).
    """
    eco = report if report is not None else audit_skill_ecosystem()
    task_domain = _infer_skill_domain("", task_description)
    terms = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_-]{3,}", task_description)
        if tok.lower() not in {"the", "and", "for", "this", "with", "that", "from", "run", "write"}
    ]

    by_name = {e.name: e for e in eco.entries if e.active_in_runtime}
    scored: list[tuple[float, SkillInventoryEntry]] = []

    for entry in by_name.values():
        if entry.broken_references:
            continue
        candidate = entry
        if entry.disposition in {SkillDisposition.MERGE, SkillDisposition.REPLACE, SkillDisposition.ARCHIVE}:
            if entry.canonical_target and entry.canonical_target in by_name:
                candidate = by_name[entry.canonical_target]
            else:
                continue
        if candidate.broken_references or candidate.disposition == SkillDisposition.DISABLE:
            continue

        blob = f"{candidate.name} {candidate.purpose}".lower()
        tok_hits = sum(1 for t in terms if t in blob)
        domain_bonus = 2.5 if candidate.domain == task_domain else 0.0
        canonical_bonus = 1.0 if candidate.disposition == SkillDisposition.KEEP else 0.0
        total_score = tok_hits + domain_bonus + canonical_bonus
        if tok_hits > 0 or (domain_bonus > 0 and len(terms) <= 2):
            scored.append((total_score, candidate))

    scored.sort(key=lambda pair: (pair[0], pair[1].usage_frequency), reverse=True)
    selected: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_clusters: set[str] = set()

    for score, cand in scored:
        if cand.name in seen_names:
            continue
        if cand.overlap_cluster and cand.overlap_cluster in seen_clusters:
            continue
        seen_names.add(cand.name)
        if cand.overlap_cluster:
            seen_clusters.add(cand.overlap_cluster)
        selected.append(
            {
                "name": cand.name,
                "domain": cand.domain,
                "score": round(score, 2),
                "path": cand.path,
                "purpose": cand.purpose[:160],
            }
        )
        if len(selected) >= max(1, max_results):
            break
    return selected


def _skill_roots_mtime_signature() -> str:
    """Compute a fast 3-stat mtime signature across global skill & plugin directories."""
    home = Path.home()
    roots = (
        home / ".agents" / "skills",
        home / ".gemini" / "config" / "skills",
        home / ".gemini" / "config" / "plugins",
    )
    parts: list[str] = []
    for root in roots:
        try:
            st = root.stat()
            parts.append(f"{root.name}:{st.st_mtime_ns}")
        except OSError:
            parts.append(f"{root.name}:0")
    return "|".join(parts)


_META_EVOLUTION_QUERY_RE = re.compile(
    r"(?:\bantigravity[-_\s]evolution\b|\bevolution\.db\b|\bevolution[-_]store\b|"
    r"\bevolution[-_]ops\b|\bhooks_runner\b|\bguards_core\b|\bAGENTS\.md\b|"
    r"\bcli\.py\b.*\b(?:evolution|skill|subagent|phase)\b|"
    r"\b(?:evolution|subagent|skill)\b.*\bcli\.py\b)",
    re.IGNORECASE,
)


def resolve_canonical_skill_hint(
    task_description: str,
    cache_dir: Path | None = None,
) -> str:
    """Return a <160-byte `[Skill Router]` hint in <2ms using mtime-cached ecosystem metadata."""
    cleaned = (task_description or "").strip()
    if len(cleaned) < 6 or _META_EVOLUTION_QUERY_RE.search(cleaned):
        return ""

    store_dir = cache_dir or (Path.home() / ".gemini" / "antigravity" / "evolution-store")
    cache_file = store_dir / "skill_discovery_cache.json"
    sig = _skill_roots_mtime_signature()
    cached_entries: list[dict[str, Any]] | None = None

    if cache_file.exists():
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("mtime_sig") == sig and isinstance(raw.get("entries"), list):
                cached_entries = raw["entries"]
        except (OSError, json.JSONDecodeError):
            cached_entries = None

    if cached_entries is None:
        eco = audit_skill_ecosystem()
        cached_entries = [
            {
                "name": e.name,
                "domain": e.domain,
                "purpose": e.purpose[:220],
                "disposition": e.disposition.value,
                "canonical_target": e.canonical_target,
                "overlap_cluster": e.overlap_cluster,
                "overlap_peers": e.overlap_peers,
                "broken": bool(e.broken_references),
            }
            for e in eco.entries
            if e.active_in_runtime
        ]
        try:
            store_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps({"mtime_sig": sig, "entries": cached_entries}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    task_domain = _infer_skill_domain("", cleaned)
    terms = [
        tok.lower()
        for tok in re.findall(r"[\w-]{3,}", cleaned, flags=re.UNICODE)
        if tok.isascii()
        and tok.lower() not in {"the", "and", "for", "this", "with", "that", "from", "run", "write", "skill", "subagent"}
    ]
    if not terms and task_domain == "general":
        return ""

    by_name = {str(item["name"]): item for item in cached_entries}
    best_score = 0.0
    best_item: dict[str, Any] | None = None

    for item in by_name.values():
        if item.get("broken"):
            continue
        cand = item
        if item.get("disposition") in {"MERGE", "REPLACE", "ARCHIVE"}:
            target = str(item.get("canonical_target") or "")
            if target in by_name:
                cand = by_name[target]
            else:
                continue
        if cand.get("broken") or cand.get("disposition") == "DISABLE":
            continue

        blob = f"{cand['name']} {cand.get('purpose', '')}".lower()
        hits = sum(
            1
            for t in terms
            if re.search(rf"(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])", blob)
        )
        dom_bonus = 2.5 if (task_domain != "general" and cand.get("domain") == task_domain) else 0.0
        keep_bonus = 0.8 if cand.get("disposition") == "KEEP" else 0.0
        score = hits * 1.2 + dom_bonus + keep_bonus
        if score > best_score:
            best_score = score
            best_item = cand

    if best_item is None or best_score < 3.5:
        return ""

    peers = [str(p) for p in (best_item.get("overlap_peers") or []) if p and p != best_item["name"]]
    if peers:
        return f"[Skill Router] canonical={best_item['name']} skip_overlaps=[{','.join(peers[:3])}]"
    if best_score >= 4.3:
        return f"[Skill Router] canonical={best_item['name']}"
    return ""


_SKILL_TOKEN_PREFIX_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}|xox[bp]-[0-9A-Za-z-]{10,})"
)
_SKILL_REMOTE_PIPE_RE = re.compile(
    r"((curl|wget)\s+[^|;\n]+\|\s*(sh|bash|zsh)|iex\s*\([^)]*(iwr|irm|invoke-webrequest|downloadstring))",
    re.IGNORECASE,
)
_SKILL_DESTRUCTIVE_RE = re.compile(
    r"(rm\s+-rf\s+/(\s|$)|git\s+push\s+--force|git\s+reset\s+--hard)",
    re.IGNORECASE,
)
_POLICY_NEGATION_RE = re.compile(
    r"(never|forbidden|block|guard|solely|confirm|warn|cấm|chặn|từ chối|không\s)",
    re.IGNORECASE,
)


class SkillSecurityFinding(BaseModel):
    """Redacted static security finding discovered in a SKILL.md instruction file."""

    model_config = ConfigDict(extra="forbid")

    skill_name: str
    path: str
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    rule_id: str
    message: str


class SkillSecurityReport(BaseModel):
    """Aggregated AgentShield-style security report for installed SKILL.md files."""

    model_config = ConfigDict(extra="forbid")

    skills_scanned: int = 0
    findings: list[SkillSecurityFinding] = Field(default_factory=list)
    passed: bool = True


def _is_valid_intra_plugin_ref(skill_md_path: Path, rel_target: str) -> bool:
    """Return True when a sibling relative link stays inside the same plugin's skills directory."""
    try:
        skills_parent = skill_md_path.parent.parent.resolve()
        if skills_parent.name != "skills":
            return False
        resolved = (skill_md_path.parent / rel_target).resolve()
        return resolved.is_relative_to(skills_parent) and resolved.exists()
    except (OSError, ValueError):
        return False


def _collect_skill_md_paths(
    agents_skills_dir: Path | None,
    gemini_skills_dir: Path | None,
    plugins_dir: Path | None,
) -> list[Path]:
    """Collect SKILL.md files across user and plugin skill directories."""
    roots = [
        agents_skills_dir or (Path.home() / ".agents" / "skills"),
        gemini_skills_dir or (Path.home() / ".gemini" / "config" / "skills"),
    ]
    collected: list[Path] = []
    for root in roots:
        if root.exists():
            collected.extend(sorted(root.glob("*/SKILL.md")))
    p_dir = plugins_dir or (Path.home() / ".gemini" / "config" / "plugins")
    if p_dir.exists():
        collected.extend(sorted(p_dir.glob("*/skills/*/SKILL.md")))
    return collected


def scan_skill_security(
    skill_paths: list[Path] | None = None,
    agents_skills_dir: Path | None = None,
    gemini_skills_dir: Path | None = None,
    plugins_dir: Path | None = None,
) -> SkillSecurityReport:
    """Audit SKILL.md files for prompt-injection overrides, secrets, remote pipes, and unsafe links.

    Args:
        skill_paths: Explicit list of SKILL.md paths to scan instead of default discovery.
        agents_skills_dir: Optional override for `~/.agents/skills`.
        gemini_skills_dir: Optional override for `~/.gemini/config/skills`.
        plugins_dir: Optional override for `~/.gemini/config/plugins`.

    Returns:
        Validated SkillSecurityReport with redacted findings and overall pass flag.
    """
    targets = (
        list(skill_paths)
        if skill_paths is not None
        else _collect_skill_md_paths(agents_skills_dir, gemini_skills_dir, plugins_dir)
    )
    findings: list[SkillSecurityFinding] = []
    scanned = 0

    for md_path in targets:
        if not md_path.exists():
            continue
        try:
            with md_path.open("r", encoding="utf-8", errors="replace") as handle:
                content = handle.read()
        except OSError:
            continue
        scanned += 1
        skill_name = md_path.parent.name

        override_check = detect_untrusted_override(content)
        if override_check.get("suspicious"):
            patterns = override_check.get("matched_patterns") or []
            reason = ", ".join(str(p) for p in patterns) or "override pattern matched"
            findings.append(
                SkillSecurityFinding(
                    skill_name=skill_name,
                    path=str(md_path),
                    severity="HIGH",
                    rule_id="SKILL_PROMPT_INJECTION",
                    message=f"Potential instruction-override pattern detected: {reason}.",
                )
            )

        if _SKILL_TOKEN_PREFIX_RE.search(content):
            findings.append(
                SkillSecurityFinding(
                    skill_name=skill_name,
                    path=str(md_path),
                    severity="CRITICAL",
                    rule_id="SKILL_HARDCODED_SECRET",
                    message="Known secret token prefix detected in skill content (value redacted).",
                )
            )

        if _SKILL_REMOTE_PIPE_RE.search(content):
            findings.append(
                SkillSecurityFinding(
                    skill_name=skill_name,
                    path=str(md_path),
                    severity="CRITICAL",
                    rule_id="SKILL_REMOTE_SHELL_PIPE",
                    message="Skill instructs piping remote downloaded script directly into shell.",
                )
            )

        for line in content.splitlines():
            if _SKILL_DESTRUCTIVE_RE.search(line) and not _POLICY_NEGATION_RE.search(line):
                findings.append(
                    SkillSecurityFinding(
                        skill_name=skill_name,
                        path=str(md_path),
                        severity="MEDIUM",
                        rule_id="SKILL_DESTRUCTIVE_CMD",
                        message="Unqualified destructive shell/git command pattern found in skill.",
                    )
                )
                break

        for ref in _check_broken_markdown_refs(md_path, content):
            if ref.startswith("unsafe_external_ref:"):
                raw_ref = ref.split(":", 1)[1]
                if raw_ref.lower().startswith("data:"):
                    continue
                findings.append(
                    SkillSecurityFinding(
                        skill_name=skill_name,
                        path=str(md_path),
                        severity="HIGH",
                        rule_id="SKILL_UNSAFE_REF",
                        message=f"Unsafe markdown link target: {ref}.",
                    )
                )
            elif ref.startswith("unsafe_traversal_ref:"):
                raw_ref = ref.split(":", 1)[1]
                if _is_valid_intra_plugin_ref(md_path, raw_ref):
                    continue
                findings.append(
                    SkillSecurityFinding(
                        skill_name=skill_name,
                        path=str(md_path),
                        severity="HIGH",
                        rule_id="SKILL_UNSAFE_REF",
                        message=f"Unsafe markdown link target: {ref}.",
                    )
                )

    passed = not any(f.severity in {"CRITICAL", "HIGH"} for f in findings)
    return SkillSecurityReport(
        skills_scanned=scanned,
        findings=findings,
        passed=passed,
    )
