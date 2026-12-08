"""Plugin subagent, internal skill, and context profile lifecycle manager."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from engine._models._primitives import utc_now_iso

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")
DEFAULT_GLOBAL_CONFIG_PATH = Path.home() / ".gemini" / "config" / "config.json"
DEFAULT_CONFIG_BACKUP_DIR = (
    Path.home() / ".gemini" / "antigravity-backup" / "evolution-config-profiles"
)

CORE_ACTIVE_SUBAGENTS: frozenset[str] = frozenset({
    "qa-engineer",
    "security-reviewer",
    "software-developer",
})

BUILTIN_IDE_SUBAGENTS: frozenset[str] = frozenset({
    "self",
    "research",
    "browser",
    "image-generator",
})

VALID_CONTEXT_PROFILES: frozenset[str] = frozenset({"coding", "network", "full"})

_CACHE_STATE: dict[str, tuple[int, set[str]] | None] = {"active_agents": None}


def _validate_slug(name: str) -> str:
    """Validate an agent or skill directory/file slug against path traversal."""
    cleaned = (name or "").strip().lower()
    if not _SAFE_SLUG_RE.match(cleaned):
        raise ValueError(
            f"Invalid component slug {name!r}: expected lowercase alphanumeric/hyphen."
        )
    return cleaned


def get_active_subagent_names(plugin_root: Path | None = None) -> set[str]:
    """Return active Evolution subagents in `agents/*.md` plus Antigravity built-in subagents."""
    root = plugin_root or _PLUGIN_ROOT
    agents_dir = root / "agents"
    use_default = plugin_root is None

    try:
        mtime_ns = agents_dir.stat().st_mtime_ns if agents_dir.exists() else 0
    except OSError:
        mtime_ns = 0

    cached = _CACHE_STATE["active_agents"]
    if use_default and cached is not None and cached[0] == mtime_ns:
        return set(cached[1])

    names = set(BUILTIN_IDE_SUBAGENTS)
    if agents_dir.exists():
        for md in agents_dir.glob("*.md"):
            if md.is_file():
                names.add(md.stem.lower())

    if use_default:
        _CACHE_STATE["active_agents"] = (mtime_ns, set(names))
    return names


def resolve_active_router_roles(
    recommended_agents: list[Any],
    plugin_root: Path | None = None,
) -> list[tuple[str, str]]:
    """Filter or remap logical team roles onto subagents actually active in runtime.

    Archived roles handled directly by Main Coordinator (`planner-architect`,
    `network-engineer`, `knowledge-engineer`, `master-orchestrator`) are omitted from
    `invoke_subagent` hints unless restored, while `researcher` remaps cleanly to
    Antigravity's built-in `research` subagent.
    """
    active = get_active_subagent_names(plugin_root=plugin_root)
    resolved: list[tuple[str, str]] = []
    seen: set[str] = set()

    for item in recommended_agents:
        role = str(getattr(item, "agent_role", "")).strip().lower()
        tier_obj = getattr(item, "model_tier", None)
        tier_val = str(getattr(tier_obj, "value", tier_obj or "strong")).strip().lower()
        if not role:
            continue
        target_role = role
        if role not in active:
            if role == "researcher" and "research" in active:
                target_role = "research"
                tier_val = "flash"
            else:
                continue
        if target_role not in seen:
            seen.add(target_role)
            resolved.append((target_role, tier_val))
    return resolved


def list_plugin_agents(plugin_root: Path | None = None) -> dict[str, Any]:
    """Return active (`agents/`) and archived (`agents_archived/`) subagent inventories."""
    root = plugin_root or _PLUGIN_ROOT
    active_dir = root / "agents"
    arch_dir = root / "agents_archived"

    active = [
        {"name": p.stem, "bytes": p.stat().st_size, "core": p.stem in CORE_ACTIVE_SUBAGENTS}
        for p in sorted(active_dir.glob("*.md"))
        if p.is_file()
    ] if active_dir.exists() else []

    archived = [
        {"name": p.stem, "bytes": p.stat().st_size}
        for p in sorted(arch_dir.glob("*.md"))
        if p.is_file()
    ] if arch_dir.exists() else []

    return {
        "active_count": len(active),
        "archived_count": len(archived),
        "active_bytes": sum(int(a["bytes"]) for a in active),
        "archived_bytes": sum(int(a["bytes"]) for a in archived),
        "active": active,
        "archived": archived,
    }


def archive_plugin_agent(
    agent_name: str,
    plugin_root: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Move an active plugin subagent from `agents/` into `agents_archived/` non-destructively."""
    slug = _validate_slug(agent_name)
    if slug in CORE_ACTIVE_SUBAGENTS and not force:
        raise ValueError(
            f"Subagent '{slug}' is one of the 3 core active roles ({sorted(CORE_ACTIVE_SUBAGENTS)}); "
            "pass force=True only if intentionally overriding."
        )
    root = plugin_root or _PLUGIN_ROOT
    src = root / "agents" / f"{slug}.md"
    if not src.exists():
        raise FileNotFoundError(f"Active subagent definition not found: {src}")
    dest_dir = root / "agents_archived"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{slug}.md"
    shutil.move(str(src), str(dest))
    _CACHE_STATE["active_agents"] = None
    return {"archived": slug, "archived_path": str(dest)}


def restore_plugin_agent(
    agent_name: str = "",
    restore_all: bool = False,
    plugin_root: Path | None = None,
) -> dict[str, Any]:
    """Restore one or all archived subagents from `agents_archived/` back into `agents/`."""
    root = plugin_root or _PLUGIN_ROOT
    arch_dir = root / "agents_archived"
    act_dir = root / "agents"
    act_dir.mkdir(parents=True, exist_ok=True)

    restored: list[str] = []
    if restore_all:
        if arch_dir.exists():
            for md in sorted(arch_dir.glob("*.md")):
                shutil.move(str(md), str(act_dir / md.name))
                restored.append(md.stem)
    else:
        slug = _validate_slug(agent_name)
        src = arch_dir / f"{slug}.md"
        if not src.exists():
            raise FileNotFoundError(f"Archived subagent '{slug}' not found in {arch_dir}")
        shutil.move(str(src), str(act_dir / src.name))
        restored.append(slug)

    _CACHE_STATE["active_agents"] = None
    return {"restored": restored, "active_dir": str(act_dir)}


def restore_plugin_skill(
    skill_name: str = "",
    restore_all: bool = False,
    plugin_root: Path | None = None,
) -> dict[str, Any]:
    """Restore one or all archived internal skills from `skills_archived/` back into `skills/`."""
    root = plugin_root or _PLUGIN_ROOT
    arch_dir = root / "skills_archived"
    act_dir = root / "skills"
    act_dir.mkdir(parents=True, exist_ok=True)

    restored: list[str] = []
    if restore_all:
        if arch_dir.exists():
            for sk_dir in sorted(arch_dir.iterdir()):
                if sk_dir.is_dir() and (sk_dir / "SKILL.md").exists():
                    dest = act_dir / sk_dir.name
                    if dest.is_symlink():
                        dest.unlink()
                    elif dest.exists():
                        shutil.rmtree(dest)
                    shutil.move(str(sk_dir), str(dest))
                    restored.append(sk_dir.name)
    else:
        slug = _validate_slug(skill_name)
        src = arch_dir / slug
        if not (src / "SKILL.md").exists():
            raise FileNotFoundError(f"Archived skill '{slug}' not found in {arch_dir}")
        dest = act_dir / slug
        if dest.is_symlink():
            dest.unlink()
        elif dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(src), str(dest))
        restored.append(slug)

    return {"restored_skills": restored, "active_skills_dir": str(act_dir)}


def get_context_profile_status(config_path: Path | None = None) -> dict[str, Any]:
    """Read current plugin context profile state from global `config.json` without mutation."""
    target = config_path if config_path is not None else DEFAULT_GLOBAL_CONFIG_PATH
    nea_enabled = True
    design_enabled = True
    exists = target.exists()

    if exists:
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            plugins = raw.get("plugins") if isinstance(raw, dict) else None
            if isinstance(plugins, dict):
                nea_cfg = plugins.get("nea-network")
                if isinstance(nea_cfg, dict) and "enabled" in nea_cfg:
                    nea_enabled = bool(nea_cfg["enabled"])
                des_cfg = plugins.get("design-playbooks")
                if isinstance(des_cfg, dict) and "enabled" in des_cfg:
                    design_enabled = bool(des_cfg["enabled"])
        except (OSError, json.JSONDecodeError):
            pass

    if not nea_enabled:
        mode = "coding"
    elif not design_enabled:
        mode = "network"
    else:
        mode = "full"

    return {
        "mode": mode,
        "nea_network_enabled": nea_enabled,
        "design_playbooks_enabled": design_enabled,
        "config_exists": exists,
    }


def set_context_profile(
    mode: str,
    config_path: Path | None = None,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Switch plugin context profile (`coding`, `network`, `full`) with automatic `.bak` backup."""
    normalized = (mode or "").strip().lower()
    if normalized not in VALID_CONTEXT_PROFILES:
        raise ValueError(
            f"Invalid context profile {mode!r}; expected one of {sorted(VALID_CONTEXT_PROFILES)}."
        )

    target = config_path if config_path is not None else DEFAULT_GLOBAL_CONFIG_PATH
    bdir = backup_dir if backup_dir is not None else DEFAULT_CONFIG_BACKUP_DIR
    bdir.mkdir(parents=True, exist_ok=True)

    current_data: dict[str, Any] = {}
    backup_path_str = ""
    if target.exists():
        raw_text = target.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Target config.json root must be a JSON object.")
        current_data = parsed
        stamp = re.sub(r"[^0-9T]", "", utc_now_iso())[:21]
        bak_file = bdir / f"config.{stamp}.json.bak"
        bak_file.write_text(raw_text, encoding="utf-8")
        backup_path_str = str(bak_file)

    plugins_raw = current_data.get("plugins")
    plugins: dict[str, Any] = dict(plugins_raw) if isinstance(plugins_raw, dict) else {}

    def _set_enabled(plug_slug: str, flag: bool) -> None:
        existing_entry = plugins.get(plug_slug)
        entry = dict(existing_entry) if isinstance(existing_entry, dict) else {}
        entry["enabled"] = flag
        plugins[plug_slug] = entry

    if normalized == "coding":
        _set_enabled("nea-network", False)
    elif normalized == "network":
        _set_enabled("nea-network", True)
        _set_enabled("design-playbooks", False)
    else:
        _set_enabled("nea-network", True)
        _set_enabled("design-playbooks", True)

    current_data["plugins"] = plugins
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(current_data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix="config.", suffix=".tmp", dir=str(target.parent))
    tmp_target = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_target.replace(target)
    except BaseException:
        tmp_target.unlink(missing_ok=True)
        raise

    status = get_context_profile_status(config_path=target)
    status["backup_path"] = backup_path_str
    return status
