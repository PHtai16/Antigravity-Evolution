"""Plugin subagent and internal skill archive/restore lifecycle manager (Phase 2)."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import Any

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")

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

_ACTIVE_AGENTS_CACHE: tuple[int, set[str]] | None = None


def _validate_slug(name: str) -> str:
    """Validate an agent or skill directory/file slug against path traversal."""
    cleaned = (name or "").strip().lower()
    if not _SAFE_SLUG_RE.match(cleaned):
        raise ValueError(f"Invalid component slug {name!r}: expected lowercase alphanumeric/hyphen.")
    return cleaned


def get_active_subagent_names(plugin_root: Path | None = None) -> set[str]:
    """Return active Evolution subagents in `agents/*.md` plus Antigravity built-in subagents."""
    global _ACTIVE_AGENTS_CACHE  # noqa: PLW0603
    root = plugin_root or _PLUGIN_ROOT
    agents_dir = root / "agents"
    use_default = plugin_root is None

    try:
        mtime_ns = agents_dir.stat().st_mtime_ns if agents_dir.exists() else 0
    except OSError:
        mtime_ns = 0

    if use_default and _ACTIVE_AGENTS_CACHE is not None and _ACTIVE_AGENTS_CACHE[0] == mtime_ns:
        return set(_ACTIVE_AGENTS_CACHE[1])

    names = set(BUILTIN_IDE_SUBAGENTS)
    if agents_dir.exists():
        for md in agents_dir.glob("*.md"):
            if md.is_file():
                names.add(md.stem.lower())

    if use_default:
        _ACTIVE_AGENTS_CACHE = (mtime_ns, set(names))
    return names


def resolve_active_router_roles(
    recommended_agents: list[Any],
    plugin_root: Path | None = None,
) -> list[tuple[str, str]]:
    """Filter or remap logical team roles onto subagents actually active in runtime.

    Archived roles handled better directly by Main Coordinator (`planner-architect`,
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
    global _ACTIVE_AGENTS_CACHE  # noqa: PLW0603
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
    _ACTIVE_AGENTS_CACHE = None
    return {"archived": slug, "archived_path": str(dest)}


def restore_plugin_agent(
    agent_name: str = "",
    restore_all: bool = False,
    plugin_root: Path | None = None,
) -> dict[str, Any]:
    """Restore one or all archived subagents from `agents_archived/` back into `agents/`."""
    global _ACTIVE_AGENTS_CACHE  # noqa: PLW0603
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

    _ACTIVE_AGENTS_CACHE = None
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
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.move(str(sk_dir), str(dest))
                    restored.append(sk_dir.name)
    else:
        slug = _validate_slug(skill_name)
        src = arch_dir / slug
        if not (src / "SKILL.md").exists():
            raise FileNotFoundError(f"Archived skill '{slug}' not found in {arch_dir}")
        dest = act_dir / slug
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(src), str(dest))
        restored.append(slug)

    return {"restored_skills": restored, "active_skills_dir": str(act_dir)}
