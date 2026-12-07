"""Skill Factory: gap detection, 12-section draft generation, testing, promotion, and rollback."""

from pathlib import Path
import re
import uuid

from engine.models import (
    SkillGapReport,
    SkillLifecycleStatus,
    SkillSpec,
)
from engine.redactor import redact_text
from engine.store import EvolutionStore, _sanitize_slug, compute_body_hash

_REQUIRED_LIST_FIELDS: tuple[str, ...] = (
    "triggers",
    "inputs",
    "outputs",
    "procedure",
    "completion_criteria",
    "anti_patterns",
    "error_handling",
    "test_cases",
)


def discover_existing_skills(
    store: EvolutionStore,
    extra_skill_roots: list[Path] | None = None,
) -> dict[str, str]:
    """Collect installed, plugin, and registered skill descriptions without loading full bodies."""
    found: dict[str, str] = {}
    default_roots = [
        Path.home() / ".gemini" / "config" / "skills",
        Path(__file__).resolve().parent.parent / "skills",
    ]
    roots = list(extra_skill_roots) if extra_skill_roots is not None else default_roots
    for root in roots:
        if not root.exists():
            continue
        for skill_md in root.glob("*/SKILL.md"):
            text = skill_md.read_text(encoding="utf-8", errors="replace")
            desc_match = re.search(r"description:\s*([^\n]+)", text)
            desc = desc_match.group(1).strip() if desc_match else skill_md.parent.name
            found[skill_md.parent.name] = desc

    for spec in store.list_skill_specs():
        if spec.status not in {SkillLifecycleStatus.DEPRECATED, SkillLifecycleStatus.ROLLED_BACK}:
            found[spec.name] = spec.purpose
    return found


def detect_skill_gap(
    task_description: str,
    domain: str,
    store: EvolutionStore,
    occurrence_count: int = 1,
    extra_skill_roots: list[Path] | None = None,
) -> SkillGapReport:
    """Check existing skills before recommending a new draft skill (anti-bloat rule)."""
    existing = discover_existing_skills(store, extra_skill_roots=extra_skill_roots)
    terms = [t.lower() for t in re.split(r"[\s,;:/\\-]+", task_description) if len(t) >= 3]
    matched: list[str] = []
    for name, summary in existing.items():
        blob = f"{name} {summary}".lower()
        score = sum(1 for term in terms if term in blob)
        if score >= 2 or (domain != "general" and domain in blob):
            matched.append(name)

    if matched:
        return SkillGapReport(
            gap_detected=False,
            domain=domain,
            matched_existing_skills=sorted(matched),
            recommended_action="reuse_existing",
            reason=f"Existing skills cover this domain/task: {', '.join(sorted(matched))}.",
            estimated_reuse_value="high",
        )

    if occurrence_count < 2:
        return SkillGapReport(
            gap_detected=True,
            domain=domain,
            matched_existing_skills=[],
            recommended_action="defer_one_off",
            reason="One-off task without prior recurrence; avoid creating a skill prematurely.",
            estimated_reuse_value="low",
        )

    return SkillGapReport(
        gap_detected=True,
        domain=domain,
        matched_existing_skills=[],
        recommended_action="create_draft",
        reason=f"Recurring gap detected in domain '{domain}' (occurrences={occurrence_count}).",
        estimated_reuse_value="medium" if occurrence_count == 2 else "high",
    )


def render_skill_markdown(spec: SkillSpec) -> str:
    """Render a complete 12-section SKILL.md document from a SkillSpec."""
    slug = _sanitize_slug(spec.name)
    lines = [
        "---",
        f"name: {slug}",
        "description: >-",
        f"  {spec.purpose} (Status: {spec.status.value}, Version: {spec.version})",
        "---",
        "",
        f"# {spec.name}",
        "",
        f"## 1. Purpose\n{spec.purpose}",
        f"## 2. Scope\n{spec.scope}",
        "## 3. Triggers\n" + "\n".join(f"- {t}" for t in spec.triggers),
        "## 4. Inputs\n" + "\n".join(f"- {i}" for i in spec.inputs),
        "## 5. Outputs\n" + "\n".join(f"- {o}" for o in spec.outputs),
        "## 6. Procedure\n" + "\n".join(f"{idx}. {step}" for idx, step in enumerate(spec.procedure, start=1)),
        "## 7. Completion Criteria\n" + "\n".join(f"- {c}" for c in spec.completion_criteria),
        "## 8. When Not To Use (Anti-Patterns)\n" + "\n".join(f"- {a}" for a in spec.anti_patterns),
        "## 9. Error Handling\n" + "\n".join(f"- {e}" for e in spec.error_handling),
        "## 10. Test Cases\n" + "\n".join(f"- {tc}" for tc in spec.test_cases),
        f"## 11. Version & Status\n- Skill ID: `{spec.skill_id}`\n- Version: `{spec.version}`\n- Status: `{spec.status.value}`\n- Domain: `{spec.domain}`\n- Body Hash: `{spec.body_hash}`",
        "## 12. Improvement Changelog\n" + ("\n".join(f"- {c}" for c in spec.changelog) if spec.changelog else "- Initial draft"),
    ]
    return redact_text("\n\n".join(lines)) + "\n"


def create_skill_draft(
    store: EvolutionStore,
    spec: SkillSpec,
) -> SkillSpec:
    """Create a structured 12-section draft Skill with duplicate prevention."""
    missing = [f for f in _REQUIRED_LIST_FIELDS if not getattr(spec, f)]
    if missing:
        raise ValueError(f"SkillSpec missing required sections: {missing}")

    candidate_hash = compute_body_hash(
        spec.purpose,
        " ".join([*spec.procedure, *spec.completion_criteria]),
    )
    for existing in store.list_skill_specs():
        if (
            existing.skill_id != spec.skill_id
            and existing.body_hash == candidate_hash
            and existing.status not in {SkillLifecycleStatus.DEPRECATED, SkillLifecycleStatus.ROLLED_BACK}
        ):
            raise ValueError(
                f"Duplicate skill blocked: matches existing skill '{existing.name}' ({existing.skill_id})."
            )

    slug = _sanitize_slug(spec.name)
    skill_dir = store.draft_skills_dir / slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"

    spec.status = SkillLifecycleStatus.DRAFT
    spec.skill_path = str(skill_file)
    if not spec.changelog:
        spec.changelog = [f"v1: Draft created for domain '{spec.domain}'"]

    saved = store.save_skill_spec(spec, change_reason="Created draft skill")
    skill_file.write_text(render_skill_markdown(saved), encoding="utf-8")
    return saved


def validate_skill_draft(
    store: EvolutionStore,
    skill_id: str,
    test_results: list[tuple[str, bool, str]],
    cost_benefit_note: str,
) -> SkillSpec:
    """Validate a draft skill independently against declared test cases and cost/benefit."""
    spec = store.get_skill_spec(skill_id)
    if spec is None:
        raise KeyError(f"Skill {skill_id!r} not found.")
    if not test_results:
        raise ValueError("Cannot mark skill TESTED without observed test case results.")
    if not cost_benefit_note.strip():
        raise ValueError("Cost/benefit evidence is required before promoting a skill.")

    failed = [(name, detail) for name, ok, detail in test_results if not ok]
    if failed:
        spec.test_evidence = f"FAILED cases: {failed}"
        store.save_skill_spec(spec, change_reason="Skill validation failed")
        raise ValueError(f"Skill {skill_id!r} failed validation tests: {failed}")

    spec.status = SkillLifecycleStatus.TESTED
    spec.test_evidence = "; ".join(f"{n}: PASS ({d})" for n, _, d in test_results)
    spec.cost_benefit_evidence = redact_text(cost_benefit_note.strip())
    spec.changelog = [*spec.changelog, f"v{spec.version + 1}: Passed {len(test_results)} independent tests"]
    saved = store.save_skill_spec(spec, change_reason="Passed independent skill tests")
    if saved.skill_path:
        Path(saved.skill_path).write_text(render_skill_markdown(saved), encoding="utf-8")
    return saved


def promote_skill(
    store: EvolutionStore,
    skill_id: str,
    target_status: SkillLifecycleStatus = SkillLifecycleStatus.VERIFIED,
    evidence: str = "",
) -> SkillSpec:
    """Promote a tested skill to VERIFIED or DEPLOYED, never bypassing testing."""
    if target_status not in {SkillLifecycleStatus.VERIFIED, SkillLifecycleStatus.DEPLOYED}:
        raise ValueError(f"Unsupported promotion target: {target_status.value}")
    spec = store.get_skill_spec(skill_id)
    if spec is None:
        raise KeyError(f"Skill {skill_id!r} not found.")
    if spec.status not in {SkillLifecycleStatus.TESTED, SkillLifecycleStatus.VERIFIED}:
        raise ValueError(
            f"Cannot promote skill {skill_id!r} from {spec.status.value}; independent testing is mandatory first."
        )
    if not spec.test_evidence.strip() or not spec.cost_benefit_evidence.strip():
        raise ValueError("Skill lacks required test or cost/benefit evidence for promotion.")

    spec.status = target_status
    note = evidence.strip() or spec.test_evidence
    spec.changelog = [*spec.changelog, f"Promoted to {target_status.value}: {note}"]
    saved = store.save_skill_spec(spec, change_reason=f"Promoted to {target_status.value}")
    if saved.skill_path:
        Path(saved.skill_path).write_text(render_skill_markdown(saved), encoding="utf-8")
    return saved


def rollback_skill(
    store: EvolutionStore,
    skill_id: str,
    target_version: int,
    reason: str = "Regression detected",
) -> SkillSpec:
    """Roll back a registered skill to a previous snapshot and re-render SKILL.md."""
    restored = store.rollback_skill_spec(skill_id, target_version=target_version, reason=reason)
    if restored.skill_path:
        Path(restored.skill_path).write_text(render_skill_markdown(restored), encoding="utf-8")
    return restored


def load_skill_progressive(
    store: EvolutionStore,
    skill_id: str,
    level: str = "summary",
) -> dict[str, object]:
    """Progressive Disclosure loader: return only summary, procedure, or full spec."""
    spec = store.get_skill_spec(skill_id)
    if spec is None:
        raise KeyError(f"Skill {skill_id!r} not found.")
    match level:
        case "summary":
            return {
                "skill_id": spec.skill_id,
                "name": spec.name,
                "status": spec.status.value,
                "version": spec.version,
                "purpose": spec.purpose,
                "triggers": spec.triggers,
            }
        case "procedure":
            return {
                "skill_id": spec.skill_id,
                "name": spec.name,
                "inputs": spec.inputs,
                "outputs": spec.outputs,
                "procedure": spec.procedure,
                "completion_criteria": spec.completion_criteria,
                "error_handling": spec.error_handling,
            }
        case _:
            return spec.model_dump()


def build_default_skill_spec(
    name: str,
    purpose: str,
    domain: str,
    procedure: list[str],
    test_cases: list[str],
    source_item_id: str = "",
) -> SkillSpec:
    """Helper to construct a valid 12-section SkillSpec ready for create_skill_draft."""
    return SkillSpec(
        skill_id=f"skill-{uuid.uuid4().hex[:8]}",
        name=name,
        purpose=purpose,
        scope=f"Reusable {domain} procedures within Antigravity Evolution.",
        triggers=[f"When handling recurring {domain} tasks matching {name}"],
        inputs=["Scoped task objective", "Target file paths or configuration inputs"],
        outputs=["Verified artifact or test output", "Observed completion evidence"],
        procedure=procedure,
        completion_criteria=["All declared test cases pass with observed output"],
        anti_patterns=[f"Do not invoke for one-off trivial questions outside {domain}"],
        error_handling=["Stop and report concrete error details if verification fails; retry <= 2"],
        test_cases=test_cases,
        domain=domain,
        source_item_id=source_item_id,
    )
