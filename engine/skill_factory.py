"""Skill Factory: gap detection, 12-section draft generation, testing, promotion, and rollback."""

from pathlib import Path
import re
import uuid

from engine.causal_learning import (
    extract_embedded_recovery_command,
    inspect_command_integrity,
    sanitize_instruction_text,
)
from engine.models import (
    ArtifactKind,
    ImprovementProposal,
    KnowledgeStatus,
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
        Path.home() / ".agents" / "skills",
        Path.home() / ".gemini" / "config" / "skills",
        Path(__file__).resolve().parent.parent / "skills",
    ]
    plugins_root = Path.home() / ".gemini" / "config" / "plugins"
    if extra_skill_roots is None and plugins_root.exists():
        for pdir in sorted(plugins_root.iterdir()):
            if pdir.is_dir() and (pdir / "skills").exists():
                default_roots.append(pdir / "skills")
    from engine.skill_registry import _parse_frontmatter

    roots = list(extra_skill_roots) if extra_skill_roots is not None else default_roots
    expanded_roots: list[Path] = []
    for root in roots:
        expanded_roots.append(root)
        if root.name == "skills" and (root.parent / "skills_archived").exists():
            expanded_roots.append(root.parent / "skills_archived")

    for root in expanded_roots:
        if not root.exists():
            continue
        for skill_md in root.glob("*/SKILL.md"):
            text = skill_md.read_text(encoding="utf-8", errors="replace")
            _, desc, _ = _parse_frontmatter(text, skill_md.parent.name)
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
    return sanitize_instruction_text("\n\n".join(lines)) + "\n"


def create_skill_draft(
    store: EvolutionStore,
    spec: SkillSpec,
) -> SkillSpec:
    """Create a structured 12-section draft Skill with duplicate prevention."""
    missing = [f for f in _REQUIRED_LIST_FIELDS if not getattr(spec, f)]
    if missing:
        raise ValueError(f"SkillSpec missing required sections: {missing}")

    for step_text in spec.procedure:
        embedded = extract_embedded_recovery_command(step_text)
        if not embedded:
            m_inline = re.search(r"\b(?:use\s+`?([^`]+?)`?)$", step_text.strip())
            embedded = m_inline.group(1).strip() if m_inline else step_text.strip()
        integrity = inspect_command_integrity(embedded)
        if not integrity.is_complete:
            raise ValueError(
                f"SkillSpec procedure contains truncated or incomplete command ({integrity.reasons}): {embedded!r}"
            )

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
    """Promote a tested skill to VERIFIED or DEPLOYED after anonymized contrastive evaluation."""
    from engine.contrastive_evaluator import evaluate_skill_contrastive
    from engine.models import EvolutionBudgetEntry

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

    eval_result = evaluate_skill_contrastive(challenger=spec)
    store.record_contrastive_evaluation(eval_result)
    store.record_evolution_budget(
        EvolutionBudgetEntry(
            budget_id=f"eb-sk-{uuid.uuid4().hex[:10]}",
            operation_kind="skill_promotion",
            scope=eval_result.scope,
            rollouts=0,
            improvement_stages=1,
            retries=0,
            llm_calls=0,
            items_evaluated=2,
            items_promoted=1 if eval_result.promote_challenger else 0,
            items_rejected=0 if eval_result.promote_challenger else 1,
            notes=eval_result.why[:240],
        )
    )
    if not eval_result.promote_challenger:
        raise ValueError(
            f"Contrastive promotion gate rejected skill {skill_id!r}: {eval_result.why}"
        )

    spec.status = target_status
    note = evidence.strip() or spec.test_evidence
    spec.changelog = [
        *spec.changelog,
        f"Promoted to {target_status.value} ({eval_result.evaluation_id}): {note}",
    ]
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


_GENERIC_CLUSTER_TAGS: frozenset[str] = frozenset(
    {
        "causal_recovery",
        "windows",
        "linux",
        "macos",
        "darwin",
        "run_command",
        "read_file",
        "write_file",
        "edit_file",
        "invoke_subagent",
        "tested",
        "general",
    }
)
_SESSION_EVIDENCE_RE = re.compile(r"\bin session\s+([A-Za-z0-9_.-]+)", re.IGNORECASE)


def auto_crystallize_skill_drafts(
    store: EvolutionStore,
    min_lessons: int = 3,
    min_sessions: int = 2,
    extra_skill_roots: list[Path] | None = None,
) -> list[SkillSpec]:
    """Synthesize 12-section DRAFT skills from recurring multi-session causal lesson clusters.

    Args:
        store: Target EvolutionStore instance.
        min_lessons: Minimum distinct VERIFIED causal lessons required in a cluster.
        min_sessions: Minimum distinct session IDs represented across those lessons.
        extra_skill_roots: Optional override skill roots for gap detection.

    Returns:
        List of newly created DRAFT SkillSpec records.
    """
    verified_items = store.query_knowledge(
        keywords="",
        include_unverified=False,
        limit=500,
        increment_usage=False,
    )
    causal_items = [
        item
        for item in verified_items
        if item.status in {KnowledgeStatus.ACTIVE, KnowledgeStatus.VERIFIED}
        and item.artifact_kind not in {ArtifactKind.EXPERIENCE, ArtifactKind.OBSERVATION}
        and ("causal_recovery" in item.tags or item.artifact_kind == ArtifactKind.RECOVERY_RULE)
    ]
    if len(causal_items) < min_lessons:
        return []

    tool_names = {"run_command", "read_file", "write_file", "edit_file", "invoke_subagent"}
    clusters: dict[tuple[str, str], list[object]] = {}
    session_map: dict[tuple[str, str], set[str]] = {}

    for item in causal_items:
        all_tokens = [t.strip().lower() for t in [*item.tags, *item.tech_context] if t.strip()]
        matched_tools = [t for t in all_tokens if t in tool_names]
        primary_tool = matched_tools[0] if matched_tools else "workflow"
        specific = sorted({t for t in all_tokens if t not in _GENERIC_CLUSTER_TAGS})
        domain = specific[0] if specific else f"{primary_tool}-ops"
        key = (domain, primary_tool)
        clusters.setdefault(key, []).append(item)

        ev_match = _SESSION_EVIDENCE_RE.search(item.verification_evidence)
        sess_id = item.source_session_id or (ev_match.group(1) if ev_match else item.item_id)
        session_map.setdefault(key, set()).add(sess_id)

    existing_slugs = {
        _sanitize_slug(s.name)
        for s in store.list_skill_specs()
        if s.status not in {SkillLifecycleStatus.DEPRECATED, SkillLifecycleStatus.ROLLED_BACK}
    }

    created: list[SkillSpec] = []
    for (domain, primary_tool), items_raw in sorted(clusters.items()):
        cluster_lessons = list(items_raw)
        distinct_sessions = session_map.get((domain, primary_tool), set())
        if len(cluster_lessons) < min_lessons or len(distinct_sessions) < min_sessions:
            continue

        candidate_name = _sanitize_slug(f"{domain}-{primary_tool}-recovery")
        if candidate_name in existing_slugs:
            continue

        gap = detect_skill_gap(
            task_description=f"{domain} {primary_tool} error recovery guardrails",
            domain=domain,
            store=store,
            occurrence_count=len(cluster_lessons),
            extra_skill_roots=extra_skill_roots,
        )
        if not gap.gap_detected:
            continue

        top_lessons = cluster_lessons[:6]
        procedure = [sanitize_instruction_text(les.summary) for les in top_lessons]
        test_cases = [
            sanitize_instruction_text(f"Verify recovery rule ({les.item_id}): {les.title}")
            for les in top_lessons[:3]
        ]
        purpose = (
            f"Prevent and recover recurring {domain} ({primary_tool}) errors distilled from "
            f"{len(cluster_lessons)} verified causal recoveries across {len(distinct_sessions)} sessions."
        )
        spec = build_default_skill_spec(
            name=candidate_name,
            purpose=purpose,
            domain=domain,
            procedure=procedure,
            test_cases=test_cases,
            source_item_id=top_lessons[0].item_id,
        )
        spec.triggers = [
            f"When running {primary_tool} operations in {domain} workflows",
            f"When troubleshooting recurring {domain} errors on local host",
        ]
        try:
            saved_draft = create_skill_draft(store, spec)
        except ValueError:
            continue

        existing_slugs.add(candidate_name)
        created.append(saved_draft)

        proposal = ImprovementProposal(
            proposal_id=f"prop-{saved_draft.skill_id}",
            title=f"Review auto-crystallized skill draft '{saved_draft.name}' ({len(cluster_lessons)} verified fixes)",
            current_behavior=(
                f"Observed {len(cluster_lessons)} recurring {domain}/{primary_tool} causal recoveries "
                f"across {len(distinct_sessions)} sessions without a dedicated playbook skill."
            ),
            observed_limitation="Individual causal fixes are scattered across raw knowledge entries.",
            proposed_improvement=(
                f"Validate and promote draft skill '{saved_draft.name}' ({saved_draft.skill_id}) "
                f"generated at {saved_draft.skill_path}."
            ),
            expected_benefit="Proactive prevention of recurring command and workflow failures.",
            potential_risks="Low; draft remains inactive until tested and explicitly promoted.",
            required_changes=[
                f"Review draft SKILL.md for {saved_draft.skill_id} at {saved_draft.skill_path}",
                f"Run cli.py skill-test {saved_draft.skill_id} and cli.py skill-promote {saved_draft.skill_id}",
            ],
            validation_strategy=f"Execute declared test cases via cli.py skill-test {saved_draft.skill_id}.",
            rollback_strategy=f"Deprecate or rollback via cli.py skill-rollback {saved_draft.skill_id} --version 1.",
            requires_user_approval=False,
        )
        store.save_proposal(proposal)

    return created
