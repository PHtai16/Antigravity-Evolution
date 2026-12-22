"""Management CLI for Antigravity Evolution knowledge store, routing, usage, and batch learning."""

import argparse
import json
import logging
from pathlib import Path
import sys
import uuid

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.agent_factory import save_verified_team_blueprint  # noqa: E402
from engine.governor import UsageGovernor  # noqa: E402
from engine.models import (  # noqa: E402
    CauseCertainty,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    ModelTier,
    SessionState,
    SkillLifecycleStatus,
    VerificationLevel,
)
from engine.routing import evaluate_routing_feedback, plan_adaptive_execution, route_agent_task  # noqa: E402
from engine.runtime_coordinator import get_runtime_capabilities  # noqa: E402
from engine.skill_factory import (  # noqa: E402
    build_default_skill_spec,
    create_skill_draft,
    detect_skill_gap,
    promote_skill,
    rollback_skill,
    validate_skill_draft,
)
from engine.store import EvolutionStore  # noqa: E402
from engine.transcript_analyzer import (  # noqa: E402
    analyze_and_record,
    backfill_causal_lessons,
    batch_learn,
)
from engine.verifier import verify_completion  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for evolution management commands."""
    parser = argparse.ArgumentParser(description="Antigravity Evolution Store CLI")
    parser.add_argument("--store-dir", type=Path, default=None, help="Override storage root directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p_query = sub.add_parser("query", help="Search stored knowledge and failure warnings")
    p_query.add_argument("keywords", nargs="?", default="")
    p_query.add_argument("--limit", type=int, default=5)
    p_query.add_argument("--include-unverified", action="store_true")
    p_query.add_argument("--workspace", action="append", default=None, help="Active workspace path for two-tier isolation")
    p_query.add_argument("--domain", default=None, help="Active domain for hard domain-tier isolation")

    p_add = sub.add_parser("add", help="Add a new knowledge item")
    p_add.add_argument("--id", dest="item_id", default="")
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--category", choices=[c.value for c in KnowledgeCategory], default="technical")
    p_add.add_argument("--summary", required=True)
    p_add.add_argument("--content", required=True)
    p_add.add_argument("--tags", default="")
    p_add.add_argument("--tech", default="")

    p_verify = sub.add_parser("verify", help="Promote an item to VERIFIED with evidence")
    p_verify.add_argument("item_id")
    p_verify.add_argument("--evidence", required=True)
    p_verify.add_argument("--certainty", choices=["confirmed", "probable"], default="confirmed")

    p_inv = sub.add_parser("invalidate", help="Mark an item INVALID or DEPRECATED")
    p_inv.add_argument("item_id")
    p_inv.add_argument("--reason", required=True)
    p_inv.add_argument(
        "--status",
        choices=["INVALID", "DEPRECATED", "SUPERSEDED", "REVOKED", "QUARANTINED", "STALE", "REJECTED", "CONFLICTED"],
        default="INVALID",
    )

    p_act = sub.add_parser("activate", help="Promote a VERIFIED item to ACTIVE for live context injection")
    p_act.add_argument("item_id")
    p_act.add_argument("--reason", default="Activated via CLI")

    p_rev = sub.add_parser("revoke", help="Revoke a knowledge item and cascade quarantine to dependent drafts")
    p_rev.add_argument("item_id")
    p_rev.add_argument("--reason", required=True)

    p_mig3 = sub.add_parser("migrate-v3", help="Audit or non-destructively migrate pre-v3 knowledge and draft skills")
    p_mig3.add_argument("--apply", action="store_true", help="Apply migration (default is preview dry-run)")

    p_opt31 = sub.add_parser(
        "optimize-v3-1",
        help="Generalize multi-repo OS rules, isolate workspace scopes, and deduplicate failure patterns",
    )
    p_opt31.add_argument("--apply", action="store_true", help="Apply optimization (default is preview dry-run)")

    sub.add_parser("learning-report", help="Show v3.0 Causal Learning effectiveness, false-positive, and reuse metrics")
    sub.add_parser("detect-conflicts", help="Detect and mark contradictory active/verified recovery rules")
    sub.add_parser("skill-audit", help="Audit all skills on disk, check overlaps/broken links, and build <40 consolidation plan")

    p_sdisc = sub.add_parser("skill-discover", help="Discover canonical non-overlapping skills for a task")
    p_sdisc.add_argument("--task", required=True)
    p_sdisc.add_argument("--limit", type=int, default=3)

    sub.add_parser("agent-list", help="List active and archived plugin subagents with byte footprints")

    p_aarch = sub.add_parser("agent-archive", help="Archive an active plugin subagent into agents_archived/")
    p_aarch.add_argument("agent_name")
    p_aarch.add_argument("--force", action="store_true", help="Allow archiving one of the 3 core subagents")

    p_arest = sub.add_parser("agent-restore", help="Restore an archived plugin subagent back into agents/")
    p_arest.add_argument("agent_name", nargs="?", default="")
    p_arest.add_argument("--all", action="store_true", dest="restore_all", help="Restore all archived subagents")

    p_srest = sub.add_parser("skill-restore", help="Restore an archived internal skill back into skills/")
    p_srest.add_argument("skill_name", nargs="?", default="")
    p_srest.add_argument("--all", action="store_true", dest="restore_all", help="Restore all archived internal skills")

    sub.add_parser("mcp-audit", help="Audit global and plugin MCP server lifecycles, schema validity, and duplicates")

    p_rb = sub.add_parser("rollback", help="Rollback an item to a previous version")
    p_rb.add_argument("item_id")
    p_rb.add_argument("--version", type=int, required=True)
    p_rb.add_argument("--reason", default="Manual rollback")

    p_skill = sub.add_parser("draft-skill", help="Generate a draft SKILL.md from an item")
    p_skill.add_argument("item_id")
    p_skill.add_argument("--name", default=None)

    p_learn = sub.add_parser("learn", help="Analyze a transcript JSONL file")
    p_learn.add_argument("--transcript", type=Path, required=True)
    p_learn.add_argument("--conversation-id", default="manual")
    p_learn.add_argument("--objective", default="")

    p_batch = sub.add_parser("batch-learn", help="Run local zero-AI batch learning over queued events")
    p_batch.add_argument("--min-events", type=int, default=3)
    p_batch.add_argument("--force", action="store_true")

    p_route = sub.add_parser("route", help="Evaluate capability-aware model routing for a task")
    p_route.add_argument("--role", required=True)
    p_route.add_argument("--task", required=True)
    p_route.add_argument("--model", choices=[m.value for m in ModelTier], default=None)

    p_reset = sub.add_parser("reset-session", help="Reset budget/circuit-breaker guard state for a session")
    p_reset.add_argument("conversation_id")

    sub.add_parser("check-staleness", help="Flag and deprecate stale knowledge items")
    sub.add_parser("usage-report", help="Show honest AI usage, token, and efficiency telemetry")
    sub.add_parser("agent-stats", help="Show aggregated agent performance statistics")
    sub.add_parser("proposals", help="List workflow improvement proposals")
    sub.add_parser("maintain", help="Run deduplication and health maintenance checks")

    p_plan = sub.add_parser("plan", help="Run Adaptive Router + Agent Architecture Factory")
    p_plan.add_argument("--task", required=True)
    p_plan.add_argument("--files", nargs="*", default=[])
    p_plan.add_argument("--conversation-id", default="")

    p_bp = sub.add_parser("blueprints", help="List or save verified reusable team blueprints")
    p_bp.add_argument("--domain", default="")
    p_bp.add_argument("--save-from-task", default="")
    p_bp.add_argument("--name", default="")
    p_bp.add_argument("--evidence", default="")

    p_sgap = sub.add_parser("skill-gap", help="Check whether a task warrants creating a new skill")
    p_sgap.add_argument("--task", required=True)
    p_sgap.add_argument("--domain", default="general")
    p_sgap.add_argument("--occurrences", type=int, default=1)

    p_screate = sub.add_parser("skill-create", help="Create a 12-section draft skill")
    p_screate.add_argument("--name", required=True)
    p_screate.add_argument("--purpose", required=True)
    p_screate.add_argument("--domain", default="general")
    p_screate.add_argument("--procedure", required=True, help="Semicolon-separated steps")
    p_screate.add_argument("--tests", required=True, help="Semicolon-separated test cases")

    p_stest = sub.add_parser("skill-test", help="Record independent test results for a draft skill")
    p_stest.add_argument("skill_id")
    p_stest.add_argument("--cases", required=True, help="Semicolon-separated passed test descriptions")
    p_stest.add_argument("--benefit", required=True)

    p_spromote = sub.add_parser("skill-promote", help="Promote a tested skill to VERIFIED or DEPLOYED")
    p_spromote.add_argument("skill_id")
    p_spromote.add_argument("--status", choices=["VERIFIED", "DEPLOYED"], default="VERIFIED")
    p_spromote.add_argument("--evidence", default="")

    p_srb = sub.add_parser("skill-rollback", help="Rollback a skill to an earlier version")
    p_srb.add_argument("skill_id")
    p_srb.add_argument("--version", type=int, required=True)
    p_srb.add_argument("--reason", default="Manual skill rollback")

    p_ver = sub.add_parser("verify-gate", help="Run Verification Engine Completion Gate")
    p_ver.add_argument("--conversation-id", default="manual")
    p_ver.add_argument("--domain", default="code")
    p_ver.add_argument("--evidence-json", required=True)
    p_ver.add_argument("--level", choices=[v.value for v in VerificationLevel], default="OFFLINE_VERIFIED")

    p_cost = sub.add_parser("cost-report", help="Show phase/agent/model/skill Cost Intelligence")
    p_cost.add_argument("--conversation-id", default="")

    p_ebudget = sub.add_parser(
        "evolution-budget",
        help="Show self-evolution budget ledger totals (rollouts, retries, promotions, scope blocks)",
    )
    p_ebudget.add_argument("--conversation-id", default="")
    p_ebudget.add_argument("--scope", default="")
    p_ebudget.add_argument("--limit", type=int, default=20)

    p_chist = sub.add_parser(
        "contrastive-history",
        help="List anonymized contrastive promotion evaluation audit records",
    )
    p_chist.add_argument("--target-type", default="")
    p_chist.add_argument("--target-id", default="")
    p_chist.add_argument("--limit", type=int, default=20)

    p_ceval = sub.add_parser(
        "contrastive-eval",
        help="Run anonymized baseline-vs-challenger contrastive evaluation on two knowledge items",
    )
    p_ceval.add_argument("--baseline-id", required=True)
    p_ceval.add_argument("--challenger-id", required=True)
    p_ceval.add_argument("--promote", action="store_true")
    p_ceval.add_argument("--status", choices=["VERIFIED", "ACTIVE"], default="VERIFIED")
    p_ceval.add_argument("--min-margin", type=float, default=0.03)

    p_app = sub.add_parser("approve-proposal", help="Mark an improvement proposal approved")
    p_app.add_argument("proposal_id")
    p_app.add_argument("--note", default="")
    p_app.add_argument("--actor", default="cli-agent")

    p_rej = sub.add_parser("reject-proposal", help="Mark an improvement proposal rejected")
    p_rej.add_argument("proposal_id")
    p_rej.add_argument("--note", default="")
    p_rej.add_argument("--actor", default="human")

    p_bk = sub.add_parser("backup", help="Create a WAL-safe backup of evolution-store")
    p_bk.add_argument("--dest", type=Path, required=True)

    p_rv = sub.add_parser("restore-verify", help="Verify backup integrity and schema consistency")
    p_rv.add_argument("--backup-dir", type=Path, required=True)

    p_bprb = sub.add_parser("blueprint-rollback", help="Rollback a team blueprint version")
    p_bprb.add_argument("blueprint_id")
    p_bprb.add_argument("--version", type=int, required=True)
    p_bprb.add_argument("--reason", default="Manual blueprint rollback")

    sub.add_parser("routing-feedback", help="Inspect recurring routing inefficiencies")
    sub.add_parser("runtime-capabilities", help="Report native vs hook vs plugin vs unsupported runtime features")
    sub.add_parser("schema-version", help="Print current SQLite schema user_version")

    p_prune = sub.add_parser(
        "prune-noise",
        help="Remove legacy generic/ephemeral failure noise and optionally backfill causal lessons",
    )
    p_prune.add_argument(
        "--backfill",
        action="store_true",
        help="Scan recent brain transcripts to backfill verified causal recovery lessons",
    )
    p_prune.add_argument(
        "--brain-dir",
        type=Path,
        default=Path.home() / ".gemini" / "antigravity" / "brain",
        help="Path to Antigravity brain directory for optional backfill",
    )
    p_prune.add_argument("--max-transcripts", type=int, default=30)
    p_prune.add_argument(
        "--consolidate",
        action="store_true",
        help="Clear pre-v2.4 unnormalized causal duplicates and boilerplate proposals before backfill",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute CLI subcommand and emit JSON output to stdout."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    store = EvolutionStore(root_dir=args.store_dir)

    match args.command:
        case "query":
            items = store.query_knowledge(
                keywords=args.keywords,
                include_unverified=args.include_unverified,
                limit=args.limit,
                workspace_paths=args.workspace,
                domain=args.domain,
            )
            failures = store.query_failures(keywords=args.keywords, limit=args.limit)
            out = {
                "knowledge": [i.model_dump() for i in items],
                "failures": [f.model_dump() for f in failures],
            }
        case "add":
            item_id = args.item_id or f"know-{uuid.uuid4().hex[:8]}"
            item = KnowledgeItem(
                item_id=item_id,
                title=args.title,
                category=KnowledgeCategory(args.category),
                status=KnowledgeStatus.UNDER_REVIEW,
                summary=args.summary,
                content=args.content,
                tags=[t.strip() for t in args.tags.split(",") if t.strip()],
                tech_context=[t.strip() for t in args.tech.split(",") if t.strip()],
            )
            saved = store.upsert_knowledge(item, change_description="Added via CLI", reason="Manual capture")
            out = saved.model_dump()
        case "verify":
            updated = store.verify_knowledge(
                args.item_id,
                evidence=args.evidence,
                certainty=CauseCertainty(args.certainty),
            )
            out = updated.model_dump()
        case "invalidate":
            updated = store.invalidate_knowledge(
                args.item_id,
                reason=args.reason,
                target_status=KnowledgeStatus(args.status),
            )
            out = updated.model_dump()
        case "activate":
            out = store.activate_knowledge(args.item_id, reason=args.reason).model_dump()
        case "revoke":
            out = store.revoke_knowledge(args.item_id, reason=args.reason)
        case "migrate-v3":
            out = store.migrate_legacy_knowledge_v3(dry_run=not args.apply)
        case "optimize-v3-1":
            out = store.optimize_knowledge_and_failures_v3_1(dry_run=not args.apply)
        case "learning-report":
            out = store.get_learning_effectiveness_report().model_dump()
        case "detect-conflicts":
            out = {"conflicts_marked": store.detect_and_mark_conflicts()}
        case "skill-audit":
            from engine.skill_registry import audit_skill_ecosystem

            usage_by_sk: dict[str, int] = {}
            for entry in store.list_cost_entries():
                if entry.skill_name:
                    usage_by_sk[entry.skill_name] = usage_by_sk.get(entry.skill_name, 0) + 1
            out = audit_skill_ecosystem(usage_by_skill=usage_by_sk).model_dump()
        case "skill-discover":
            from engine.skill_registry import discover_skills_for_task

            out = {"recommended_skills": discover_skills_for_task(args.task, max_results=args.limit)}
        case "agent-list":
            from engine.agent_registry import list_plugin_agents

            out = list_plugin_agents()
        case "agent-archive":
            from engine.agent_registry import archive_plugin_agent

            out = archive_plugin_agent(args.agent_name, force=args.force)
        case "agent-restore":
            from engine.agent_registry import restore_plugin_agent

            out = restore_plugin_agent(args.agent_name, restore_all=args.restore_all)
        case "skill-restore":
            from engine.agent_registry import restore_plugin_skill

            out = restore_plugin_skill(args.skill_name, restore_all=args.restore_all)
        case "mcp-audit":
            from engine.mcp_lifecycle import audit_mcp_lifecycle

            out = audit_mcp_lifecycle()
        case "rollback":
            rolled = store.rollback_knowledge(args.item_id, target_version=args.version, reason=args.reason)
            out = rolled.model_dump()
        case "draft-skill":
            path = store.generate_draft_skill(args.item_id, skill_name=args.name)
            out = {"draft_skill_path": str(path)}
        case "learn":
            out = analyze_and_record(
                store=store,
                transcript_path=args.transcript,
                conversation_id=args.conversation_id,
                objective=args.objective,
            )
        case "batch-learn":
            out = batch_learn(
                store=store, min_events=args.min_events, force=args.force
            ).model_dump()
        case "route":
            req = ModelTier(args.model) if args.model else None
            out = route_agent_task(
                role=args.role,
                task_description=args.task,
                requested_model=req,
            ).model_dump()
        case "reset-session":
            fresh = store.save_session_state(SessionState(conversation_id=args.conversation_id))
            out = fresh.model_dump()
        case "check-staleness":
            out = {"deprecated_ids": store.refresh_staleness()}
        case "usage-report":
            out = UsageGovernor(store=store).generate_usage_report().model_dump()
        case "agent-stats":
            out = {"agents": store.get_agent_stats()}
        case "proposals":
            out = {"proposals": [p.model_dump() for p in store.list_proposals()]}
        case "maintain":
            out = store.run_maintenance().model_dump()
        case "plan":
            active = store.get_session_state(args.conversation_id).active_subagents if args.conversation_id else {}
            out = plan_adaptive_execution(
                args.task,
                store=store,
                active_sessions=active,
                workspace_files=args.files,
            ).model_dump()
        case "blueprints":
            if args.save_from_task:
                plan = plan_adaptive_execution(args.save_from_task, store=store)
                bp = save_verified_team_blueprint(
                    store=store,
                    name=args.name or "Verified Team Blueprint",
                    plan=plan,
                    evidence=args.evidence,
                )
                out = bp.model_dump()
            else:
                bps = store.find_team_blueprints(domain=args.domain, verified_only=False)
                out = {"blueprints": [b.model_dump() for b in bps]}
        case "skill-gap":
            out = detect_skill_gap(
                task_description=args.task,
                domain=args.domain,
                store=store,
                occurrence_count=args.occurrences,
            ).model_dump()
        case "skill-create":
            steps = [s.strip() for s in args.procedure.split(";") if s.strip()]
            tests = [t.strip() for t in args.tests.split(";") if t.strip()]
            spec = build_default_skill_spec(
                name=args.name,
                purpose=args.purpose,
                domain=args.domain,
                procedure=steps,
                test_cases=tests,
            )
            out = create_skill_draft(store, spec).model_dump()
        case "skill-test":
            cases = [(f"case-{idx + 1}", True, c.strip()) for idx, c in enumerate(args.cases.split(";")) if c.strip()]
            out = validate_skill_draft(store, args.skill_id, test_results=cases, cost_benefit_note=args.benefit).model_dump()
        case "skill-promote":
            out = promote_skill(
                store,
                args.skill_id,
                target_status=SkillLifecycleStatus(args.status),
                evidence=args.evidence,
            ).model_dump()
        case "skill-rollback":
            out = rollback_skill(
                store,
                args.skill_id,
                target_version=args.version,
                reason=args.reason,
            ).model_dump()
        case "verify-gate":
            raw_ev = json.loads(args.evidence_json)
            parsed_ev = {
                str(k): (bool(v[0]), str(v[1]))
                for k, v in raw_ev.items()
            }
            out = verify_completion(
                store=store,
                conversation_id=args.conversation_id,
                domain=args.domain,
                observed_evidence=parsed_ev,
                verification_level=VerificationLevel(args.level),
            ).model_dump()
        case "cost-report":
            out = UsageGovernor(store=store).generate_cost_report(conversation_id=args.conversation_id)
        case "evolution-budget":
            summary = store.get_evolution_budget_summary(
                conversation_id=args.conversation_id,
                scope=args.scope,
            )
            entries = store.list_evolution_budget_entries(
                conversation_id=args.conversation_id,
                scope=args.scope,
                limit=args.limit,
            )
            out = {
                "summary": summary.model_dump(),
                "recent_entries": [e.model_dump() for e in entries],
            }
        case "contrastive-history":
            evals = store.list_contrastive_evaluations(
                target_type=args.target_type,
                target_id=args.target_id,
                limit=args.limit,
            )
            out = {"evaluations": [e.model_dump() for e in evals]}
        case "contrastive-eval":
            from engine.contrastive_evaluator import evaluate_knowledge_contrastive

            base_item = store.get_knowledge(args.baseline_id)
            chal_item = store.get_knowledge(args.challenger_id)
            if base_item is None:
                raise KeyError(f"Baseline item {args.baseline_id!r} not found.")
            if chal_item is None:
                raise KeyError(f"Challenger item {args.challenger_id!r} not found.")
            if args.promote:
                out = store.promote_knowledge_contrastive(
                    baseline_id=args.baseline_id,
                    challenger_item=chal_item,
                    target_status=KnowledgeStatus(args.status),
                    min_margin=args.min_margin,
                )
            else:
                res = evaluate_knowledge_contrastive(
                    baseline=base_item,
                    challenger=chal_item,
                    min_margin=args.min_margin,
                )
                store.record_contrastive_evaluation(res)
                out = res.model_dump()
        case "approve-proposal":
            out = store.update_proposal_status(args.proposal_id, "approved", note=args.note, actor=args.actor).model_dump()
        case "reject-proposal":
            out = store.update_proposal_status(args.proposal_id, "rejected", note=args.note, actor=args.actor).model_dump()
        case "backup":
            dest = store.backup_store(args.dest)
            out = {"backup_dir": str(dest), "verified": store.verify_backup(dest)}
        case "restore-verify":
            out = store.verify_backup(args.backup_dir)
        case "blueprint-rollback":
            out = store.rollback_team_blueprint(
                args.blueprint_id, target_version=args.version, reason=args.reason
            ).model_dump()
        case "routing-feedback":
            out = evaluate_routing_feedback(store)
        case "runtime-capabilities":
            out = get_runtime_capabilities()
        case "schema-version":
            out = {"schema_version": store.get_schema_version()}
        case "prune-noise":
            pruned = store.prune_noisy_failures()
            consolidated = (
                store.consolidate_for_v24_upgrade() if args.consolidate else {}
            )
            if args.backfill:
                from engine.skill_factory import auto_crystallize_skill_drafts

                backfilled = backfill_causal_lessons(
                    store=store,
                    brain_dir=args.brain_dir,
                    max_transcripts=args.max_transcripts,
                )
                drafts = auto_crystallize_skill_drafts(store)
                out = {
                    **pruned,
                    **consolidated,
                    **backfilled,
                    "auto_draft_skills_created": len(drafts),
                }
            else:
                out = {**pruned, **consolidated}
        case _:
            out = {}

    sys.stdout.write(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
