"""Phase 5 tests: autonomous workflow optimization across sessions and recurring skill crystallization."""

from __future__ import annotations

import json
from pathlib import Path

from engine import hooks_runner
from engine.models import (
    HookInput,
    KnowledgeCategory,
    KnowledgeStatus,
    LeaseMode,
    SkillLifecycleStatus,
)
from engine.routing import build_context_pack
from engine.store import EvolutionStore
from engine.workflow_evolver import (
    compute_workflow_intent_signature,
    evolve_completed_workflow,
)


def test_repeated_workflow_optimizes_procedure_and_crystallizes_skill_draft_on_second_session(
    tmp_path: Path,
) -> None:
    """Verify Session 1 captures VERIFIED workflow, Session 2 recalls, optimizes, activates, and drafts SKILL.md."""
    store = EvolutionStore(root_dir=tmp_path / "wf-evolve-store")
    isolated_skills = tmp_path / "empty-skills"
    isolated_skills.mkdir(parents=True)

    sig1, terms1 = compute_workflow_intent_signature(
        "Synthesize telemetry parquet partitioner with blake2b checksum verifier"
    )
    sig2, _ = compute_workflow_intent_signature(
        "Synthesize parquet telemetry partitioner with blake2b checksum validation"
    )
    assert sig1 != ""
    assert len(terms1) >= 3
    assert sig1.split("::")[1] == sig2.split("::")[1]

    res_s1 = evolve_completed_workflow(
        store=store,
        conversation_id="conv-wf-session-1",
        objective="Synthesize telemetry parquet partitioner with blake2b checksum verifier",
        step_count=9,
        error_count=2,
        tests_executed=True,
        final_step_error=False,
        tools_used=["read_file", "edit_file", "run_command"],
        subagents_used=["software-developer"],
        edited_code_files=["partitioner/writer.py", "partitioner/checksum.py"],
        extra_skill_roots=[isolated_skills],
    )
    assert res_s1["action"] == "created_workflow"
    assert res_s1["skill_id"] is None
    wf_id = res_s1["item_id"]
    assert wf_id is not None

    item_v1 = store.get_knowledge(wf_id)
    assert item_v1 is not None
    assert item_v1.category == KnowledgeCategory.WORKFLOW
    assert item_v1.status == KnowledgeStatus.VERIFIED
    assert item_v1.version == 1
    assert "steps=9, retries=2" in item_v1.content

    recalled_pack = build_context_pack(
        store=store,
        keywords="parquet partitioner blake2b checksum",
    )
    assert any(it["item_id"] == wf_id for it in recalled_pack.items)
    assert "workflow" in recalled_pack.rendered_text.lower()

    res_s2 = evolve_completed_workflow(
        store=store,
        conversation_id="conv-wf-session-2",
        objective="Synthesize telemetry parquet partitioner with blake2b checksum verifier",
        step_count=4,
        error_count=0,
        tests_executed=True,
        final_step_error=False,
        tools_used=["read_file", "edit_file", "run_command"],
        subagents_used=["software-developer", "qa-engineer"],
        edited_code_files=["partitioner/writer.py", "partitioner/checksum.py"],
        extra_skill_roots=[isolated_skills],
    )
    assert res_s2["action"] == "optimized_workflow"
    assert res_s2["optimized"] is True
    assert res_s2["sessions_count"] == 2
    assert res_s2["skill_id"] is not None

    item_v2 = store.get_knowledge(wf_id)
    assert item_v2 is not None
    assert item_v2.status == KnowledgeStatus.ACTIVE
    assert item_v2.version == 2
    assert "steps=4, retries=0" in item_v2.content
    assert "Optimized from 9 steps/2 retries to 4 steps/0 retries" in item_v2.summary

    draft_skill = store.get_skill_spec(res_s2["skill_id"])
    assert draft_skill is not None
    assert draft_skill.status == SkillLifecycleStatus.DRAFT
    assert draft_skill.source_item_id == wf_id
    skill_md_path = Path(draft_skill.skill_path)
    assert skill_md_path.exists()
    md_body = skill_md_path.read_text(encoding="utf-8")
    assert "## 6. Procedure" in md_body
    assert "## 12. Improvement Changelog" in md_body

    proposals = store.list_proposals()
    assert any(p.proposal_id == f"prop-{draft_skill.skill_id}" for p in proposals)


def test_unverified_or_child_turns_skip_workflow_learning_while_conflicts_enrich_playbook(
    tmp_path: Path,
) -> None:
    """Verify unverified or child turns do not create noise and lease conflicts enrich workflow guidance."""
    store = EvolutionStore(root_dir=tmp_path / "wf-guard-store")

    skip_no_tests = evolve_completed_workflow(
        store=store,
        conversation_id="conv-untested",
        objective="Implement distributed raft log compaction engine",
        step_count=6,
        error_count=0,
        tests_executed=False,
        final_step_error=False,
        tools_used=["edit_file"],
        subagents_used=[],
        edited_code_files=["raft/compactor.py"],
    )
    assert skip_no_tests["item_id"] is None

    skip_child = evolve_completed_workflow(
        store=store,
        conversation_id="conv-child",
        objective="Implement distributed raft log compaction engine",
        step_count=6,
        error_count=0,
        tests_executed=True,
        final_step_error=False,
        tools_used=["edit_file", "run_command"],
        subagents_used=[],
        edited_code_files=["raft/compactor.py"],
        is_child_subagent=True,
    )
    assert skip_child["item_id"] is None

    store.acquire_resource_lease(
        resource_path=str(tmp_path / "raft" / "compactor.py"),
        conversation_id="sub-holder",
        parent_conversation_id="conv-parent-wf",
        agent_role="software-developer",
        lease_mode=LeaseMode.WRITE,
    )
    store.acquire_resource_lease(
        resource_path=str(tmp_path / "raft" / "compactor.py"),
        conversation_id="sub-contender",
        parent_conversation_id="conv-parent-wf",
        agent_role="software-developer",
        lease_mode=LeaseMode.WRITE,
    )

    with_conflict = evolve_completed_workflow(
        store=store,
        conversation_id="conv-parent-wf",
        objective="Implement distributed raft log compaction engine",
        step_count=5,
        error_count=1,
        tests_executed=True,
        final_step_error=False,
        tools_used=["invoke_subagent", "run_command"],
        subagents_used=["software-developer"],
        edited_code_files=["raft/compactor.py"],
    )
    assert with_conflict["item_id"] is not None
    saved_wf = store.get_knowledge(with_conflict["item_id"])
    assert saved_wf is not None
    assert "write-lease contention" in saved_wf.content


def test_handle_stop_triggers_workflow_evolution_automatically(tmp_path: Path) -> None:
    """Verify hooks_runner.handle_stop captures a verified multi-step workflow end-to-end."""
    store = EvolutionStore(root_dir=tmp_path / "stop-wf-store")
    transcript = tmp_path / "stop_wf.jsonl"
    steps = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "content": "Build deterministic merkle snapshot verifier module",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "write_file", "args": {"Path": "merkle/verifier.py", "Content": "x = 1\n"}}
            ],
        },
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "write_file", "args": {"Path": "tests/test_merkle.py", "Content": "def test_ok(): pass\n"}}
            ],
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": "pytest -q"}}
            ],
        },
    ]
    transcript.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")

    hooks_runner.handle_stop(
        HookInput(
            conversationId="conv-merkle-stop",
            transcriptPath=str(transcript),
            lastUserInput="Build deterministic merkle snapshot verifier module",
            terminationReason="NO_TOOL_CALL",
        ),
        store,
    )

    matches = store.query_knowledge("merkle snapshot verifier", include_unverified=False)
    assert any(m.category == KnowledgeCategory.WORKFLOW for m in matches)


def test_revoked_and_quarantined_workflows_never_resurrect_and_trivial_turns_skip(
    tmp_path: Path,
) -> None:
    """Verify REVOKED/QUARANTINED workflow items stay retired and <3-step or low-signal turns skip."""
    store = EvolutionStore(root_dir=tmp_path / "retired-wf-store")

    trivial = evolve_completed_workflow(
        store=store,
        conversation_id="conv-triv",
        objective="Implement deterministic bloom filter serializer",
        step_count=2,
        error_count=0,
        tests_executed=True,
        final_step_error=False,
        tools_used=["edit_file", "run_command"],
        subagents_used=[],
        edited_code_files=["bloom/ser.py"],
    )
    assert trivial["action"] == "skipped_trivial_turn"
    assert trivial["item_id"] is None

    low_sig = evolve_completed_workflow(
        store=store,
        conversation_id="conv-low",
        objective="ok",
        step_count=5,
        error_count=0,
        tests_executed=True,
        final_step_error=False,
        tools_used=["edit_file", "run_command"],
        subagents_used=[],
        edited_code_files=["bloom/ser.py"],
    )
    assert low_sig["action"] == "skipped_low_signal_objective"

    s1 = evolve_completed_workflow(
        store=store,
        conversation_id="conv-rev-1",
        objective="Implement deterministic bloom filter serializer",
        step_count=6,
        error_count=1,
        tests_executed=True,
        final_step_error=False,
        tools_used=["edit_file", "run_command"],
        subagents_used=[],
        edited_code_files=["bloom/ser.py"],
    )
    wf_id = s1["item_id"]
    assert wf_id is not None

    store.revoke_knowledge(wf_id, reason="Unsafe obsolete serializer pattern")
    revoked_item = store.get_knowledge(wf_id)
    assert revoked_item is not None
    assert revoked_item.status == KnowledgeStatus.REVOKED

    s2 = evolve_completed_workflow(
        store=store,
        conversation_id="conv-rev-2",
        objective="Implement deterministic bloom filter serializer",
        step_count=4,
        error_count=0,
        tests_executed=True,
        final_step_error=False,
        tools_used=["edit_file", "run_command"],
        subagents_used=[],
        edited_code_files=["bloom/ser.py"],
    )
    assert s2["action"] == "skipped_retired_workflow"
    after_s2 = store.get_knowledge(wf_id)
    assert after_s2 is not None
    assert after_s2.status == KnowledgeStatus.REVOKED

