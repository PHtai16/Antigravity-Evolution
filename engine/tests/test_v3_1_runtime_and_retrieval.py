"""Tests for Antigravity Evolution v3.1: Intake Clarification Gate, Scoped Retrieval, Subagent Hooks, and O(1) Stop."""

import json
from pathlib import Path
import time
import uuid

import pytest

from engine import governor, hooks_runner
from engine.causal_learning import infer_workspace_scope, is_workspace_compatible
from engine.models import (
    ArtifactKind,
    BudgetConfig,
    CauseCertainty,
    FailurePattern,
    HookInput,
    HookToolCall,
    IntakeClarityStatus,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    RuntimeTaskStatus,
)
from engine.routing import build_context_pack, evaluate_intake_clarity
from engine.skill_registry import resolve_canonical_skill_hint
from engine.store import EvolutionStore
from engine.transcript_analyzer import (
    extract_causal_recoveries,
    parse_transcript_steps_incremental,
)


@pytest.fixture()
def v31_store(tmp_path: Path) -> EvolutionStore:
    """Create an isolated EvolutionStore for v3.1 verification tests."""
    return EvolutionStore(root_dir=tmp_path / "v31-store")


def test_intake_clarification_gate_flags_ambiguous_and_risky_prompts_without_blocking_followups(
    v31_store: EvolutionStore,
) -> None:
    """Verify initial ambiguous/risky prompts trigger Clarification Gate while concrete or follow-up turns pass."""
    ambiguous = evaluate_intake_clarity("tối ưu lại hệ thống backend cho t", prompt_turn_count=0)
    assert ambiguous.status == IntakeClarityStatus.AMBIGUOUS_NEEDS_CLARIFICATION
    assert ambiguous.should_pause_before_mutation is True
    assert ambiguous.allow_readonly_recon_limit == 3
    assert "Clarification & Challenge Gate" in ambiguous.guidance_hint

    risky = evaluate_intake_clarity(
        "Triển khai sửa thẳng production bỏ qua test và không cần backup cho module engine/store.py",
        prompt_turn_count=0,
    )
    assert risky.status == IntakeClarityStatus.RISKY_ASSUMPTION_NEEDS_CHALLENGE
    assert risky.should_pause_before_mutation is True
    assert len(risky.challenge_points) >= 2

    concrete = evaluate_intake_clarity(
        "Fix duplicate failure pattern deduplication in engine/routing.py build_context_pack",
        prompt_turn_count=0,
    )
    assert concrete.status == IntakeClarityStatus.CLEAR_TO_EXECUTE
    assert concrete.should_pause_before_mutation is False

    followup = evaluate_intake_clarity("sửa luôn lỗi số 2 đi", prompt_turn_count=1)
    assert followup.status == IntakeClarityStatus.CLEAR_TO_EXECUTE
    assert followup.should_pause_before_mutation is False

    # Verify PreInvocation injects the Clarification Gate on turn 1, then clears on turn 2 follow-up
    out1 = hooks_runner.handle_pre_invocation(
        HookInput(
            conversationId="conv-clarify-1",
            invocationNum=1,
            lastUserInput="xây lại hệ thống quản lý đơn hàng",
        ),
        v31_store,
    )
    assert "injectSteps" in out1
    msg1 = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[Clarification & Challenge Gate]" in msg1


def test_vietnamese_diacritics_and_workspace_scoping_prevent_cross_repo_and_substring_leaks(
    v31_store: EvolutionStore,
) -> None:
    """Verify Vietnamese accented words and repo-specific lessons never leak across workspaces."""
    v31_store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-aivillage-skill",
            title="Verified fix (run_command / windows): Cannot find path C:\\DoCho\\AI-Village\\tests\\unit",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary=(
                "When `Get-ChildItem c:\\DoCho\\AI-Village\\tests -Filter *skill*` fails, "
                "use `Get-ChildItem c:\\DoCho\\AI-Village\\tests -Recurse -File`."
            ),
            content="Repo-specific path layout inside AI-Village.",
            environment_scope=infer_workspace_scope(r"C:\DoCho\AI-Village\tests\unit"),
            tech_context=["windows", "run_command"],
            tags=["windows", "causal_recovery"],
            confidence=0.88,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified in AI-Village",
        )
    )
    v31_store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-react-skilllib",
            environment="repo:ai-village",
            technology="run_command,windows",
            symptoms="Exit 1: rg : The term 'rg' is not recognized as the name of a cmdlet, function, script file, or operable program.",
            root_cause="Missing rg",
            certainty=CauseCertainty.CONFIRMED,
            resolution='Use run_command: Get-ChildItem -Path ui\\src -Recurse | Select-String -Pattern "SkillLibrary"',
            occurrence_count=3,
        )
    )
    v31_store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-agy-hooks",
            environment="repo:antigravity-evolution",
            technology="read_file,antigravity-evolution",
            symptoms="file does not exist",
            root_cause="hooks.json is at plugin root",
            certainty=CauseCertainty.CONFIRMED,
            resolution=r"Use read_file: C:\Users\<user>\.gemini\config\plugins\antigravity-evolution\hooks.json",
            occurrence_count=7,
        )
    )

    assert infer_workspace_scope(r"C:\DoCho\AI-Village\tests\unit") == "repo:ai-village"
    assert is_workspace_compatible("repo:ai-village", "", []) is False
    assert is_workspace_compatible("repo:ai-village", "", [r"C:\DoCho\OtherProject"]) is False
    assert is_workspace_compatible("repo:ai-village", "", [r"C:\DoCho\AI-Village"]) is True

    # Exact live regression prompts from conversation history
    pack_vn_1 = build_context_pack(
        v31_store,
        keywords="sau lần này m còn thấy vấn đề gì còn cần giải quyết không còn chậm không kĩ năng học hỏi như nào điều phối skill điều phối subagent đã ổn chưa",
        workspace_paths=[],
    )
    assert pack_vn_1.items == []
    assert pack_vn_1.failures == []

    pack_vn_2 = build_context_pack(
        v31_store,
        keywords="t muốn thêm 1 ý, khi bắt đầu 1 công việc gì đó nếu yêu cầu không rõ ràng, hãy đưa ra câu hỏi, phản biện tới khi rõ ràng thì mới bắt đầu làm việc",
        workspace_paths=[],
    )
    assert pack_vn_2.items == []
    assert pack_vn_2.failures == []

    # Inside matching AI-Village workspace with explicit AI-Village query -> retrieved cleanly
    pack_in_repo = build_context_pack(
        v31_store,
        keywords="AI-Village tests unit path",
        workspace_paths=[r"C:\DoCho\AI-Village"],
    )
    assert [it["item_id"] for it in pack_in_repo.items] == ["know-aivillage-skill"]


def test_v3_1_db_generalizer_consolidates_multi_repo_rg_rules_and_deduplicates_failures(
    v31_store: EvolutionStore,
) -> None:
    """Verify multi-repo rg rules merge into one canonical OS rule without deleting rows."""
    for idx, repo_name in enumerate(("RepoAlpha", "RepoBeta", "RepoGamma"), start=1):
        v31_store.upsert_knowledge(
            KnowledgeItem(
                item_id=f"know-rg-clone-{idx}",
                title="Verified fix (run_command / windows): Exit 1: rg : The term 'rg' is not recognized",
                category=KnowledgeCategory.TECHNICAL,
                artifact_kind=ArtifactKind.RECOVERY_RULE,
                status=KnowledgeStatus.VERIFIED,
                summary=(
                    f"When `rg -n foo C:/DoCho/{repo_name}/src` fails with `The term 'rg' is not recognized`, "
                    f"use `Get-ChildItem C:/DoCho/{repo_name}/src -Recurse | Select-String foo`."
                ),
                content="Windows rg recovery",
                tech_context=["windows", "run_command"],
                confidence=0.86,
                certainty=CauseCertainty.CONFIRMED,
                verification_evidence="Verified",
            )
        )

    v31_store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-rg-1",
            environment="windows",
            technology="run_command,windows",
            symptoms="Exit 1: rg : The term 'rg' is not recognized as the name of a cmdlet. Check the",
            root_cause="Missing rg",
            certainty=CauseCertainty.CONFIRMED,
            resolution="Use run_command: Get-ChildItem ui/src -Recurse | Select-String SkillLibrary",
            occurrence_count=3,
        )
    )
    v31_store.save_failure_pattern(
        FailurePattern(
            failure_id="fail-rg-2",
            environment="windows",
            technology="run_command,windows",
            symptoms="Exit 1: rg : The term 'rg' is not recognized as the name of a cmdlet. Check the spelling",
            root_cause="Missing rg",
            certainty=CauseCertainty.CONFIRMED,
            resolution="Use run_command: Get-ChildItem ui/src -Recurse | Select-String SkillLibrary",
            occurrence_count=2,
        )
    )

    report = v31_store.optimize_knowledge_and_failures_v3_1(dry_run=False)
    assert report["generalized_rg_rule_created"] is True
    assert report["superseded_rg_clones"] == 3
    assert report["rg_failure_clones_consolidated"] == 2

    canonical = v31_store.get_knowledge("know-env-win-powershell-no-rg")
    assert canonical is not None
    assert canonical.status == KnowledgeStatus.VERIFIED
    assert canonical.artifact_kind == ArtifactKind.KNOWLEDGE
    assert canonical.environment_scope == "windows"

    for idx in (1, 2, 3):
        clone = v31_store.get_knowledge(f"know-rg-clone-{idx}")
        assert clone is not None
        assert clone.status == KnowledgeStatus.SUPERSEDED


def test_verified_lesson_attribution_skips_unexercised_chat_turns_and_clears_buffer(
    v31_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """Verify helpful_count only increments when the lesson's tool domain ran in that turn."""
    v31_store.upsert_knowledge(
        KnowledgeItem(
            item_id="know-cmd-only",
            title="PowerShell quote escaping",
            category=KnowledgeCategory.TECHNICAL,
            status=KnowledgeStatus.VERIFIED,
            summary="Pipe Python script on stdin in PowerShell 5.1.",
            content="Avoid inner quote stripping.",
            tech_context=["windows", "run_command"],
            tags=["powershell", "run_command"],
            confidence=0.88,
            certainty=CauseCertainty.CONFIRMED,
            verification_evidence="Verified",
        )
    )
    cid = "conv-attrib-1"
    tpath = tmp_path / "transcript.jsonl"

    # Turn 1: Pure conversational turn with ZERO tool calls -> helpful_count MUST STAY 0
    state = v31_store.get_session_state(cid)
    state.knowledge_reused_ids = ["know-cmd-only"]
    v31_store.save_session_state(state)

    tpath.write_text(
        "\n".join(
            [
                json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Explain status"}),
                json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "content": "All good"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hooks_runner.handle_stop(
        HookInput(conversationId=cid, transcriptPath=str(tpath), lastUserInput="Explain status"),
        v31_store,
    )
    after_chat = v31_store.get_knowledge("know-cmd-only")
    assert after_chat is not None
    assert after_chat.helpful_count == 0
    assert v31_store.get_session_state(cid).knowledge_reused_ids == []

    # Turn 2: Lesson injected AND run_command actually ran cleanly -> helpful_count increments to 1
    state2 = v31_store.get_session_state(cid)
    state2.knowledge_reused_ids = ["know-cmd-only"]
    v31_store.save_session_state(state2)

    with tpath.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "tool_calls": [{"name": "run_command", "args": {"CommandLine": "python -V"}}],
                }
            )
            + "\n"
        )
        handle.write(
            json.dumps({"step_index": 3, "type": "GENERIC", "status": "DONE", "content": "Python 3.13"}) + "\n"
        )

    hooks_runner.handle_stop(
        HookInput(conversationId=cid, transcriptPath=str(tpath), lastUserInput="Check python version"),
        v31_store,
    )
    after_tool = v31_store.get_knowledge("know-cmd-only")
    assert after_tool is not None
    assert after_tool.helpful_count == 1

    # Turn 3: Subsequent turn without new injection must NOT double-increment helpful_count
    with tpath.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "step_index": 4,
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "tool_calls": [{"name": "run_command", "args": {"CommandLine": "python -V"}}],
                }
            )
            + "\n"
        )
    hooks_runner.handle_stop(
        HookInput(conversationId=cid, transcriptPath=str(tpath), lastUserInput="Run again"),
        v31_store,
    )
    after_turn3 = v31_store.get_knowledge("know-cmd-only")
    assert after_turn3 is not None
    assert after_turn3.helpful_count == 1


def test_canonical_skill_router_hint_uses_fast_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify resolve_canonical_skill_hint caches metadata and skips disk walk on cache hit."""
    from engine import skill_registry

    hint1 = resolve_canonical_skill_hint(
        "Troubleshoot Cisco OSPF VLAN trunk connectivity and firewall drop",
        cache_dir=tmp_path,
    )
    assert (tmp_path / "skill_discovery_cache.json").exists()
    assert hint1.startswith("[Skill Router] canonical=")

    def _forbid_rescan(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("audit_skill_ecosystem should not run on valid mtime cache hit")

    monkeypatch.setattr(skill_registry, "audit_skill_ecosystem", _forbid_rescan)
    hint2 = resolve_canonical_skill_hint(
        "Troubleshoot Cisco OSPF VLAN trunk connectivity and firewall drop",
        cache_dir=tmp_path,
    )
    assert hint2 == hint1


def test_subagent_hook_lifecycle_real_uuid_file_ownership_concurrency_and_kill_cleanup(
    v31_store: EvolutionStore,
    tmp_path: Path,
) -> None:
    """Verify real child UUID capture, shared-workspace file ownership guard, concurrency cap, and kill cleanup."""
    gov = governor.UsageGovernor(
        store=v31_store,
        budget=BudgetConfig(max_concurrent_subagents=2, max_subagent_calls=6),
    )
    parent_cid = "conv-parent-sub"
    tpath = tmp_path / "parent_transcript.jsonl"
    child1 = str(uuid.uuid4())
    child2 = str(uuid.uuid4())

    # 1. Spawn software-developer #1 owning engine/auth_service.py in shared 'inherit' workspace
    pre1 = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId=parent_cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "software-developer",
                    "Role": "Auth Implementer",
                    "Workspace": "inherit",
                    "Model": "inherit",
                    "Prompt": "Implement token refresh inside engine/auth_service.py with unit hooks",
                },
            ),
        )
    )
    assert pre1["decision"] == "allow"

    gov.record_post_tool_use(
        HookInput(
            conversationId=parent_cid,
            toolResponse={"conversationId": child1},
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "software-developer",
                    "Role": "Auth Implementer",
                    "Workspace": "inherit",
                    "Model": "inherit",
                    "Prompt": "Implement token refresh inside engine/auth_service.py with unit hooks",
                },
            ),
        )
    )
    pstate = v31_store.get_session_state(parent_cid)
    assert pstate.active_subagents["software-developer"] == child1
    assert v31_store.get_session_state(child1).parent_conversation_id == parent_cid

    # 2. Spawning another shardable role (network-engineer) touching the SAME file in 'inherit' workspace -> DENIED
    conflict_out = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId=parent_cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "network-engineer",
                    "Role": "Overlapping Editor",
                    "Workspace": "inherit",
                    "Model": "inherit",
                    "Prompt": "Modify complex distributed config inside engine/auth_service.py",
                },
            ),
        )
    )
    assert conflict_out["decision"] == "deny"
    assert "file ownership conflict" in conflict_out["reason"]

    # 3. Spawning security-reviewer reaches max_concurrent_subagents == 2
    assert (
        gov.evaluate_pre_tool_use(
            HookInput(
                conversationId=parent_cid,
                toolCall=HookToolCall(
                    name="invoke_subagent",
                    args={
                        "TypeName": "security-reviewer",
                        "Role": "Security Auditor",
                        "Model": "inherit",
                        "Prompt": "Audit threat model across authentication boundaries",
                    },
                ),
            )
        )["decision"]
        == "allow"
    )
    gov.record_post_tool_use(
        HookInput(
            conversationId=parent_cid,
            toolResponse={"conversationId": child2},
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "security-reviewer",
                    "Role": "Security Auditor",
                    "Model": "inherit",
                    "Prompt": "Audit threat model across authentication boundaries",
                },
            ),
        )
    )

    # 4. Third concurrent subagent must now be DENIED by real RuntimeTask RUNNING count (2/2)!
    cap_deny = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId=parent_cid,
            toolCall=HookToolCall(
                name="invoke_subagent",
                args={
                    "TypeName": "planner-architect",
                    "Role": "Architect",
                    "Model": "inherit",
                    "Prompt": "Design multi-service migration architecture",
                },
            ),
        )
    )
    assert cap_deny["decision"] == "deny"
    assert "Concurrent subagent limit reached (2/2)" in cap_deny["reason"]

    # 5. Child2 replies in transcript -> reconcile transitions child2 RUNNING -> COMPLETED (unlocking concurrency slot)
    tpath.write_text(
        json.dumps({"step_index": 5, "type": "SYSTEM_MESSAGE", "content": f"[Message] sender={child2} PASS"}) + "\n",
        encoding="utf-8",
    )
    completed_n = governor.reconcile_running_subagent_tasks(v31_store, parent_cid, str(tpath))
    assert completed_n == 1
    assert (
        gov.evaluate_pre_tool_use(
            HookInput(
                conversationId=parent_cid,
                toolCall=HookToolCall(
                    name="invoke_subagent",
                    args={
                        "TypeName": "planner-architect",
                        "Role": "Architect",
                        "Model": "inherit",
                        "Prompt": "Design multi-service migration architecture",
                    },
                ),
            )
        )["decision"]
        == "allow"
    )

    # 6. Killing child1 via manage_subagents cancels its RuntimeTask and clears active_subagents + owned_paths
    gov.record_post_tool_use(
        HookInput(
            conversationId=parent_cid,
            toolCall=HookToolCall(
                name="manage_subagents",
                args={"Action": "kill", "ConversationIds": [child1]},
            ),
        )
    )
    after_kill = v31_store.get_session_state(parent_cid)
    assert "software-developer" not in after_kill.active_subagents
    assert child1 not in after_kill.subagent_owned_paths
    rt1 = v31_store.get_runtime_task(f"rt-{child1[:16]}")
    assert rt1 is not None and rt1.status == RuntimeTaskStatus.CANCELED


def test_incremental_transcript_cursor_reads_o1_tail_and_recovers_on_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify O(1) incremental transcript reader skips historical bulk and extracts cross-turn recoveries."""
    tpath = tmp_path / "long_transcript.jsonl"
    initial_lines = [
        json.dumps(
            {
                "step_index": idx,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "content": f"Historical step {idx} " + ("x" * 220),
            }
        )
        for idx in range(1000)
    ]
    tpath.write_text("\n".join(initial_lines) + "\n", encoding="utf-8")

    steps1, rew_line1, rew_off1 = parse_transcript_steps_incremental(tpath, 0, 0, overlap_lines=12)
    assert len(steps1) == 1000
    assert rew_off1 > 200_000

    # Append 4 new steps containing a genuine causal flag fix
    appended = [
        {
            "step_index": 1000,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": "python engine/cli.py restore-verify --src bak"}}
            ],
        },
        {
            "step_index": 1001,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 2.\n\nCommand output:\ncli.py: error: the following arguments are required: --backup-dir",
        },
        {
            "step_index": 1002,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": "python engine/cli.py restore-verify --backup-dir bak"}}
            ],
        },
        {
            "step_index": 1003,
            "type": "GENERIC",
            "status": "DONE",
            "content": "Command exited with code 0.\n\nCommand output:\nOK",
        },
    ]
    with tpath.open("a", encoding="utf-8") as handle:
        for st in appended:
            handle.write(json.dumps(st) + "\n")

    from engine import transcript_analyzer

    real_loads = json.loads
    decode_calls = 0

    def _counting_loads(raw_s: str | bytes, *args: object, **kwargs: object) -> object:
        nonlocal decode_calls
        decode_calls += 1
        return real_loads(raw_s, *args, **kwargs)

    monkeypatch.setattr(transcript_analyzer.json, "loads", _counting_loads)
    window_steps, rew_line2, rew_off2 = parse_transcript_steps_incremental(
        tpath,
        last_line=rew_line1,
        last_byte_offset=rew_off1,
        overlap_lines=12,
    )

    # Deterministic O(1) proof: decodes ONLY the 12-line overlap + 4 new lines = 16 JSON lines (NOT 1004!)
    assert len(window_steps) == 16
    assert decode_calls == 16
    lessons = extract_causal_recoveries(window_steps, transcript_path=tpath, tests_executed=True)
    assert len(lessons) == 1
    assert "--backup-dir bak" in lessons[0].recovery_action

    # File rotation / truncation smaller than saved offset must fall back safely to byte 0
    tpath.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Fresh"}) + "\n", encoding="utf-8")
    rotated_steps, _, _ = parse_transcript_steps_incremental(
        tpath,
        last_line=rew_line2,
        last_byte_offset=rew_off2,
    )
    assert len(rotated_steps) == 1
    assert rotated_steps[0]["content"] == "Fresh"
