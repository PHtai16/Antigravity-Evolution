"""Phase 4 tests: atomic SQLite dynamic subagent resource leases and concurrent write protection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from engine import hooks_runner
from engine.governor import UsageGovernor
from engine.guards_core import has_subagents_active_flag, try_pre_tool_use_fast
from engine.models import (
    HookInput,
    HookToolCall,
    LeaseMode,
    LeaseStatus,
    ModelTier,
    RuntimeTaskNode,
    RuntimeTaskStatus,
)
from engine.store import CURRENT_SCHEMA_VERSION, EvolutionStore, normalize_lease_path


def test_single_agent_fast_path_skips_sqlite_until_subagents_active_flag_armed(
    tmp_path: Path,
) -> None:
    """Verify write_file stays on zero-SQLite fast path when no subagents or leases are active."""
    store = EvolutionStore(root_dir=tmp_path / "fast-lease-store")
    assert store.get_schema_version() == CURRENT_SCHEMA_VERSION
    assert CURRENT_SCHEMA_VERSION >= 7
    assert has_subagents_active_flag(store.root_dir) is False

    payload = {
        "conversationId": "conv-solo",
        "toolCall": {
            "name": "write_file",
            "args": {"Path": str(tmp_path / "solo.py"), "Content": "x = 1\n"},
        },
    }
    fast_res = try_pre_tool_use_fast(payload, store.root_dir)
    assert fast_res == {"decision": "allow"}

    lease_out = store.acquire_resource_lease(
        resource_path=str(tmp_path / "shared.py"),
        conversation_id="conv-sub-1",
        parent_conversation_id="conv-main",
        agent_role="software-developer",
        lease_mode=LeaseMode.WRITE,
    )
    assert lease_out.granted is True
    assert has_subagents_active_flag(store.root_dir) is True
    assert try_pre_tool_use_fast(payload, store.root_dir) is None

    released = store.release_session_leases("conv-sub-1")
    assert released == 1
    assert has_subagents_active_flag(store.root_dir) is False
    assert try_pre_tool_use_fast(payload, store.root_dir) == {"decision": "allow"}


def test_pretooluse_blocks_conflicting_sibling_writes_and_allows_disjoint_or_post_stop_writes(
    tmp_path: Path,
) -> None:
    """Verify dynamic WRITE leases block concurrent sibling edits on the same file and release at Stop."""
    store = EvolutionStore(root_dir=tmp_path / "gov-lease-store")
    gov = UsageGovernor(store=store)
    ws_root = tmp_path / "workspace"
    ws_root.mkdir(parents=True)

    for sub_cid in ("conv-sub-a", "conv-sub-b"):
        st = store.get_session_state(sub_cid)
        st.parent_conversation_id = "conv-parent"
        store.save_session_state(st)

    res_a1 = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-sub-a",
            workspacePaths=[str(ws_root)],
            toolCall=HookToolCall(
                name="edit_file",
                args={"Path": "src/service.py", "Target": "a", "Replacement": "b"},
            ),
        )
    )
    assert res_a1["decision"] == "allow"

    res_a2 = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-sub-a",
            workspacePaths=[str(ws_root)],
            toolCall=HookToolCall(
                name="edit_file",
                args={"Path": str(ws_root / "src" / "service.py"), "Target": "b", "Replacement": "c"},
            ),
        )
    )
    assert res_a2["decision"] == "allow"

    res_b_conflict = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-sub-b",
            workspacePaths=[str(ws_root)],
            toolCall=HookToolCall(
                name="write_file",
                args={"Path": "SRC\\SERVICE.PY", "Content": "race\n"},
            ),
        )
    )
    assert res_b_conflict["decision"] == "deny"
    assert "dynamic file lease conflict" in res_b_conflict["reason"]

    conflicts = store.list_resource_conflicts(parent_conversation_id="conv-parent")
    assert len(conflicts) == 1
    assert conflicts[0].holder_conversation_id == "conv-sub-a"
    assert conflicts[0].requester_conversation_id == "conv-sub-b"

    res_b_disjoint = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-sub-b",
            workspacePaths=[str(ws_root)],
            toolCall=HookToolCall(
                name="write_file",
                args={"Path": "src/disjoint_module.py", "Content": "ok = True\n"},
            ),
        )
    )
    assert res_b_disjoint["decision"] == "allow"

    transcript_a = tmp_path / "sub_a_transcript.jsonl"
    transcript_a.write_text(
        json.dumps(
            {
                "type": "CORTEX_STEP_TYPE_RUN_COMMAND",
                "status": "DONE",
                "runCommand": {"commandLine": "pytest -q", "exitCode": 0, "combinedOutput": "ok"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    hooks_runner.handle_stop(
        HookInput(
            conversationId="conv-sub-a",
            transcriptPath=str(transcript_a),
            lastUserInput="Implement src/service.py",
            terminationReason="NO_TOOL_CALL",
            fullyIdle=True,
        ),
        store,
    )

    res_b_after_release = gov.evaluate_pre_tool_use(
        HookInput(
            conversationId="conv-sub-b",
            workspacePaths=[str(ws_root)],
            toolCall=HookToolCall(
                name="edit_file",
                args={"Path": "src/service.py", "Target": "c", "Replacement": "d"},
            ),
        )
    )
    assert res_b_after_release["decision"] == "allow"


def test_ttl_expiration_and_shared_read_leases_prevent_deadlocks(tmp_path: Path) -> None:
    """Verify shared READ leases coexist while expired WRITE leases auto-expire without deadlock."""
    store = EvolutionStore(root_dir=tmp_path / "ttl-lease-store")
    target = str(tmp_path / "module_x.py")

    r1 = store.acquire_resource_lease(target, "reader-1", lease_mode=LeaseMode.READ)
    r2 = store.acquire_resource_lease(target, "reader-2", lease_mode=LeaseMode.READ)
    assert r1.granted is True
    assert r2.granted is True

    w_blocked = store.acquire_resource_lease(target, "writer-1", lease_mode=LeaseMode.WRITE)
    assert w_blocked.granted is False

    store.release_session_leases("reader-1")
    store.release_session_leases("reader-2")

    w_granted = store.acquire_resource_lease(
        target,
        "stale-writer",
        lease_mode=LeaseMode.WRITE,
        ttl_seconds=5,
    )
    assert w_granted.granted is True
    assert w_granted.lease is not None

    past_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    with store._connect() as conn, conn:
        conn.execute(
            "UPDATE resource_leases SET acquired_at = ? WHERE lease_id = ?",
            (past_iso, w_granted.lease.lease_id),
        )

    w_takeover = store.acquire_resource_lease(target, "fresh-writer", lease_mode=LeaseMode.WRITE)
    assert w_takeover.granted is True
    active = store.list_active_leases()
    assert len(active) == 1
    assert active[0].conversation_id == "fresh-writer"
    assert active[0].status == LeaseStatus.ACTIVE


def test_multithreaded_concurrent_begin_immediate_lease_contention(tmp_path: Path) -> None:
    """Prove zero race condition when 6 threads simultaneously request WRITE lease on the same file."""
    store = EvolutionStore(root_dir=tmp_path / "race-lease-store")
    shared_target = normalize_lease_path(str(tmp_path / "contended_core.py"))

    def _try_lock(worker_idx: int) -> bool:
        store_local = EvolutionStore(root_dir=store.root_dir)
        out = store_local.acquire_resource_lease(
            resource_path=shared_target,
            conversation_id=f"worker-thread-{worker_idx}",
            parent_conversation_id="parent-race",
            agent_role="software-developer",
            lease_mode=LeaseMode.WRITE,
        )
        return out.granted

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_try_lock, range(6)))

    assert results.count(True) == 1
    assert results.count(False) == 5

    active = store.list_active_leases(parent_conversation_id="parent-race")
    conflicts = store.list_resource_conflicts(parent_conversation_id="parent-race")
    assert len(active) == 1
    assert len(conflicts) == 5


def test_parent_lease_preserved_read_upgrade_guarded_and_early_stop_releases_leases(
    tmp_path: Path,
) -> None:
    """Verify parent leases survive child completion, READ->WRITE upgrade checks peers, and idle Stop releases."""
    store = EvolutionStore(root_dir=tmp_path / "edge-lease-store")
    parent_file = str(tmp_path / "coordinator_owned.py")

    store.save_runtime_task(
        RuntimeTaskNode(
            task_id="rt-child-done",
            conversation_id="conv-parent",
            title="Completed child worker",
            agent_role="software-developer",
            instance_id="conv-child-done",
            child_conversation_id="conv-child-done",
            model_tier=ModelTier.STRONG,
            status=RuntimeTaskStatus.COMPLETED,
        )
    )
    store.save_runtime_task(
        RuntimeTaskNode(
            task_id="rt-child-pending",
            conversation_id="conv-parent",
            title="Pending downstream QA worker",
            agent_role="qa-engineer",
            instance_id="conv-child-pending",
            child_conversation_id="conv-child-pending",
            model_tier=ModelTier.FLASH,
            status=RuntimeTaskStatus.PENDING,
        )
    )

    p_lock = store.acquire_resource_lease(
        resource_path=parent_file,
        conversation_id="conv-parent",
        parent_conversation_id="conv-parent",
        agent_role="main-coordinator",
        lease_mode=LeaseMode.WRITE,
    )
    assert p_lock.granted is True

    steal_attempt = store.acquire_resource_lease(
        resource_path=parent_file,
        conversation_id="conv-other-sibling",
        parent_conversation_id="conv-parent",
        agent_role="software-developer",
        lease_mode=LeaseMode.WRITE,
    )
    assert steal_attempt.granted is False

    orphan_file = str(tmp_path / "child_orphan.py")
    c_lock = store.acquire_resource_lease(
        resource_path=orphan_file,
        conversation_id="conv-child-done",
        parent_conversation_id="conv-parent",
        agent_role="software-developer",
        lease_mode=LeaseMode.WRITE,
    )
    assert c_lock.granted is True
    parent_reclaim = store.acquire_resource_lease(
        resource_path=orphan_file,
        conversation_id="conv-parent",
        parent_conversation_id="conv-parent",
        agent_role="main-coordinator",
        lease_mode=LeaseMode.WRITE,
    )
    assert parent_reclaim.granted is True

    upgrade_file = str(tmp_path / "upgrade_target.py")
    assert store.acquire_resource_lease(upgrade_file, "reader-a", lease_mode=LeaseMode.READ).granted is True
    assert store.acquire_resource_lease(upgrade_file, "reader-b", lease_mode=LeaseMode.READ).granted is True
    denied_upg = store.acquire_resource_lease(upgrade_file, "reader-a", lease_mode=LeaseMode.WRITE)
    assert denied_upg.granted is False
    store.release_session_leases("reader-b")
    allowed_upg = store.acquire_resource_lease(upgrade_file, "reader-a", lease_mode=LeaseMode.WRITE)
    assert allowed_upg.granted is True
    assert allowed_upg.lease is not None
    assert allowed_upg.lease.lease_mode == LeaseMode.WRITE

    empty_transcript = tmp_path / "empty.jsonl"
    empty_transcript.write_text("", encoding="utf-8")
    hooks_runner.handle_stop(
        HookInput(
            conversationId="reader-a",
            transcriptPath=str(empty_transcript),
            terminationReason="NO_TOOL_CALL",
            fullyIdle=True,
        ),
        store,
    )
    assert [x for x in store.list_active_leases() if x.conversation_id == "reader-a"] == []

