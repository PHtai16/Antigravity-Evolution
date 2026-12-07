"""Tests for event-driven batch learning, knowledge capture fix, staleness, and mock replay."""

import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import hooks_runner  # noqa: E402
from engine.models import (  # noqa: E402
    CauseCertainty,
    HookInput,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
)
from engine.store import EvolutionStore  # noqa: E402
from engine.transcript_analyzer import analyze_and_record, batch_learn  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore for learning tests."""
    return EvolutionStore(root_dir=tmp_path / "learn-store")


def test_recovered_errors_with_passing_tests_capture_knowledge_and_tokens(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Fixes bug where intermediate recovered errors blocked all KnowledgeItem capture."""
    transcript = tmp_path / "recovered.jsonl"
    lines = [
        json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Fix parser bug", "created_at": "2026-12-01T10:00:00+00:00"}),
        json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "ERROR", "model": "gemini-4-hydrogen-high", "input_tokens": 1000, "output_tokens": 120, "cache_read_tokens": 500, "content": "KeyError: missing id", "tool_calls": [{"name": "edit_file", "args": {"Path": "src/parser.py"}}]}),
        json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-4-hydrogen-high", "input_tokens": 1100, "output_tokens": 150, "cache_read_tokens": 1200, "content": "Fixed and tested", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "qa-engineer", "Model": "flash"}}, {"name": "run_command", "args": {"CommandLine": "pytest -q"}}], "created_at": "2026-12-01T10:01:00+00:00"}),
    ]
    transcript.write_text("\n".join(lines), encoding="utf-8")

    summary = analyze_and_record(store=store, transcript_path=transcript, conversation_id="conv-rec-1")
    assert summary["recorded"] is True
    assert summary["input_tokens"] == 2100
    assert summary["output_tokens"] == 270
    assert summary["cache_read_tokens"] == 1700
    assert summary["subagent_calls"] == 1

    # Knowledge item MUST be captured when recovery succeeded and tests passed
    items = store.query_knowledge("parser", include_unverified=True)
    assert len(items) == 1
    assert items[0].status == KnowledgeStatus.UNDER_REVIEW

    # Subagent metrics recorded separately in addition to master-orchestrator
    stats = {s["agent_name"]: s for s in store.get_agent_stats()}
    assert "master-orchestrator" in stats
    assert "qa-engineer" in stats
    assert stats["master-orchestrator"]["total_input_tokens"] == 2100


def test_failure_patterns_deduplicate_repeated_signatures(store: EvolutionStore, tmp_path: Path) -> None:
    """Identical failures across multiple transcripts update/increment instead of duplicating rows."""
    for idx in range(3):
        t_path = tmp_path / f"t_{idx}.jsonl"
        t_path.write_text(
            json.dumps({
                "step_index": 0,
                "type": "PLANNER_RESPONSE",
                "status": "ERROR",
                "content": "FileNotFoundError: missing config.yaml",
                "tool_calls": [{"name": "read_file", "args": {"Path": "config.yaml"}}],
            }),
            encoding="utf-8",
        )
        analyze_and_record(store=store, transcript_path=t_path, conversation_id=f"conv-f-{idx}")

    failures = store.query_failures("FileNotFoundError", limit=10)
    assert len(failures) == 1


def test_event_driven_batch_learning_and_stop_hook_no_spam(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Stop hook records local events without AI calls and skips continue loop on doc-only edits."""
    doc_transcript = tmp_path / "doc.jsonl"
    doc_transcript.write_text(
        json.dumps({
            "step_index": 0,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "tool_calls": [{"name": "write_file", "args": {"Path": "README.md"}}],
        }),
        encoding="utf-8",
    )
    out = hooks_runner.handle_stop(
        HookInput(conversationId="c-doc", transcriptPath=str(doc_transcript), terminationReason="NO_TOOL_CALL"),
        store,
    )
    assert out == {}

    # Queue events and batch-process locally
    for i in range(3):
        t_path = tmp_path / f"ev_{i}.jsonl"
        t_path.write_text(
            json.dumps({
                "step_index": 0,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "tool_calls": [
                    {"name": "write_file", "args": {"Path": f"src/mod_{i}.py"}},
                    {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
                ],
            }),
            encoding="utf-8",
        )
        store.enqueue_learning_event(
            conversation_id=f"conv-b-{i}",
            event_type="task_completed",
            payload={"transcript_path": str(t_path), "objective": f"Build mod {i}"},
        )

    batch_report = batch_learn(store=store, min_events=3)
    assert batch_report.processed_events == 3
    assert batch_report.ai_calls_used == 0

    # Running batch_learn again does not reprocess already processed events
    second = batch_learn(store=store, min_events=1)
    assert second.processed_events == 0


def test_duplicate_skill_prevention_and_staleness_deprecation(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Prevents creating duplicate draft skills and flags stale file-bound knowledge."""
    watched = tmp_path / "watched.py"
    watched.write_text("def old(): pass", encoding="utf-8")

    k1 = KnowledgeItem(
        item_id="k-skill-1",
        title="Router Config Check",
        category=KnowledgeCategory.WORKFLOW,
        status=KnowledgeStatus.VERIFIED,
        summary="Validate router ACL syntax offline.",
        content="Run offline ACL parser before commit.",
        file_hashes={str(watched): "deadbeef" * 8},
        verification_evidence="Verified by unit test",
        certainty=CauseCertainty.CONFIRMED,
    )
    store.upsert_knowledge(k1)
    p1 = store.generate_draft_skill("k-skill-1")
    assert p1.exists()

    # Second item with different ID but same content hash should reuse/prevent duplicate skill dir
    k2 = KnowledgeItem(
        item_id="k-skill-2",
        title="Router Config Check Duplicate",
        category=KnowledgeCategory.WORKFLOW,
        status=KnowledgeStatus.VERIFIED,
        summary="Validate router ACL syntax offline.",
        content="Run offline ACL parser before commit.",
        verification_evidence="Verified by unit test",
        certainty=CauseCertainty.CONFIRMED,
    )
    store.upsert_knowledge(k2)
    with pytest.raises(ValueError, match="duplicate"):
        store.generate_draft_skill("k-skill-2")

    # Staleness check marks k-skill-1 DEPRECATED when file hash no longer matches
    stale_ids = store.refresh_staleness()
    assert "k-skill-1" in stale_ids
    updated = store.get_knowledge("k-skill-1")
    assert updated is not None
    assert updated.status == KnowledgeStatus.DEPRECATED
