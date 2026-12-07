"""Tests for capability-aware Agent Intelligence Routing and context selection."""

from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.models import (  # noqa: E402
    CauseCertainty,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    ModelTier,
    TaskComplexity,
)
from engine.routing import (  # noqa: E402
    build_context_pack,
    classify_complexity,
    file_sha256,
    is_knowledge_stale,
    route_agent_task,
)
from engine.store import EvolutionStore  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore for routing tests."""
    return EvolutionStore(root_dir=tmp_path / "store")


def test_classify_complexity_identifies_tier0_local_operations() -> None:
    """Deterministic checks like git diff, pytest, and JSON validation route to Tier 0 local."""
    assert classify_complexity("Run pytest on engine tests and check git status") == TaskComplexity.TIER_0_LOCAL
    assert classify_complexity("Validate config.json schema and list files") == TaskComplexity.TIER_0_LOCAL
    assert classify_complexity("Fix typo in single utility function") == TaskComplexity.TIER_1_SINGLE
    assert classify_complexity("Refactor auth module and database schema across 4 files with QA") == TaskComplexity.TIER_2_COORDINATED
    assert classify_complexity("Design distributed multi-service architecture migration with security audit") == TaskComplexity.TIER_3_ADVANCED


def test_route_agent_task_enforces_capability_floors() -> None:
    """Lightweight models handle reading/classification; complex/architecture tasks refuse downgrade."""
    # Lightweight tasks -> flash / flash_lite
    read_decision = route_agent_task(
        role="researcher",
        task_description="Summarize API docs and read configuration files",
    )
    assert read_decision.recommended_model == ModelTier.FLASH
    assert read_decision.use_subagent is True

    classify_decision = route_agent_task(
        role="researcher",
        task_description="Classify log entries and extract metadata tags",
    )
    assert classify_decision.recommended_model == ModelTier.FLASH_LITE

    # Complex / architecture / security tasks -> STRONG, even if caller requests flash_lite
    arch_decision = route_agent_task(
        role="planner-architect",
        task_description="Design new multi-tenant auth architecture",
        requested_model=ModelTier.FLASH_LITE,
    )
    assert arch_decision.recommended_model == ModelTier.STRONG
    assert "capability" in arch_decision.reason.lower()

    sec_decision = route_agent_task(
        role="security-reviewer",
        task_description="Audit authentication bypass and SQL injection risks",
        requested_model=ModelTier.FLASH,
    )
    assert sec_decision.recommended_model == ModelTier.STRONG

    hard_bug = route_agent_task(
        role="software-developer",
        task_description="Debug race condition and deadlock across async worker pool",
        requested_model=ModelTier.FLASH_LITE,
    )
    assert hard_bug.recommended_model == ModelTier.STRONG


def test_route_agent_task_reuses_active_subagent_session() -> None:
    """When an active subagent session exists for a role, routing recommends send_message reuse."""
    decision = route_agent_task(
        role="researcher",
        task_description="Read second module doc",
        active_sessions={"researcher": "conv-res-123"},
    )
    assert decision.reuse_session_id == "conv-res-123"


def test_context_pack_filters_stale_and_respects_byte_budget(
    store: EvolutionStore, tmp_path: Path
) -> None:
    """Context selection excludes stale/unverified lessons and enforces byte limits."""
    target_file = tmp_path / "module.py"
    target_file.write_text("v1", encoding="utf-8")
    v1_hash = file_sha256(target_file)

    fresh = KnowledgeItem(
        item_id="k-fresh",
        title="Fresh SQLite WAL tip",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.VERIFIED,
        summary="Always set WAL mode with busy timeout.",
        content="Use PRAGMA journal_mode=WAL.",
        tags=["sqlite", "module"],
        file_hashes={str(target_file): v1_hash},
        verification_evidence="Verified in pytest",
        certainty=CauseCertainty.CONFIRMED,
    )
    stale = KnowledgeItem(
        item_id="k-stale",
        title="Stale module note",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.VERIFIED,
        summary="Old behavior of module.py",
        content="Old workaround",
        tags=["module"],
        file_hashes={str(target_file): "0" * 64},
        verification_evidence="Old test",
        certainty=CauseCertainty.CONFIRMED,
    )
    store.upsert_knowledge(fresh)
    store.upsert_knowledge(stale)

    assert is_knowledge_stale(fresh) is False
    assert is_knowledge_stale(stale) is True

    pack = build_context_pack(store=store, keywords="module sqlite", max_bytes=600)
    ids = [item["item_id"] for item in pack.items]
    assert "k-fresh" in ids
    assert "k-stale" not in ids
    assert pack.total_bytes <= 600
    assert len(pack.stale_detected_ids) == 1
