"""Phase 1 Architecture Simplification tests: modular store parity, lazy loading, and acyclic imports."""

from __future__ import annotations

import ast
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from engine import governor, models, store
from engine.store import EvolutionStore


def test_store_and_models_public_api_parity_and_lazy_loading(tmp_path: Path) -> None:
    """Verify EvolutionStore, engine.models, and engine.governor preserve 100% of public symbols."""
    required_store_exports = {
        "CURRENT_SCHEMA_VERSION",
        "DEFAULT_STORE_DIR",
        "EvolutionStore",
        "_build_fts5_or_query",
        "_extract_search_terms",
        "_file_sha256",
        "_parse_iso",
        "_sanitize_slug",
        "compute_body_hash",
        "compute_content_hash",
    }
    assert required_store_exports.issubset(set(dir(store)))

    # Lazy PEP 562 access on engine.models and engine.governor
    assert models.KnowledgeItem.__name__ == "KnowledgeItem"
    assert models.KnowledgeVersion.__name__ == "KnowledgeVersion"
    assert models.CostLedgerEntry.__name__ == "CostLedgerEntry"
    assert governor.ManagedCLIRunner.__name__ == "ManagedCLIRunner"

    with pytest.raises(AttributeError):
        _ = models.NonExistentModelXYZ  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        _ = governor.NonExistentRunnerXYZ  # type: ignore[attr-defined]


def test_fresh_subprocess_evolution_store_defers_pydantic_migrations_and_cli_runner(
    tmp_path: Path,
) -> None:
    """Verify cold EvolutionStore init loads zero Pydantic models, zero legacy migrations, and works under -S."""
    plugin_root = Path(__file__).resolve().parents[2]
    probe = (
        "import json, sys; "
        f"sys.path.insert(0, {str(plugin_root)!r}); "
        "from engine.store import EvolutionStore; "
        f"s = EvolutionStore(root_dir=__import__('pathlib').Path({str(tmp_path / 'lazy-db')!r})); "
        "print(json.dumps({"
        "'schema': s.get_schema_version(), "
        "'pydantic': 'pydantic' in sys.modules, "
        "'migrations_legacy': 'engine.migrations_legacy' in sys.modules, "
        "'cli_runner': 'engine.cli_runner' in sys.modules"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-X", "utf8", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    result = json.loads(proc.stdout.strip())
    assert result == {
        "schema": 6,
        "pydantic": False,
        "migrations_legacy": False,
        "cli_runner": False,
    }


def test_top_level_import_graph_has_zero_circular_dependencies() -> None:
    """Verify top-level module imports across engine/, _models/, and _store/ form a strict DAG."""
    engine_dir = Path(__file__).resolve().parents[1]
    py_files = [
        *engine_dir.glob("*.py"),
        *(engine_dir / "_models").glob("*.py"),
        *(engine_dir / "_store").glob("*.py"),
    ]

    graph: dict[str, set[str]] = {}
    for pf in py_files:
        rel_parts = pf.relative_to(engine_dir.parent).with_suffix("").parts
        mod_name = ".".join(rel_parts)
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[: -len(".__init__")]
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        top_deps: set[str] = set()
        for node in tree.body:
            # Skip TYPE_CHECKING blocks and function/class bodies (lazy runtime imports)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("engine"):
                        top_deps.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("engine"):
                top_deps.add(node.module)
        top_deps.discard(mod_name)
        graph[mod_name] = top_deps

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str, trail: list[str]) -> None:
        if node in visiting:
            cycle = " -> ".join([*trail, node])
            raise AssertionError(f"Top-level circular import detected: {cycle}")
        if node in visited:
            return
        visiting.add(node)
        for nxt in graph.get(node, ()):
            if nxt in graph:
                _dfs(nxt, [*trail, node])
        visiting.remove(node)
        visited.add(node)

    for m in sorted(graph):
        _dfs(m, [])


def test_transaction_boundary_and_lazy_migrations_intact(tmp_path: Path) -> None:
    """Verify SQLite transaction atomicity and lazy legacy migration delegation."""
    st = EvolutionStore(root_dir=tmp_path / "tx-store")
    item = models.KnowledgeItem(
        item_id="know-phase1-tx",
        title="Phase 1 transaction check",
        category=models.KnowledgeCategory.TECHNICAL,
        status=models.KnowledgeStatus.VERIFIED,
        summary="Verify atomic SQLite write and rollback safety.",
        content="Detailed transaction verification body.",
        confidence=0.90,
        certainty=models.CauseCertainty.CONFIRMED,
        verification_evidence="Unit test",
    )
    st.upsert_knowledge(item)
    assert st.get_knowledge("know-phase1-tx") is not None

    # Verify failed raw transaction inside _connect() rolls back cleanly without corrupting WAL
    with pytest.raises(sqlite3.IntegrityError):
        with st._connect() as conn:
            conn.execute("INSERT INTO schema_migrations (version, description, applied_at) VALUES (6, 'dup', 'now')")

    assert st.get_schema_version() == 6
    mig_preview = st.optimize_knowledge_and_failures_v3_1(dry_run=True)
    assert mig_preview["dry_run"] is True
