"""Persistent versioned storage facade for Antigravity Evolution (modularized in Phase 1)."""

from __future__ import annotations

from typing import Any

from engine._store._base import _StoreConnectionBase
from engine._store._blueprints_runtime import _BlueprintsRuntimeMixin
from engine._store._evolution_ledger import _EvolutionLedgerMixin
from engine._store._failures_events import _FailuresEventsMixin
from engine._store._helpers import (
    CURRENT_SCHEMA_VERSION,
    DEFAULT_STORE_DIR,
    _CERTAINTY_RANK,
    _GENERIC_META_TERMS,
    _RETIRED_OR_BLOCKED_STATUSES,
    _RETRIEVAL_STOPWORDS,
    _STATUS_RANK,
    _TECH_2CHAR_ALLOWLIST,
    _TRUSTED_CONTEXT_STATUSES,
    _build_fts5_or_query,
    _extract_search_terms,
    _file_sha256,
    _parse_iso,
    _sanitize_slug,
    compute_body_hash,
    compute_content_hash,
    logger,
)
from engine._store._knowledge import _KnowledgeStoreMixin
from engine._store._leases import _ResourceLeasesMixin, normalize_lease_path
from engine._store._proposals_audit import _ProposalsAuditMixin
from engine._store._telemetry_sessions import _TelemetrySessionsMixin


class EvolutionStore(
    _StoreConnectionBase,
    _KnowledgeStoreMixin,
    _FailuresEventsMixin,
    _ProposalsAuditMixin,
    _TelemetrySessionsMixin,
    _EvolutionLedgerMixin,
    _BlueprintsRuntimeMixin,
    _ResourceLeasesMixin,
):
    """SQLite and filesystem backed repository for Antigravity Evolution."""

    def prune_noisy_failures(self) -> dict[str, int]:
        """Remove legacy timestamp-prefixed or ephemeral non-actionable failure rows (lazy-loaded)."""
        from engine import migrations_legacy

        return migrations_legacy.prune_noisy_failures(self)

    def consolidate_for_v24_upgrade(self) -> dict[str, int]:
        """Consolidate pre-v2.4 causal duplicates and boilerplate proposals (lazy-loaded)."""
        from engine import migrations_legacy

        return migrations_legacy.consolidate_for_v24_upgrade(self)

    def migrate_legacy_knowledge_v3(self, dry_run: bool = True) -> dict[str, Any]:
        """Audit and non-destructively migrate pre-v3 knowledge and draft skills (lazy-loaded)."""
        from engine import migrations_legacy

        return migrations_legacy.migrate_legacy_knowledge_v3(self, dry_run=dry_run)

    def optimize_knowledge_and_failures_v3_1(self, dry_run: bool = True) -> dict[str, Any]:
        """Generalize multi-repo OS rules, isolate workspace scopes, and deduplicate failures (lazy-loaded)."""
        from engine import migrations_legacy

        return migrations_legacy.optimize_knowledge_and_failures_v3_1(self, dry_run=dry_run)


__all__ = [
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
    "normalize_lease_path",
]
