"""Internal EvolutionStore domain mixin (_evolution_ledger) for budget and contrastive audit."""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3
from typing import TYPE_CHECKING, Any

from engine.redactor import redact_data

if TYPE_CHECKING:
    from engine.models import (
        ContrastiveEvaluationResult,
        EvolutionBudgetEntry,
        EvolutionBudgetSummary,
    )


class _EvolutionLedgerMixin:
    """Responsibility-scoped EvolutionStore methods for self-evolution budget and contrastive evaluations."""

    def record_evolution_budget(self, entry: EvolutionBudgetEntry) -> EvolutionBudgetEntry:
        """Persist a redacted EvolutionBudgetEntry tracking rollouts, retries, promotions, and scope blocks."""
        from engine.models import EvolutionBudgetEntry

        sanitized = EvolutionBudgetEntry.model_validate(redact_data(entry.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evolution_budget_ledger (
                    budget_id, conversation_id, operation_kind, scope,
                    rollouts, improvement_stages, retries, llm_calls,
                    items_evaluated, items_promoted, items_rejected,
                    items_blocked_by_scope, context_bytes_injected,
                    estimated_cost_usd, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.budget_id,
                    sanitized.conversation_id,
                    sanitized.operation_kind,
                    sanitized.scope,
                    sanitized.rollouts,
                    sanitized.improvement_stages,
                    sanitized.retries,
                    sanitized.llm_calls,
                    sanitized.items_evaluated,
                    sanitized.items_promoted,
                    sanitized.items_rejected,
                    sanitized.items_blocked_by_scope,
                    sanitized.context_bytes_injected,
                    sanitized.estimated_cost_usd,
                    sanitized.notes,
                    sanitized.created_at,
                ),
            )
        return sanitized

    @staticmethod
    def _row_to_budget_entry(row: sqlite3.Row) -> EvolutionBudgetEntry:
        """Convert a SQLite row into a validated EvolutionBudgetEntry."""
        from engine.models import EvolutionBudgetEntry

        return EvolutionBudgetEntry(
            budget_id=str(row["budget_id"]),
            conversation_id=str(row["conversation_id"] or ""),
            operation_kind=str(row["operation_kind"]),
            scope=str(row["scope"] or "global"),
            rollouts=int(row["rollouts"] or 0),
            improvement_stages=int(row["improvement_stages"] or 0),
            retries=int(row["retries"] or 0),
            llm_calls=int(row["llm_calls"] or 0),
            items_evaluated=int(row["items_evaluated"] or 0),
            items_promoted=int(row["items_promoted"] or 0),
            items_rejected=int(row["items_rejected"] or 0),
            items_blocked_by_scope=int(row["items_blocked_by_scope"] or 0),
            context_bytes_injected=int(row["context_bytes_injected"] or 0),
            estimated_cost_usd=row["estimated_cost_usd"],
            notes=str(row["notes"] or ""),
            created_at=str(row["created_at"]),
        )

    def list_evolution_budget_entries(
        self,
        conversation_id: str = "",
        operation_kind: str = "",
        scope: str = "",
        limit: int = 100,
    ) -> list[EvolutionBudgetEntry]:
        """List stored EvolutionBudgetEntry records ordered newest first."""
        capped = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if conversation_id.strip():
            clauses.append("conversation_id = ?")
            params.append(conversation_id.strip())
        if operation_kind.strip():
            clauses.append("operation_kind = ?")
            params.append(operation_kind.strip())
        if scope.strip():
            clauses.append("scope = ?")
            params.append(scope.strip().lower())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(capped)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM evolution_budget_ledger {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_budget_entry(r) for r in rows]

    def get_evolution_budget_summary(
        self,
        conversation_id: str = "",
        scope: str = "",
    ) -> EvolutionBudgetSummary:
        """Aggregate rollout, retry, zero-LLM, promotion, and scope-block budget totals."""
        from engine.models import EvolutionBudgetSummary

        clauses: list[str] = []
        params: list[Any] = []
        if conversation_id.strip():
            clauses.append("conversation_id = ?")
            params.append(conversation_id.strip())
        if scope.strip():
            clauses.append("scope = ?")
            params.append(scope.strip().lower())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM evolution_budget_ledger {where_sql}",
                params,
            ).fetchall()

        if not rows:
            return EvolutionBudgetSummary()

        total_entries = len(rows)
        total_rollouts = 0
        total_stages = 0
        total_retries = 0
        total_llm = 0
        total_eval = 0
        total_prom = 0
        total_rej = 0
        total_blocks = 0
        total_ctx_bytes = 0
        zero_llm_entries = 0
        by_op: dict[str, dict[str, int]] = {}
        by_scope: dict[str, dict[str, int]] = {}

        for r in rows:
            rollouts = int(r["rollouts"] or 0)
            stages = int(r["improvement_stages"] or 0)
            retries = int(r["retries"] or 0)
            llm = int(r["llm_calls"] or 0)
            evaluated = int(r["items_evaluated"] or 0)
            promoted = int(r["items_promoted"] or 0)
            rejected = int(r["items_rejected"] or 0)
            blocked = int(r["items_blocked_by_scope"] or 0)
            ctx_b = int(r["context_bytes_injected"] or 0)

            total_rollouts += rollouts
            total_stages += stages
            total_retries += retries
            total_llm += llm
            total_eval += evaluated
            total_prom += promoted
            total_rej += rejected
            total_blocks += blocked
            total_ctx_bytes += ctx_b
            if llm == 0:
                zero_llm_entries += 1

            op_key = str(r["operation_kind"])
            op_bucket = by_op.setdefault(
                op_key,
                {
                    "entries": 0,
                    "rollouts": 0,
                    "improvement_stages": 0,
                    "retries": 0,
                    "llm_calls": 0,
                    "promoted": 0,
                    "rejected": 0,
                    "scope_blocks": 0,
                },
            )
            op_bucket["entries"] += 1
            op_bucket["rollouts"] += rollouts
            op_bucket["improvement_stages"] += stages
            op_bucket["retries"] += retries
            op_bucket["llm_calls"] += llm
            op_bucket["promoted"] += promoted
            op_bucket["rejected"] += rejected
            op_bucket["scope_blocks"] += blocked

            sc_key = str(r["scope"] or "global")
            sc_bucket = by_scope.setdefault(
                sc_key,
                {"entries": 0, "promoted": 0, "rejected": 0, "scope_blocks": 0},
            )
            sc_bucket["entries"] += 1
            sc_bucket["promoted"] += promoted
            sc_bucket["rejected"] += rejected
            sc_bucket["scope_blocks"] += blocked

        decisions = total_prom + total_rej
        accept_rate = round(total_prom / decisions, 4) if decisions > 0 else None
        zero_ratio = round(zero_llm_entries / total_entries, 4) if total_entries > 0 else None

        return EvolutionBudgetSummary(
            total_entries=total_entries,
            total_rollouts=total_rollouts,
            total_improvement_stages=total_stages,
            total_retries=total_retries,
            total_llm_calls=total_llm,
            total_items_evaluated=total_eval,
            total_items_promoted=total_prom,
            total_items_rejected=total_rej,
            total_scope_blocks=total_blocks,
            total_context_bytes_injected=total_ctx_bytes,
            promotion_acceptance_rate=accept_rate,
            zero_llm_ratio=zero_ratio,
            by_operation=by_op,
            by_scope=by_scope,
        )

    def record_contrastive_evaluation(
        self,
        result: ContrastiveEvaluationResult,
    ) -> ContrastiveEvaluationResult:
        """Persist a redacted ContrastiveEvaluationResult audit record in SQLite."""
        from engine.models import ContrastiveEvaluationResult

        sanitized = ContrastiveEvaluationResult.model_validate(redact_data(result.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO contrastive_evaluations (
                    evaluation_id, target_type, target_id, scope,
                    blind_order_json, blind_mapping_json, winning_slot, winner,
                    promote_challenger, baseline_score, challenger_score,
                    score_delta, min_margin, axis_breakdown_json,
                    why, experience_lesson, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.evaluation_id,
                    sanitized.target_type,
                    sanitized.target_id,
                    sanitized.scope,
                    json.dumps(sanitized.blind_order),
                    json.dumps(sanitized.blind_mapping),
                    sanitized.winning_slot,
                    sanitized.winner,
                    1 if sanitized.promote_challenger else 0,
                    sanitized.baseline_score,
                    sanitized.challenger_score,
                    sanitized.score_delta,
                    sanitized.min_margin,
                    json.dumps(sanitized.axis_breakdown),
                    sanitized.why,
                    sanitized.experience_lesson,
                    sanitized.created_at,
                ),
            )
        return sanitized

    def list_contrastive_evaluations(
        self,
        target_type: str = "",
        target_id: str = "",
        limit: int = 50,
    ) -> list[ContrastiveEvaluationResult]:
        """List stored ContrastiveEvaluationResult records ordered newest first."""
        from engine.models import ContrastiveEvaluationResult

        capped = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if target_type.strip():
            clauses.append("target_type = ?")
            params.append(target_type.strip().lower())
        if target_id.strip():
            clauses.append("target_id = ?")
            params.append(target_id.strip())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(capped)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM contrastive_evaluations {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()

        results: list[ContrastiveEvaluationResult] = []
        for r in rows:
            results.append(
                ContrastiveEvaluationResult(
                    evaluation_id=str(r["evaluation_id"]),
                    target_type=str(r["target_type"]),
                    target_id=str(r["target_id"]),
                    scope=str(r["scope"] or "global"),
                    blind_order=json.loads(r["blind_order_json"] or "[]"),
                    blind_mapping=json.loads(r["blind_mapping_json"] or "{}"),
                    winning_slot=str(r["winning_slot"] or "TIE"),
                    winner=str(r["winner"] or "tie"),
                    promote_challenger=bool(r["promote_challenger"]),
                    baseline_score=float(r["baseline_score"] or 0.0),
                    challenger_score=float(r["challenger_score"] or 0.0),
                    score_delta=float(r["score_delta"] or 0.0),
                    min_margin=float(r["min_margin"] or 0.03),
                    axis_breakdown=json.loads(r["axis_breakdown_json"] or "{}"),
                    why=str(r["why"] or ""),
                    experience_lesson=str(r["experience_lesson"] or ""),
                    created_at=str(r["created_at"]),
                )
            )
        return results
