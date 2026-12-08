"""Internal EvolutionStore domain mixin (_telemetry_sessions) with unified telemetry_ledger."""

from __future__ import annotations

from contextlib import closing
import sqlite3
from typing import TYPE_CHECKING, Any

from engine._models._primitives import (
    TelemetryRecordKind,
    UsageSource,
    utc_now_iso,
)
from engine.redactor import redact_data

if TYPE_CHECKING:
    from engine.models import (
        AgentMetricRecord,
        CostLedgerEntry,
        SessionState,
        TelemetryLedgerEntry,
        UsageRecord,
    )


class _TelemetrySessionsMixin:
    """Responsibility-scoped EvolutionStore methods (_telemetry_sessions)."""

    def record_agent_metric(self, metric: AgentMetricRecord) -> AgentMetricRecord:
        """Persist an observed AgentMetricRecord and mirror it into telemetry_ledger."""
        from engine.models import AgentMetricRecord

        sanitized = AgentMetricRecord.model_validate(redact_data(metric.model_dump()))
        tok_src = (
            UsageSource.MEASURED.value
            if (sanitized.input_tokens is not None or sanitized.output_tokens is not None)
            else UsageSource.UNAVAILABLE.value
        )
        test_int = None if sanitized.test_passed is None else (1 if sanitized.test_passed else 0)
        succ_int = 1 if sanitized.succeeded else 0
        qa_int = 1 if sanitized.qa_rejected else 0

        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_metrics (
                    metric_id, agent_name, conversation_id, task_category, model_name,
                    succeeded, test_passed, qa_rejected, retry_count, step_count,
                    duration_seconds, input_tokens, output_tokens, cache_read_tokens,
                    subagent_calls, duplicate_reads, loop_count, knowledge_reused,
                    context_bytes, local_ops, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.metric_id,
                    sanitized.agent_name,
                    sanitized.conversation_id,
                    sanitized.task_category,
                    sanitized.model_name,
                    succ_int,
                    test_int,
                    qa_int,
                    sanitized.retry_count,
                    sanitized.step_count,
                    sanitized.duration_seconds,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.subagent_calls,
                    sanitized.duplicate_reads,
                    sanitized.loop_count,
                    sanitized.knowledge_reused,
                    sanitized.context_bytes,
                    sanitized.local_ops,
                    sanitized.notes,
                    sanitized.created_at,
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO telemetry_ledger (
                    ledger_id, record_kind, legacy_source_table, legacy_source_id,
                    conversation_id, task_id, agent_name, model_name,
                    requested_model, resolved_model, actual_execution_model,
                    provider, skill_name, workflow_phase, task_category, token_source,
                    input_tokens, output_tokens, cached_input_tokens, cache_read_tokens, cache_write_tokens,
                    model_calls, subagent_calls, step_count, retry_count, error_count,
                    duplicate_reads, loop_count, local_ops, knowledge_reused, context_bytes,
                    duration_seconds, succeeded, test_passed, qa_rejected, status,
                    estimated_cost_usd, actual_cost, notes, start_time, end_time, created_at
                ) VALUES (
                    ?, 'AGENT_PERFORMANCE', 'agent_metrics', ?,
                    ?, ?, ?, ?,
                    'UNKNOWN', 'UNKNOWN', ?,
                    'antigravity', '', '', ?, ?,
                    ?, ?, NULL, ?, NULL,
                    0, ?, ?, ?, 0,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    NULL, NULL, ?, '', '', ?
                )
                """,
                (
                    f"am:{sanitized.metric_id}",
                    sanitized.metric_id,
                    sanitized.conversation_id,
                    sanitized.conversation_id,
                    sanitized.agent_name,
                    sanitized.model_name,
                    sanitized.model_name or "UNKNOWN",
                    sanitized.task_category,
                    tok_src,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.subagent_calls,
                    sanitized.step_count,
                    sanitized.retry_count,
                    sanitized.duplicate_reads,
                    sanitized.loop_count,
                    sanitized.local_ops,
                    sanitized.knowledge_reused,
                    sanitized.context_bytes,
                    sanitized.duration_seconds,
                    succ_int,
                    test_int,
                    qa_int,
                    "succeeded" if sanitized.succeeded else "failed",
                    sanitized.notes,
                    sanitized.created_at,
                ),
            )
        return sanitized

    def get_agent_stats(self) -> list[dict[str, Any]]:
        """Aggregate measurable performance statistics per agent role."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    agent_name,
                    COUNT(*) AS runs,
                    SUM(succeeded) AS successes,
                    SUM(qa_rejected) AS qa_rejections,
                    AVG(retry_count) AS avg_retries,
                    AVG(step_count) AS avg_steps,
                    AVG(duration_seconds) AS avg_duration_seconds,
                    SUM(input_tokens) AS total_input_tokens,
                    SUM(output_tokens) AS total_output_tokens,
                    SUM(cache_read_tokens) AS total_cache_read_tokens,
                    SUM(subagent_calls) AS total_subagent_calls,
                    SUM(duplicate_reads) AS total_duplicate_reads,
                    SUM(loop_count) AS total_loops,
                    SUM(knowledge_reused) AS total_knowledge_reused,
                    SUM(local_ops) AS total_local_ops
                FROM agent_metrics
                GROUP BY agent_name
                ORDER BY runs DESC, agent_name ASC
                """
            ).fetchall()
        stats: list[dict[str, Any]] = []
        for r in rows:
            runs = int(r["runs"])
            successes = int(r["successes"] or 0)
            qa_rejections = int(r["qa_rejections"] or 0)
            stats.append(
                {
                    "agent_name": r["agent_name"],
                    "runs": runs,
                    "success_rate": round(successes / runs, 3) if runs else 0.0,
                    "qa_rejection_rate": round(qa_rejections / runs, 3) if runs else 0.0,
                    "avg_retries": round(float(r["avg_retries"] or 0.0), 2),
                    "avg_steps": round(float(r["avg_steps"] or 0.0), 1),
                    "avg_duration_seconds": (
                        round(float(r["avg_duration_seconds"]), 2)
                        if r["avg_duration_seconds"] is not None
                        else None
                    ),
                    "total_input_tokens": r["total_input_tokens"],
                    "total_output_tokens": r["total_output_tokens"],
                    "total_cache_read_tokens": r["total_cache_read_tokens"],
                    "total_subagent_calls": int(r["total_subagent_calls"] or 0),
                    "total_duplicate_reads": int(r["total_duplicate_reads"] or 0),
                    "total_loops": int(r["total_loops"] or 0),
                    "total_knowledge_reused": int(r["total_knowledge_reused"] or 0),
                    "total_local_ops": int(r["total_local_ops"] or 0),
                }
            )
        return stats

    def record_usage(self, record: UsageRecord) -> UsageRecord:
        """Persist a redacted UsageRecord and mirror it into telemetry_ledger."""
        from engine.models import UsageRecord

        sanitized = UsageRecord.model_validate(redact_data(record.model_dump()))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO usage_records (
                    record_id, provider, model, agent_name, task_id, session_id,
                    start_time, end_time, input_tokens, output_tokens,
                    cached_input_tokens, cache_read_tokens, token_source,
                    requested_model, resolved_model, actual_execution_model,
                    estimated_cost, actual_cost, retry_count, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.record_id,
                    sanitized.provider,
                    sanitized.model,
                    sanitized.agent_name,
                    sanitized.task_id,
                    sanitized.session_id,
                    sanitized.start_time,
                    sanitized.end_time,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cached_input_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.token_source.value,
                    sanitized.requested_model,
                    sanitized.resolved_model,
                    sanitized.actual_execution_model,
                    sanitized.estimated_cost,
                    sanitized.actual_cost,
                    sanitized.retry_count,
                    sanitized.status,
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO telemetry_ledger (
                    ledger_id, record_kind, legacy_source_table, legacy_source_id,
                    conversation_id, task_id, agent_name, model_name,
                    requested_model, resolved_model, actual_execution_model,
                    provider, skill_name, workflow_phase, task_category, token_source,
                    input_tokens, output_tokens, cached_input_tokens, cache_read_tokens, cache_write_tokens,
                    model_calls, subagent_calls, step_count, retry_count, error_count,
                    duplicate_reads, loop_count, local_ops, knowledge_reused, context_bytes,
                    duration_seconds, succeeded, test_passed, qa_rejected, status,
                    estimated_cost_usd, actual_cost, notes, start_time, end_time, created_at
                ) VALUES (
                    ?, 'RESOURCE_CONSUMPTION', 'usage_records', ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, '', '', '', ?,
                    ?, ?, ?, ?, NULL,
                    0, 0, 0, ?, 0,
                    0, 0, 0, 0, 0,
                    NULL, NULL, NULL, 0, ?,
                    ?, ?, '', ?, ?, ?
                )
                """,
                (
                    f"ur:{sanitized.record_id}",
                    sanitized.record_id,
                    sanitized.session_id,
                    sanitized.task_id,
                    sanitized.agent_name,
                    sanitized.model,
                    sanitized.requested_model,
                    sanitized.resolved_model,
                    sanitized.actual_execution_model,
                    sanitized.provider,
                    sanitized.token_source.value,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cached_input_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.retry_count,
                    sanitized.status,
                    sanitized.estimated_cost,
                    sanitized.actual_cost,
                    sanitized.start_time,
                    sanitized.end_time,
                    sanitized.end_time,
                ),
            )
        return sanitized

    def list_usage(self) -> list[UsageRecord]:
        """Return stored UsageRecord entries ordered newest first."""
        from engine.models import UsageRecord

        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM usage_records ORDER BY end_time DESC"
            ).fetchall()
        results: list[UsageRecord] = []
        for r in rows:
            keys = set(r.keys())
            results.append(
                UsageRecord(
                    record_id=r["record_id"],
                    provider=r["provider"],
                    model=r["model"],
                    agent_name=r["agent_name"],
                    task_id=r["task_id"],
                    session_id=r["session_id"],
                    start_time=r["start_time"],
                    end_time=r["end_time"],
                    input_tokens=r["input_tokens"],
                    output_tokens=r["output_tokens"],
                    cached_input_tokens=r["cached_input_tokens"],
                    cache_read_tokens=r["cache_read_tokens"],
                    token_source=UsageSource(r["token_source"]),
                    requested_model=r["requested_model"] if "requested_model" in keys else "UNKNOWN",
                    resolved_model=r["resolved_model"] if "resolved_model" in keys else "UNKNOWN",
                    actual_execution_model=r["actual_execution_model"] if "actual_execution_model" in keys else "UNKNOWN",
                    estimated_cost=r["estimated_cost"],
                    actual_cost=r["actual_cost"],
                    retry_count=int(r["retry_count"] or 0),
                    status=r["status"],
                )
            )
        return results

    def get_session_state(self, conversation_id: str) -> SessionState:
        """Load or initialize persistent guard state for a conversation."""
        from engine.models import SessionState

        cid = conversation_id or "default"
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT state_json FROM session_states WHERE conversation_id = ?",
                (cid,),
            ).fetchone()
        if row is None:
            return SessionState(conversation_id=cid)
        try:
            return SessionState.model_validate_json(row["state_json"])
        except ValueError:
            return SessionState(conversation_id=cid)

    def save_session_state(self, state: SessionState) -> SessionState:
        """Persist updated SessionState safely and synchronize fast guard flags."""
        from engine.guards_core import sync_guard_flags

        state.updated_at = utc_now_iso()
        payload = state.model_dump_json()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO session_states (conversation_id, state_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (state.conversation_id, payload, state.updated_at),
            )
        sync_guard_flags(self.root_dir, state.model_dump())
        return state

    def record_cost_entry(self, entry: CostLedgerEntry) -> CostLedgerEntry:
        """Idempotently record a redacted CostLedgerEntry and mirror it into telemetry_ledger."""
        from engine.models import CostLedgerEntry

        sanitized = CostLedgerEntry.model_validate(redact_data(entry.model_dump()))
        succ_int = 1 if sanitized.succeeded else 0
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cost_ledger (
                    entry_id, conversation_id, task_id, agent_name, model,
                    requested_model, resolved_model, actual_execution_model,
                    skill_name, workflow_phase, input_tokens, output_tokens,
                    cache_read_tokens, cache_write_tokens, token_source, model_calls,
                    subagent_calls, duration_seconds, retry_count, error_count,
                    succeeded, estimated_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized.entry_id,
                    sanitized.conversation_id,
                    sanitized.task_id,
                    sanitized.agent_name,
                    sanitized.model,
                    sanitized.requested_model,
                    sanitized.resolved_model,
                    sanitized.actual_execution_model,
                    sanitized.skill_name,
                    sanitized.workflow_phase,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.cache_write_tokens,
                    sanitized.token_source.value,
                    sanitized.model_calls,
                    sanitized.subagent_calls,
                    sanitized.duration_seconds,
                    sanitized.retry_count,
                    sanitized.error_count,
                    succ_int,
                    sanitized.estimated_cost_usd,
                    sanitized.created_at,
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO telemetry_ledger (
                    ledger_id, record_kind, legacy_source_table, legacy_source_id,
                    conversation_id, task_id, agent_name, model_name,
                    requested_model, resolved_model, actual_execution_model,
                    provider, skill_name, workflow_phase, task_category, token_source,
                    input_tokens, output_tokens, cached_input_tokens, cache_read_tokens, cache_write_tokens,
                    model_calls, subagent_calls, step_count, retry_count, error_count,
                    duplicate_reads, loop_count, local_ops, knowledge_reused, context_bytes,
                    duration_seconds, succeeded, test_passed, qa_rejected, status,
                    estimated_cost_usd, actual_cost, notes, start_time, end_time, created_at
                ) VALUES (
                    ?, 'PHASE_COST_ATTRIBUTION', 'cost_ledger', ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    'antigravity', ?, ?, '', ?,
                    ?, ?, NULL, ?, ?,
                    ?, ?, 0, ?, ?,
                    0, 0, 0, 0, 0,
                    ?, ?, NULL, 0, ?,
                    ?, NULL, '', '', '', ?
                )
                """,
                (
                    f"cl:{sanitized.entry_id}",
                    sanitized.entry_id,
                    sanitized.conversation_id,
                    sanitized.task_id,
                    sanitized.agent_name,
                    sanitized.model,
                    sanitized.requested_model,
                    sanitized.resolved_model,
                    sanitized.actual_execution_model,
                    sanitized.skill_name,
                    sanitized.workflow_phase,
                    sanitized.token_source.value,
                    sanitized.input_tokens,
                    sanitized.output_tokens,
                    sanitized.cache_read_tokens,
                    sanitized.cache_write_tokens,
                    sanitized.model_calls,
                    sanitized.subagent_calls,
                    sanitized.retry_count,
                    sanitized.error_count,
                    sanitized.duration_seconds,
                    succ_int,
                    "succeeded" if sanitized.succeeded else "failed",
                    sanitized.estimated_cost_usd,
                    sanitized.created_at,
                ),
            )
        return sanitized

    def list_cost_entries(self, conversation_id: str = "") -> list[CostLedgerEntry]:
        """List CostLedgerEntry records ordered newest first."""
        from engine.models import CostLedgerEntry

        with closing(self._connect()) as conn:
            if conversation_id:
                rows = conn.execute(
                    "SELECT * FROM cost_ledger WHERE conversation_id = ? ORDER BY created_at DESC",
                    (conversation_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM cost_ledger ORDER BY created_at DESC"
                ).fetchall()
        results: list[CostLedgerEntry] = []
        for r in rows:
            keys = set(r.keys())
            results.append(
                CostLedgerEntry(
                    entry_id=r["entry_id"],
                    conversation_id=r["conversation_id"],
                    task_id=r["task_id"],
                    agent_name=r["agent_name"],
                    model=r["model"],
                    requested_model=r["requested_model"] if "requested_model" in keys else "UNKNOWN",
                    resolved_model=r["resolved_model"] if "resolved_model" in keys else "UNKNOWN",
                    actual_execution_model=r["actual_execution_model"] if "actual_execution_model" in keys else "UNKNOWN",
                    skill_name=r["skill_name"],
                    workflow_phase=r["workflow_phase"],
                    input_tokens=r["input_tokens"],
                    output_tokens=r["output_tokens"],
                    cache_read_tokens=r["cache_read_tokens"],
                    cache_write_tokens=r["cache_write_tokens"],
                    token_source=UsageSource(r["token_source"]),
                    model_calls=int(r["model_calls"] or 0),
                    subagent_calls=int(r["subagent_calls"] or 0),
                    duration_seconds=r["duration_seconds"],
                    retry_count=int(r["retry_count"] or 0),
                    error_count=int(r["error_count"] or 0),
                    succeeded=bool(r["succeeded"]),
                    estimated_cost_usd=r["estimated_cost_usd"],
                    created_at=r["created_at"],
                )
            )
        return results

    def sync_telemetry_ledger(self) -> dict[str, int]:
        """Run idempotent non-destructive backfill from all 3 legacy tables into telemetry_ledger."""
        with closing(self._connect()) as conn, conn:
            return self._backfill_telemetry_ledger_on_conn(conn)

    @staticmethod
    def _row_to_telemetry_ledger(row: sqlite3.Row) -> TelemetryLedgerEntry:
        """Convert a SQLite telemetry_ledger row into a validated TelemetryLedgerEntry."""
        from engine.models import TelemetryLedgerEntry

        return TelemetryLedgerEntry(
            ledger_id=str(row["ledger_id"]),
            record_kind=TelemetryRecordKind(str(row["record_kind"])),
            legacy_source_table=str(row["legacy_source_table"]),
            legacy_source_id=str(row["legacy_source_id"]),
            conversation_id=str(row["conversation_id"]),
            task_id=str(row["task_id"] or ""),
            agent_name=str(row["agent_name"]),
            model_name=str(row["model_name"] or ""),
            requested_model=str(row["requested_model"] or "UNKNOWN"),
            resolved_model=str(row["resolved_model"] or "UNKNOWN"),
            actual_execution_model=str(row["actual_execution_model"] or "UNKNOWN"),
            provider=str(row["provider"] or "antigravity"),
            skill_name=str(row["skill_name"] or ""),
            workflow_phase=str(row["workflow_phase"] or ""),
            task_category=str(row["task_category"] or ""),
            token_source=UsageSource(str(row["token_source"] or "unavailable")),
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cached_input_tokens=row["cached_input_tokens"],
            cache_read_tokens=row["cache_read_tokens"],
            cache_write_tokens=row["cache_write_tokens"],
            model_calls=int(row["model_calls"] or 0),
            subagent_calls=int(row["subagent_calls"] or 0),
            step_count=int(row["step_count"] or 0),
            retry_count=int(row["retry_count"] or 0),
            error_count=int(row["error_count"] or 0),
            duplicate_reads=int(row["duplicate_reads"] or 0),
            loop_count=int(row["loop_count"] or 0),
            local_ops=int(row["local_ops"] or 0),
            knowledge_reused=int(row["knowledge_reused"] or 0),
            context_bytes=int(row["context_bytes"] or 0),
            duration_seconds=row["duration_seconds"],
            succeeded=None if row["succeeded"] is None else bool(row["succeeded"]),
            test_passed=None if row["test_passed"] is None else bool(row["test_passed"]),
            qa_rejected=bool(row["qa_rejected"]),
            status=str(row["status"] or ""),
            estimated_cost_usd=row["estimated_cost_usd"],
            actual_cost=row["actual_cost"],
            notes=str(row["notes"] or ""),
            start_time=str(row["start_time"] or ""),
            end_time=str(row["end_time"] or ""),
            created_at=str(row["created_at"]),
        )

    def list_telemetry_ledger(
        self,
        record_kind: TelemetryRecordKind | None = None,
        conversation_id: str = "",
        limit: int = 200,
    ) -> list[TelemetryLedgerEntry]:
        """Query unified telemetry_ledger entries filtered optionally by kind and conversation."""
        capped = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []
        if record_kind is not None:
            clauses.append("record_kind = ?")
            params.append(record_kind.value)
        if conversation_id.strip():
            clauses.append("conversation_id = ?")
            params.append(conversation_id.strip())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(capped)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM telemetry_ledger {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_telemetry_ledger(r) for r in rows]

    def reconcile_telemetry_ledger(self) -> dict[str, Any]:
        """Verify 100% row-count and token-sum parity between legacy tables and telemetry_ledger."""
        with closing(self._connect()) as conn:
            def _stats(sql: str, args: tuple[Any, ...] = ()) -> dict[str, int]:
                row = conn.execute(sql, args).fetchone()
                return {
                    "rows": int(row[0] or 0),
                    "input_tokens": int(row[1] or 0),
                    "output_tokens": int(row[2] or 0),
                    "cache_read_tokens": int(row[3] or 0),
                }

            legacy_am = _stats(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cache_read_tokens), 0) FROM agent_metrics"
            )
            legacy_ur = _stats(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cache_read_tokens), 0) FROM usage_records"
            )
            legacy_cl = _stats(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cache_read_tokens), 0) FROM cost_ledger"
            )

            ledger_am = _stats(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cache_read_tokens), 0) FROM telemetry_ledger WHERE record_kind = 'AGENT_PERFORMANCE'"
            )
            ledger_ur = _stats(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cache_read_tokens), 0) FROM telemetry_ledger WHERE record_kind = 'RESOURCE_CONSUMPTION'"
            )
            ledger_cl = _stats(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cache_read_tokens), 0) FROM telemetry_ledger WHERE record_kind = 'PHASE_COST_ATTRIBUTION'"
            )
            total_ledger = int(
                conn.execute("SELECT COUNT(*) FROM telemetry_ledger").fetchone()[0] or 0
            )

        reconciled = (
            legacy_am == ledger_am
            and legacy_ur == ledger_ur
            and legacy_cl == ledger_cl
            and total_ledger == (legacy_am["rows"] + legacy_ur["rows"] + legacy_cl["rows"])
        )
        return {
            "reconciled": reconciled,
            "total_ledger_rows": total_ledger,
            "agent_performance": {"legacy": legacy_am, "ledger": ledger_am},
            "resource_consumption": {"legacy": legacy_ur, "ledger": ledger_ur},
            "phase_cost_attribution": {"legacy": legacy_cl, "ledger": ledger_cl},
        }
