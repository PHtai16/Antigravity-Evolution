"""Atomic SQLite dynamic file and resource lease mixin for concurrent subagents."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING
import uuid

from engine._models._primitives import LeaseMode, LeaseStatus, utc_now_iso
from engine._store._helpers import _parse_iso

if TYPE_CHECKING:
    from engine.models import LeaseAcquisitionOutcome, ResourceConflict, ResourceLease


def normalize_lease_path(
    raw_path: str,
    workspace_paths: list[str] | None = None,
) -> str:
    """Resolve and normalize a file path into a canonical OS-consistent lease key."""
    cleaned = (raw_path or "").strip().strip("\"'")
    if not cleaned:
        return ""
    candidate = Path(cleaned)
    if not candidate.is_absolute() and workspace_paths:
        for wp in workspace_paths:
            if wp and wp.strip():
                candidate = Path(wp.strip()) / candidate
                break
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = candidate
    normed = os.path.normcase(os.path.normpath(str(resolved)))
    return normed.replace("\\", "/")


class _ResourceLeasesMixin:
    """Atomic SQLite BEGIN IMMEDIATE resource leasing across parallel subagents."""

    def sync_subagents_active_flag(self, conn: sqlite3.Connection | None = None) -> bool:
        """Create or remove `.guard_flags/subagents_active.flag` reflecting active subagents/leases."""
        if conn is not None:
            has_lease = (
                conn.execute(
                    "SELECT 1 FROM resource_leases WHERE status = 'ACTIVE' LIMIT 1"
                ).fetchone()
                is not None
            )
            has_running = (
                conn.execute(
                    "SELECT 1 FROM runtime_tasks WHERE status = 'running' LIMIT 1"
                ).fetchone()
                is not None
            )
        else:
            with closing(self._connect()) as local_conn:
                has_lease = (
                    local_conn.execute(
                        "SELECT 1 FROM resource_leases WHERE status = 'ACTIVE' LIMIT 1"
                    ).fetchone()
                    is not None
                )
                has_running = (
                    local_conn.execute(
                        "SELECT 1 FROM runtime_tasks WHERE status = 'running' LIMIT 1"
                    ).fetchone()
                    is not None
                )

        active = has_lease or has_running
        flags_dir = Path(self.root_dir) / ".guard_flags"
        marker = flags_dir / "subagents_active.flag"
        try:
            if active:
                flags_dir.mkdir(parents=True, exist_ok=True)
                if not marker.exists():
                    marker.write_text("1", encoding="utf-8")
            elif marker.exists():
                marker.unlink(missing_ok=True)
        except OSError:
            pass
        return active

    @staticmethod
    def _row_to_lease(row: sqlite3.Row) -> ResourceLease:
        """Convert a SQLite resource_leases row into a ResourceLease model."""
        from engine.models import ResourceLease

        return ResourceLease(
            lease_id=str(row["lease_id"]),
            resource_path=str(row["resource_path"]),
            conversation_id=str(row["conversation_id"]),
            parent_conversation_id=str(row["parent_conversation_id"] or ""),
            agent_role=str(row["agent_role"] or ""),
            lease_mode=LeaseMode(str(row["lease_mode"] or "WRITE")),
            status=LeaseStatus(str(row["status"] or "ACTIVE")),
            ttl_seconds=int(row["ttl_seconds"] or 900),
            acquired_at=str(row["acquired_at"]),
            released_at=str(row["released_at"]) if row["released_at"] else None,
        )

    @staticmethod
    def _row_to_conflict(row: sqlite3.Row) -> ResourceConflict:
        """Convert a SQLite resource_conflicts row into a ResourceConflict model."""
        from engine.models import ResourceConflict

        return ResourceConflict(
            conflict_id=str(row["conflict_id"]),
            resource_path=str(row["resource_path"]),
            holder_conversation_id=str(row["holder_conversation_id"]),
            requester_conversation_id=str(row["requester_conversation_id"]),
            parent_conversation_id=str(row["parent_conversation_id"] or ""),
            resolution_action=str(row["resolution_action"] or "deny_serialize"),
            created_at=str(row["created_at"]),
        )

    def acquire_resource_lease(
        self,
        resource_path: str,
        conversation_id: str,
        parent_conversation_id: str = "",
        agent_role: str = "",
        lease_mode: LeaseMode = LeaseMode.WRITE,
        ttl_seconds: int = 900,
        workspace_paths: list[str] | None = None,
    ) -> LeaseAcquisitionOutcome:
        """Atomically acquire or refresh a READ/WRITE file lease under BEGIN IMMEDIATE."""
        from engine.models import LeaseAcquisitionOutcome, ResourceConflict, ResourceLease

        norm_path = normalize_lease_path(resource_path, workspace_paths=workspace_paths)
        req_cid = (conversation_id or "default").strip()
        parent_cid = (parent_conversation_id or req_cid).strip()
        safe_ttl = max(1, int(ttl_seconds))
        if not norm_path:
            return LeaseAcquisitionOutcome(granted=True, reason="empty_path_noop")

        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA journal_mode=WAL;")

        outcome: LeaseAcquisitionOutcome
        try:
            conn.execute("BEGIN IMMEDIATE")
            now_dt = datetime.now(timezone.utc)
            now_iso = now_dt.isoformat()

            active_rows = conn.execute(
                "SELECT * FROM resource_leases WHERE resource_path = ? AND status = 'ACTIVE'",
                (norm_path,),
            ).fetchall()

            surviving_rows: list[sqlite3.Row] = []
            for row in active_rows:
                acq_dt = _parse_iso(str(row["acquired_at"])) or now_dt
                row_ttl = max(1, int(row["ttl_seconds"] or 900))
                if acq_dt + timedelta(seconds=row_ttl) <= now_dt:
                    conn.execute(
                        "UPDATE resource_leases SET status = 'EXPIRED', released_at = ? WHERE lease_id = ?",
                        (now_iso, row["lease_id"]),
                    )
                    continue

                holder_cid = str(row["conversation_id"])
                if holder_cid != req_cid:
                    still_running = conn.execute(
                        """
                        SELECT 1 FROM runtime_tasks
                        WHERE conversation_id != ?
                          AND (
                              json_extract(task_json, '$.child_conversation_id') = ?
                              OR json_extract(task_json, '$.instance_id') = ?
                          )
                          AND status = 'running'
                        LIMIT 1
                        """,
                        (holder_cid, holder_cid, holder_cid),
                    ).fetchone()
                    finished_task = conn.execute(
                        """
                        SELECT 1 FROM runtime_tasks
                        WHERE conversation_id != ?
                          AND (
                              json_extract(task_json, '$.child_conversation_id') = ?
                              OR json_extract(task_json, '$.instance_id') = ?
                          )
                          AND status IN ('completed', 'failed', 'canceled')
                        LIMIT 1
                        """,
                        (holder_cid, holder_cid, holder_cid),
                    ).fetchone()
                    if finished_task is not None and still_running is None:
                        conn.execute(
                            "UPDATE resource_leases SET status = 'RELEASED', released_at = ? WHERE lease_id = ?",
                            (now_iso, row["lease_id"]),
                        )
                        continue
                surviving_rows.append(row)

            other_rows = [r for r in surviving_rows if str(r["conversation_id"]) != req_cid]
            own_rows = [r for r in surviving_rows if str(r["conversation_id"]) == req_cid]

            can_grant = False
            if not other_rows:
                can_grant = True
            elif lease_mode == LeaseMode.READ and all(
                str(r["lease_mode"]) == LeaseMode.READ.value for r in other_rows
            ):
                can_grant = True

            if not can_grant:
                blocker = next(
                    (r for r in other_rows if str(r["lease_mode"]) == LeaseMode.WRITE.value),
                    other_rows[0],
                )
                holder_cid = str(blocker["conversation_id"])
                holder_role = str(blocker["agent_role"] or "subagent")
                holder_mode = str(blocker["lease_mode"] or "WRITE")
                conflict_id = f"conf-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO resource_conflicts (
                        conflict_id, resource_path, holder_conversation_id,
                        requester_conversation_id, parent_conversation_id,
                        resolution_action, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conflict_id,
                        norm_path,
                        holder_cid,
                        req_cid,
                        parent_cid,
                        "deny_serialize",
                        now_iso,
                    ),
                )
                conn.execute("COMMIT")
                conflict = ResourceConflict(
                    conflict_id=conflict_id,
                    resource_path=norm_path,
                    holder_conversation_id=holder_cid,
                    requester_conversation_id=req_cid,
                    parent_conversation_id=parent_cid,
                    resolution_action="deny_serialize",
                    created_at=now_iso,
                )
                reason = (
                    f"UsageGovernor dynamic file lease conflict: '{norm_path}' is locked ({holder_mode}) "
                    f"by active conversation '{holder_cid}' (role={holder_role}). "
                    "Edit disjoint files, wait for the holder to finish, or isolate in Workspace='share'."
                )
                outcome = LeaseAcquisitionOutcome(
                    granted=False,
                    conflict=conflict,
                    reason=reason,
                )
            elif own_rows:
                existing = own_rows[0]
                new_mode = (
                    LeaseMode.WRITE.value
                    if (
                        lease_mode == LeaseMode.WRITE
                        or str(existing["lease_mode"]) == LeaseMode.WRITE.value
                    )
                    else LeaseMode.READ.value
                )
                conn.execute(
                    """
                    UPDATE resource_leases
                    SET lease_mode = ?, ttl_seconds = ?, acquired_at = ?, agent_role = ?
                    WHERE lease_id = ?
                    """,
                    (
                        new_mode,
                        safe_ttl,
                        now_iso,
                        agent_role or str(existing["agent_role"] or ""),
                        existing["lease_id"],
                    ),
                )
                conn.execute("COMMIT")
                refreshed = ResourceLease(
                    lease_id=str(existing["lease_id"]),
                    resource_path=norm_path,
                    conversation_id=req_cid,
                    parent_conversation_id=str(existing["parent_conversation_id"] or parent_cid),
                    agent_role=agent_role or str(existing["agent_role"] or ""),
                    lease_mode=LeaseMode(new_mode),
                    status=LeaseStatus.ACTIVE,
                    ttl_seconds=safe_ttl,
                    acquired_at=now_iso,
                    released_at=None,
                )
                outcome = LeaseAcquisitionOutcome(
                    granted=True,
                    lease=refreshed,
                    reason="reentrant_lease_refreshed",
                )
            else:
                lease_id = f"lease-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO resource_leases (
                        lease_id, resource_path, conversation_id, parent_conversation_id,
                        agent_role, lease_mode, status, ttl_seconds, acquired_at, released_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, NULL)
                    """,
                    (
                        lease_id,
                        norm_path,
                        req_cid,
                        parent_cid,
                        agent_role,
                        lease_mode.value,
                        safe_ttl,
                        now_iso,
                    ),
                )
                conn.execute("COMMIT")
                created = ResourceLease(
                    lease_id=lease_id,
                    resource_path=norm_path,
                    conversation_id=req_cid,
                    parent_conversation_id=parent_cid,
                    agent_role=agent_role,
                    lease_mode=lease_mode,
                    status=LeaseStatus.ACTIVE,
                    ttl_seconds=safe_ttl,
                    acquired_at=now_iso,
                    released_at=None,
                )
                outcome = LeaseAcquisitionOutcome(
                    granted=True,
                    lease=created,
                    reason="lease_acquired",
                )

            self.sync_subagents_active_flag(conn=conn)
            return outcome
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def release_session_leases(self, conversation_id: str) -> int:
        """Atomically release all ACTIVE leases held by `conversation_id`."""
        target_cid = (conversation_id or "").strip()
        if not target_cid:
            return 0
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            conn.execute("BEGIN IMMEDIATE")
            now_iso = utc_now_iso()
            cur = conn.execute(
                """
                UPDATE resource_leases
                SET status = 'RELEASED', released_at = ?
                WHERE conversation_id = ? AND status = 'ACTIVE'
                """,
                (now_iso, target_cid),
            )
            released_count = int(cur.rowcount or 0)
            conn.execute("COMMIT")
            self.sync_subagents_active_flag(conn=conn)
            return released_count
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def list_active_leases(self, parent_conversation_id: str = "") -> list[ResourceLease]:
        """List currently ACTIVE resource leases, optionally scoped to a parent session."""
        with closing(self._connect()) as conn:
            if parent_conversation_id.strip():
                rows = conn.execute(
                    """
                    SELECT * FROM resource_leases
                    WHERE status = 'ACTIVE'
                      AND (parent_conversation_id = ? OR conversation_id = ?)
                    ORDER BY acquired_at ASC
                    """,
                    (parent_conversation_id.strip(), parent_conversation_id.strip()),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM resource_leases WHERE status = 'ACTIVE' ORDER BY acquired_at ASC"
                ).fetchall()
        return [self._row_to_lease(r) for r in rows]

    def list_resource_conflicts(
        self,
        parent_conversation_id: str = "",
        limit: int = 50,
    ) -> list[ResourceConflict]:
        """Return recorded resource lease contention audit events."""
        capped = max(1, int(limit))
        with closing(self._connect()) as conn:
            if parent_conversation_id.strip():
                rows = conn.execute(
                    """
                    SELECT * FROM resource_conflicts
                    WHERE parent_conversation_id = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (parent_conversation_id.strip(), capped),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM resource_conflicts ORDER BY created_at DESC LIMIT ?",
                    (capped,),
                ).fetchall()
        return [self._row_to_conflict(r) for r in rows]
