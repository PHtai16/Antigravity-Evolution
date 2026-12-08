"""Stdio MCP App server exposing the Antigravity Evolution Side Pane dashboard."""

import argparse
from contextlib import closing
import json
import logging
from pathlib import Path
import sys
from typing import Any

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine.causal_learning import sanitize_instruction_text  # noqa: E402
from engine.models import KnowledgeStatus  # noqa: E402
from engine.redactor import redact_data  # noqa: E402
from engine.store import EvolutionStore  # noqa: E402

logger = logging.getLogger(__name__)

DASHBOARD_URI = "ui://evolution/dashboard.html"
DASHBOARD_MIME = "text/html;profile=mcp-app"
_UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "dashboard.html"


class EvolutionMCPServer:
    """Lightweight JSON-RPC 2.0 MCP App server for Antigravity Side Pane & Global views."""

    def __init__(
        self,
        store: EvolutionStore,
        html_path: Path | None = None,
    ) -> None:
        """Initialize EvolutionMCPServer with a target EvolutionStore and UI HTML path.

        Args:
            store: Persistent EvolutionStore instance.
            html_path: Optional override path to the self-contained dashboard HTML file.
        """
        self.store = store
        self.html_path = html_path if html_path is not None else _UI_HTML_PATH

    def build_dashboard_snapshot(
        self,
        query: str = "",
        limit: int = 25,
    ) -> dict[str, Any]:
        """Collect redacted store statistics, FTS5 lessons, draft skills, and proposals.

        Args:
            query: Optional FTS5 search keywords.
            limit: Maximum number of knowledge items to include.

        Returns:
            Redacted dictionary suitable for MCP App structuredContent rendering.
        """
        capped_limit = max(1, min(int(limit or 25), 100))
        items = self.store.query_knowledge(
            keywords=query.strip(),
            include_unverified=False,
            limit=capped_limit,
            increment_usage=False,
        )
        skills = self.store.list_skill_specs()
        proposals = self.store.list_proposals()
        agent_stats = self.store.get_agent_stats()

        with closing(self.store._connect()) as conn:
            verified_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM knowledge_items WHERE status IN ('VERIFIED', 'ACTIVE')"
                ).fetchone()[0]
            )
            active_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM knowledge_items WHERE status = 'ACTIVE'"
                ).fetchone()[0]
            )
            quarantined_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM knowledge_items WHERE status = 'QUARANTINED'"
                ).fetchone()[0]
            )
            total_reuses = int(
                conn.execute(
                    "SELECT COALESCE(SUM(usage_count), 0) FROM knowledge_items"
                ).fetchone()[0]
            )
            fp_count = int(
                conn.execute("SELECT COUNT(*) FROM failure_patterns").fetchone()[0]
            )
            sessions_tracked = int(
                conn.execute("SELECT COUNT(*) FROM session_states").fetchone()[0]
            )

        def _scrub_ui(val: Any) -> Any:
            match val:
                case str():
                    return sanitize_instruction_text(val)
                case list():
                    return [_scrub_ui(v) for v in val]
                case dict():
                    return {
                        str(k): _scrub_ui(v)
                        for k, v in val.items()
                        if str(k) not in {"source_session_id", "file_hashes"}
                    }
                case _:
                    return val

        proposal_dicts: list[dict[str, Any]] = []
        for pr in proposals[:30]:
            p_dump = pr.model_dump()
            notes = {a.reason for a in self.store.list_approval_audits(pr.proposal_id) if a.reason}
            p_dump["content_hash"] = self.store._proposal_content_hash(pr, audit_notes=notes)
            proposal_dicts.append(p_dump)

        snapshot: dict[str, Any] = {
            "stats": {
                "schema_version": self.store.get_schema_version(),
                "verified_count": verified_count,
                "active_count": active_count,
                "quarantined_count": quarantined_count,
                "total_reuses": total_reuses,
                "failure_patterns_count": fp_count,
                "sessions_tracked": sessions_tracked,
            },
            "query": sanitize_instruction_text(query.strip()),
            "knowledge": [it.model_dump() for it in items],
            "skills": [sk.model_dump() for sk in skills],
            "proposals": proposal_dicts,
            "agent_stats": agent_stats,
        }
        return _scrub_ui(redact_data(snapshot))

    def _list_tools(self) -> list[dict[str, Any]]:
        """Return MCP tool definitions keeping mutation tools app-only (`0` model bloat)."""
        app_only_meta: dict[str, Any] = {"ui": {"visibility": ["app"]}}
        return [
            {
                "name": "evolution_open_dashboard",
                "title": "Evolution",
                "description": (
                    "Open the Antigravity Evolution Side Pane dashboard to inspect FTS5 verified "
                    "lessons, review auto-crystallized skill drafts, and monitor session health."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Optional FTS5 search query to filter verified lessons.",
                        }
                    },
                    "additionalProperties": False,
                },
                "_meta": {
                    "ui": {"resourceUri": DASHBOARD_URI},
                    "com.google.antigravity/ui": {
                        "entrypoints": [
                            {"type": "aux_pane", "title": "Evolution"},
                            {"type": "global", "title": "Evolution"},
                        ]
                    },
                },
            },
            {
                "name": "evolution_app_query",
                "title": "Query Evolution Store",
                "description": "App-only FTS5 search and dashboard refresh.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "additionalProperties": False,
                },
                "_meta": app_only_meta,
            },
            {
                "name": "evolution_app_retire_item",
                "title": "Retire Knowledge Item",
                "description": "App-only tool to deprecate a noisy or outdated lesson.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["item_id"],
                    "additionalProperties": False,
                },
                "_meta": app_only_meta,
            },
            {
                "name": "evolution_app_decide_proposal",
                "title": "Approve or Reject Proposal",
                "description": "App-only tool to record user approval or rejection on a proposal.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "proposal_id": {"type": "string"},
                        "decision": {"type": "string", "enum": ["approved", "rejected"]},
                        "expected_content_hash": {"type": "string"},
                    },
                    "required": ["proposal_id", "decision"],
                    "additionalProperties": False,
                },
                "_meta": app_only_meta,
            },
        ]

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch an MCP tool call and return content + structuredContent."""
        match name:
            case "evolution_open_dashboard" | "evolution_app_query":
                raw_q = arguments.get("query", "")
                if raw_q is not None and not isinstance(raw_q, str):
                    raise ValueError("query must be a string.")
                q = str(raw_q or "")
                raw_lim = arguments.get("limit", 25)
                if not isinstance(raw_lim, (int, float, str, type(None))) or isinstance(raw_lim, bool):
                    raise ValueError("limit must be an integer.")
                lim = int(raw_lim or 25)
                snap = self.build_dashboard_snapshot(query=q, limit=lim)
                stats = snap["stats"]
                summary = (
                    f"Evolution Dashboard ready: {stats['verified_count']} verified lessons, "
                    f"{len(snap['skills'])} skill drafts, {stats['total_reuses']} total reuses."
                )
                return {
                    "content": [{"type": "text", "text": summary}],
                    "structuredContent": snap,
                    "isError": False,
                }
            case "evolution_app_retire_item":
                item_id = str(arguments.get("item_id", "") or "").strip()
                reason = str(
                    arguments.get("reason", "") or "Deprecated via Evolution Side Pane"
                ).strip()
                if not item_id:
                    raise ValueError("item_id is required.")
                self.store.invalidate_knowledge(
                    item_id=item_id,
                    reason=reason,
                    target_status=KnowledgeStatus.DEPRECATED,
                )
                snap = self.build_dashboard_snapshot()
                return {
                    "content": [{"type": "text", "text": f"Deprecated lesson {item_id}."}],
                    "structuredContent": snap,
                    "isError": False,
                }
            case "evolution_app_decide_proposal":
                prop_id = str(arguments.get("proposal_id", "") or "").strip()
                decision = str(arguments.get("decision", "") or "").strip().lower()
                exp_hash = str(arguments.get("expected_content_hash", "") or "").strip()
                if not prop_id:
                    raise ValueError("proposal_id is required.")
                if decision not in {"approved", "rejected"}:
                    raise ValueError("decision must be 'approved' or 'rejected'.")
                if decision == "approved" and not exp_hash:
                    raise ValueError(
                        "expected_content_hash is required to approve a proposal (TOCTOU integrity check)."
                    )
                self.store.update_proposal_status(
                    prop_id,
                    new_status=decision,
                    note=f"Decided via Evolution Side Pane ({decision})",
                    actor="human",
                    expected_content_hash=exp_hash,
                )
                snap = self.build_dashboard_snapshot()
                return {
                    "content": [
                        {"type": "text", "text": f"Proposal {prop_id} marked {decision}."}
                    ],
                    "structuredContent": snap,
                    "isError": False,
                }
            case _:
                raise KeyError(f"Unknown tool: {name}")

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification.

        Args:
            message: Parsed JSON-RPC 2.0 dictionary.

        Returns:
            JSON-RPC 2.0 response dict for requests, or None for notifications.
        """
        method = str(message.get("method", ""))
        req_id = message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        if req_id is None:
            return None

        try:
            match method:
                case "initialize":
                    client_ver = str(params.get("protocolVersion", "") or "2025-03-26")
                    result: dict[str, Any] = {
                        "protocolVersion": client_ver,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"listChanged": False},
                        },
                        "serverInfo": {
                            "name": "antigravity-evolution",
                            "version": "3.0.0",
                        },
                    }
                case "ping":
                    result = {}
                case "tools/list":
                    result = {"tools": self._list_tools()}
                case "resources/list":
                    result = {
                        "resources": [
                            {
                                "uri": DASHBOARD_URI,
                                "name": "Evolution Dashboard",
                                "description": "Interactive Side Pane dashboard for Antigravity Evolution",
                                "mimeType": DASHBOARD_MIME,
                                "_meta": {"ui": {"prefersBorder": False}},
                            }
                        ]
                    }
                case "resources/read":
                    uri = str(params.get("uri", ""))
                    if uri != DASHBOARD_URI:
                        raise KeyError(f"Unknown resource URI: {uri}")
                    html_text = self.html_path.read_text(encoding="utf-8")
                    result = {
                        "contents": [
                            {
                                "uri": DASHBOARD_URI,
                                "mimeType": DASHBOARD_MIME,
                                "text": html_text,
                                "_meta": {"ui": {"prefersBorder": False}},
                            }
                        ]
                    }
                case "tools/call":
                    tool_name = str(params.get("name", ""))
                    raw_args = params.get("arguments")
                    tool_args = raw_args if isinstance(raw_args, dict) else {}
                    try:
                        result = self._call_tool(tool_name, tool_args)
                    except (KeyError, ValueError, TypeError, PermissionError) as tool_exc:
                        result = {
                            "content": [{"type": "text", "text": f"Error: {tool_exc}"}],
                            "isError": True,
                        }
                case _:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except (KeyError, ValueError, TypeError, PermissionError, OSError) as exc:
            logger.error("MCP request error on %s: %s", method, exc)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }


def serve_stdio(store: EvolutionStore) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP server loop on stdin/stdout."""
    server = EvolutionMCPServer(store=store)
    for raw_line in sys.stdin:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            logger.warning("Ignoring malformed JSON-RPC line: %s", exc)
            continue
        if not isinstance(payload, dict):
            continue
        response = server.handle_request(payload)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for launching the Antigravity Evolution MCP App server."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Antigravity Evolution MCP App server")
    parser.add_argument("--store-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    store = EvolutionStore(root_dir=args.store_dir)
    return serve_stdio(store)


if __name__ == "__main__":
    raise SystemExit(main())
