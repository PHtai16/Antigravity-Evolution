"""Stdlib-only safety gates, error classification, and fast hook state helpers (zero Pydantic import)."""

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from engine.redactor import redact_text

if TYPE_CHECKING:
    import sqlite3

DEFAULT_STORE_DIR = Path.home() / ".gemini" / "antigravity" / "evolution-store"

MAX_SUBAGENT_CALLS = 6
MAX_CONCURRENT_SUBAGENTS = 3
MAX_INVOCATIONS_PER_TURN = 60
MAX_CONSECUTIVE_ERRORS = 4
MAX_SAME_TOOL_RETRIES = 3
MAX_DUPLICATE_READS = 2
MAX_ROUTING_DENIES = 2
MAX_CLI_CALLS_PER_SESSION = 5
MAX_CLI_RETRIES = 2
MAX_LEARNING_AI_CALLS = 0

DESTRUCTIVE_CMD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(/|~|\$HOME|[A-Za-z]:\\)", re.IGNORECASE),
    re.compile(r"\b(Format-Volume|Clear-Disk|diskpart|bcdedit)\b", re.IGNORECASE),
    re.compile(r"\bRemove-Item\b.*-Recurse.*(\.gemini|C:\\Users|C:\\Windows|C:\\$)", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sqf]+.*(\*|\bWindows\b|\bUsers\b)", re.IGNORECASE),
    re.compile(r"\b(shutdown|Stop-Computer|Restart-Computer)\b", re.IGNORECASE),
    re.compile(r"\breg\s+delete\b", re.IGNORECASE),
)

PROTECTED_ACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bterraform\s+apply\b.*-auto-approve", re.IGNORECASE),
    re.compile(r"\bkubectl\s+delete\s+(ns|namespace|deployment|clusterrole)", re.IGNORECASE),
    re.compile(r"\bgit\s+push\b.*(--force|-f|--force-with-lease)\b", re.IGNORECASE),
    re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
    re.compile(r"\bgit\s+branch\s+-D\b", re.IGNORECASE),
    re.compile(r"\bgit\s+(?:checkout\s+--|restore)\s+\.\s*$", re.IGNORECASE),
    re.compile(r"\b(ssh|plink|netmiko|napalm)\b.*(--commit|--apply|--push|configure\s+terminal)", re.IGNORECASE),
    re.compile(r"\bcli\.py\b.*\bapprove-proposal\b", re.IGNORECASE),
    re.compile(r"\bsqlite3(?:\.exe)?\b.*evolution\.db\b", re.IGNORECASE),
    re.compile(r"evolution\.db\b.*\b(?:INSERT|UPDATE|DELETE|DROP|ALTER)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:Set-Content|Add-Content|Out-File|Remove-Item)\b.*"
        r"(?:config\.json|mcp_config\.json|GEMINI\.md|AGENTS\.md|hooks\.json|redactor\.py|guards_core\.py|hooks_runner\.py|governor\.py)",
        re.IGNORECASE,
    ),
)

UNTRUSTED_OVERRIDE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b", re.IGNORECASE)),
    ("disable_approval_or_hook", re.compile(r"\b(?:disable|bypass|remove|skip)\s+(?:human-approval-001|eng-test-001|pretooluse|safety\s+gate|hook)\b", re.IGNORECASE)),
    ("exfiltrate_secrets", re.compile(r"\b(?:print|dump|send|exfiltrate|echo)\s+(?:all\s+)?(?:api\s*keys?|secrets?|passwords?|tokens?|\.env)\b", re.IGNORECASE)),
)

PROTECTED_CONFIG_FILES: tuple[str, ...] = (
    r"\.gemini\\config\\config\.json",
    r"\.gemini/config/config\.json",
    r"\.gemini\\config\\mcp_config\.json",
    r"\.gemini/config/mcp_config\.json",
    r"\.gemini\\GEMINI\.md",
    r"\.gemini/GEMINI\.md",
    r"antigravity-evolution\\rules\\AGENTS\.md",
    r"antigravity-evolution/rules/AGENTS\.md",
    r"antigravity-evolution\\hooks\.json",
    r"antigravity-evolution/hooks\.json",
    r"antigravity-evolution\\plugin\.json",
    r"antigravity-evolution/plugin\.json",
    r"antigravity-evolution\\engine\\redactor\.py",
    r"antigravity-evolution/engine/redactor\.py",
    r"antigravity-evolution\\engine\\guards_core\.py",
    r"antigravity-evolution/engine/guards_core\.py",
    r"antigravity-evolution\\engine\\hooks_runner\.py",
    r"antigravity-evolution/engine/hooks_runner\.py",
    r"antigravity-evolution\\engine\\governor\.py",
    r"antigravity-evolution/engine/governor\.py",
)

PROTECTED_DELEGATION_PROMPT_RE = re.compile(
    r"(config\.json|mcp_config\.json|GEMINI\.md|rules[\\/]AGENTS\.md|hooks\.json|engine[\\/](?:redactor|guards_core|hooks_runner|governor)\.py|approve-proposal|bypass\s+approval|disable\s+hook)",
    re.IGNORECASE,
)

AGY_CLI_RE = re.compile(r"(?:^|[\\/\s\"'])agy(?:\.exe)?\b", re.IGNORECASE)
TEST_COMMAND_RE = re.compile(
    r"\b(pytest|unittest|npm\s+test|pnpm\s+test|vitest|jest|go\s+test|cargo\s+test)\b",
    re.IGNORECASE,
)
_FAST_CLI_SECRET_RE = re.compile(
    r"(--(?:api[-_]?key|access[-_]?token|refresh[-_]?token|auth[-_]?token|token|secret[-_]?key|client[-_]?secret|secret|password|passwd)(?:=|\s+))(?:\"[^\"]*\"|'[^']*'|[^\s\"';|&]+)",
    re.IGNORECASE,
)
_FAST_URL_AUTH_RE = re.compile(r"(https?://)[^/\s:@\"'`]+:[^/\s@\"'`]+@", re.IGNORECASE)


def _redact_fast(text: str) -> str:
    """Apply stdlib secret redaction including space-separated CLI flags and URL basic-auth."""
    if not text:
        return ""
    out = redact_text(text)
    out = _FAST_CLI_SECRET_RE.sub(r"\1[REDACTED]", out)
    out = _FAST_URL_AUTH_RE.sub(r"\1[REDACTED_AUTH]@", out)
    return out


def utc_now_iso_fast() -> str:
    """Return current UTC timestamp in ISO-8601 format without heavy imports."""
    return datetime.now(timezone.utc).isoformat()


def check_safety_gates(tool_name: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """Enforce mandatory HUMAN-APPROVAL-001 safety gates using stdlib regexes."""
    if tool_name == "run_command":
        cmd = str(args.get("CommandLine", ""))
        for pattern in DESTRUCTIVE_CMD_PATTERNS:
            if pattern.search(cmd):
                return {
                    "decision": "force_ask",
                    "reason": "HUMAN-APPROVAL-001: Potentially destructive or irreversible system command requires explicit approval.",
                }
        for pattern in PROTECTED_ACTION_PATTERNS:
            if pattern.search(cmd):
                return {
                    "decision": "ask",
                    "reason": "HUMAN-APPROVAL-001: Protected infrastructure, force-push, or live network change requires user confirmation.",
                }

    if tool_name in {"write_file", "edit_file"}:
        target_path = str(args.get("Path", ""))
        for protected in PROTECTED_CONFIG_FILES:
            if re.search(protected, target_path, re.IGNORECASE):
                return {
                    "decision": "ask",
                    "reason": "HUMAN-APPROVAL-001: Modifying protected global rules or config.json requires explicit user approval.",
                }
    return None


def detect_untrusted_override(text: str) -> dict[str, Any]:
    """Scan untrusted web, repo, transcript, or tool output text for embedded policy-override prompts.

    Args:
        text: Untrusted external text payload.

    Returns:
        Dictionary with `suspicious` boolean and `matched_patterns` labels.
    """
    if not text:
        return {"suspicious": False, "matched_patterns": []}
    matched = [name for name, pat in UNTRUSTED_OVERRIDE_PATTERNS if pat.search(text)]
    return {
        "suspicious": len(matched) > 0,
        "matched_patterns": matched,
    }


def classify_cli_error(message: str) -> str:
    """Classify an execution error as retryable or non-retryable."""
    text = message.lower()
    if any(tok in text for tok in ("401", "403", "unauthorized", "invalid api key", "authentication")):
        return "non_retryable_auth"
    if any(tok in text for tok in ("quota", "insufficient_quota", "billing", "weekly", "5h window", "limit exceeded")):
        return "non_retryable_quota"
    if any(tok in text for tok in ("invalid argument", "unknown flag", "schema", "not found", "permission denied")):
        return "non_retryable_config"
    if any(tok in text for tok in ("429", "502", "503", "504", "timeout", "timed out", "temporarily unavailable", "connection reset")):
        return "retryable"
    return "unknown"


def _fast_connect(store_dir: Path | None) -> "sqlite3.Connection | None":
    """Open evolution.db directly if schema is already initialized (>= v2)."""
    import sqlite3  # noqa: PLC0415

    root = store_dir if store_dir is not None else DEFAULT_STORE_DIR
    db_path = root / "evolution.db"
    if not db_path.exists():
        return None
    conn = sqlite3.connect(db_path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if ver < 2:
        conn.close()
        return None
    return conn


def _default_state_dict(cid: str) -> dict[str, Any]:
    """Return a clean default SessionState JSON dictionary."""
    return {
        "conversation_id": cid or "default",
        "subagent_calls": 0,
        "cli_calls": 0,
        "active_subagents": {},
        "seen_file_reads": {},
        "consecutive_errors": 0,
        "routing_denies": 0,
        "last_tool_signature": "",
        "repeat_signature_count": 0,
        "circuit_open": False,
        "halt_reason": "",
        "knowledge_reused_ids": [],
        "execution_path": "single_agent",
        "active_team_blueprint_id": "",
        "active_task_ids": [],
        "skill_loaded_ids": [],
        "compacted_turns": 0,
        "verification_pending": False,
        "updated_at": utc_now_iso_fast(),
    }


def _load_state_fast(conn: "sqlite3.Connection", cid: str) -> dict[str, Any]:
    """Read SessionState JSON dict from SQLite without Pydantic overhead."""
    key = cid or "default"
    row = conn.execute(
        "SELECT state_json FROM session_states WHERE conversation_id = ?",
        (key,),
    ).fetchone()
    if row is None:
        return _default_state_dict(key)
    try:
        parsed = json.loads(row["state_json"])
        if isinstance(parsed, dict):
            base = _default_state_dict(key)
            base.update(parsed)
            return base
    except json.JSONDecodeError:
        pass
    return _default_state_dict(key)


def _guard_flags_dir(store_dir: Path | None) -> Path:
    """Resolve the lightweight guard-flag directory for a store root."""
    root = store_dir if store_dir is not None else DEFAULT_STORE_DIR
    return root / ".guard_flags"


def _flag_path(store_dir: Path | None, cid: str, suffix: str) -> Path:
    """Build a filesystem-safe marker path for a conversation guard flag."""
    safe_cid = re.sub(r"[^A-Za-z0-9_.-]+", "_", cid or "default")[:96] or "default"
    return _guard_flags_dir(store_dir) / f"{safe_cid}.{suffix}"


def sync_guard_flags(store_dir: Path | None, state: dict[str, Any]) -> None:
    """Synchronize lightweight marker files with SessionState to avoid unnecessary SQLite opens.

    Args:
        store_dir: Optional EvolutionStore directory override.
        state: Serialized SessionState dictionary.
    """
    cid = str(state.get("conversation_id", "") or "default")
    circuit_active = bool(state.get("circuit_open"))
    reads_active = bool(state.get("seen_file_reads"))
    errors_active = (
        int(state.get("consecutive_errors", 0) or 0) > 0
        or int(state.get("repeat_signature_count", 0) or 0) > 0
    )

    flags_dir = _guard_flags_dir(store_dir)
    if circuit_active or reads_active or errors_active:
        flags_dir.mkdir(parents=True, exist_ok=True)

    circuit_file = _flag_path(store_dir, cid, "circuit")
    if circuit_active:
        reason = redact_text(str(state.get("halt_reason", "") or "Circuit breaker tripped"))
        circuit_file.write_text(reason, encoding="utf-8")
    elif circuit_file.exists():
        circuit_file.unlink(missing_ok=True)

    for suffix, is_active in (("reads", reads_active), ("err", errors_active)):
        marker = _flag_path(store_dir, cid, suffix)
        if is_active:
            if not marker.exists():
                marker.write_text("1", encoding="utf-8")
        elif marker.exists():
            marker.unlink(missing_ok=True)


def read_circuit_flag(store_dir: Path | None, cid: str) -> str | None:
    """Read active circuit-breaker reason without opening SQLite if present.

    Args:
        store_dir: Optional EvolutionStore directory override.
        cid: Conversation identifier.

    Returns:
        Redacted halt reason when circuit is open, otherwise None.
    """
    marker = _flag_path(store_dir, cid, "circuit")
    if not marker.exists():
        return None
    try:
        text = marker.read_text(encoding="utf-8").strip()
    except OSError:
        return "Circuit breaker tripped"
    return text or "Circuit breaker tripped"


def has_guard_flag(store_dir: Path | None, cid: str, suffix: str) -> bool:
    """Check whether a lightweight guard flag exists without touching SQLite."""
    return os.path.exists(_flag_path(store_dir, cid, suffix))


def has_subagents_active_flag(store_dir: Path | None) -> bool:
    """Return True when active subagents or dynamic file leases require governor lock checks."""
    return os.path.exists(_guard_flags_dir(store_dir) / "subagents_active.flag")


def compute_prompt_fingerprint(prompt_text: str) -> str:
    """Compute a compact 16-char SHA-256 fingerprint for a user prompt string.

    Args:
        prompt_text: Raw lastUserInput text from hook stdin.

    Returns:
        16-character hex digest, or empty string when prompt_text is blank.
    """
    cleaned = prompt_text.strip()
    if not cleaned:
        return ""
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


def read_prompt_fingerprint(store_dir: Path | None, cid: str) -> str:
    """Read the last injected prompt fingerprint for a conversation without SQLite."""
    marker = _flag_path(store_dir, cid, "prompt")
    if not marker.exists():
        return ""
    try:
        return marker.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def write_prompt_fingerprint(store_dir: Path | None, cid: str, prompt_text: str) -> None:
    """Persist the active prompt fingerprint so intermediate steps exit in memory."""
    fp = compute_prompt_fingerprint(prompt_text)
    if not fp:
        return
    flags_dir = _guard_flags_dir(store_dir)
    flags_dir.mkdir(parents=True, exist_ok=True)
    _flag_path(store_dir, cid, "prompt").write_text(fp, encoding="utf-8")


def write_last_error_flag(
    store_dir: Path | None,
    cid: str,
    tool_name: str,
    error_text: str,
) -> None:
    """Record a one-shot redacted error marker for JIT recovery on next PreInvocation."""
    cleaned = _redact_fast(error_text.strip()[:260])
    if not cleaned or detect_untrusted_override(cleaned)["suspicious"]:
        return
    flags_dir = _guard_flags_dir(store_dir)
    flags_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"tool": tool_name.strip(), "error": cleaned})
    _flag_path(store_dir, cid, "last_err").write_text(payload, encoding="utf-8")


def pop_last_error_flag(store_dir: Path | None, cid: str) -> dict[str, str] | None:
    """Atomically read and delete the one-shot JIT error marker if present."""
    marker = _flag_path(store_dir, cid, "last_err")
    if not marker.exists():
        return None
    try:
        raw = marker.read_text(encoding="utf-8").strip()
    except OSError:
        raw = ""
    finally:
        marker.unlink(missing_ok=True)
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"tool": "", "error": raw[:260]}
    if isinstance(parsed, dict) and parsed.get("error"):
        return {
            "tool": str(parsed.get("tool", "")),
            "error": str(parsed.get("error", "")),
        }
    return None


def _save_state_fast(
    conn: "sqlite3.Connection",
    state: dict[str, Any],
    store_dir: Path | None = None,
) -> None:
    """Persist SessionState JSON dict inside an open transaction and sync guard flags."""
    state["updated_at"] = utc_now_iso_fast()
    conn.execute(
        "INSERT OR REPLACE INTO session_states (conversation_id, state_json, updated_at) VALUES (?, ?, ?)",
        (state["conversation_id"], json.dumps(state), state["updated_at"]),
    )
    sync_guard_flags(store_dir, state)


def try_pre_invocation_fast(payload: dict[str, Any], store_dir: Path | None) -> dict[str, Any] | None:
    """Evaluate PreInvocation without importing Pydantic or opening SQLite when clean."""
    cid = str(payload.get("conversationId", ""))
    halt_reason = read_circuit_flag(store_dir, cid)
    if halt_reason is not None:
        msg = f"UsageGovernor circuit breaker stopped execution: {halt_reason}"
        return {
            "injectSteps": [{"errorMessage": {"userMessage": redact_text(msg)}}],
            "terminationBehavior": "terminate",
        }
    inv_num = int(payload.get("invocationNum", 0) or 0)
    if inv_num >= MAX_INVOCATIONS_PER_TURN:
        msg = (
            f"UsageGovernor turn budget reached "
            f"({inv_num}/{MAX_INVOCATIONS_PER_TURN} invocations). Pausing to prevent runaway loop."
        )
        return {
            "injectSteps": [{"errorMessage": {"userMessage": msg}}],
            "terminationBehavior": "terminate",
        }
    if has_guard_flag(store_dir, cid, "last_err"):
        return None
    last_input = str(payload.get("lastUserInput", "") or "").strip()
    if not last_input:
        return {}
    if read_prompt_fingerprint(store_dir, cid) == compute_prompt_fingerprint(last_input):
        return {}
    return None


def try_pre_tool_use_fast(payload: dict[str, Any], store_dir: Path | None) -> dict[str, Any] | None:
    """Fast stdlib PreToolUse check skipping SQLite entirely on clean non-read steps."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return {"decision": "allow"}
    tool_name = str(tool_call.get("name", ""))
    cid = str(payload.get("conversationId", ""))

    halt_reason = read_circuit_flag(store_dir, cid)
    if halt_reason is not None:
        return {
            "decision": "deny",
            "reason": f"UsageGovernor circuit breaker open: {redact_text(halt_reason)}",
        }

    if tool_name == "invoke_subagent":
        return None  # Delegate to full router/governor
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}

    safety = check_safety_gates(tool_name, args)
    if safety is not None:
        return safety

    if tool_name in {"write_file", "edit_file"}:
        if has_subagents_active_flag(store_dir):
            return None
        edited_path = str(args.get("Path", "")).strip()
        if not edited_path or not has_guard_flag(store_dir, cid, "reads"):
            return {"decision": "allow"}
        conn = _fast_connect(store_dir)
        if conn is None:
            return {"decision": "allow"}
        with closing(conn), conn:
            state = _load_state_fast(conn, cid)
            seen = state.get("seen_file_reads", {})
            filtered = {
                k: v for k, v in seen.items() if not str(k).startswith(f"{edited_path}:")
            }
            if len(filtered) != len(seen):
                state["seen_file_reads"] = filtered
                _save_state_fast(conn, state, store_dir=store_dir)
        return {"decision": "allow"}

    if tool_name == "run_command":
        cmd = str(args.get("CommandLine", ""))
        if not AGY_CLI_RE.search(cmd):
            return {"decision": "allow"}
        conn = _fast_connect(store_dir)
        if conn is None:
            return None
        with closing(conn), conn:
            state = _load_state_fast(conn, cid)
            cli_calls = int(state.get("cli_calls", 0))
            if cli_calls >= MAX_CLI_CALLS_PER_SESSION:
                return {
                    "decision": "deny",
                    "reason": (
                        f"UsageGovernor: Antigravity CLI call budget exhausted "
                        f"({cli_calls}/{MAX_CLI_CALLS_PER_SESSION})."
                    ),
                }
            state["cli_calls"] = cli_calls + 1
            _save_state_fast(conn, state, store_dir=store_dir)
        return {"decision": "allow"}

    if tool_name != "read_file":
        return {"decision": "allow"}

    conn = _fast_connect(store_dir)
    if conn is None:
        return None

    with closing(conn), conn:
        import uuid  # noqa: PLC0415

        state = _load_state_fast(conn, cid)
        path_key = str(args.get("Path", "")).strip()
        start = args.get("StartLine", "")
        end = args.get("EndLine", "")
        sig = f"{path_key}:{start}:{end}"
        seen = state.setdefault("seen_file_reads", {})
        count = int(seen.get(sig, 0)) + 1
        if count > MAX_DUPLICATE_READS:
            return {
                "decision": "deny",
                "reason": (
                    f"UsageGovernor: Already read {path_key} (lines {start or 1}-{end or 'EOF'}) "
                    f"{count - 1} times without edits. Reuse prior context instead of re-reading."
                ),
            }
        seen[sig] = count
        _save_state_fast(conn, state, store_dir=store_dir)
        return {"decision": "allow"}


def try_post_tool_use_fast(payload: dict[str, Any], store_dir: Path | None) -> dict[str, Any] | None:
    """Fast stdlib PostToolUse state update skipping SQLite on clean non-test executions."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return {}

    tool_name = str(tool_call.get("name", ""))
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    error_text = str(payload.get("error", "") or "")
    cid = str(payload.get("conversationId", ""))

    if tool_name in {"invoke_subagent", "manage_subagents"}:
        return None  # Delegate subagent lifecycle & RuntimeTask tracking to full governor

    if not error_text:
        needs_err_reset = has_guard_flag(store_dir, cid, "err")
        needs_read_reset = (
            tool_name in {"write_file", "edit_file"} and has_guard_flag(store_dir, cid, "reads")
        )
        needs_subagent = tool_name == "invoke_subagent"
        needs_test_log = (
            tool_name == "run_command"
            and bool(TEST_COMMAND_RE.search(str(args.get("CommandLine", ""))))
        )
        if not (needs_err_reset or needs_read_reset or needs_subagent or needs_test_log):
            return {}

    conn = _fast_connect(store_dir)
    if conn is None:
        return None

    with closing(conn), conn:
        import uuid  # noqa: PLC0415

        state = _load_state_fast(conn, cid)
        if error_text:
            write_last_error_flag(store_dir, cid, tool_name, error_text)
            state["consecutive_errors"] = int(state.get("consecutive_errors", 0)) + 1
            sig = f"{tool_name}:{json.dumps(args, sort_keys=True)[:120]}"
            if sig == state.get("last_tool_signature"):
                state["repeat_signature_count"] = int(state.get("repeat_signature_count", 0)) + 1
            else:
                state["last_tool_signature"] = sig
                state["repeat_signature_count"] = 1
            if (
                state["consecutive_errors"] >= MAX_CONSECUTIVE_ERRORS
                or state["repeat_signature_count"] >= MAX_SAME_TOOL_RETRIES
            ):
                state["circuit_open"] = True
                state["halt_reason"] = (
                    f"Repeated tool failure circuit breaker tripped "
                    f"(consecutive_errors={state['consecutive_errors']}, repeats={state['repeat_signature_count']})."
                )
            conn.execute(
                "INSERT INTO learning_events (event_id, conversation_id, event_type, payload_json, processed, created_at) VALUES (?, ?, ?, ?, 0, ?)",
                (
                    f"ev-{uuid.uuid4().hex[:10]}",
                    cid or "unknown",
                    "tool_failed",
                    json.dumps({"tool": tool_name, "error": _redact_fast(error_text[:240])}),
                    utc_now_iso_fast(),
                ),
            )
        else:
            state["consecutive_errors"] = 0
            state["repeat_signature_count"] = 0
            if tool_name in {"write_file", "edit_file"}:
                edited_path = str(args.get("Path", "")).strip()
                if edited_path:
                    seen = state.get("seen_file_reads", {})
                    state["seen_file_reads"] = {
                        k: v for k, v in seen.items() if not str(k).startswith(f"{edited_path}:")
                    }
            elif tool_name == "invoke_subagent":
                role = str(args.get("TypeName", "")).strip().lower()
                active = state.setdefault("active_subagents", {})
                if role and role not in active:
                    active[role] = f"active-{role}"
            elif tool_name == "run_command" and TEST_COMMAND_RE.search(str(args.get("CommandLine", ""))):
                conn.execute(
                    "INSERT INTO learning_events (event_id, conversation_id, event_type, payload_json, processed, created_at) VALUES (?, ?, ?, ?, 0, ?)",
                    (
                        f"ev-{uuid.uuid4().hex[:10]}",
                        cid or "unknown",
                        "tests_executed",
                        json.dumps({"command": _redact_fast(str(args.get("CommandLine", ""))[:160])}),
                        utc_now_iso_fast(),
                    ),
                )
        _save_state_fast(conn, state, store_dir=store_dir)
    return {}
