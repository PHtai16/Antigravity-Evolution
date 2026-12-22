"""Evidence-based Causal Learning Engine v3.0: failure classification, truncation checks, and scoring."""

from __future__ import annotations

from pathlib import Path
import platform
import re
from typing import TYPE_CHECKING

from engine._models._primitives import (
    ArtifactKind,
    FailureCategory,
    KnowledgeStatus,
)
from engine.redactor import redact_text

if TYPE_CHECKING:
    from engine.models import CausalLinkAssessment, CommandIntegrityResult

_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_EMAIL_PII_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_URL_BASIC_AUTH_RE = re.compile(
    r"(https?://)[^/\s:@\"'`]+:[^/\s@\"'`]+@",
    re.IGNORECASE,
)
_CLI_SECRET_FLAG_RE = re.compile(
    r"(--(?:api[-_]?key|access[-_]?token|refresh[-_]?token|auth[-_]?token|token|secret[-_]?key|client[-_]?secret|secret|password|passwd)(?:=|\s+))(?:\"[^\"]*\"|'[^']*'|[^\s\"';|&]+)",
    re.IGNORECASE,
)
_CURL_USER_AUTH_RE = re.compile(
    r"(\bcurl(?:\.exe)?\b[^\r\n]*?\s(?:-u|--user)\s+)(?:\"[^\"]*\"|'[^']*'|[^\s\"']+)",
    re.IGNORECASE,
)
_EXTRA_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|glpat-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|npm_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{20,})\b"
)
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
)
_USER_PROFILE_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/]+Users[\\/]+)[^\\/\r\n\"'`<>|]+",
    re.IGNORECASE,
)
_UNIX_HOME_PATH_RE = re.compile(
    r"(/(?:Users|home)/)[^/\r\n\"'`<>|]+",
)
_EPHEMERAL_SCRATCH_RE = re.compile(
    r"(?:brain[\\/]+(?:[0-9a-f-]{36}|<session-id>|<uuid>)[\\/]+scratch"
    r"|[\\/](?:pytest-of-[^\\/]+|pytest-\d+|tmp|temp)[\\/])",
    re.IGNORECASE,
)
_TRUNCATION_MARKER_RE = re.compile(
    r"(?:\.\.\.\[compacted\]|\[\.\.\.\]|<truncated|\[truncated|\u2026$|\.{3}$)",
    re.IGNORECASE,
)
_USE_SHORT_FRAGMENT_RE = re.compile(
    r"^(?:use\s+)?(?:[A-Za-z]{1,2}|\$[A-Za-z0-9_]{0,2})$"
)
_DANGLING_PIPE_FRAGMENT_RE = re.compile(
    r"(?:[|;]\s*(?:Sel|Sele|G|Ge|Get|Wri|Writ|Write-|For|ForE|Whe|Wher|Out|Out-|Con|Conv|Rem|Remo|pyt|pyth|pow|powe|\$[A-Za-z0-9_]{0,2}))$"
)
_DANGLING_OPERATOR_RE = re.compile(
    r"(?:[|&\\=,(\[{]|&&|\|\||[A-Za-z0-9_]-)$"
)
_SUMMARY_USE_CMD_RE = re.compile(r"\buse\s+`([^`]+)`\.?\s*$", re.DOTALL)
_CONTENT_RECOVERY_RE = re.compile(
    r"^Verified Recovery:\s*(.+)$",
    re.MULTILINE | re.DOTALL,
)
_GENERIC_EXIT_ONLY_RE = re.compile(
    r"^(?:Command exited with code \d+\.?|Exit \d+:\s*)$",
    re.IGNORECASE,
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "true",
        "false",
        "null",
        "none",
        "utf8",
        "force",
        "path",
        "error",
        "silent",
        "silentlycontinue",
        "erroraction",
        "write",
        "output",
        "host",
        "echo",
        "run_command",
        "invoke_subagent",
        "read_file",
        "edit_file",
        "write_file",
    }
)


def sanitize_instruction_text(text: str) -> str:
    """Redact secrets, PII emails, usernames in paths, and raw session UUIDs from prompt text.

    Args:
        text: Raw instruction, summary, title, or diagnostic text.

    Returns:
        Sanitized text safe to store and inject into model context.
    """
    if not text:
        return ""
    cleaned = redact_text(text)
    cleaned = _URL_BASIC_AUTH_RE.sub(r"\1[REDACTED_AUTH]@", cleaned)
    cleaned = _CLI_SECRET_FLAG_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _CURL_USER_AUTH_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _EXTRA_TOKEN_PREFIX_RE.sub("[REDACTED]", cleaned)
    cleaned = _JWT_RE.sub("[REDACTED_JWT]", cleaned)
    cleaned = _EMAIL_PII_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _UUID_RE.sub("<session-id>", cleaned)
    cleaned = _USER_PROFILE_PATH_RE.sub(r"\1<user>", cleaned)
    cleaned = _UNIX_HOME_PATH_RE.sub(r"\1<user>", cleaned)
    return cleaned


def extract_embedded_recovery_command(summary: str, content: str = "") -> str:
    """Extract the recovery command embedded in a knowledge summary or content body.

    Args:
        summary: KnowledgeItem summary field.
        content: Optional KnowledgeItem content field.

    Returns:
        Extracted recovery command string, or empty string if none is embedded.
    """
    match_sum = _SUMMARY_USE_CMD_RE.search(summary.strip())
    if match_sum:
        return match_sum.group(1).strip()
    match_cnt = _CONTENT_RECOVERY_RE.search(content.strip())
    if match_cnt:
        return match_cnt.group(1).strip()
    return ""


def _check_quote_and_delimiter_balance(text: str) -> list[str]:
    """Scan a command string for unclosed quotes, here-strings, or brackets."""
    issues: list[str] = []
    in_single = False
    in_double = False
    in_here_single = False
    in_here_double = False
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}

    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        nxt = text[idx + 1] if idx + 1 < length else ""

        if in_here_single:
            if ch == "'" and nxt == "@":
                in_here_single = False
                idx += 2
                continue
            idx += 1
            continue

        if in_here_double:
            if ch == '"' and nxt == "@":
                in_here_double = False
                idx += 2
                continue
            idx += 1
            continue

        if in_single:
            if ch == "'":
                if nxt == "'":
                    idx += 2
                    continue
                in_single = False
            idx += 1
            continue

        if in_double:
            if ch == "`" and nxt == '"':
                idx += 2
                continue
            if ch == '"':
                bs_count = 0
                back_idx = idx - 1
                while back_idx >= 0 and text[back_idx] == "\\":
                    bs_count += 1
                    back_idx -= 1
                if bs_count % 2 == 0:
                    in_double = False
            idx += 1
            continue

        if ch == "@" and nxt == "'" and (idx == 0 or text[idx - 1] in " \t\r\n=(|;"):
            in_here_single = True
            idx += 2
            continue
        if ch == "@" and nxt == '"' and (idx == 0 or text[idx - 1] in " \t\r\n=(|;"):
            in_here_double = True
            idx += 2
            continue

        if ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                issues.append("unbalanced_delimiters")
                return issues
            stack.pop()
        idx += 1

    if in_single or in_double or in_here_single or in_here_double:
        issues.append("unbalanced_quotes")
    if stack:
        issues.append("unbalanced_delimiters")
    return issues


def inspect_command_integrity(command_text: str) -> CommandIntegrityResult:
    """Verify that a command or recovery instruction is syntactically whole and untruncated.

    Args:
        command_text: Candidate command or recovery snippet.

    Returns:
        CommandIntegrityResult with completeness boolean and concrete failure reasons.
    """
    stripped = command_text.strip()
    from engine.models import CommandIntegrityResult

    has_uuid = bool(_UUID_RE.search(stripped))
    has_scratch = bool(_EPHEMERAL_SCRATCH_RE.search(stripped))

    if not stripped:
        return CommandIntegrityResult(
            is_complete=False,
            reasons=["empty_command"],
            has_session_uuid=has_uuid,
            has_ephemeral_scratch=has_scratch,
        )

    reasons: list[str] = []
    if len(stripped) < 3 or _USE_SHORT_FRAGMENT_RE.match(stripped):
        reasons.append("truncated_short_fragment")

    if _TRUNCATION_MARKER_RE.search(stripped):
        reasons.append("contains_truncation_marker")

    if _DANGLING_OPERATOR_RE.search(stripped):
        reasons.append("dangling_trailing_operator")

    if _DANGLING_PIPE_FRAGMENT_RE.search(stripped):
        reasons.append("dangling_pipe_or_statement_fragment")

    reasons.extend(_check_quote_and_delimiter_balance(stripped))
    dedup_reasons = list(dict.fromkeys(reasons))
    return CommandIntegrityResult(
        is_complete=len(dedup_reasons) == 0,
        reasons=dedup_reasons,
        has_session_uuid=has_uuid,
        has_ephemeral_scratch=has_scratch,
    )


def classify_failure_category(
    tool_name: str,
    failed_action: str,
    error_symptom: str,
) -> FailureCategory:
    """Deterministically classify a tool failure into one of 14 causal failure categories.

    Args:
        tool_name: Name of the tool that failed (e.g., 'run_command', 'invoke_subagent').
        failed_action: Summary or command string of the failed call.
        error_symptom: Extracted diagnostic stderr or hook error text.

    Returns:
        Matched FailureCategory enum member.
    """
    blob = f"{tool_name} {error_symptom}".lower()
    err_low = error_symptom.lower()

    if "already active" in err_low and ("subagent" in err_low or tool_name == "invoke_subagent"):
        return FailureCategory.AGENT_ALREADY_RUNNING

    if any(
        tok in err_low
        for tok in (
            "budget exhausted",
            "quota",
            "insufficient_quota",
            "circuit breaker",
            "limit reached",
            "429",
            "memoryerror",
            "no space left",
        )
    ):
        return FailureCategory.RESOURCE_EXHAUSTION

    if "tool call denied by pre-tool hook" in err_low or "usagegovernor model routing" in err_low or "capability guard" in err_low:
        return FailureCategory.TOOL_INVOCATION_REJECTED

    if any(
        tok in err_low
        for tok in (
            "permission denied",
            "access is denied",
            "permissionerror",
            "unauthorized",
            "401",
            "403",
            "human-approval-001",
        )
    ):
        return FailureCategory.PERMISSION_DENIED

    if any(
        tok in err_low
        for tok in (
            "syntaxerror",
            "indentationerror",
            "parsererror",
            "jsondecodeerror",
            "unterminated string literal",
            "missing ) after argument list",
            "unexpected token",
            "not a valid statement separator",
            "scriptblock should only be specified",
        )
    ):
        return FailureCategory.SYNTAX_ERROR

    if any(
        tok in err_low
        for tok in (
            "modulenotfounderror",
            "importerror",
            "no module named",
            "is not recognized as the name of a cmdlet",
            "command not found",
        )
    ):
        return FailureCategory.MISSING_DEPENDENCY

    if any(
        tok in err_low
        for tok in (
            "the following arguments are required",
            "unrecognized arguments",
            "invalid choice",
            "unexpected keyword argument",
            "parameterbindingexception",
            "cannot bind parameter",
            "invalid argument",
            "validationerror",
        )
    ):
        return FailureCategory.INVALID_ARGUMENT

    if any(
        tok in err_low
        for tok in (
            "filenotfounderror",
            "file does not exist",
            "cannot find path",
            "no such file or directory",
            "cannot remove item",
            "not a git repository",
        )
    ):
        return FailureCategory.PATH_ERROR

    if any(tok in err_low for tok in ("timed out", "timeouterror", "timeout expired", "deadline exceeded")):
        return FailureCategory.TIMEOUT

    if any(
        tok in err_low
        for tok in (
            "connectionerror",
            "connection refused",
            "connection reset",
            "urlerror",
            "502",
            "503",
            "504",
            "name or service not known",
        )
    ):
        return FailureCategory.NETWORK_FAILURE

    if any(
        tok in err_low
        for tok in (
            "operationalerror",
            "no such table",
            "no such column",
            "database is locked",
            "integrityerror",
            "schema",
            "version mismatch",
        )
    ):
        return FailureCategory.CONFIGURATION_MISMATCH

    if any(
        tok in err_low
        for tok in (
            "already read",
            "target content not found",
            "stale",
        )
    ):
        return FailureCategory.CONTEXT_MISMATCH

    if any(tok in err_low for tok in ("assertionerror", " test session starts", "failed ")) or (
        "pytest" in failed_action.lower() and "exit" in blob
    ):
        return FailureCategory.TEST_FAILURE

    return FailureCategory.UNKNOWN_FAILURE


def _significant_tokens(text: str) -> set[str]:
    """Extract normalized domain/identifier tokens (>=3 chars) for causal overlap checks."""
    cleaned = _UUID_RE.sub(" ", text.lower())
    raw = re.findall(r"[a-z0-9_.-]{3,}", cleaned)
    tokens: set[str] = set()
    for tok in raw:
        base = tok.strip("._-")
        if len(base) >= 3 and base not in _STOPWORDS and not base.isdigit():
            tokens.add(base)
    return tokens


_WORKSPACE_PROJECT_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/](?:DoCho|projects|repos|work|workspace|dev|code|src)[\\/]|"
    r"/(?:home|Users)/[^/\\]+[\\/](?:DoCho|projects|repos|work|workspace|dev|code)[\\/])"
    r"([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
_PLUGIN_REPO_PATH_RE = re.compile(
    r"\.gemini[\\/]config[\\/]plugins[\\/]([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
_REMOTE_REPO_URL_RE = re.compile(
    r"(?:api\.github\.com/repos/|github\.com/|raw\.githubusercontent\.com/|gitlab\.com/|bitbucket\.org/)"
    r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
_NON_REPO_URL_SEGMENTS: frozenset[str] = frozenset(
    {
        "settings",
        "issues",
        "pulls",
        "explore",
        "topics",
        "login",
        "signup",
        "features",
        "marketplace",
        "orgs",
        "users",
        "pricing",
        "about",
        "docs",
    }
)
_PROJECT_RUNTIME_DB_RE = re.compile(
    r"(?:\.runtime[\\/]|sqlite3\.connect\(\s*[\"'][^\"']*?[\\/]?)"
    r"([A-Za-z0-9_.-]+?)\.(?:db|sqlite|sqlite3)\b",
    re.IGNORECASE,
)
_STANDALONE_PROJECT_DB_RE = re.compile(
    r"(?:^|[\s\"'`(=/\\])([A-Za-z][A-Za-z0-9_-]{2,})\.(?:db|sqlite|sqlite3)\b",
    re.IGNORECASE,
)
_GENERIC_DB_NAMES: frozenset[str] = frozenset(
    {
        "test",
        "sample",
        "example",
        "demo",
        "temp",
        "tmp",
        "app",
        "data",
        "main",
        "local",
        "memory",
    }
)
_KNOWN_GLOBAL_OS_SCOPES: frozenset[str] = frozenset(
    {"", "global", "windows", "linux", "macos", "darwin"}
)
_REPO_RELATIVE_SUBPATH_RE = re.compile(
    r"(?:(?:^|[\s\"'`(=])(?:ui[\\/]src|core[\\/.](?:runtime|orchestration|events|tools|tasks|skills)|"
    r"tools[\\/.](?:registry_bootstrap|code|files)|engines[\\/](?:antigravity|[A-Za-z0-9_-]+)|"
    r"agents[\\/]roles[\\/]|docs[\\/](?:PROGRESS|governance)[\\/.]|"
    r"tests[\\/](?:unit|integration|runtime|quality|stage_a|e2e|skills|orchestration|api|acceptance|\*\*)|"
    r"api[\\/]routes_|apps[\\/]|scripts[\\/]|\.runtime[\\/]|\.venv[\\/]Scripts[\\/]python)"
    r"|\b[0-9a-f]{7}\s+(?:feat|fix|docs|chore|refactor|test)\("
    r"|\b(?:NEAClient\.__init__|WorkflowLifecycleController)\b)",
    re.IGNORECASE,
)


def normalize_scope_slug(raw: str) -> str:
    """Normalize a workspace, repository, or project database name into a canonical slug."""
    cleaned = re.sub(r"\.git$", "", (raw or "").strip().lower())
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    return slug


def detect_project_specific_markers(text: str) -> list[str]:
    """Detect repository URLs, project paths, or project-local DB markers inside text."""
    sample = (text or "").strip()
    if not sample:
        return []
    markers: list[str] = []

    for match in _PLUGIN_REPO_PATH_RE.finditer(sample):
        slug = normalize_scope_slug(match.group(1))
        if slug:
            markers.append(f"repo:{slug}")

    for match in _WORKSPACE_PROJECT_PATH_RE.finditer(sample):
        slug = normalize_scope_slug(match.group(1))
        if slug:
            markers.append(f"repo:{slug}")

    for match in _REMOTE_REPO_URL_RE.finditer(sample):
        owner = match.group(1).strip().lower()
        repo = normalize_scope_slug(match.group(2))
        if owner not in _NON_REPO_URL_SEGMENTS and repo and repo not in _NON_REPO_URL_SEGMENTS:
            markers.append(f"repo:{repo}")

    for match in _PROJECT_RUNTIME_DB_RE.finditer(sample):
        raw_db = match.group(1).strip().lower()
        slug = normalize_scope_slug(raw_db)
        if slug == "evolution":
            markers.append("repo:antigravity-evolution")
        elif slug and slug not in _GENERIC_DB_NAMES:
            markers.append(f"repo:{slug}")

    for match in _STANDALONE_PROJECT_DB_RE.finditer(sample):
        raw_db = match.group(1).strip().lower()
        slug = normalize_scope_slug(raw_db)
        if slug == "evolution":
            markers.append("repo:antigravity-evolution")
        elif slug and slug not in _GENERIC_DB_NAMES and ("_" in raw_db or "-" in raw_db):
            markers.append(f"repo:{slug}")

    if not markers and _REPO_RELATIVE_SUBPATH_RE.search(sample):
        markers.append("repo:legacy-project")

    return list(dict.fromkeys(markers))


def parse_environment_scope(environment_scope: str) -> tuple[str, str, str]:
    """Parse two-tier environment_scope into (tier, workspace_slug, domain_name)."""
    raw = (environment_scope or "").strip().lower()
    if not raw or raw in _KNOWN_GLOBAL_OS_SCOPES:
        return ("global", "", "")

    ws_slug = ""
    dom_name = ""
    for segment in raw.split("|"):
        part = segment.strip()
        if part.startswith("repo:"):
            ws_slug = normalize_scope_slug(part[5:])
        elif part.startswith("workspace:"):
            ws_slug = normalize_scope_slug(part[10:])
        elif part.startswith("domain:"):
            dom_name = normalize_scope_slug(part[7:])

    if ws_slug:
        return ("workspace", ws_slug, dom_name)
    if dom_name:
        return ("domain", "", dom_name)
    return ("global", "", "")


def infer_workspace_scope(
    text: str,
    workspace_paths: list[str] | None = None,
    domain: str = "",
) -> str:
    """Infer whether a lesson/failure belongs to a specific repository, domain, or global OS scope."""
    sample = (text or "").strip()
    if sample:
        m_plug = _PLUGIN_REPO_PATH_RE.search(sample)
        if m_plug:
            return f"repo:{normalize_scope_slug(m_plug.group(1))}"
        m_proj = _WORKSPACE_PROJECT_PATH_RE.search(sample)
        if m_proj:
            return f"repo:{normalize_scope_slug(m_proj.group(1))}"
        markers = detect_project_specific_markers(sample)
        concrete_markers = [m for m in markers if m != "repo:legacy-project"]
        if concrete_markers:
            return concrete_markers[0]
        if workspace_paths:
            for raw_wp in workspace_paths:
                if not raw_wp:
                    continue
                raw_name = Path(raw_wp).name.strip().lower()
                slug = normalize_scope_slug(raw_name)
                if raw_name and len(raw_name) >= 3 and re.search(
                    rf"\b{re.escape(raw_name)}\b", sample, re.IGNORECASE
                ):
                    return f"repo:{slug}"
            if _REPO_RELATIVE_SUBPATH_RE.search(sample):
                first_slug = normalize_scope_slug(Path(workspace_paths[0]).name)
                if first_slug:
                    return f"repo:{first_slug}"
        elif markers:
            return markers[0]
    clean_domain = normalize_scope_slug(domain)
    if clean_domain and clean_domain not in {"general", "global", "unknown"}:
        return f"domain:{clean_domain}"
    cur_os = platform.system().strip().lower()
    return "macos" if cur_os == "darwin" else (cur_os or "windows")


def is_workspace_compatible(
    environment_scope: str,
    text_hint: str,
    workspace_paths: list[str] | None = None,
    active_domain: str | None = None,
) -> bool:
    """Enforce two-tier hard isolation for workspace/repo and domain-scoped knowledge."""
    active_slugs: set[str] = set()
    for raw_wp in workspace_paths or []:
        if not raw_wp:
            continue
        name = Path(raw_wp).name.strip().lower()
        if name:
            active_slugs.add(name)
            norm = normalize_scope_slug(name)
            if norm:
                active_slugs.add(norm)

    _, req_repo, req_domain = parse_environment_scope(environment_scope)
    if not req_repo:
        inferred = infer_workspace_scope(text_hint)
        if inferred.startswith("repo:"):
            req_repo = normalize_scope_slug(inferred[5:])

    if req_repo:
        if req_repo not in active_slugs:
            return False

    if not active_slugs and _REPO_RELATIVE_SUBPATH_RE.search(text_hint or ""):
        return False

    if req_domain:
        norm_active = normalize_scope_slug(active_domain or "")
        if not norm_active or norm_active == "general" or norm_active != req_domain:
            return False

    return True


def compute_environment_fit(tech_context: list[str], runtime_os: str | None = None) -> float:
    """Compute compatibility score [0.0..1.0] between an item's tech_context and active OS.

    Args:
        tech_context: Tags/environment markers stored on the knowledge item.
        runtime_os: Optional OS string override ('windows', 'linux', 'darwin').

    Returns:
        Float score between 0.2 and 1.0.
    """
    current_os = (runtime_os or platform.system()).strip().lower()
    if current_os == "darwin":
        current_os = "macos"
    ctx = {t.strip().lower() for t in tech_context if t.strip()}
    os_tags = ctx & {"windows", "linux", "macos", "darwin"}
    if not os_tags:
        return 0.90
    if current_os in os_tags or (current_os == "macos" and "darwin" in os_tags):
        return 1.0
    return 0.35


def evaluate_causal_link(
    tool_name: str,
    failed_action: str,
    error_symptom: str,
    recovery_tool_name: str,
    recovery_action: str,
    step_distance: int,
    intervening_user_input: bool = False,
    tests_executed: bool = False,
    environment_info: str = "windows",
) -> CausalLinkAssessment:
    """Assess whether candidate `recovery_action` has genuine causal evidence fixing `failed_action`.

    Implements the 6 causal evidence conditions of Evolution v3.0 Section 3.1:
    1. Same workflow/objective (no intervening USER_INPUT, bounded step distance).
    2. Root-cause relevance matched to classified FailureCategory.
    3. Concrete action/parameter/target delta.
    4. Direct retry/recovery link on the target entity.
    5. Clean post-fix outcome (caller pre-filters non-error candidate steps).
    6. Absence of confounding independent action or session-ephemeral scratch dependency.

    Args:
        tool_name: Failed tool name.
        failed_action: Untruncated failed command/target.
        error_symptom: Extracted diagnostic error string.
        recovery_tool_name: Candidate recovery tool name.
        recovery_action: Untruncated candidate recovery command/target.
        step_distance: Timeline index distance (>= 1) between failed step and recovery step.
        intervening_user_input: True if a USER_INPUT step occurred between failure and candidate.
        tests_executed: True if automated tests passed in the session.
        environment_info: Runtime environment identifier.

    Returns:
        CausalLinkAssessment with decision, lifecycle status, multi-axis scores, and rationale.
    """
    category = classify_failure_category(tool_name, failed_action, error_symptom)
    from engine.models import CausalLinkAssessment, CommandIntegrityResult

    env_fit = compute_environment_fit([environment_info])

    if intervening_user_input:
        return CausalLinkAssessment(
            is_causal=False,
            failure_category=category,
            target_status=KnowledgeStatus.REJECTED,
            rejection_reason="intervening_user_input_started_new_objective",
            environment_fit=env_fit,
        )

    if step_distance < 1 or step_distance > 5:
        return CausalLinkAssessment(
            is_causal=False,
            failure_category=category,
            target_status=KnowledgeStatus.REJECTED,
            rejection_reason="step_distance_exceeds_causal_window",
            environment_fit=env_fit,
        )

    if _GENERIC_EXIT_ONLY_RE.match(error_symptom.strip()):
        return CausalLinkAssessment(
            is_causal=False,
            failure_category=category,
            target_status=KnowledgeStatus.CANDIDATE,
            rejection_reason="generic_exit_code_without_diagnostic_signal",
            environment_fit=env_fit,
        )

    if recovery_tool_name == "run_command":
        integrity = inspect_command_integrity(recovery_action)
    else:
        integrity = inspect_command_integrity(recovery_action) if len(recovery_action) >= 3 else CommandIntegrityResult(is_complete=False, reasons=["short_target"])

    if not integrity.is_complete:
        return CausalLinkAssessment(
            is_causal=False,
            failure_category=category,
            artifact_kind=ArtifactKind.OBSERVATION,
            target_status=KnowledgeStatus.QUARANTINED,
            pattern_confidence=0.15,
            verification_score=0.0,
            environment_fit=env_fit,
            rejection_reason=f"truncated_or_incomplete_recovery:{','.join(integrity.reasons)}",
        )

    if category == FailureCategory.AGENT_ALREADY_RUNNING:
        if recovery_tool_name == "invoke_subagent":
            return CausalLinkAssessment(
                is_causal=False,
                failure_category=category,
                target_status=KnowledgeStatus.REJECTED,
                rejection_reason="agent_already_running_cannot_recover_by_respawning",
                environment_fit=env_fit,
            )

    if category == FailureCategory.RESOURCE_EXHAUSTION:
        return CausalLinkAssessment(
            is_causal=False,
            failure_category=category,
            artifact_kind=ArtifactKind.OBSERVATION,
            target_status=KnowledgeStatus.CANDIDATE,
            pattern_confidence=0.30,
            verification_score=0.20,
            environment_fit=env_fit,
            rejection_reason="resource_exhaustion_requires_budget_governance_not_command_pair",
        )

    if integrity.has_ephemeral_scratch:
        return CausalLinkAssessment(
            is_causal=False,
            failure_category=category,
            artifact_kind=ArtifactKind.OBSERVATION,
            target_status=KnowledgeStatus.CANDIDATE,
            pattern_confidence=0.35,
            verification_score=0.25,
            environment_fit=env_fit,
            rejection_reason="recovery_depends_on_ephemeral_session_scratch_path",
        )

    if tool_name != recovery_tool_name and not (
        category == FailureCategory.AGENT_ALREADY_RUNNING and recovery_tool_name == "send_message"
    ):
        return CausalLinkAssessment(
            is_causal=False,
            failure_category=category,
            target_status=KnowledgeStatus.REJECTED,
            rejection_reason="mismatched_tool_without_valid_cross_tool_recovery",
            environment_fit=env_fit,
        )

    evidence: list[str] = []
    failed_tokens = _significant_tokens(failed_action)
    recovery_tokens = _significant_tokens(recovery_action)
    shared_tokens = failed_tokens & recovery_tokens
    union_count = max(1, len(failed_tokens | recovery_tokens))
    jaccard = len(shared_tokens) / union_count
    overlap_min = len(shared_tokens) / max(1, min(len(failed_tokens), len(recovery_tokens)))

    if tool_name in {"read_file", "write_file", "edit_file"}:
        f_path = Path(failed_action.replace("\\", "/"))
        r_path = Path(recovery_action.replace("\\", "/"))
        if f_path.name.lower() != r_path.name.lower():
            return CausalLinkAssessment(
                is_causal=False,
                failure_category=category,
                target_status=KnowledgeStatus.REJECTED,
                rejection_reason="file_operation_targets_different_filename",
                environment_fit=env_fit,
            )
        evidence.append(f"same_target_filename:{f_path.name}")
        overlap_score = 0.85
    elif tool_name == "invoke_subagent":
        type_re = re.compile(r'"TypeName"\s*:\s*"([^"]+)"', re.IGNORECASE)
        m_fail = type_re.search(failed_action)
        m_rec = type_re.search(recovery_action)
        if m_fail and m_rec and m_fail.group(1).lower() != m_rec.group(1).lower():
            return CausalLinkAssessment(
                is_causal=False,
                failure_category=category,
                target_status=KnowledgeStatus.REJECTED,
                rejection_reason="subagent_recovery_switched_to_unrelated_role",
                environment_fit=env_fit,
            )
        if category == FailureCategory.TOOL_INVOCATION_REJECTED and '"Model"' in recovery_action:
            evidence.append("explicit_model_parameter_added_for_same_role")
            overlap_score = 0.88
        elif overlap_min >= 0.5:
            evidence.append("shared_subagent_invocation_target")
            overlap_score = round(overlap_min, 3)
        else:
            return CausalLinkAssessment(
                is_causal=False,
                failure_category=category,
                target_status=KnowledgeStatus.REJECTED,
                rejection_reason="insufficient_subagent_causal_overlap",
                environment_fit=env_fit,
            )
    else:
        if category == FailureCategory.SYNTAX_ERROR:
            if len(shared_tokens) < 2 or overlap_min < 0.45:
                return CausalLinkAssessment(
                    is_causal=False,
                    failure_category=category,
                    target_status=KnowledgeStatus.REJECTED,
                    rejection_reason="syntax_error_followed_by_unrelated_command",
                    environment_fit=env_fit,
                )
            evidence.append(f"syntax_repaired_on_shared_tokens:{','.join(sorted(shared_tokens)[:4])}")
            overlap_score = min(0.90, 0.50 + 0.40 * overlap_min)
        elif category == FailureCategory.INVALID_ARGUMENT:
            if len(shared_tokens) < 2 or overlap_min < 0.45:
                return CausalLinkAssessment(
                    is_causal=False,
                    failure_category=category,
                    target_status=KnowledgeStatus.REJECTED,
                    rejection_reason="invalid_argument_followed_by_different_tool_target",
                    environment_fit=env_fit,
                )
            evidence.append(f"cli_flag_corrected_for_same_command:{','.join(sorted(shared_tokens)[:4])}")
            overlap_score = min(0.92, 0.55 + 0.35 * overlap_min)
        elif category == FailureCategory.MISSING_DEPENDENCY:
            stem_match = any(
                (ft in rt or rt in ft) and len(min(ft, rt, key=len)) >= 3
                for ft in failed_tokens
                for rt in recovery_tokens
            )
            if not stem_match or step_distance > 2:
                return CausalLinkAssessment(
                    is_causal=False,
                    failure_category=category,
                    target_status=KnowledgeStatus.CANDIDATE,
                    rejection_reason="missing_dependency_without_domain_equivalent_command",
                    environment_fit=env_fit,
                )
            evidence.append("missing_binary_replaced_by_domain_equivalent_at_immediate_step")
            overlap_score = 0.76
        else:
            if len(shared_tokens) < 2 or (overlap_min < 0.40 and jaccard < 0.25):
                return CausalLinkAssessment(
                    is_causal=False,
                    failure_category=category,
                    target_status=KnowledgeStatus.REJECTED,
                    rejection_reason="unrelated_subsequent_command_low_token_overlap",
                    environment_fit=env_fit,
                )
            evidence.append(f"shared_command_target_tokens:{','.join(sorted(shared_tokens)[:4])}")
            overlap_score = min(0.88, 0.45 + 0.40 * overlap_min)

    proximity_bonus = 0.06 if step_distance == 1 else (0.03 if step_distance == 2 else 0.0)
    test_bonus = 0.07 if tests_executed else 0.0
    specificity_bonus = 0.04 if category != FailureCategory.UNKNOWN_FAILURE else -0.10

    raw_conf = overlap_score * 0.78 + 0.10 + proximity_bonus + test_bonus + specificity_bonus
    pattern_conf = round(max(0.45, min(0.95, raw_conf)), 4)
    if abs(pattern_conf - 0.92) < 1e-3:
        pattern_conf = 0.91

    verif_score = round(
        min(0.95, (0.62 if step_distance <= 2 else 0.52) + (0.20 if tests_executed else 0.0) + (0.08 if len(shared_tokens) >= 2 else 0.0)),
        4,
    )

    is_strong = (
        category != FailureCategory.UNKNOWN_FAILURE
        and pattern_conf >= 0.72
        and verif_score >= 0.60
    )
    target_status = KnowledgeStatus.VERIFIED if is_strong else KnowledgeStatus.VALIDATED
    evidence.append(f"step_distance={step_distance}")
    if tests_executed:
        evidence.append("session_automated_tests_executed")

    return CausalLinkAssessment(
        is_causal=True,
        failure_category=category,
        artifact_kind=ArtifactKind.RECOVERY_RULE,
        target_status=target_status,
        pattern_confidence=pattern_conf,
        verification_score=verif_score,
        environment_fit=env_fit,
        evidence_reasons=evidence,
    )
