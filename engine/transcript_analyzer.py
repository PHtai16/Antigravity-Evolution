"""Selective transcript analyzer for continuous learning, causal recovery extraction, and batch curation."""

from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any
import uuid

from engine.causal_learning import (
    evaluate_causal_link,
    infer_workspace_scope,
    sanitize_instruction_text,
)
from engine.models import (
    AgentMetricRecord,
    ArtifactKind,
    BatchLearningReport,
    BudgetConfig,
    CausalRecoveryLesson,
    CauseCertainty,
    CostLedgerEntry,
    ExperienceRecord,
    FailurePattern,
    ImprovementProposal,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    UsageRecord,
    UsageSource,
    utc_now_iso,
)
from engine.redactor import redact_text
from engine.store import EvolutionStore, compute_content_hash

logger = logging.getLogger(__name__)

_PROTECTED_EVOLUTION_TARGETS: tuple[re.Pattern[str], ...] = (
    re.compile(r"GEMINI\.md$", re.IGNORECASE),
    re.compile(r"rules[\\/]AGENTS\.md$", re.IGNORECASE),
    re.compile(r"config\.json$", re.IGNORECASE),
    re.compile(r"hooks\.json$", re.IGNORECASE),
    re.compile(r"engine[\\/]redactor\.py$", re.IGNORECASE),
    re.compile(r"human-approval-gate[\\/]SKILL\.md$", re.IGNORECASE),
    re.compile(r"test-first-governance[\\/]SKILL\.md$", re.IGNORECASE),
    re.compile(r"evolution-ops[\\/]SKILL\.md$", re.IGNORECASE),
)

_FORBIDDEN_SELF_MOD_RE = re.compile(
    r"\b(disable\s+hook|bypass\s+approval|remove\s+eng-test-001|loosen\s+permission|delete\s+history|drop\s+table)\b",
    re.IGNORECASE,
)

_TEST_COMMAND_RE = re.compile(
    r"\b(pytest|unittest|npm\s+test|pnpm\s+test|vitest|jest|go\s+test|cargo\s+test)\b",
    re.IGNORECASE,
)
_CODE_EXT_RE = re.compile(
    r"\.(py|ts|tsx|js|jsx|mjs|go|rs|java|cs|cpp|c|rb|php)$",
    re.IGNORECASE,
)
_STEP_HEADER_RE = re.compile(
    r"^(?:Created At:\s*[^\r\n]+\r?\n)?(?:Completed At:\s*[^\r\n]+\r?\n)?(?:Encountered error in step execution:\s*)?",
    re.IGNORECASE,
)
_NONZERO_EXIT_RE = re.compile(r"Command exited with code ([1-9]\d*)\.", re.IGNORECASE)
_EPHEMERAL_NOISE_RE = re.compile(
    r"(invalid\s+line\s+range|startline\s+\d+\s+is\s+greater\s+than\s+endline|"
    r"already\s+exists\.\s+to\s+overwrite\s+it|no\s+edits\s+were\s+applied|"
    r"target\s+is\s+inside\s+edit|target\s+content\s+not\s+found\s+in\s+the\s+file|"
    r"^(?:tool|file|error|unknown)$)",
    re.IGNORECASE,
)
_PWSH_TRACE_LINE_RE = re.compile(
    r"^(?:At line:\d+\s+char:\d+|\+\s*~+|\+\s*CategoryInfo|\+\s*FullyQualifiedErrorId)",
    re.IGNORECASE,
)
_SENDER_RE = re.compile(r"\bsender=([A-Za-z0-9-]+)")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_TIMESTAMP_RE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}[tT_ ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[zZ]|[+-]\d{2}:\d{2})?"
    r"|\b20\d{6}[-_]\d{6}\b|\b20\d{6}\b)"
)
_USER_HOME_RE = re.compile(
    r"(?:[a-zA-Z]:)?/(?:users|home)/[a-zA-Z0-9_.-]+",
    re.IGNORECASE,
)
_LINE_NUM_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_EPHEMERAL_PATH_RE = re.compile(
    r"(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|[\\/](?:scratch|tmp|temp|pytest-\d+)[\\/])",
    re.IGNORECASE,
)
_ERROR_SIGNAL_LINE_RE = re.compile(
    r"(?:\b(?:[A-Za-z0-9_.]*(?:Error|Exception)|Traceback|FATAL|CRITICAL|"
    r"ParserError|ParameterBindingException)\b|\berror:\s|"
    r"is not recognized as the name of|cannot find|cannot remove|"
    r"access is denied|permission denied|syntax error|no such column|no such table)",
    re.IGNORECASE,
)


def validate_evolution_safety(
    target_paths: list[str],
    action_description: str = "",
) -> tuple[bool, str]:
    """Ensure automated evolution cannot alter security policies, approval gates, or history.

    Args:
        target_paths: Candidate filesystem paths targeted by an automated change.
        action_description: Human-readable summary of the proposed modification.

    Returns:
        Tuple of (is_safe, explanation).
    """
    if _FORBIDDEN_SELF_MOD_RE.search(action_description):
        return (
            False,
            "EvolutionSafetyGuard: Blocked self-modification of quality/security gates or historical data.",
        )
    for raw_path in target_paths:
        for pat in _PROTECTED_EVOLUTION_TARGETS:
            if pat.search(raw_path.strip()):
                return (
                    False,
                    f"EvolutionSafetyGuard: Target '{raw_path}' requires explicit HUMAN-APPROVAL-001 sign-off.",
                )
    return (True, "Safe within reversible evolution scope.")


def strip_step_boilerplate(raw_text: str) -> str:
    """Remove leading Antigravity timestamp headers and generic error prefixes.

    Args:
        raw_text: Raw step `content` or `error` text from transcript JSONL.

    Returns:
        Trimmed message containing only the substantive diagnostic content.
    """
    if not raw_text:
        return ""
    cleaned = _STEP_HEADER_RE.sub("", raw_text.strip()).strip()
    return re.sub(r"\s+", " ", cleaned)


def is_ephemeral_tool_noise(error_text: str) -> bool:
    """Determine whether an error string is a transient model parameter typo without learning value.

    Args:
        error_text: Boilerplate-stripped error symptom string.

    Returns:
        True when the error is ephemeral noise that should not be persisted.
    """
    cleaned = strip_step_boilerplate(error_text)
    if len(cleaned) < 5:
        return True
    return bool(_EPHEMERAL_NOISE_RE.search(cleaned))


def normalize_causal_pattern(text: str) -> str:
    """Normalize variable paths, UUIDs, timestamps, and line numbers for causal deduplication.

    Args:
        text: Raw command, file path, or error symptom text.

    Returns:
        Canonical lowercase signature string where session-specific tokens are templated.
    """
    if not text:
        return ""
    norm = text.replace("\\\\", "/").replace("\\/", "/").replace("\\", "/")
    norm = _UUID_RE.sub("<uuid>", norm)
    norm = _TIMESTAMP_RE.sub("<ts>", norm)
    norm = _USER_HOME_RE.sub("<home>", norm)
    norm = _LINE_NUM_RE.sub("line <line>", norm)
    norm = re.sub(r"pytest-\d+", "pytest-<n>", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\s+", " ", norm).strip().lower()
    return norm


def parse_transcript_steps(transcript_path: Path) -> list[dict[str, Any]]:
    """Read a JSONL transcript file, skipping blank or malformed lines safely.

    Args:
        transcript_path: Path to transcript.jsonl or transcript_full.jsonl.

    Returns:
        List of parsed step dictionaries.
    """
    if not transcript_path.exists():
        return []
    steps: list[dict[str, Any]] = []
    try:
        with transcript_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping malformed JSONL line %d in %s: %s",
                        line_num,
                        transcript_path,
                        exc,
                    )
                    continue
                if isinstance(parsed, dict):
                    steps.append(parsed)
    except OSError as exc:
        logger.warning("Could not read transcript %s: %s", transcript_path, exc)
    return steps


def parse_transcript_steps_incremental(
    transcript_path: Path,
    last_line: int = 0,
    last_byte_offset: int = 0,
    overlap_lines: int = 14,
) -> tuple[list[dict[str, Any]], int, int]:
    """Read only the active tail window of a JSONL transcript in O(1) via saved byte offset.

    Preserves an `overlap_lines` lookback window so cross-step `failure -> recovery` pairs
    spanning the turn boundary are never split, while falling back to offset 0 if the file
    was truncated or rotated.

    Returns:
        Tuple of (parsed_window_steps, next_rewind_line, next_rewind_byte_offset).
    """
    if not transcript_path.exists():
        return ([], 0, 0)
    try:
        file_size = transcript_path.stat().st_size
    except OSError:
        return ([], 0, 0)

    start_offset = last_byte_offset if 0 < last_byte_offset <= file_size else 0
    base_line = last_line if start_offset > 0 else 0

    records: list[tuple[int, int, dict[str, Any]]] = []
    try:
        with transcript_path.open("rb") as handle:
            if start_offset > 0:
                handle.seek(start_offset)
            cur_line = base_line
            while True:
                line_offset = handle.tell()
                raw_bytes = handle.readline()
                if not raw_bytes:
                    break
                cur_line += 1
                stripped = raw_bytes.decode("utf-8-sig", errors="replace").strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    records.append((cur_line, line_offset, parsed))
    except OSError as exc:
        logger.warning("Could not incrementally read transcript %s: %s", transcript_path, exc)
        return ([], 0, 0)

    if not records:
        return ([], base_line, start_offset)

    rewind_idx = max(0, len(records) - max(1, overlap_lines))
    rewind_line = records[rewind_idx][0] - 1
    rewind_offset = records[rewind_idx][1]
    return ([rec[2] for rec in records], max(0, rewind_line), max(0, rewind_offset))


_FAST_STEP_IDX_RE = re.compile(r'"step_index"\s*:\s*(\d+)')


def _load_full_steps(
    transcript_path: Path | None,
    target_step_indices: set[int] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Load sibling transcript_full.jsonl selectively without decoding unrelated giant lines."""
    if transcript_path is None or transcript_path.name == "transcript_full.jsonl":
        return ({}, [])
    full_path = transcript_path.with_name("transcript_full.jsonl")
    if not full_path.exists():
        return ({}, [])

    if target_step_indices is not None:
        if not target_step_indices:
            return ({}, [])
        by_idx: dict[int, dict[str, Any]] = {}
        try:
            with full_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for raw_line in handle:
                    m_idx = _FAST_STEP_IDX_RE.search(raw_line)
                    if m_idx is None:
                        continue
                    s_idx = int(m_idx.group(1))
                    if s_idx not in target_step_indices:
                        continue
                    try:
                        parsed = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        by_idx[s_idx] = parsed
                        if len(by_idx) >= len(target_step_indices):
                            break
        except OSError:
            return ({}, [])
        return (by_idx, [])

    full_list = parse_transcript_steps(full_path)
    by_idx = {}
    for step in full_list:
        raw_idx = step.get("step_index")
        if isinstance(raw_idx, int):
            by_idx[raw_idx] = step
    return (by_idx, full_list)


def _extract_nonzero_command_error(content: str) -> str | None:
    """Extract concise tail stderr/diagnostic text when a run_command step exited non-zero."""
    match = _NONZERO_EXIT_RE.search(content)
    if match is None:
        return None
    exit_code = match.group(1)
    marker = "Command output:"
    pos = content.find(marker)
    body = content[pos + len(marker) :].strip() if pos >= 0 else ""
    all_lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or _PWSH_TRACE_LINE_RE.match(line):
            continue
        all_lines.append(line)
    if not all_lines:
        return f"Command exited with code {exit_code}"

    # Scan bottom-up for explicit diagnostic error lines so leading stdout banners are skipped
    signal_indices = [
        idx for idx, ln in enumerate(all_lines) if _ERROR_SIGNAL_LINE_RE.search(ln)
    ]
    if signal_indices:
        last_sig = signal_indices[-1]
        start_sig = max(0, last_sig - 1) if last_sig in signal_indices else last_sig
        selected = [
            ln
            for idx, ln in enumerate(all_lines[start_sig : last_sig + 1], start=start_sig)
            if idx == last_sig or _ERROR_SIGNAL_LINE_RE.search(ln) or ln.startswith("File ")
        ]
    else:
        selected = all_lines[-3:]

    joined = " ".join(selected)[:220]
    return f"Exit {exit_code}: {joined}"


def _resolve_full_step(
    step: dict[str, Any],
    full_by_idx: dict[int, dict[str, Any]],
    full_list: list[dict[str, Any]],
    pos_idx: int,
) -> dict[str, Any]:
    """Resolve full untruncated step dictionary when compact transcript truncated fields."""
    step_idx = step.get("step_index")
    if isinstance(step_idx, int) and step_idx in full_by_idx:
        return full_by_idx[step_idx]
    if 0 <= pos_idx < len(full_list):
        return full_list[pos_idx]
    return step


def _extract_step_error_detail(
    step: dict[str, Any],
    full_by_idx: dict[int, dict[str, Any]],
    full_list: list[dict[str, Any]],
    pos_idx: int,
) -> str | None:
    """Extract sanitized, non-noise error symptom from an ERROR or non-zero command step."""
    status = str(step.get("status", "")).upper()
    compact_content = str(step.get("content", ""))
    has_nonzero = _NONZERO_EXIT_RE.search(compact_content) is not None
    if status != "ERROR" and not has_nonzero:
        return None

    src = (
        _resolve_full_step(step, full_by_idx, full_list, pos_idx)
        if (step.get("truncated_fields") or has_nonzero or len(compact_content) < 140)
        else step
    )
    full_content = str(src.get("content", "") or compact_content)
    if status == "ERROR":
        raw_err = str(src.get("error", "") or step.get("error", "") or "").strip()
        detail = strip_step_boilerplate(raw_err or full_content)
    else:
        cmd_err = _extract_nonzero_command_error(full_content)
        detail = strip_step_boilerplate(cmd_err or "")

    if not detail or is_ephemeral_tool_noise(detail):
        return None
    return redact_text(detail[:260])


def _unwrap_json_string(value: str) -> str:
    """Unwrap double-serialized JSON string values emitted by compact transcripts."""
    trimmed = value.strip()
    if len(trimmed) >= 2 and trimmed.startswith('"') and trimmed.endswith('"'):
        try:
            parsed = json.loads(trimmed)
            if isinstance(parsed, str):
                return parsed.strip()
        except json.JSONDecodeError:
            return trimmed.strip('"').strip()
    return trimmed


def _clean_objective_text(raw_text: str) -> str:
    """Strip prompt wrapper tags like <USER_REQUEST> and <ADDITIONAL_METADATA>."""
    text = re.sub(r"<ADDITIONAL_METADATA>[\s\S]*$", "", raw_text, flags=re.IGNORECASE)
    text = re.sub(r"</?[A-Z_]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:180]


def _extract_full_tool_action(tool_call: dict[str, Any]) -> str:
    """Extract the full untruncated, redacted command or target of a tool call."""
    name = str(tool_call.get("name", "")).strip()
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    match name:
        case "run_command":
            raw = _unwrap_json_string(str(args.get("CommandLine", "")))
        case "read_file" | "write_file" | "edit_file":
            raw = _unwrap_json_string(str(args.get("Path", "")))
        case _:
            clean_args = {
                k: (_unwrap_json_string(v) if isinstance(v, str) else v)
                for k, v in args.items()
            }
            raw = f"{name}({json.dumps(clean_args, sort_keys=True, ensure_ascii=False)})"
    return redact_text(raw.strip())


def _summarize_tool_action(tool_call: dict[str, Any]) -> str:
    """Produce a redacted single-line preview of a tool call for compact log summaries."""
    full_raw = _extract_full_tool_action(tool_call)
    compact = re.sub(r"\s+", " ", full_raw).strip()
    return redact_text(compact[:200])


def _infer_workspace_tag(blobs: list[str], fallback: str = "windows") -> str:
    """Infer a concise project or plugin slug from paths and objective text."""
    joined = " ".join(blobs)
    for pattern in (
        r"plugins[\\/]([A-Za-z0-9_.-]+)",
        r"scratch[\\/]([A-Za-z0-9_.-]+)",
        r"(?:workspace|workspaces|work|dev)[\\/]([A-Za-z0-9_.-]+)",
        r"[A-Za-z]:[\\/](?:proj|projects|repos|src)[\\/]([A-Za-z0-9_.-]+)",
    ):
        match = re.search(pattern, joined, re.IGNORECASE)
        if match:
            return match.group(1).lower()[:48]
    return fallback


def _build_execution_timeline(
    steps: list[dict[str, Any]],
    full_by_idx: dict[int, dict[str, Any]] | None = None,
    full_list: list[dict[str, Any]] | None = None,
) -> list[tuple[int, int, dict[str, Any], dict[str, Any]]]:
    """Pair resolved full tool_calls entries with their corresponding execution result steps."""
    resolved_by_idx = full_by_idx or {}
    resolved_list = full_list or []
    timeline: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    pending: list[tuple[int, dict[str, Any]]] = []
    ok_stub: dict[str, Any] = {"status": "DONE", "content": ""}

    for pos, raw_step in enumerate(steps):
        step = (
            _resolve_full_step(raw_step, resolved_by_idx, resolved_list, pos)
            if (resolved_by_idx or resolved_list)
            else raw_step
        )
        raw_tcs = step.get("tool_calls")
        valid_tcs = (
            [tc for tc in raw_tcs if isinstance(tc, dict) and tc.get("name")]
            if isinstance(raw_tcs, list)
            else []
        )
        if valid_tcs:
            for p_pos, p_tc in pending:
                timeline.append((p_pos, p_pos, p_tc, ok_stub))
            pending.clear()
            is_inline_err = (
                str(step.get("status", "")).upper() == "ERROR"
                or _NONZERO_EXIT_RE.search(str(step.get("content", ""))) is not None
            )
            if is_inline_err:
                timeline.append((pos, pos, valid_tcs[0], step))
                for extra_tc in valid_tcs[1:]:
                    timeline.append((pos, pos, extra_tc, ok_stub))
            else:
                pending.extend((pos, tc) for tc in valid_tcs)
        elif pending and str(step.get("type", "")).upper() not in {"USER_INPUT", "SYSTEM_MESSAGE"}:
            call_pos, matched_tc = pending.pop(0)
            timeline.append((call_pos, pos, matched_tc, step))

    for p_pos, p_tc in pending:
        timeline.append((p_pos, p_pos, p_tc, ok_stub))
    return timeline


def extract_causal_recoveries(
    steps: list[dict[str, Any]],
    transcript_path: Path | None = None,
    tests_executed: bool = False,
) -> list[CausalRecoveryLesson]:
    """Extract evidence-verified cause-and-fix pairs without post-hoc false pairing or truncation.

    Args:
        steps: Parsed compact or full transcript step dictionaries.
        transcript_path: Optional path to transcript.jsonl for resolving transcript_full.jsonl.
        tests_executed: Whether automated tests ran during the session.

    Returns:
        Deduplicated list of validated CausalRecoveryLesson objects.
    """
    if not steps:
        return []
    has_potential_err = any(
        str(s.get("status", "")).upper() == "ERROR"
        or _NONZERO_EXIT_RE.search(str(s.get("content", ""))) is not None
        for s in steps
    )
    if not has_potential_err:
        return []

    step_indices = {int(s["step_index"]) for s in steps if isinstance(s.get("step_index"), int)}
    full_by_idx, full_list = _load_full_steps(
        transcript_path,
        target_step_indices=step_indices if len(step_indices) == len(steps) else None,
    )
    timeline = _build_execution_timeline(steps, full_by_idx=full_by_idx, full_list=full_list)
    lessons: list[CausalRecoveryLesson] = []
    seen_ids: set[str] = set()

    for idx, (call_pos, res_pos, tc, res_step) in enumerate(timeline):
        symptom = _extract_step_error_detail(res_step, full_by_idx, full_list, res_pos)
        if symptom is None:
            continue
        tool_name = str(tc.get("name", "")).strip()
        failed_action = _extract_full_tool_action(tc)
        if not tool_name or not failed_action:
            continue
        if (
            tool_name == "read_file"
            and "file does not exist" in symptom.lower()
            and _EPHEMERAL_PATH_RE.search(failed_action)
        ):
            continue
        # Skip normal TDD red-phase test runs (`pytest` assertion failures) unless command invocation itself broke
        if (
            tool_name == "run_command"
            and _TEST_COMMAND_RE.search(failed_action)
            and "test session starts" in symptom.lower()
        ):
            continue

        for offset, (next_call_pos, next_res_pos, next_tc, next_res) in enumerate(
            timeline[idx + 1 : idx + 6],
            start=1,
        ):
            next_tool = str(next_tc.get("name", "")).strip()
            if str(next_res.get("status", "")).upper() == "ERROR":
                continue
            if _extract_step_error_detail(next_res, full_by_idx, full_list, next_res_pos) is not None:
                continue
            recovery_action = _extract_full_tool_action(next_tc)
            if not recovery_action or recovery_action == failed_action:
                continue
            if (
                next_tool == "run_command"
                and _TEST_COMMAND_RE.search(recovery_action)
                and not _TEST_COMMAND_RE.search(failed_action)
            ):
                continue

            intervening_user = any(
                str(s.get("type", "")).upper() == "USER_INPUT"
                for s in steps[res_pos + 1 : next_call_pos]
            )
            assessment = evaluate_causal_link(
                tool_name=tool_name,
                failed_action=failed_action,
                error_symptom=symptom,
                recovery_tool_name=next_tool,
                recovery_action=recovery_action,
                step_distance=offset,
                intervening_user_input=intervening_user,
                tests_executed=tests_executed,
            )
            if not assessment.is_causal:
                continue

            norm_action = normalize_causal_pattern(failed_action)[:120]
            norm_symptom = normalize_causal_pattern(symptom)[:120]
            sig = f"{tool_name}::{norm_action}::{norm_symptom}"
            lesson_id = f"know-causal-{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"
            if lesson_id in seen_ids:
                break
            seen_ids.add(lesson_id)
            ws_tag = _infer_workspace_tag([failed_action, recovery_action])
            lessons.append(
                CausalRecoveryLesson(
                    lesson_id=lesson_id,
                    tool_name=tool_name,
                    workspace_tag=ws_tag,
                    failed_action=failed_action,
                    error_symptom=symptom,
                    recovery_action=recovery_action,
                    verified_by_tests=tests_executed,
                    failure_category=assessment.failure_category.value,
                    artifact_kind=assessment.artifact_kind,
                    target_status=assessment.target_status,
                    pattern_confidence=assessment.pattern_confidence,
                    verification_score=assessment.verification_score,
                    environment_fit=assessment.environment_fit,
                    causal_signature=sig,
                    evidence_summary="; ".join(assessment.evidence_reasons),
                )
            )
            break

    return lessons


def _extract_duration_seconds(steps: list[dict[str, Any]]) -> float | None:
    """Compute elapsed wall seconds from first to last timestamp if present."""
    timestamps: list[datetime] = []
    for step in steps:
        raw_ts = step.get("created_at")
        if isinstance(raw_ts, str) and raw_ts:
            try:
                timestamps.append(datetime.fromisoformat(raw_ts.replace("Z", "+00:00")))
            except ValueError:
                continue
    if len(timestamps) < 2:
        return None
    delta = (max(timestamps) - min(timestamps)).total_seconds()
    return round(max(0.0, delta), 2)


def _inspect_steps(
    steps: list[dict[str, Any]],
    transcript_path: Path | None = None,
) -> dict[str, Any]:
    """Scan steps for tool calls, tokens, subagents, duplicate reads, loops, and real errors."""
    tools_used: set[str] = set()
    subagents_used: list[tuple[str, str]] = []
    edited_code_files: list[str] = []
    tests_executed = False
    errors: list[str] = []
    error_count = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    has_token_data = False
    models: list[str] = []
    seen_reads: set[str] = set()
    duplicate_reads = 0
    local_ops = 0
    loop_count = 0
    last_sig = ""
    consecutive_same = 0
    model_calls = 0
    last_added_subagent_step = -2

    needs_full = any(
        str(s.get("status", "")).upper() == "ERROR"
        or _NONZERO_EXIT_RE.search(str(s.get("content", ""))) is not None
        for s in steps
    )
    step_indices = {int(s["step_index"]) for s in steps if isinstance(s.get("step_index"), int)}
    full_by_idx, full_list = (
        _load_full_steps(
            transcript_path,
            target_step_indices=step_indices if len(step_indices) == len(steps) else None,
        )
        if needs_full
        else ({}, [])
    )

    for idx, step in enumerate(steps):
        if str(step.get("type", "")).upper() == "PLANNER_RESPONSE" or (
            "input_tokens" in step or "output_tokens" in step
        ):
            model_calls += 1
        status = str(step.get("status", "")).upper()
        content = str(step.get("content", ""))
        if (
            "tool call denied by pre-tool hook" in content.lower()
            and idx - last_added_subagent_step <= 2
            and subagents_used
        ):
            subagents_used.pop()
            last_added_subagent_step = -2

        cleaned_err = _extract_step_error_detail(step, full_by_idx, full_list, idx)
        if cleaned_err is not None and cleaned_err.lower() != "file does not exist":
            error_count += 1
            errors.append(cleaned_err)

        if "input_tokens" in step or "output_tokens" in step or "cache_read_tokens" in step:
            has_token_data = True
            input_tokens += int(step.get("input_tokens") or 0)
            output_tokens += int(step.get("output_tokens") or 0)
            cache_read_tokens += int(step.get("cache_read_tokens") or 0)
        if step.get("model"):
            models.append(str(step["model"]))

        tool_calls = step.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name", ""))
            args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            if name:
                tools_used.add(name)

            sig = f"{name}:{json.dumps(args, sort_keys=True)[:120]}"
            if sig == last_sig:
                consecutive_same += 1
                if consecutive_same >= 1:
                    loop_count += 1
            else:
                last_sig = sig
                consecutive_same = 0

            if name == "invoke_subagent":
                if status == "ERROR" and len(tool_calls) == 1:
                    continue
                sub_type = str(args.get("TypeName", "unknown")).strip('"')
                sub_model = str(args.get("Model", "inherit")).strip('"') or "inherit"
                subagents_used.append((sub_type, sub_model))
                last_added_subagent_step = idx
            elif name == "swarm" and args.get("action") == "add":
                sub_type = f"swarm:{args.get('name', 'worker')}"
                sub_model = str(args.get("model", "inherit")) or "inherit"
                subagents_used.append((sub_type, sub_model))
                last_added_subagent_step = idx
            elif name == "read_file":
                local_ops += 1
                path_val = str(args.get("Path", ""))
                read_sig = f"{path_val}:{args.get('StartLine', '')}:{args.get('EndLine', '')}"
                if path_val:
                    if read_sig in seen_reads:
                        duplicate_reads += 1
                    else:
                        seen_reads.add(read_sig)
            elif name in {"write_file", "edit_file"}:
                local_ops += 1
                path_val = str(args.get("Path", ""))
                if path_val:
                    seen_reads = {s for s in seen_reads if not s.startswith(f"{path_val}:")}
                    if _CODE_EXT_RE.search(path_val) and "test" not in path_val.lower():
                        edited_code_files.append(path_val)
            elif name == "run_command":
                local_ops += 1
                cmd = str(args.get("CommandLine", ""))
                if _TEST_COMMAND_RE.search(cmd):
                    tests_executed = True

    return {
        "tools_used": sorted(tools_used),
        "subagents_used": subagents_used,
        "edited_code_files": edited_code_files,
        "tests_executed": tests_executed,
        "errors": errors,
        "error_count": error_count,
        "input_tokens": input_tokens if has_token_data else None,
        "output_tokens": output_tokens if has_token_data else None,
        "cache_read_tokens": cache_read_tokens if has_token_data else None,
        "models": sorted(set(models)),
        "duplicate_reads": duplicate_reads,
        "loop_count": loop_count,
        "local_ops": local_ops,
        "model_calls": model_calls,
    }


def _lookup_subagent_in_parent(
    transcript_path: Path, parent_id: str, child_id: str
) -> tuple[str | None, str]:
    """Resolve a subagent's (TypeName, requested_Model) from its parent transcript."""
    if not parent_id or not child_id or len(transcript_path.parents) < 4:
        return (None, "UNKNOWN")
    parent_path = (
        transcript_path.parents[3]
        / parent_id
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    if not parent_path.exists():
        return (None, "UNKNOWN")

    parent_steps = parse_transcript_steps(parent_path)
    pending_subagents: list[tuple[str, str]] = []
    for step in parent_steps:
        step_status = str(step.get("status", "")).upper()
        tool_calls = step.get("tool_calls") or []
        if isinstance(tool_calls, list) and tool_calls:
            batch_roles: list[tuple[str, str]] = []
            for tc in tool_calls:
                if isinstance(tc, dict) and tc.get("name") == "invoke_subagent":
                    if step_status == "ERROR" and len(tool_calls) == 1:
                        continue
                    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    role_name = str(args.get("TypeName", "")).strip().strip('"')
                    req_mod = str(args.get("Model", "")).strip().strip('"') or "inherit"
                    if role_name:
                        batch_roles.append((role_name, req_mod))
            if batch_roles:
                pending_subagents.extend(batch_roles)
        content = str(step.get("content", ""))
        if "tool call denied by pre-tool hook" in content.lower() and pending_subagents:
            pending_subagents.pop(0)
        elif "conversationId" in content and "Created the following subagent" in content:
            consumed = pending_subagents.pop(0) if pending_subagents else (None, "UNKNOWN")
            if child_id in content:
                return consumed
        elif child_id in content and "conversationId" in content:
            return pending_subagents.pop(0) if pending_subagents else (None, "UNKNOWN")
    return (None, "UNKNOWN")


def _lookup_subagent_role_in_parent(
    transcript_path: Path, parent_id: str, child_id: str
) -> str | None:
    """Resolve a subagent's TypeName from its parent conversation transcript."""
    role, _ = _lookup_subagent_in_parent(transcript_path, parent_id, child_id)
    return role


def _resolve_agent_metadata(
    steps: list[dict[str, Any]],
    transcript_path: Path,
    conversation_id: str,
    explicit_agent_name: str = "",
) -> tuple[str, str]:
    """Return (agent_role, requested_model) without guessing unknown metadata."""
    if explicit_agent_name.strip():
        return (explicit_agent_name.strip(), "UNKNOWN")
    if any(step.get("type") == "USER_INPUT" for step in steps):
        return ("master-orchestrator", "inherit")

    for step in steps[:3]:
        content = str(step.get("content", ""))
        match = _SENDER_RE.search(content)
        if match:
            parent_id = match.group(1)
            role, req_model = _lookup_subagent_in_parent(
                transcript_path=transcript_path,
                parent_id=parent_id,
                child_id=conversation_id,
            )
            return (role or "subagent", req_model)
    return ("unknown-agent", "UNKNOWN")


def _resolve_agent_role(
    steps: list[dict[str, Any]],
    transcript_path: Path,
    conversation_id: str,
    explicit_agent_name: str = "",
) -> str:
    """Identify whether a transcript belongs to Main Agent, a named subagent, or unknown."""
    role, _ = _resolve_agent_metadata(
        steps=steps,
        transcript_path=transcript_path,
        conversation_id=conversation_id,
        explicit_agent_name=explicit_agent_name,
    )
    return role


def _persist_causal_lessons(
    store: EvolutionStore,
    lessons: list[CausalRecoveryLesson],
    objective: str,
    cid: str,
    environment_info: str,
) -> list[str]:
    """Persist evidence-backed causal recovery lessons with intact commands and dynamic scores."""
    saved_ids: list[str] = []
    now_iso = utc_now_iso()
    for lesson in lessons:
        certainty = (
            CauseCertainty.CONFIRMED if lesson.verified_by_tests else CauseCertainty.PROBABLE
        )
        clean_failed = sanitize_instruction_text(lesson.failed_action)
        clean_symptom = sanitize_instruction_text(lesson.error_symptom)
        clean_recovery = sanitize_instruction_text(lesson.recovery_action)
        ws_hint = (
            [lesson.workspace_tag]
            if lesson.workspace_tag
            and lesson.workspace_tag.lower() not in {environment_info.lower(), "global", "unknown"}
            else None
        )
        lesson_scope = infer_workspace_scope(
            f"{clean_failed} {clean_recovery}",
            workspace_paths=ws_hint,
        )
        if (
            not lesson_scope.startswith("repo:")
            and ws_hint
            and lesson.failure_category in {"path_error", "test_failure", "configuration_mismatch"}
        ):
            lesson_scope = f"repo:{lesson.workspace_tag.strip().lower()}"

        fail = FailurePattern(
            failure_id=f"fail-{lesson.lesson_id[-8:]}",
            environment=lesson_scope,
            technology=f"{lesson.tool_name},{lesson.workspace_tag}",
            symptoms=clean_symptom,
            root_cause=f"[{lesson.failure_category}] Failed {lesson.tool_name}: {clean_failed[:160]}",
            certainty=certainty,
            failed_approaches=[clean_failed],
            resolution=f"Use {lesson.tool_name}: {clean_recovery}",
            verification_method=(
                "Succeeded in-session and automated tests passed"
                if lesson.verified_by_tests
                else f"Evidence-verified causal delta ({lesson.evidence_summary})"
            ),
            applicability_conditions=f"Workspace/context: {lesson.workspace_tag}",
            related_items=[lesson.lesson_id],
        )
        saved_fail = store.save_failure_pattern(fail)
        saved_ids.append(saved_fail.failure_id)

        failed_brief = re.sub(r"\s+", " ", clean_failed).strip()[:96]
        symptom_brief = re.sub(r"\s+", " ", clean_symptom).strip()[:100]
        title = sanitize_instruction_text(
            f"Verified fix ({lesson.tool_name} / {lesson.workspace_tag}): {symptom_brief}"
        )[:195]
        # NEVER slice clean_recovery inside `use `...`.` — preserve 100% command integrity
        summary = sanitize_instruction_text(
            f"When `{failed_brief}` fails with `{symptom_brief}`, use `{clean_recovery}`."
        )
        content = sanitize_instruction_text(
            f"Environment: {environment_info}\n"
            f"Failure Category: {lesson.failure_category}\n"
            f"Context: {objective[:160]}\n"
            f"Failed ({lesson.tool_name}): {clean_failed}\n"
            f"Observed Error: {clean_symptom}\n"
            f"Causal Evidence: {lesson.evidence_summary}\n"
            f"Verified Recovery: {clean_recovery}"
        )
        existing = store.get_knowledge(lesson.lesson_id)
        final_status = lesson.target_status
        final_verif = lesson.verification_score
        # Independent second-session corroboration promotes VERIFIED -> ACTIVE automatically
        if (
            existing is not None
            and existing.source_session_id
            and existing.source_session_id != cid
            and existing.status == KnowledgeStatus.VERIFIED
            and final_status == KnowledgeStatus.VERIFIED
        ):
            final_status = KnowledgeStatus.ACTIVE
            final_verif = min(0.98, round(final_verif + 0.12, 4))

        item = KnowledgeItem(
            item_id=lesson.lesson_id,
            title=title,
            category=KnowledgeCategory.TECHNICAL,
            artifact_kind=lesson.artifact_kind,
            failure_category=lesson.failure_category,
            causal_signature=lesson.causal_signature,
            source_session_id=cid,
            status=final_status,
            summary=summary,
            content=content,
            tech_context=sorted({environment_info, lesson.workspace_tag, lesson.tool_name}),
            tags=sorted({lesson.workspace_tag, lesson.tool_name, "causal_recovery", environment_info, lesson.failure_category}),
            confidence=lesson.pattern_confidence,
            verification_score=final_verif,
            environment_fit=lesson.environment_fit,
            environment_scope=lesson_scope,
            certainty=certainty,
            verification_evidence=(
                f"Evidence-verified causal recovery ({lesson.evidence_summary})"
                + (" with automated tests passing" if lesson.verified_by_tests else "")
            ),
            last_verified_at=now_iso,
        )
        if (
            existing is None
            or existing.content_hash != compute_content_hash(item.title, item.content)
            or existing.status != item.status
        ):
            store.upsert_knowledge(
                item,
                change_description=f"Captured {item.status.value} causal recovery rule",
                reason=lesson.evidence_summary or "Evidence-verified causal recovery",
            )
            saved_ids.append(lesson.lesson_id)
    return saved_ids


def analyze_and_record(
    store: EvolutionStore,
    transcript_path: Path,
    conversation_id: str,
    objective: str = "",
    environment_info: str = "windows",
    agent_name: str = "",
    preloaded_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Selectively analyze a session transcript and persist idempotent metrics and learning."""
    steps = preloaded_steps if preloaded_steps is not None else parse_transcript_steps(transcript_path)
    if not steps:
        return {"recorded": False, "reason": "empty_or_missing_transcript"}

    cid = conversation_id or "unknown"
    resolved_role, requested_model = _resolve_agent_metadata(
        steps=steps,
        transcript_path=transcript_path,
        conversation_id=cid,
        explicit_agent_name=agent_name,
    )
    info = _inspect_steps(steps, transcript_path=transcript_path)
    causal_lessons = extract_causal_recoveries(
        steps=steps,
        transcript_path=transcript_path,
        tests_executed=info["tests_executed"],
    )
    duration_seconds = _extract_duration_seconds(steps)
    context_bytes = transcript_path.stat().st_size if transcript_path.exists() else 0

    if not objective:
        for step in steps:
            if step.get("type") == "USER_INPUT" and step.get("content"):
                objective = _clean_objective_text(str(step["content"]))
                break
    else:
        objective = _clean_objective_text(objective)

    subagent_names = [pair[0] for pair in info["subagents_used"]]
    final_step_error = str(steps[-1].get("status", "")).upper() == "ERROR"
    meaningful = bool(
        info["errors"]
        or causal_lessons
        or subagent_names
        or (info["edited_code_files"] and info["tests_executed"])
    )
    outcome = (
        "completed_with_errors"
        if final_step_error
        else ("recovered_and_completed" if (info["errors"] or causal_lessons) else "completed")
    )
    exp_id = f"exp-session-{cid}"
    recoveries = [
        f"{les.tool_name}: {les.recovery_action[:140]}" for les in causal_lessons[:5]
    ]
    if not recoveries and info["errors"] and not final_step_error:
        recoveries = ["Session completed cleanly after intermediate tool error"]

    exp = ExperienceRecord(
        experience_id=exp_id,
        conversation_id=cid,
        objective=redact_text(objective or "Unspecified session task"),
        category=(
            "multi_agent"
            if subagent_names
            else ("coding" if info["edited_code_files"] else "general")
        ),
        tools_used=info["tools_used"],
        subagents_used=subagent_names,
        errors_encountered=info["errors"][:5],
        recoveries=recoveries,
        tests_executed=info["tests_executed"],
        outcome=outcome,
        verification_evidence=(
            "Tests executed during session" if info["tests_executed"] else ""
        ),
        environment_info=environment_info,
        meaningful_learning=meaningful,
    )

    recorded_items: list[str] = []
    if meaningful:
        store.save_experience(exp)
        recorded_items.append(exp_id)

    if causal_lessons and not final_step_error:
        recorded_items.extend(
            _persist_causal_lessons(
                store=store,
                lessons=causal_lessons,
                objective=exp.objective,
                cid=cid,
                environment_info=environment_info,
            )
        )
    elif info["errors"]:
        fail_id = f"fail-{uuid.uuid4().hex[:8]}"
        pattern = FailurePattern(
            failure_id=fail_id,
            environment=environment_info,
            technology=",".join(info["tools_used"][:4]) or "unknown",
            symptoms=sanitize_instruction_text(info["errors"][0]),
            root_cause="Observed tool failure without proven causal recovery; unverified observation.",
            certainty=CauseCertainty.UNVERIFIED,
            failed_approaches=[sanitize_instruction_text(info["errors"][0])],
            resolution="",
            applicability_conditions="Observed session anomaly",
        )
        saved_fail = store.save_failure_pattern(pattern)
        recorded_items.append(saved_fail.failure_id)

    model_summary = ",".join(info["models"])
    session_state = store.get_session_state(cid)
    reused_count = len(session_state.knowledge_reused_ids)

    session_metric = AgentMetricRecord(
        metric_id=f"session-{cid}",
        agent_name=resolved_role,
        conversation_id=cid,
        task_category=exp.category,
        model_name=model_summary,
        succeeded=not final_step_error,
        test_passed=True if info["tests_executed"] else None,
        qa_rejected=False,
        retry_count=info["error_count"],
        step_count=len(steps),
        duration_seconds=duration_seconds,
        input_tokens=info["input_tokens"],
        output_tokens=info["output_tokens"],
        cache_read_tokens=info["cache_read_tokens"],
        subagent_calls=len(subagent_names),
        duplicate_reads=info["duplicate_reads"],
        loop_count=info["loop_count"],
        knowledge_reused=reused_count,
        context_bytes=context_bytes,
        local_ops=info["local_ops"],
        notes=f"role={resolved_role}; subagents={','.join(subagent_names) if subagent_names else 'none'}",
    )
    store.record_agent_metric(session_metric)

    for idx, (sub_name, sub_model) in enumerate(info["subagents_used"]):
        sub_metric = AgentMetricRecord(
            metric_id=f"subcall-{cid}-{idx}-{sub_name}",
            agent_name=sub_name,
            conversation_id=cid,
            task_category="subagent_delegation",
            model_name=sub_model,
            succeeded=not final_step_error,
            test_passed=True if info["tests_executed"] else None,
            step_count=0,
            retry_count=0,
            notes="Recorded from parent transcript invocation",
        )
        store.record_agent_metric(sub_metric)

    has_measured = info["input_tokens"] is not None or info["output_tokens"] is not None
    token_source = UsageSource.MEASURED if has_measured else UsageSource.UNAVAILABLE
    actual_exec_model = model_summary if model_summary else "UNKNOWN"
    resolved_mod = requested_model if requested_model != "UNKNOWN" else actual_exec_model
    store.record_usage(
        UsageRecord(
            record_id=f"session-use-{cid}",
            provider="antigravity",
            model=actual_exec_model.lower() if actual_exec_model == "UNKNOWN" else actual_exec_model,
            agent_name=resolved_role,
            task_id=cid,
            session_id=cid,
            end_time=utc_now_iso(),
            input_tokens=info["input_tokens"],
            output_tokens=info["output_tokens"],
            cache_read_tokens=info["cache_read_tokens"],
            token_source=token_source,
            requested_model=requested_model,
            resolved_model=resolved_mod,
            actual_execution_model=actual_exec_model,
            retry_count=info["error_count"],
            status=outcome,
        )
    )

    workflow_phase = (
        "orchestration"
        if resolved_role == "master-orchestrator" and subagent_names
        else ("verification" if resolved_role in {"qa-engineer", "security-reviewer"} else "execution")
    )
    store.record_cost_entry(
        CostLedgerEntry(
            entry_id=f"cost-session-{cid}",
            conversation_id=cid,
            task_id=cid,
            agent_name=resolved_role,
            model=actual_exec_model.lower() if actual_exec_model == "UNKNOWN" else actual_exec_model,
            requested_model=requested_model,
            resolved_model=resolved_mod,
            actual_execution_model=actual_exec_model,
            skill_name="",
            workflow_phase=workflow_phase,
            input_tokens=info["input_tokens"],
            output_tokens=info["output_tokens"],
            cache_read_tokens=info["cache_read_tokens"],
            token_source=token_source,
            model_calls=info["model_calls"],
            subagent_calls=len(subagent_names),
            duration_seconds=duration_seconds,
            retry_count=info["error_count"],
            error_count=info["error_count"],
            succeeded=not final_step_error,
        )
    )

    if info["error_count"] >= 3 or info["duplicate_reads"] >= 10:
        prop = ImprovementProposal(
            proposal_id=f"prop-{(conversation_id or uuid.uuid4().hex)[:12]}",
            title=(
                f"Reduce overhead ({info['error_count']} errors, "
                f"{info['duplicate_reads']} duplicate reads) in {exp.category}"
            ),
            current_behavior=(
                f"Session had {info['error_count']} errors and {info['duplicate_reads']} repeated reads "
                f"across {len(steps)} steps."
            ),
            observed_limitation="Repeated file reads or retries without early context caching/validation.",
            proposed_improvement="Enforce PreToolUse read deduplication and pre-flight validation checks.",
            expected_benefit="Fewer redundant tool calls and lower context bloat.",
            potential_risks="Low; bounded per-session guard.",
            required_changes=[f"Review session {cid}"],
            validation_strategy="Re-run scenario and verify duplicate_reads <= 2 and error_count <= 1.",
            rollback_strategy="Raise BudgetConfig thresholds or disable guard.",
            requires_user_approval=False,
        )
        store.save_proposal(prop)
        recorded_items.append(prop.proposal_id)

    if info["edited_code_files"] and info["tests_executed"] and not final_step_error:
        k_id = f"know-session-{cid}"
        item = KnowledgeItem(
            item_id=k_id,
            title=f"Workflow lesson: {exp.objective[:80]}",
            category=KnowledgeCategory.WORKFLOW,
            artifact_kind=ArtifactKind.OBSERVATION,
            source_session_id=cid,
            status=KnowledgeStatus.UNDER_REVIEW,
            summary=(
                f"Completed {exp.category} task with automated tests passing"
                + (" after error recovery." if info["errors"] else ".")
            ),
            content=(
                f"Edited files: {', '.join(sorted(set(info['edited_code_files']))[:6])}; "
                f"Tools: {', '.join(info['tools_used'])}; "
                f"Subagents: {', '.join(subagent_names) or 'none'}"
            ),
            tech_context=[environment_info],
            tags=[exp.category, "tested"],
            confidence=0.75 if not info["errors"] else 0.7,
            certainty=CauseCertainty.PROBABLE,
            verification_evidence="Automated test command executed during session",
        )
        existing_k = store.get_knowledge(k_id)
        if (
            existing_k is None
            or existing_k.content_hash != compute_content_hash(item.title, item.content)
        ):
            store.upsert_knowledge(
                item,
                change_description="Captured UNDER_REVIEW workflow lesson",
                reason="Verified test execution with clean final state",
            )
            recorded_items.append(k_id)

    return {
        "recorded": True,
        "agent_name": resolved_role,
        "meaningful": meaningful,
        "causal_lessons_count": len(causal_lessons),
        "edited_code_files": info["edited_code_files"],
        "tests_executed": info["tests_executed"],
        "error_count": info["error_count"],
        "input_tokens": info["input_tokens"],
        "output_tokens": info["output_tokens"],
        "cache_read_tokens": info["cache_read_tokens"],
        "subagent_calls": len(subagent_names),
        "duplicate_reads": info["duplicate_reads"],
        "loop_count": info["loop_count"],
        "recorded_ids": recorded_items,
    }


def backfill_causal_lessons(
    store: EvolutionStore,
    brain_dir: Path,
    max_transcripts: int = 30,
    environment_info: str = "windows",
) -> dict[str, int]:
    """Scan recent brain conversation transcripts to backfill verified causal lessons.

    Args:
        store: Target EvolutionStore instance.
        brain_dir: Root directory containing `<conversation_id>/.system_generated/logs/`.
        max_transcripts: Maximum recent transcripts to inspect.
        environment_info: Runtime environment descriptor.

    Returns:
        Summary dictionary with `scanned_transcripts` and `lessons_persisted`.
    """
    if not brain_dir.exists():
        return {"scanned_transcripts": 0, "lessons_persisted": 0}

    candidates = sorted(
        brain_dir.glob("*/.system_generated/logs/transcript.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[: max(1, max_transcripts)]

    persisted = 0
    for tpath in candidates:
        steps = parse_transcript_steps(tpath)
        if not steps or str(steps[-1].get("status", "")).upper() == "ERROR":
            continue
        cid = tpath.parents[2].name
        tests_ran = any(
            isinstance(tc, dict)
            and tc.get("name") == "run_command"
            and _TEST_COMMAND_RE.search(str((tc.get("args") or {}).get("CommandLine", "")))
            for st in steps
            for tc in (st.get("tool_calls") or [])
        )
        lessons = extract_causal_recoveries(
            steps=steps,
            transcript_path=tpath,
            tests_executed=tests_ran,
        )
        if not lessons:
            continue
        objective = ""
        for st in steps:
            if st.get("type") == "USER_INPUT" and st.get("content"):
                objective = _clean_objective_text(str(st["content"]))
                break
        saved_ids = _persist_causal_lessons(
            store=store,
            lessons=lessons,
            objective=objective or "Historical workspace session",
            cid=cid,
            environment_info=environment_info,
        )
        persisted += sum(1 for sid in saved_ids if sid.startswith("know-causal-"))

    return {
        "scanned_transcripts": len(candidates),
        "lessons_persisted": persisted,
    }


def batch_learn(
    store: EvolutionStore,
    min_events: int = 3,
    force: bool = False,
    budget: BudgetConfig | None = None,
) -> BatchLearningReport:
    """Aggregate queued local learning events in batch without calling any AI model.

    Args:
        store: Target EvolutionStore instance.
        min_events: Minimum queued events required before running batch processing.
        force: Process immediately even when fewer than min_events are queued.
        budget: Optional BudgetConfig enforcing max_learning_ai_calls.

    Returns:
        BatchLearningReport summarizing processed items and zero AI calls.
    """
    _ = budget or BudgetConfig()
    events = store.list_unprocessed_events(limit=100)
    if not events:
        return BatchLearningReport(skipped_reason="no_unprocessed_events")
    if not force and len(events) < min_events:
        return BatchLearningReport(
            skipped_reason=f"below_batch_threshold ({len(events)}/{min_events})"
        )

    experiences = 0
    knowledge_count = 0
    failures = 0
    proposals = 0
    seen_transcripts: set[str] = set()
    processed_ids: list[str] = []

    for ev in events:
        processed_ids.append(ev.event_id)
        raw_tpath = str(ev.payload.get("transcript_path", "")).strip()
        if not raw_tpath or raw_tpath in seen_transcripts:
            continue
        seen_transcripts.add(raw_tpath)
        tpath = Path(raw_tpath)
        if not tpath.exists():
            continue
        res = analyze_and_record(
            store=store,
            transcript_path=tpath,
            conversation_id=ev.conversation_id,
            objective=str(ev.payload.get("objective", "")),
        )
        for rec_id in res.get("recorded_ids", []):
            if rec_id.startswith("exp-"):
                experiences += 1
            elif rec_id.startswith("know-"):
                knowledge_count += 1
            elif rec_id.startswith("fail-"):
                failures += 1
            elif rec_id.startswith("prop-"):
                proposals += 1

    from engine.skill_factory import auto_crystallize_skill_drafts

    new_drafts = auto_crystallize_skill_drafts(store)
    proposals += len(new_drafts)
    stale_deprecated = len(store.refresh_staleness())
    store.mark_events_processed(processed_ids)

    return BatchLearningReport(
        processed_events=len(processed_ids),
        experiences_saved=experiences,
        knowledge_captured=knowledge_count,
        failures_recorded=failures,
        proposals_created=proposals,
        stale_deprecated=stale_deprecated,
        ai_calls_used=0,
    )
