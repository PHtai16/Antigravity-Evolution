"""Pure-stdlib helpers, FTS5 query builders, and constants for EvolutionStore."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
import re

from engine._models._primitives import CauseCertainty, KnowledgeStatus


logger = logging.getLogger(__name__)

DEFAULT_STORE_DIR = Path.home() / ".gemini" / "antigravity" / "evolution-store"
CURRENT_SCHEMA_VERSION = 6

_STATUS_RANK: dict[str, int] = {
    KnowledgeStatus.ACTIVE.value: 4,
    KnowledgeStatus.VERIFIED.value: 3,
    KnowledgeStatus.VALIDATED.value: 2,
    KnowledgeStatus.UNDER_REVIEW.value: 2,
    KnowledgeStatus.CANDIDATE.value: 1,
    KnowledgeStatus.NORMALIZED.value: 1,
    KnowledgeStatus.COLLECTED.value: 0,
    KnowledgeStatus.RAW.value: 0,
}

_TRUSTED_CONTEXT_STATUSES: tuple[str, ...] = (
    KnowledgeStatus.ACTIVE.value,
    KnowledgeStatus.VERIFIED.value,
)

_RETIRED_OR_BLOCKED_STATUSES: frozenset[str] = frozenset(
    {
        KnowledgeStatus.REJECTED.value,
        KnowledgeStatus.STALE.value,
        KnowledgeStatus.CONFLICTED.value,
        KnowledgeStatus.QUARANTINED.value,
        KnowledgeStatus.REVOKED.value,
        KnowledgeStatus.DEPRECATED.value,
        KnowledgeStatus.INVALID.value,
        KnowledgeStatus.SUPERSEDED.value,
    }
)

_CERTAINTY_RANK: dict[str, int] = {
    CauseCertainty.CONFIRMED.value: 3,
    CauseCertainty.PROBABLE.value: 2,
    CauseCertainty.UNVERIFIED.value: 1,
}


def compute_content_hash(title: str, content: str) -> str:
    """Compute a normalized SHA-256 hash for deduplication checks.

    Args:
        title: Knowledge item title.
        content: Knowledge item body.

    Returns:
        Hexadecimal SHA-256 digest string.
    """
    normalized = re.sub(r"\s+", " ", f"{title.strip().lower()}::{content.strip().lower()}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_body_hash(summary: str, content: str) -> str:
    """Compute a normalized SHA-256 hash of summary and content for skill deduplication."""
    normalized = re.sub(r"\s+", " ", f"{summary.strip().lower()}::{content.strip().lower()}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _sanitize_slug(name: str) -> str:
    """Convert arbitrary text into a lowercase hyphenated directory slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "unnamed-skill"


_TECH_2CHAR_ALLOWLIST: frozenset[str] = frozenset(
    {"rg", "uv", "go", "js", "ts", "py", "sh", "db", "ci", "ip", "os", "ui", "vm", "ai"}
)
_RETRIEVAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "this", "that", "from", "into", "when", "what", "how",
        "why", "who", "where", "which", "can", "you", "are", "was", "were", "not", "have",
        "has", "had", "will", "would", "should", "could", "use", "using", "used", "about",
        "after", "before", "then", "than", "also", "just", "more", "some", "any", "all",
        "cho", "của", "và", "các", "những", "một", "hai", "này", "đó", "khi", "nếu", "thì",
        "mới", "còn", "cần", "đã", "đang", "sẽ", "không", "chưa", "rồi", "làm", "việc",
        "công", "yêu", "cầu", "câu", "hỏi", "đưa", "ra", "vào", "lên", "xuống", "thêm",
        "bắt", "đầu", "sau", "lần", "thấy", "vấn", "đề", "giải", "quyết", "như", "nào",
        "tới", "rõ", "ràng", "hãy", "muốn", "để", "với", "trong", "ngoài", "trên", "dưới",
        "phản", "biện", "điều", "phối", "kiểm", "tra", "xem", "thử", "ổn", "chậm", "nhanh",
        "kĩ", "kỹ", "năng", "học", "bây", "giờ", "hiện", "tại", "bước", "quy", "trình",
    }
)
_GENERIC_META_TERMS: frozenset[str] = frozenset(
    {
        "skill", "skills", "subagent", "subagents", "agent", "agents", "tool", "tools",
        "file", "files", "code", "test", "tests", "hook", "hooks", "rule", "rules", "plan",
        "task", "tasks", "step", "steps", "run", "check", "update", "fix", "error",
    }
)


def _extract_search_terms(keywords: str) -> list[str]:
    """Extract Unicode-intact technical search tokens matching FTS5 unicode61 word boundaries."""
    raw_tokens = re.findall(r"\w+", (keywords or "").lower(), flags=re.UNICODE)
    cleaned: list[str] = []
    for raw in raw_tokens:
        tok = raw.strip("_")
        if not tok or tok.isdigit() or tok in _RETRIEVAL_STOPWORDS:
            continue
        if len(tok) < 3 and tok not in _TECH_2CHAR_ALLOWLIST:
            continue
        cleaned.append(tok)
    return list(dict.fromkeys(cleaned))[:24]


def _build_fts5_or_query(keywords: str) -> str:
    """Tokenize free-form keywords or stderr text into a safe FTS5 OR expression."""
    terms = [
        re.sub(r"[^a-z0-9_]", "", tok)
        for tok in _extract_search_terms(keywords)
        if tok.isascii()
    ]
    valid = [t for t in dict.fromkeys(terms) if len(t) >= 3 or t in _TECH_2CHAR_ALLOWLIST]
    return " OR ".join(f'"{tok}"' for tok in valid)


def _file_sha256(path: Path) -> str | None:
    """Compute SHA-256 of a local file, returning None if unreadable."""
    try:
        if not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _parse_iso(raw_ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp safely."""
    if not raw_ts:
        return None
    try:
        parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None

