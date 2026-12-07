"""Secret redaction utilities applied before persisting any experience or snapshot."""

import re
from typing import Any

REDACTED_VALUE = "[REDACTED]"

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Private key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.IGNORECASE,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Bearer / Authorization tokens
    (
        re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"'`]+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
        r"\1[REDACTED]",
    ),
    # Common cloud & VCS token prefixes
    (
        re.compile(r"\b(sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b"),
        REDACTED_VALUE,
    ),
    # Cisco / network device secrets and community strings
    (
        re.compile(r"(?im)^(\s*(?:enable\s+(?:secret|password))(?:\s+\d+)?\s+)\S+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?im)^(\s*username\s+\S+(?:\s+privilege\s+\d+)?\s+(?:secret|password)(?:\s+\d+)?\s+)\S+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?im)^(\s*snmp-server\s+community\s+)\S+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?im)^(\s*(?:set\s+)?(?:psk|pre-shared-key|wpa-psk|passphrase)\s+)[^\s;]+"),
        r"\1[REDACTED]",
    ),
    # Generic key=value / key: value credential pairs
    (
        re.compile(
            r"(?i)((?:api[_-]?key|access[_-]?token|refresh[_-]?token|secret[_-]?key|client[_-]?secret|password|passwd|pwd|token|csrf[_-]?token)\s*[:=]\s*[\"']?)([^\s\"',;}{]+)"
        ),
        r"\1[REDACTED]",
    ),
)


def redact_text(text: str) -> str:
    """Return text with recognized secrets, passwords, tokens, and network keys redacted.

    Args:
        text: Arbitrary input string that may contain sensitive credentials.

    Returns:
        Sanitized string safe for storage and diagnostic logs.
    """
    if not text:
        return text
    sanitized = text
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def redact_data(value: Any) -> Any:
    """Recursively redact sensitive strings inside nested dicts, lists, and tuples.

    Args:
        value: Arbitrary JSON-serializable Python structure.

    Returns:
        Deeply sanitized copy preserving structure.
    """
    match value:
        case str():
            return redact_text(value)
        case list():
            return [redact_data(item) for item in value]
        case tuple():
            return [redact_data(item) for item in value]
        case dict():
            return {str(k): redact_data(v) for k, v in value.items()}
        case _:
            return value
