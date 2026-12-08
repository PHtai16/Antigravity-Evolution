# Unified Code Engineering Governance (Levels 1–3)

Reconciles **Ponytail** minimal-change discipline with **Python / Pydantic v2 / ENG-TEST-001** standards so engineering rigor scales proportionally with risk rather than bloating trivial edits.

## 1. Complexity Levels

| Level | Scope Examples | Change Style | Pydantic v2 Policy | Docstrings & Logging | Testing Requirement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Level 1 — Simple** | Typo fix, small condition tweak, config/doc edit, localized 1-file bug fix | **Ponytail Minimal Diff**: zero new dependencies, zero speculative abstractions | **Not required** for internal variables or simple dicts | Docstring only if adding a new public API; no extra logging | Targeted existing test run or 1 focused regression assertion |
| **Level 2 — Normal Feature** | New module, CLI command, workflow change, external API integration | Clean single-responsibility functions, explicit type hints, specific `except` clauses | **Boundary only**: external API payloads, CLI/tool inputs, complex persisted configs | Google docstrings on public functions/classes; operational lifecycle/error `logging` | Unit tests covering behavior, edge cases, and failure paths (mocking external I/O) |
| **Level 3 — Critical System** | SQLite/DB migration, auth/permissions, `PreToolUse` hooks, MCP lifecycle, multi-agent orchestration, redaction | Strict schema validation, explicit rollback plan, independent review when high-risk | **Mandatory** across all external/storage/hook boundaries | Full public + side-effect docstrings; structured redacted operational logging | Unit + integration + regression + migration/rollback verification (`ENG-TEST-001`) |

## 2. Boundary-Only Pydantic Rule
- Use Pydantic v2 models where data crosses an **API, tool, hook, CLI, or persistent storage boundary**, or requires schema compatibility guarantees.
- Do **not** wrap simple local helper dictionaries or transient loop state in Pydantic classes when no validation boundary exists.

## 3. Test Integrity (`ENG-TEST-001`)
- Match test depth to risk level (unit, integration, regression, security, migration).
- Never skip tests on a risky behavioral change merely because the line diff is small.
- Never weaken assertions, delete failing tests without documented justification, or report unexecuted tests as passing.
