# Antigravity Evolution (`v3.1.0`)

Multi-agent governance, intake clarification & Socratic challenge gate, workspace-scoped causal recovery learning, canonical skill routing, hook-enforced subagent lifecycle, `O(1)` incremental transcript analysis, Side Pane MCP App dashboard, `ENG-TEST-001` test-first governance, and `HUMAN-APPROVAL-001` safety gates for Google Antigravity (`2.0+`).

---

## Key Capabilities (`v3.1.0`)

- **Intake Clarification & Socratic Challenge Gate (`v3.1.0`)**: Detects underspecified initial requests or risky architectural assumptions (`skip test`, `no backup`, hardcoded secrets) without falsely blocking follow-up commands in active threads, guiding the agent to inspect at most 2–3 files, push back on weak trade-offs, and resolve ambiguity via `ask_question` before mutating code.
- **Workspace-Scoped Retrieval, Unicode Tokenization & Rule Generalization (`v3.1.0`)**: Locks repo-specific lessons to `repo:<slug>` so project paths never leak into unrelated or workspaceless sessions, tokenizes Unicode/Vietnamese prompts without slicing diacritics, verifies tool-domain execution before incrementing `helpful_count`, and consolidates multi-repo OS fixes via `cli.py optimize-v3-1`.
- **Hook-Enforced Subagent Lifecycle & `O(1)` Incremental `Stop` (`v3.1.0`)**: Captures real spawned subagent UUIDs into `runtime_tasks`, enforces concurrent subagent caps (`<= 3`) and shared-workspace `owned_paths` conflict checks in `PreToolUse`, cleans up killed workers on `manage_subagents`, injects `mtime`-cached `[Skill Router]` hints, and reads `transcript.jsonl` incrementally from saved byte offsets at `Stop`.

- **Evidence-Based Causal Learning Engine (`v3.0.0`)**: Eliminates post-hoc sequential false pairing (`step A fails -> unrelated step B succeeds`). Requires same-objective continuity, classified `FailureCategory` relevance (14 categories including `agent_already_running`, `syntax_error`, `invalid_argument`, `missing_dependency`, `path_error`, `resource_exhaustion`), concrete parameter/target delta, and clean outcome verification before creating a `RECOVERY_RULE`.
- **6-Stage Learning Lifecycle & Multi-Axis Scoring (`v3.0.0`)**: Separates `EXPERIENCE`, `OBSERVATION`, `KNOWLEDGE`, `RECOVERY_RULE`, `SKILL`, and `GLOBAL_RULE` across `COLLECTED -> NORMALIZED -> CANDIDATE -> VALIDATED -> VERIFIED -> ACTIVE` plus guard states `REJECTED`, `STALE`, `CONFLICTED`, `QUARANTINED`, and `REVOKED`. Replaces hardcoded confidence constants with dynamic `pattern_confidence`, `verification_score`, and `environment_fit`.
- **Anti-Truncation Guard, Conflict Detection & Revocation Cascade (`v3.0.0`)**: Resolves full untruncated `tool_calls` from `transcript_full.jsonl`, preserves multi-line scripts and Windows paths, automatically quarantines truncated or quote-unbalanced commands, strips session UUIDs and PII from prompt-facing text, flags contradictory rules as `CONFLICTED`, and cascades `revoke` to dependent draft skills and failure patterns.
- **Skill Ecosystem Registry & Progressive Discovery (`v3.0.0`)**: Scans `~/.agents/skills`, `~/.gemini/config/skills`, and plugin bundles (`cli.py skill-audit` / `skill-discover`), detects broken markdown references and overlapping triggers, and routes tasks to a single canonical skill per functional cluster.
- **MCP Lifecycle & Manifest Schema Auditor (`v3.0.0`)**: Verifies `plugin.json` schema compliance, detects decoupled or duplicate MCP servers (`cli.py mcp-audit`), stages backed-up plugin `mcp_config.json` migrations, and tests stdio startup, reconnect, crash resilience, and zero-orphan process cleanup.
- **Prompt-Fingerprinted `python -S` Fast-Path Hooks & Native Side Pane `MCP App`**: Preserves zero-SQLite `.guard_flags` fast paths on `PreInvocation`, `PreToolUse`, and `PostToolUse`, plus the Side Pane `Evolution` dashboard (`0` extra mutation tool bloat in AI model context).
- **Proportional Complexity Governance (Levels 1–3)**: Reconciles minimal-diff discipline (Level 1 Simple) with boundary-only Pydantic validation (Level 2 Normal) and full migration/rollback rigor (Level 3 Critical) alongside `ENG-TEST-001` and `HUMAN-APPROVAL-001`.

---

## Repository Structure

```text
antigravity-evolution/
├── plugin.json              # Antigravity plugin manifest (v3.1.0)
├── hooks.json               # Lifecycle hooks (SessionStart, PreInvocation, PreToolUse, PostToolUse, Stop)
├── mcp_config.json          # Native Side Pane MCP App server registration
├── pyproject.toml           # Python 3.10+ dependencies & pytest configuration
├── rules/
│   └── AGENTS.md            # Concise Global Operating Charter (v3.1)
├── docs/
│   └── governance/          # On-demand complexity, learning, security & Git delivery policies
│       ├── ENGINEERING_COMPLEXITY_LEVELS.md
│       └── LEARNING_AND_SECURITY_POLICY.md
├── agents/                  # 8 specialized subagent definitions
├── skills/                  # 6 operational skills
└── engine/                  # Core Python 3.10+ runtime & test suite (Schema v6)
    ├── causal_learning.py   # Failure taxonomy, causal evidence verifier & truncation guard
    ├── skill_registry.py    # Ecosystem skill inventory, overlap planner & progressive discovery
    ├── mcp_lifecycle.py     # Plugin manifest validator, MCP audit & stdio process verifier
    ├── cli.py               # Management, migration, discovery & audit CLI
    ├── mcp_server.py        # Stdio JSON-RPC MCP App server for Side Pane UI
    ├── ui/dashboard.html    # Self-contained dark/light MCP App dashboard
    ├── guards_core.py       # Zero-dependency stdlib safety/git/injection guards & .guard_flags
    ├── hooks_runner.py      # Fast-path hook entrypoint
    ├── governor.py          # UsageGovernor, circuit breakers & ManagedCLIRunner
    ├── routing.py           # Adaptive Task Router, Level 1-3 classifier & context builder
    ├── agent_factory.py     # Team blueprint synthesis & reuse
    ├── runtime_coordinator.py
    ├── skill_factory.py     # 12-section gated Skill Factory with truncation prevention
    ├── store.py             # SQLite v6 WAL store, FTS5 BM25, v3 migration & backup/restore
    ├── transcript_analyzer.py
    ├── verifier.py          # Verification Engine & evidence arbitration
    ├── redactor.py          # Secret & credential redaction
    ├── models.py            # Pydantic v2 domain schemas
    └── tests/               # Comprehensive pytest regression suite
```

---

## Installation

1. **Prerequisites**: Python `3.10+` and `pydantic>=2.0`:
   ```bash
   pip install "pydantic>=2.0,<3.0"
   ```
2. **Clone into Antigravity's plugins directory**:
   - **Windows (PowerShell)**:
     ```powershell
     git clone https://github.com/PHtai16/Antigravity-Evolution.git "$HOME\.gemini\config\plugins\antigravity-evolution"
     ```
   - **macOS / Linux**:
     ```bash
     git clone https://github.com/PHtai16/Antigravity-Evolution.git "$HOME/.gemini/config/plugins/antigravity-evolution"
     ```
3. Restart Antigravity (or toggle **Antigravity Evolution** in the Customizations panel). Runtime data is stored outside the plugin directory at `~/.gemini/antigravity/evolution-store/`.

---

## CLI Quick Reference

Run commands from the plugin root (`~/.gemini/config/plugins/antigravity-evolution`):

```bash
# Causal learning audit, non-destructive v3 migration & effectiveness metrics
python -X utf8 engine/cli.py migrate-v3
python -X utf8 engine/cli.py migrate-v3 --apply
python -X utf8 engine/cli.py learning-report
python -X utf8 engine/cli.py detect-conflicts
python -X utf8 engine/cli.py activate <item_id>
python -X utf8 engine/cli.py revoke <item_id> --reason "Superseded or invalid"

# Skill ecosystem inventory, overlap consolidation plan & progressive discovery
python -X utf8 engine/cli.py skill-audit
python -X utf8 engine/cli.py skill-discover --task "Write E2E Playwright login test"

# MCP server lifecycle & decoupled server audit
python -X utf8 engine/cli.py mcp-audit

# Adaptive task triage, FTS5 knowledge query & store maintenance
python -X utf8 engine/cli.py plan --task "Refactor middleware and add unit tests"
python -X utf8 engine/cli.py query "sqlite wal windows" --limit 5
python -X utf8 engine/cli.py maintain
python -X utf8 engine/cli.py cost-report
python -X utf8 engine/cli.py usage-report

# WAL-safe store backup & verification
python -X utf8 engine/cli.py backup --dest ~/.gemini/antigravity-backup/evolution-snapshot
python -X utf8 engine/cli.py restore-verify --backup-dir ~/.gemini/antigravity-backup/evolution-snapshot
```

---

## Running Tests

```bash
pip install "pytest>=7.4"
python -X utf8 -m pytest -q
```
