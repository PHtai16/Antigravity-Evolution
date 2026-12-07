# Antigravity Evolution (`v2.3.0`)

Autonomous multi-agent orchestration, causal recovery learning, failure intelligence, capability-aware model routing, `ENG-TEST-001` test-first governance, and `HUMAN-APPROVAL-001` safety gates for Google Antigravity (`2.0+`).

---

## Key Capabilities

- **Low-Latency Stdlib Hook Guards (`v2.3.0`)**: `PreToolUse` and `PostToolUse` run under `python -S -X utf8` using zero-SQLite `.guard_flags` markers and stdlib-only pattern evaluation on clean tool calls, keeping safety enforcement deterministic with minimal Windows/macOS/Linux subprocess overhead.
- **Causal Recovery Learning (`v2.3.0`)**: Extracts verified `failed command -> root error -> recovery edit/command -> passing verification` chains directly from `transcript_full.jsonl` while filtering ephemeral tool boilerplate and normal TDD red-phase `pytest` runs.
- **Adaptive Tier 0–3 Orchestration**: Routes requests dynamically across `fast_path` (`0` subagents), `single_agent`, and `multi_agent` DAG coordination patterns (`pipeline`, `fan_out_fan_in`, `expert_pool`, `producer_reviewer`, `supervisor`, `hierarchical`).
- **Capability-Aware Model Routing & Budget Governance**: Enforces model capability floors (`flash_lite`, `flash`, `inherit`/`pro`), duplicate file-read prevention with automatic `write_file`/`edit_file` cache invalidation, circuit breakers, and non-double-counted `cost_ledger` telemetry.
- **Mandatory Governance Gates**:
  - `ENG-TEST-001`: Spec-first & test-first verification before completion (`Stop` hook verifies code edits have passing test execution).
  - `HUMAN-APPROVAL-001`: Blocks destructive commands, protected global config mutations, live-network pushes, and unapproved external/production actions.
- **WAL-Safe Persistent Store & Secret Redaction**: Stores versioned knowledge items, failure patterns, team blueprints, proposals, and draft skills in `~/.gemini/antigravity/evolution-store/evolution.db` (`PRAGMA user_version = 4`) with automatic credential/token redaction (`engine/redactor.py`).

---

## Repository Structure

```text
antigravity-evolution/
├── plugin.json              # Antigravity plugin manifest
├── hooks.json               # Lifecycle hooks (SessionStart, PreToolUse, PostToolUse, Stop)
├── pyproject.toml           # Python 3.10+ dependencies & pytest configuration
├── rules/
│   └── AGENTS.md            # Global operating charter (Tier 0-3, ENG-TEST-001, HUMAN-APPROVAL-001)
├── agents/                  # 8 specialized subagent definitions
│   ├── master-orchestrator.md
│   ├── planner-architect.md
│   ├── researcher.md
│   ├── software-developer.md
│   ├── network-engineer.md
│   ├── qa-engineer.md
│   ├── security-reviewer.md
│   └── knowledge-engineer.md
├── skills/                  # 6 on-demand operational skills
│   ├── orchestrate-task/
│   ├── test-first-governance/
│   ├── continuous-learning/
│   ├── knowledge-retrieval/
│   ├── human-approval-gate/
│   └── evolution-maintenance/
└── engine/                  # Core Python 3.10+ runtime & test suite
    ├── cli.py               # Management, planning, maintenance & learning CLI
    ├── guards_core.py       # Zero-dependency stdlib safety guards & .guard_flags sync
    ├── hooks_runner.py      # Fast-path hook entrypoint
    ├── governor.py          # UsageGovernor, circuit breakers & ManagedCLIRunner
    ├── routing.py           # Adaptive Task Router & scoped context builder
    ├── agent_factory.py     # Team blueprint synthesis & reuse
    ├── runtime_coordinator.py
    ├── skill_factory.py     # 12-section gated Skill Factory
    ├── store.py             # SQLite v4 WAL store, migrations & backup/restore
    ├── transcript_analyzer.py
    ├── verifier.py          # Verification Engine & evidence arbitration
    ├── redactor.py          # Secret & credential redaction
    ├── models.py            # Pydantic v2 domain schemas
    └── tests/               # Comprehensive pytest suite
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
3. Restart Antigravity (or toggle **Antigravity Evolution** in the Plugins / Customizations panel). Runtime data is automatically initialized outside the plugin directory at `~/.gemini/antigravity/evolution-store/`.

---

## CLI Quick Reference

Run commands from the plugin root (`~/.gemini/config/plugins/antigravity-evolution`):

```bash
# Adaptive task triage & execution plan
python -X utf8 engine/cli.py plan --task "Refactor authentication middleware and add unit tests"

# Query verified knowledge & confirmed failure patterns
python -X utf8 engine/cli.py query "sqlite wal windows" --limit 5

# Process queued learning events & backfill causal recovery lessons
python -X utf8 engine/cli.py batch-learn --force
python -X utf8 engine/cli.py prune-noise --backfill

# Store health, staleness check & cost/usage reports
python -X utf8 engine/cli.py maintain
python -X utf8 engine/cli.py check-staleness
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
