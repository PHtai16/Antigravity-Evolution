# Antigravity Evolution

Multi-agent orchestration, self-evolving causal learning, AgentShield security auditing, and engineering governance for Google Antigravity (`2.0+`).

> **Version note:** Package manifests (`plugin.json` and `pyproject.toml`) currently declare `3.2.0`. The `main` branch already ships the `v3.3` contrastive evaluator and evolution ledger (`5dc74d8`) together with the AgentShield scanners and upgraded review playbooks (`b538576`) on SQLite **Schema v8**.

---

## Định hướng Gốc (Founding North Star)

Từ một yêu cầu ngắn gọn của người dùng, hệ thống tự động chạy trọn chu trình kỹ thuật khép kín và tự hoàn thiện dần theo thời gian:

1. **Phân tích, phản biện và lập kế hoạch**: Không đoán mò khi đề bài mơ hồ. Hệ thống khảo sát tối đa vài file liên quan, chỉ ra giả định yếu hoặc đánh đổi kỹ thuật, rồi chốt kế hoạch từng bước trước khi sửa mã.
2. **Điều phối subagent song song**: Tự phân loại quy mô tác vụ, tách nhánh độc lập và khóa file theo từng subagent để tránh ghi đè lẫn nhau. Bản hiện tại giữ 3 subagent chủ lực trong `agents/` nhằm gọn ngữ cảnh mỗi lượt, đồng thời lưu 5 subagent chuyên biệt trong `agents_archived/` và 6 skill cũ trong `skills_archived/` để khôi phục nhanh bằng CLI.
3. **Thực thi an toàn và kiểm chứng độc lập**: Khóa thao tác phá hủy (`DestructiveGuard`), ngắt vòng lặp đốt quota, và tách người viết khỏi người kiểm định thông qua kiểm thử thực tế cùng rà soát đối kháng bởi `qa-engineer` và `security-reviewer`.
4. **Tự học nhân quả và tích lũy quy trình**: Lỗi đã gặp trên máy hoặc từng dự án được giữ đúng phạm vi để không lặp lại. Những quy trình đa bước lặp đi lặp lại qua nhiều phiên đã kiểm chứng được nâng cấp thành playbook `WORKFLOW` và tạo bản nháp skill `SKILL.md` có cổng đánh giá đối chiếu trước khi đưa vào dùng.

---

## Current Capabilities

### Contrastive Evaluator & Evolution Ledger (`v3.3`, commit `5dc74d8`)
- **Zero-LLM Blind Contrastive Evaluator (`engine/contrastive_evaluator.py`)**: Scores anonymized baseline vs. challenger candidates across four bounded axes (`safety_hygiene` `0.30`, `verification_evidence` `0.30`, `execution_efficiency` `0.20`, `historical_reliability` `0.20`) before promoting competing knowledge items or workflows.
- **Evolution Budget & Contrastive Audit Ledger (`engine/_store/_evolution_ledger.py`)**: Persists redacted entries into `evolution_budget_ledger` and `contrastive_evaluations` tables (Schema v8), tracking rollouts, improvement stages, retries, zero-LLM ratio, promotions, rejections, and cross-repo scope blocks.
- **CLI & Dashboard Integration**: Exposes `evolution-budget`, `contrastive-history`, and `contrastive-eval` commands in `engine/cli.py`, reflected in the Side Pane dashboard (`engine/ui/dashboard.html`).

### AgentShield Security Scanners & Review Playbooks (commit `b538576`)
- **MCP Config Security Scanner (`scan_mcp_config_security` in `engine/mcp_lifecycle.py`)**: Audits global and plugin `mcp_config.json` files for hardcoded secrets or token prefixes, unsafe env placeholders, remote pipe execution, shell binary dangerous flags, unpinned packages, and root path mounts, returning a redacted `McpSecurityReport`.
- **Skill Security Scanner (`scan_skill_security` in `engine/skill_registry.py`)**: Audits `SKILL.md` files for prompt-injection policy overrides, hardcoded tokens, remote pipe commands, destructive shell patterns, and broken or unsafe intra-plugin relative links, returning a `SkillSecurityReport`.
- **Upgraded Review & Orchestration Playbooks**:
  - `agents/qa-engineer.md`: Two-Tier Independent Verification (Tier 1 Spec Compliance Gate, Tier 2 Code & Test Quality Gate) plus mandatory regression capture for discovered bugs.
  - `agents/security-reviewer.md`: Six-step workflow covering coverage-led hunting, independent disproof validation, structured verdicts (`confirmed` / `needs_validation` / `rejected`), line-range re-verification, and read-only sandbox mandate for untrusted execution.
  - `skills/evolution-ops/SKILL.md`: Multi-Angle Pre-Code Critique for Level 3 work (Product/Scope, Engineering, Design/Security), isolated `git worktree` / `Workspace="branch"` or `"share"` guidance for concurrent edits, and Compact Session Handoff template.

### Autonomous Self-Evolving Architecture (`v3.2.0`)
- **Modular Store & Lazy PEP 562 Models**: `EvolutionStore` (`engine/store.py`) composes domain mixins under `engine/_store/` with lazy-loaded Pydantic v2 models under `engine/_models/` and lazy legacy migrations (`engine/migrations_legacy.py`).
- **Atomic SQLite Subagent Resource Leases (Schema v8)**: `resource_leases` and `resource_conflicts` (`engine/_store/_leases.py`) gated behind `.guard_flags/subagents_active.flag` prevent concurrent sibling file-overwrite races, expire stale TTL locks, and release leases on subagent `Stop`.
- **Autonomous Workflow Evolution & Skill Crystallization (`engine/workflow_evolver.py`)**: Compares repeated verified multi-step tasks across sessions, upgrades `WORKFLOW` playbooks when cleaner paths succeed, and drafts 12-section `SKILL.md` proposals for recurring verified patterns.
- **Unified Telemetry Ledger**: Reconciles `agent_metrics`, `usage_records`, and `cost_ledger` into `telemetry_ledger` without losing row or token totals.
- **Side Pane MCP App Controls (`engine/mcp_server.py`)**: Ships `evolution_open_dashboard` plus app-only dashboard controls (`evolution_app_query`, `evolution_app_retire_item`, `evolution_app_decide_proposal`, `evolution_app_toggle_subagent`, `evolution_app_set_context_profile`) with automatic `config.json` backups and no extra mutation tool bloat in normal model turns.

### Intake, Scoped Retrieval & Lifecycle Guards (`v3.1.0` & `v3.0.0`)
- **Socratic Intake Clarification Gate**: Guides the agent to inspect at most 2-3 files read-only, challenge weak assumptions or risky shortcuts, and clarify scope with `ask_question` before modifying code on ambiguous requests.
- **Workspace-Scoped Retrieval & Unicode Tokenization**: Locks repo-specific lessons to `repo:<slug>` to prevent cross-project path leakage, tokenizes Unicode/Vietnamese prompts safely, and verifies tool-domain execution before incrementing `helpful_count`.
- **Hook-Enforced Lifecycle & `O(1)` Incremental `Stop`**: Runs `SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, and `Stop` via `hooks.json` (`python -S` fast paths for `PreInvocation`, `PreToolUse`, and `PostToolUse`), enforcing subagent concurrency caps, duplicate-read blocking, circuit breakers, and incremental `transcript.jsonl` byte-offset ingestion.
- **Evidence-Based Causal Learning**: Classifies `EXPERIENCE`, `OBSERVATION`, `KNOWLEDGE`, `RECOVERY_RULE`, `SKILL`, and `GLOBAL_RULE` across `COLLECTED -> NORMALIZED -> CANDIDATE -> VALIDATED -> VERIFIED -> ACTIVE` plus guard states `REJECTED`, `STALE`, `CONFLICTED`, `QUARANTINED`, and `REVOKED`. Reads untruncated commands from `transcript_full.jsonl`, quarantines truncated commands, redacts secrets/PII, detects conflicts, and cascades revocations.
- **Proportional Governance (Levels 1-3)**: Balances minimal diffs (Level 1) against boundary Pydantic validation (Level 2) and full migration/rollback rigor with `ENG-TEST-001` (Level 3), while `DestructiveGuard` blocks irreversible disk wipes, `git push --force`, and `git reset --hard`. See [ENGINEERING_COMPLEXITY_LEVELS.md](docs/governance/ENGINEERING_COMPLEXITY_LEVELS.md) and [LEARNING_AND_SECURITY_POLICY.md](docs/governance/LEARNING_AND_SECURITY_POLICY.md).

---

## Architecture Overview

```mermaid
flowchart LR
    U["User Prompt"] --> H["hooks.json (SessionStart / PreInvocation / PreToolUse / PostToolUse / Stop)"]
    H --> G["guards_core.py & governor.py"]
    H --> R["routing.py & agent_registry.py"]
    H --> C["causal_learning.py & workflow_evolver.py"]
    C --> CE["contrastive_evaluator.py"]
    CE --> S["EvolutionStore (SQLite Schema v8 WAL)"]
    R --> A["agents/ (3 active, 5 archived)"]
    R --> SK["skills/evolution-ops (1 active, 6 archived)"]
    S --> M["mcp_server.py & ui/dashboard.html"]
    ML["mcp_lifecycle.py & skill_registry.py (AgentShield)"] --> S
```

---

## Repository Structure

```text
antigravity-evolution/
├── plugin.json                  # Antigravity plugin manifest (version 3.2.0)
├── hooks.json                   # Lifecycle hooks (SessionStart, PreInvocation, PreToolUse, PostToolUse, Stop)
├── mcp_config.json              # Stdio MCP App server registration ("evolution")
├── pyproject.toml               # Python 3.10+ dependencies & pytest config (version 3.2.0)
├── rules/
│   └── AGENTS.md                # Global Operating Charter & Founding North Star
├── docs/
│   └── governance/
│       ├── ENGINEERING_COMPLEXITY_LEVELS.md
│       └── LEARNING_AND_SECURITY_POLICY.md
├── agents/                      # 3 active core subagents: qa-engineer, security-reviewer, software-developer
├── agents_archived/             # 5 archived specialist subagents (restorable via agent-restore)
├── skills/
│   └── evolution-ops/           # Unified operational playbook (with Level 3 critique & handoff guidance)
├── skills_archived/             # 6 archived legacy skills (restorable via skill-restore)
└── engine/
    ├── _models/                 # Lazy PEP 562 Pydantic submodules (_core, _learning, _primitives, _telemetry_gov)
    ├── _store/                  # Modular SQLite Schema v8 WAL mixins
    │   ├── _base.py             # Table initialization & schema management (v8)
    │   ├── _knowledge.py        # Knowledge items, versions, FTS5 retrieval & contrastive promotion
    │   ├── _failures_events.py  # Failure patterns, experiences & learning events
    │   ├── _proposals_audit.py  # Improvement proposals, approval & rollback audit
    │   ├── _telemetry_sessions.py # Metrics, usage records, sessions & unified telemetry_ledger
    │   ├── _evolution_ledger.py # evolution_budget_ledger & contrastive_evaluations
    │   ├── _blueprints_runtime.py # Team blueprints, skills, runtime tasks & verification runs
    │   ├── _leases.py           # Atomic resource_leases & resource_conflicts
    │   └── _helpers.py          # CURRENT_SCHEMA_VERSION = 8 and shared helpers
    ├── store.py                 # Facade composing all _store mixins into EvolutionStore
    ├── models.py                # Public lazy export surface over _models
    ├── contrastive_evaluator.py # Zero-LLM anonymized baseline-vs-challenger evaluator
    ├── causal_learning.py       # Failure taxonomy, causal verifier & truncation guard
    ├── workflow_evolver.py      # Cross-session workflow optimizer & recurring skill crystallizer
    ├── agent_registry.py        # Subagent, skill & context profile lifecycle manager
    ├── skill_registry.py        # Ecosystem skill audit, discovery & AgentShield scan_skill_security
    ├── mcp_lifecycle.py         # Manifest validation, MCP audit & AgentShield scan_mcp_config_security
    ├── skill_factory.py         # 12-section gated skill generator & version rollback
    ├── agent_factory.py         # Team blueprint synthesis & reuse
    ├── runtime_coordinator.py   # Persistent runtime DAG coordination
    ├── transcript_analyzer.py   # Transcript parsing & incremental ingestion
    ├── verifier.py              # Verification Engine & Completion Gate
    ├── governor.py              # UsageGovernor & circuit breakers
    ├── guards_core.py           # Stdlib safety/git/injection guards & .guard_flags
    ├── hooks_runner.py          # Fast-path lifecycle hook entrypoint
    ├── routing.py               # Adaptive task router, Level 1-3 classifier & context builder
    ├── cli_runner.py            # Lazy-loaded ManagedCLIRunner
    ├── migrations_legacy.py     # Lazy-loaded historical migrations & noise pruning
    ├── redactor.py              # Secret & credential redaction
    ├── cli.py                   # Offline audit, maintenance, ledger & backup CLI
    ├── mcp_server.py            # Stdio JSON-RPC MCP App server for Side Pane UI
    ├── ui/dashboard.html        # Self-contained dark/light Side Pane dashboard
    └── tests/                   # 24 pytest test modules
```

---

## Installation

1. **Prerequisites**: Python `3.10+` and `pydantic>=2.0,<3.0`:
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
3. Restart Antigravity or enable **Antigravity Evolution** in the Plugins/Customizations panel. Runtime state lives outside the plugin folder at `~/.gemini/antigravity/evolution-store/`.

---

## CLI Reference (Offline Diagnostics & Maintenance)

Daily operation runs automatically through `hooks.json` and the Side Pane dashboard (`evolution_open_dashboard`). Run `engine/cli.py` from the plugin root when you need offline inspection, manual transitions, or WAL-safe backups:

```bash
# Schema, runtime capabilities & store health
python -X utf8 engine/cli.py schema-version
python -X utf8 engine/cli.py runtime-capabilities
python -X utf8 engine/cli.py maintain
python -X utf8 engine/cli.py prune-noise

# Evolution budget ledger & contrastive evaluations (v3.3)
python -X utf8 engine/cli.py evolution-budget
python -X utf8 engine/cli.py contrastive-history --limit 20
python -X utf8 engine/cli.py contrastive-eval --baseline-id <base_id> --challenger-id <chal_id>
python -X utf8 engine/cli.py contrastive-eval --baseline-id <base_id> --challenger-id <chal_id> --promote --status VERIFIED --min-margin 0.03

# Causal learning audit, v3 migration & lifecycle controls
python -X utf8 engine/cli.py migrate-v3
python -X utf8 engine/cli.py migrate-v3 --apply
python -X utf8 engine/cli.py learning-report
python -X utf8 engine/cli.py detect-conflicts
python -X utf8 engine/cli.py activate <item_id>
python -X utf8 engine/cli.py revoke <item_id> --reason "Superseded or invalid"

# Skill ecosystem, subagent archive & MCP lifecycle auditing
python -X utf8 engine/cli.py skill-audit
python -X utf8 engine/cli.py skill-discover --task "Write E2E Playwright login test"
python -X utf8 engine/cli.py mcp-audit
python -X utf8 engine/cli.py agent-list
python -X utf8 engine/cli.py agent-archive <agent_name>
python -X utf8 engine/cli.py agent-restore <agent_name>
python -X utf8 engine/cli.py skill-restore <skill_name>

# Planning, FTS5 retrieval & telemetry reports
python -X utf8 engine/cli.py plan --task "Refactor middleware and add unit tests"
python -X utf8 engine/cli.py query "sqlite wal windows" --limit 5
python -X utf8 engine/cli.py cost-report
python -X utf8 engine/cli.py usage-report

# WAL-safe backup & integrity verification
python -X utf8 engine/cli.py backup --dest ~/.gemini/antigravity-backup/evolution-snapshot
python -X utf8 engine/cli.py restore-verify --backup-dir ~/.gemini/antigravity-backup/evolution-snapshot
```

---

## Side Pane MCP App Tools

Registered in `mcp_config.json` as server `evolution` (`engine/mcp_server.py`):

| Tool | Role |
|---|---|
| `evolution_open_dashboard` | Opens the Evolution Side Pane UI |
| `evolution_app_query` | Reads store metrics, lessons, proposals, ledger, and context state for the UI |
| `evolution_app_retire_item` | Retires/invalidates a knowledge item from the UI |
| `evolution_app_decide_proposal` | Approves or rejects a workflow/skill proposal from the UI |
| `evolution_app_toggle_subagent` | Enables or archives a plugin subagent with reversible file move |
| `evolution_app_set_context_profile` | Switches context profile with automatic `config.json` backup |

---

## Running Tests

```bash
pip install "pytest>=7.4"
python -X utf8 -m pytest -q
```

Verified on the current `main` tree (`b538576`): `152 passed in 41.43s`.
