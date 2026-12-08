# Antigravity Evolution (`v3.2.0`)

Multi-agent orchestration, self-evolving causal learning, and zero-sloppiness engineering governance for Google Antigravity (`2.0+`).

---

## Định hướng Gốc & Mục đích Cốt lõi (Founding North Star)

Antigravity Evolution sinh ra để từ **một prompt yêu cầu đơn giản** của người dùng, hệ thống tự động vận hành trọn vẹn một chu trình kỹ thuật khép kín và ngày càng thông minh hơn:

1. **Phân tích, Phản biện & Lên kế hoạch chi tiết**: Không đoán mò làm bừa khi yêu cầu chưa rõ; tự động khảo sát ngữ cảnh, phản biện kỹ thuật và hỏi chốt cho tới khi rõ ràng rồi lập kế hoạch thực thi cụ thể từng bước.
2. **Chia việc & Điều phối Subagent song song để tăng tốc**: Tự động đánh giá quy mô công việc, chia tách các nhánh độc lập và điều phối các subagent chuyên trách chạy song song có kiểm soát xung đột tài nguyên để rút ngắn thời gian thực hiện. *(Kiến trúc v3.2 giữ 3 subagent chủ lực thường trực trong `agents/` để tối ưu ngữ cảnh mỗi lượt, đồng thời bảo toàn nguyên vẹn 5 subagent chuyên biệt trong `agents_archived/` và 6 skill gốc trong `skills_archived/` để khôi phục 1 lệnh bất cứ khi nào cần mở rộng đội hình).*
3. **Thực thi chuẩn xác, không mắc lỗi**: Chặn làm bừa trước khi sửa, khóa thao tác phá hủy, tự ngắt cầu dao khi kẹt vòng lặp đốt quota, và chống bệnh "tự viết tự khen" bằng kiểm thử thực tế kết hợp kiểm định đối kháng độc lập (`qa-engineer`, `security-reviewer`).
4. **Tự tiến hóa & Tích lũy năng lực sau mỗi phiên**:
   - **Với công việc đã từng thực hiện**: Nhớ chính xác lỗi thật trên máy và từng dự án để không bao giờ vấp lần hai, đồng thời đối chiếu hiệu quả để cải tiến cách làm gọn và nhanh hơn.
   - **Với công việc mới có khả năng lặp đi lặp lại**: Tự động đúc kết quy trình đã kiểm chứng nhân quả thành Tri thức chuẩn (`VERIFIED` / `ACTIVE`) và kết tinh thành Skill tái sử dụng, giúp những lần gặp lại về sau chỉ cần một prompt ngắn là triển khai bài bản hơn hẳn lần đầu.

---

## Key Capabilities (`v3.2.0`)

- **Autonomous Self-Evolving Architecture (`v3.2.0`)**:
  - **64% Faster Cold Store & Lazy PEP 562 Models**: Modular `engine/_store/` mixins and deferred Pydantic compilation (`engine/_models/`) cut `EvolutionStore` cold startup from `491 ms` to `175 ms` (`p50`) while preserving `~114 ms` `python -S` fast-path hooks.
  - **Atomic SQLite Dynamic Subagent Resource Leases (`Schema v8`)**: `BEGIN IMMEDIATE` `resource_leases` and `resource_conflicts` gated behind `.guard_flags/subagents_active.flag` (`0 ms` single-agent cost) prevent concurrent sibling file-overwrite races, auto-expire stale TTL locks, and release on subagent `Stop`.
  - **Autonomous Workflow Optimization & Recurring Skill Crystallization (`engine/workflow_evolver.py`)**: Compares repeated verified multi-step tasks across sessions, upgrades `WORKFLOW` playbooks when cleaner execution paths succeed, and automatically drafts 12-section `SKILL.md` proposals after `>= 2` verified sessions.
  - **100% Autonomous Operation & Side Pane `Controls`**: Periodic `Stop` hygiene auto-refreshes staleness and conflicts without manual CLI calls, while the Side Pane `Evolution` MCP App exposes app-only (`0` LLM tool bloat) controls to toggle archived subagents and switch `Coding` / `Network` / `Full` context profiles with automatic `config.json` backups.
  - **Unified Non-Destructive Telemetry Ledger**: Synchronizes `AGENT_PERFORMANCE` (`agent_metrics`), `RESOURCE_CONSUMPTION` (`usage_records`), and `PHASE_COST_ATTRIBUTION` (`cost_ledger`) into `telemetry_ledger` with 100% row and token reconciliation.

- **Intake Clarification & Socratic Challenge Gate (`v3.1.0`)**: Detects underspecified initial requests or risky architectural assumptions (`skip test`, `no backup`, hardcoded secrets) without falsely blocking follow-up commands in active threads, guiding the agent to inspect at most 2–3 files, push back on weak trade-offs, and resolve ambiguity via `ask_question` before mutating code.
- **Workspace-Scoped Retrieval, Unicode Tokenization & Rule Generalization (`v3.1.0`)**: Locks repo-specific lessons to `repo:<slug>` so project paths never leak into unrelated or workspaceless sessions, tokenizes Unicode/Vietnamese prompts without slicing diacritics, verifies tool-domain execution before incrementing `helpful_count`, and consolidates multi-repo OS fixes via `cli.py optimize-v3-1`.
- **Hook-Enforced Subagent Lifecycle & `O(1)` Incremental `Stop` (`v3.1.0`)**: Captures real spawned subagent UUIDs into `runtime_tasks`, enforces concurrent subagent caps (`<= 3`) and shared-workspace `owned_paths` conflict checks in `PreToolUse`, cleans up killed workers on `manage_subagents`, injects `mtime`-cached `[Skill Router]` hints, and reads `transcript.jsonl` incrementally from saved byte offsets at `Stop`.

- **Evidence-Based Causal Learning Engine (`v3.0.0`)**: Eliminates post-hoc sequential false pairing (`step A fails -> unrelated step B succeeds`). Requires same-objective continuity, classified `FailureCategory` relevance (14 categories including `agent_already_running`, `syntax_error`, `invalid_argument`, `missing_dependency`, `path_error`, `resource_exhaustion`), concrete parameter/target delta, and clean outcome verification before creating a `RECOVERY_RULE`.
- **6-Stage Learning Lifecycle & Multi-Axis Scoring (`v3.0.0`)**: Separates `EXPERIENCE`, `OBSERVATION`, `KNOWLEDGE`, `RECOVERY_RULE`, `SKILL`, and `GLOBAL_RULE` across `COLLECTED -> NORMALIZED -> CANDIDATE -> VALIDATED -> VERIFIED -> ACTIVE` plus guard states `REJECTED`, `STALE`, `CONFLICTED`, `QUARANTINED`, and `REVOKED`. Replaces hardcoded confidence constants with dynamic `pattern_confidence`, `verification_score`, and `environment_fit`.
- **Anti-Truncation Guard, Conflict Detection & Revocation Cascade (`v3.0.0`)**: Resolves full untruncated `tool_calls` from `transcript_full.jsonl`, preserves multi-line scripts and Windows paths, automatically quarantines truncated or quote-unbalanced commands, strips session UUIDs and PII from prompt-facing text, flags contradictory rules as `CONFLICTED`, and cascades `revoke` to dependent draft skills and failure patterns.
- **Skill Ecosystem Registry & Progressive Discovery (`v3.0.0`)**: Scans `~/.agents/skills`, `~/.gemini/config/skills`, and plugin bundles (`cli.py skill-audit` / `skill-discover`), detects broken markdown references and overlapping triggers, and routes tasks to a single canonical skill per functional cluster.
- **MCP Lifecycle & Manifest Schema Auditor (`v3.0.0`)**: Verifies `plugin.json` schema compliance, detects decoupled or duplicate MCP servers (`cli.py mcp-audit`), stages backed-up plugin `mcp_config.json` migrations, and tests stdio startup, reconnect, crash resilience, and zero-orphan process cleanup.
- **Prompt-Fingerprinted `python -S` Fast-Path Hooks & Native Side Pane `MCP App`**: Preserves zero-SQLite `.guard_flags` fast paths on `PreInvocation`, `PreToolUse`, and `PostToolUse`, plus the Side Pane `Evolution` dashboard (`0` extra mutation tool bloat in AI model context).
- **Proportional Complexity Governance (Levels 1–3)**: Reconciles minimal-diff discipline (Level 1 Simple) with boundary-only Pydantic validation (Level 2 Normal) and full migration/rollback rigor (Level 3 Critical) alongside `ENG-TEST-001` and `DestructiveGuard` (blocking irreversible disk wipes and `force-push`/`hard-reset` with zero file-edit approval friction).

---

## Repository Structure

```text
antigravity-evolution/
├── plugin.json              # Antigravity plugin manifest
├── hooks.json               # Lifecycle hooks (SessionStart, PreInvocation, PreToolUse, PostToolUse, Stop)
├── mcp_config.json          # Native Side Pane MCP App server registration
├── pyproject.toml           # Python 3.10+ dependencies & pytest configuration
├── rules/
│   └── AGENTS.md            # Concise Global Operating Charter & Founding North Star
├── docs/
│   └── governance/          # On-demand complexity, learning, security & Git delivery policies
│       ├── ENGINEERING_COMPLEXITY_LEVELS.md
│       └── LEARNING_AND_SECURITY_POLICY.md
├── agents/                  # 3 active core subagents (qa-engineer, security-reviewer, software-developer)
├── agents_archived/         # 5 preserved specialist subagents restorable via agent-restore
├── skills/
│   └── evolution-ops/       # Unified operational playbook
├── skills_archived/         # 6 preserved legacy governance skills restorable via skill-restore
└── engine/                  # Core Python 3.10+ runtime & test suite (Schema v8, modularized)
    ├── _models/             # Lazy-loaded PEP 562 Pydantic domain submodules
    ├── _store/              # Modular SQLite v8 WAL store mixins (including _leases.py & unified ledger)
    ├── agent_registry.py    # Subagent, skill & context profile lifecycle manager
    ├── workflow_evolver.py  # Autonomous cross-session workflow optimizer & skill crystallizer
    ├── migrations_legacy.py # Lazy-loaded historical store migrations
    ├── cli_runner.py        # Lazy-loaded ManagedCLIRunner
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

## Optional Offline Maintenance & Emergency Backup CLI

Normal daily operation runs **100% automatically** through lifecycle hooks and the Side Pane `Evolution` dashboard (`evolution_open_dashboard`). Use `engine/cli.py` only for offline batch diagnostics or emergency WAL backups from `~/.gemini/config/plugins/antigravity-evolution`:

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
