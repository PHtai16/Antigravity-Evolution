---
name: evolution-ops
description: >-
  Operational CLI playbook for Antigravity Evolution v3.2: causal store
  maintenance, skill/MCP/subagent audits, archive/restore, Skill Factory
  promotion gates, WAL backups, and Completion Gate recording.
---

# Antigravity Evolution Operational Playbook (`v3.2`)

Core runtime rules (`ENG-TEST-001`, `HUMAN-APPROVAL-001`, Level 1–3 rigor, Clarification Gate, and Subagent reuse) are enforced continuously via `rules/AGENTS.md` and Python lifecycle hooks. Load this skill only when executing manual store administration, ecosystem audits, Skill Factory workflows, or rollback operations.

## 1. Store Health, Causal Learning & Knowledge Lifecycle
```powershell
$cli = "$HOME/.gemini/config/plugins/antigravity-evolution/engine/cli.py"
python -X utf8 $cli maintain
python -X utf8 $cli learning-report
python -X utf8 $cli detect-conflicts
python -X utf8 $cli check-staleness
python -X utf8 $cli query "<keywords>" --limit 5
python -X utf8 $cli verify <item_id> --evidence "<reproducible_output>"
python -X utf8 $cli activate <item_id> --reason "<why>"
python -X utf8 $cli revoke <item_id> --reason "<why>"
python -X utf8 $cli rollback <item_id> --version <n> --reason "<why>"
python -X utf8 $cli optimize-v3-1 --apply
```

## 2. Subagent, Skill & MCP Ecosystem Management
```powershell
python -X utf8 $cli agent-list
python -X utf8 $cli agent-restore <planner-architect|network-engineer|researcher|knowledge-engineer|master-orchestrator>
python -X utf8 $cli agent-archive <agent_name>
python -X utf8 $cli skill-restore <legacy_skill_name>
python -X utf8 $cli skill-audit
python -X utf8 $cli skill-discover --task "<task_summary>"
python -X utf8 $cli mcp-audit
```

## 3. Gated Skill Factory (Recurring Gaps Only)
1. Verify recurring gap (`>= 2` occurrences): `python -X utf8 $cli skill-gap --task "<goal>" --domain "<domain>" --occurrences 2`
2. Draft 12-section spec: `python -X utf8 $cli skill-create --name "<slug>" --purpose "<goal>" --domain "<domain>" --procedure "step1;step2" --tests "case1;case2"`
3. Validate independently: `python -X utf8 $cli skill-test <skill_id> --cases "case1;case2" --benefit "<evidence>"`
4. Promote (`DEPLOYED` requires human-approved proposal): `python -X utf8 $cli skill-promote <skill_id> --status VERIFIED --evidence "<pytest_output>"`

## 4. Formal Completion Gate, Proposals & WAL Backups
- Pipe `verify-gate` JSON via stdin script in PowerShell 5.1 (required `code` keys: `tests_passed`, `static_or_lint_checked`, `regression_safe`).
- Review proposals & telemetry: `python -X utf8 $cli proposals` / `cost-report` / `usage-report` (or open the Side Pane UI via `evolution_open_dashboard`).
- WAL-safe backup & verification:
```powershell
python -X utf8 $cli backup --dest "$HOME/.gemini/antigravity-backup/evolution-snapshot"
python -X utf8 $cli restore-verify --backup-dir "$HOME/.gemini/antigravity-backup/evolution-snapshot"
```
