---
name: evolution-maintenance
description: >-
  Audits and maintains the Antigravity Evolution 3.0 store, causal learning
  metrics, team blueprints, skill ecosystem registry, MCP lifecycle, cost
  intelligence ledger, proposals, and schema migrations with verified rollback.
---

# Evolution Store Maintenance & Ecosystem Audit (v3.0)

Run periodic or on-demand maintenance on `~/.gemini/antigravity/evolution-store/`:

1. **Health, causal learning quality, conflict check, skill & MCP lifecycle audit**:
   ```powershell
   $cli = "$HOME/.gemini/config/plugins/antigravity-evolution/engine/cli.py"
   python -X utf8 $cli maintain
   python -X utf8 $cli learning-report
   python -X utf8 $cli detect-conflicts
   python -X utf8 $cli skill-audit
   python -X utf8 $cli mcp-audit
   python -X utf8 $cli check-staleness
   python -X utf8 $cli schema-version
   ```
2. **Batch learning, Cost Intelligence & Runtime Capabilities**:
   ```powershell
   python -X utf8 $cli batch-learn
   python -X utf8 $cli cost-report
   python -X utf8 $cli usage-report
   python -X utf8 $cli runtime-capabilities
   ```
3. **Blueprints & Proposals**:
   ```powershell
   python -X utf8 $cli blueprints
   python -X utf8 $cli proposals
   ```
   Changes to global rules, security policies, approval gates, or destructive schema edits require explicit user approval (`HUMAN-APPROVAL-001`).
4. **Backup & Rollback**:
   ```powershell
   python -X utf8 $cli backup --dest "$HOME/.gemini/antigravity-backup/evolution-snapshot"
   python -X utf8 $cli restore-verify --backup-dir "$HOME/.gemini/antigravity-backup/evolution-snapshot"
   ```
   - Toggle off `antigravity-evolution` in Antigravity Customizations UI to disable immediately.
