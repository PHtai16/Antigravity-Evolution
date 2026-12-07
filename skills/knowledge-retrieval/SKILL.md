---
name: knowledge-retrieval
description: >-
  Progressive-disclosure retrieval of verified technical knowledge, confirmed
  failure patterns, reusable skills, and agent/usage metrics from the persistent
  evolution store before starting tasks.
---

# Progressive Knowledge Retrieval

Before starting medium, large, or unfamiliar tasks:

1. **Query Targeted Verified Context**:
   ```powershell
   $cli = "$HOME/.gemini/config/plugins/antigravity-evolution/engine/cli.py"
   python -X utf8 $cli query "<keywords>" --limit 5
   ```
2. **Check Freshness & Provenance**:
   - Prefer `VERIFIED` items with matching `tech_context` and fresh `file_hashes`.
   - Review `CONFIRMED` / `PROBABLE` failure patterns before retrying failing commands.
   - Run `check-staleness` if workspace files changed significantly since the lesson was recorded.
3. **Inspect Telemetry & Usage**:
   ```powershell
   python -X utf8 $cli agent-stats
   python -X utf8 $cli usage-report
   ```
4. **Share Lean Context**: Include only concise relevant snippets in subagent briefs instead of re-reading full project files.
