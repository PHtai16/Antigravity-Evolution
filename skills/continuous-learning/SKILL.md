---
name: continuous-learning
description: >-
  Evolution 2.0 continuous learning, Skill Factory, failure intelligence, and
  safety-guarded improvement pipeline. Uses zero-AI local batch curation,
  versioned verification gates, staleness detection, and secret redaction.
---

# Continuous Learning & Skill Factory (Evolution 2.3)

Learning runs locally without extra AI calls per event. `PostToolUse` (`run_command|invoke_subagent`) and `Stop` queue events and record non-double-counted `cost_ledger` telemetry; Fast Path queries bypass heavy learning overhead.

## Selective Extraction & Verification Lifecycle
- Extract verified causal recovery lessons (`failed command -> root error -> recovery fix -> passing command`) directly from `transcript_full.jsonl` while skipping normal TDD red-phase `pytest` runs and ephemeral tool noise.
- Distinguish `RAW` / `UNDER_REVIEW` observations from `VERIFIED` knowledge. Never auto-promote `RAW` items without reproducible evidence.
- Deduplicate `failure_patterns` by normalized `(technology, symptoms)` signature and track `usage_count` when lessons are injected at `SessionStart`.
- Preserve proposal decisions (`approved`, `rejected`, `deployed`, `rolled_back`) across transcript re-analysis.
- Detect stale knowledge via SHA-256 file hashes and TTL (`check-staleness`).
- **Evolution Safety Guard**: Never auto-modify `GEMINI.md`, `rules/AGENTS.md`, `config.json`, `hooks.json`, `engine/redactor.py`, `HUMAN-APPROVAL-001`, or `ENG-TEST-001` without explicit user approval.

## Skill Factory (10-Step Gated Flow)
1. Check existing skills first (`cli.py skill-gap --task "<goal>" --domain "<domain>" --occurrences <n>`). Never create a skill for a one-off task.
2. Create a complete 12-section draft (`cli.py skill-create`) only for recurring gaps.
3. Validate independently (`cli.py skill-test`) with declared test cases and cost/benefit evidence.
4. Promote to `VERIFIED` / `DEPLOYED` (`cli.py skill-promote`) only after passing tests; use `cli.py skill-rollback` on regression.

## CLI Operations
Run from `$HOME/.gemini/config/plugins/antigravity-evolution`:
- Batch-process queued events (0 AI calls): `python -X utf8 engine/cli.py batch-learn --force`
- Prune noisy failures & backfill causal lessons: `python -X utf8 engine/cli.py prune-noise --backfill`
- Analyze transcript manually: `python -X utf8 engine/cli.py learn --transcript <path> --objective "<goal>"`
- Verify knowledge: `python -X utf8 engine/cli.py verify <item_id> --evidence "<output>"`
- Check skill gap: `python -X utf8 engine/cli.py skill-gap --task "<goal>" --domain "<domain>" --occurrences 2`
- Rollback knowledge or skill: `python -X utf8 engine/cli.py rollback <item_id> --version <n>` / `skill-rollback <skill_id> --version <n>`
