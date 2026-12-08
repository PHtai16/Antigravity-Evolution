---
name: continuous-learning
description: >-
  Evolution 2.0 continuous learning, Skill Factory, failure intelligence, and
  safety-guarded improvement pipeline. Uses zero-AI local batch curation,
  versioned verification gates, staleness detection, and secret redaction.
---

# Continuous Learning & Skill Factory (Evolution 3.0)

Learning runs locally without extra AI calls per event. `PostToolUse` (`run_command|invoke_subagent`) and `Stop` queue events and record non-double-counted `cost_ledger` telemetry; Fast Path queries bypass heavy learning overhead.

## Evidence-Based Causal Lifecycle (`COLLECTED -> NORMALIZED -> CANDIDATE -> VALIDATED -> VERIFIED -> ACTIVE`)
- Separate `EXPERIENCE`, `OBSERVATION`, `KNOWLEDGE`, `RECOVERY_RULE`, `SKILL`, and `GLOBAL_RULE`. Never treat sequential success as causal proof without FailureCategory match, concrete action/parameter delta, and clean outcome verification.
- Any truncated or quote-unbalanced recovery command is automatically marked `QUARANTINED`. Contradictory rules are marked `CONFLICTED`, and wrong rules are retired via `cli.py revoke` with downstream skill cascade.
- Strip raw session UUIDs, usernames, emails, and secrets from model-facing text while retaining `source_session_id` internally for audit.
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
- Verify or activate knowledge: `python -X utf8 engine/cli.py verify <item_id> --evidence "<output>"` / `activate <item_id>`
- Revoke faulty knowledge & cascade: `python -X utf8 engine/cli.py revoke <item_id> --reason "<why>"`
- Audit & migrate legacy store + learning metrics: `python -X utf8 engine/cli.py migrate-v3` / `learning-report`
- Check skill gap & ecosystem overlaps: `python -X utf8 engine/cli.py skill-gap --task "<goal>" --domain "<domain>" --occurrences 2` / `skill-audit`
- Rollback knowledge or skill: `python -X utf8 engine/cli.py rollback <item_id> --version <n>` / `skill-rollback <skill_id> --version <n>`
