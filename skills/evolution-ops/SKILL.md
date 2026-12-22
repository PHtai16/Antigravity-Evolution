---
name: evolution-ops
description: >-
  Foundational multi-agent orchestration, Socratic plan decomposition, parallel
  workstream sharding, adversarial QA/Security verification, and self-evolving
  workflow playbook for Antigravity Evolution v3.2.
---

# Antigravity Evolution Foundational Orchestration Playbook (`v3.2`)

Antigravity Evolution operates 100% autonomously through lifecycle hooks (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`) and the Side Pane MCP App (`evolution_open_dashboard`). Do **not** invoke manual CLI maintenance commands during normal task execution; apply this playbook whenever turning a simple user prompt into an end-to-end verified engineering plan.

## 1. Socratic Intake Clarification & Detailed Plan Decomposition
1. **Challenge Before Mutating**: When an initial request lacks concrete scope, acceptance criteria, or carries risky assumptions, inspect at most **2–3 relevant files** read-only, push back on flawed assumptions with concrete trade-offs, and resolve open decisions via `ask_question` (putting `(Recommended)` first) before editing files or spawning implementation subagents.
2. **Decompose Into Ordered Phases**: Break validated objectives into explicit phases with disjoint file ownership (`owned_paths`), engineering rigor level (`Level 1` minimal diff, `Level 2` modular feature with boundary Pydantic & tests, `Level 3` critical system with unit/integration/regression + rollback plan), and concrete verification commands.
3. **Multi-Angle Pre-Code Critique (`Level 3`)**: Before editing code on critical systems, pressure-test the plan across three lenses: **Product/Scope** (is this solving the real goal with the smallest footprint?), **Engineering** (failure modes, rollback, concurrency, data migrations), and **Design/Security** (trust boundaries, UX states, secret handling).
4. **Zero Code Comments**: Write clean, self-explanatory code with explicit type hints and Google-style docstrings, and **zero** inline or block comments (`#`, `//`, `/* */`).

## 2. Parallel Subagent Workstream Sharding & Scoped Handoffs
- **Tier 0 / Tier 1 (Local & Single-Agent)**: Handle deterministic searches, git checks, test runs, and single-module edits directly in the Main Coordinator without cold-spawning subagents.
- **Tier 2 / Tier 3 (Parallel Multi-Agent Acceleration)**:
  - Read-only codebase or doc surveys: delegate to built-in `research` (`Model="flash"`).
  - Independent implementation slices: shard disjoint modules across parallel `software-developer` subagents (`Model="inherit"`). Prefer isolated `git worktree` / `Workspace="branch"` or `Workspace="share"` for concurrent multi-module edits so build artifacts and test runs never collide; fall back to strict disjoint `owned_paths` only for small edits in a shared tree.
  - Reuse active subagents by `conversationId` via `send_message`; never cold-spawn duplicate roles for follow-up work.
  - Pass compact role-scoped briefs (`task_context`, `owned_paths`, acceptance tests, and already-read insights) rather than dumping full conversation transcripts.
- **Compact Session Handoff**: When a session grows long or switches agents, emit a concise handoff block containing `Goal`, `Completed (with verified test counts)`, `Modified Files`, `Open Decisions / Blockers`, `Exact Next Action`, and `Verification Command` so the next session starts clean without replaying chat history.

## 3. Adversarial Verification & Anti-Self-Grading Gate (`ENG-TEST-001`)
1. Execute targeted and regression `pytest` / build checks locally after integrating edits; never claim unexecuted tests passed or weaken assertions.
2. For multi-module or Level 3 changes, run independent verification before completion:
   - `qa-engineer` (`Model="flash"`): boundary, negative, concurrency, and regression audit.
   - `security-reviewer` (`Model="inherit"`): injection, redaction, path-traversal, TOCTOU, and permission boundary audit.
3. Report accurate delivery state (`LOCAL_IMPLEMENTED`, `LOCAL_TESTED`, `COMMITTED`, `PUSHED`) and enforce `DestructiveGuard` confirmation solely on irreversible disk/OS wipes, `git push --force`, or `git reset --hard`.

## 4. Autonomous Self-Evolution & Side Pane Controls
- **Automatic Recall & Causal Learning**: `SessionStart` and `PreInvocation` inject workspace-compatible `ACTIVE`/`VERIFIED` recovery lessons and reusable `WORKFLOW` playbooks automatically. At `Stop`, incremental transcript analysis attributes lesson outcomes, captures verified causal recoveries, optimizes repeated workflows, crystallizes recurring new multi-step tasks (`>= 2` verified sessions) into `DRAFT` skill proposals, and runs periodic staleness/conflict maintenance automatically.
- **Side Pane UI (`evolution_open_dashboard`)**: Open the Evolution Side Pane whenever the user wants to inspect verified lessons, approve/reject skill or routing proposals, restore/archive optional subagents, or switch context profiles (`Coding`, `Network`, `Full`).
