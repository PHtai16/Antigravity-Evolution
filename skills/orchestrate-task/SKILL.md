---
name: orchestrate-task
description: >-
  Adaptive multi-agent orchestration workflow (Evolution 2.0) for Master
  Orchestrator. Routes tasks onto Fast Path, Single-Agent, or Multi-Agent
  blueprints, coordinates bounded parallelism, scopes context handoffs, and
  enforces Verification Engine completion gates.
---

# Adaptive Multi-Agent Orchestration

## Step 1 — Adaptive Triage (Complexity on Demand)
Run deterministic adaptive planning before spawning any subagent:
```powershell
$cli = "$HOME/.gemini/config/plugins/antigravity-evolution/engine/cli.py"
python -X utf8 $cli plan --task "<summary>"
```
- **Fast Path (`fast_path`)**: Simple informational questions or Tier 0 local checks (`git`, `pytest`, lint, JSON/YAML validation, store queries) -> answer or run directly with 0 subagents.
- **Single-Agent Path (`single_agent`)**: Focused single-domain work -> execute in Main Agent or 1 matched role using relevant verified skills.
- **Multi-Agent Path (`multi_agent`)**: Cross-domain, multi-module, or high-risk tasks -> use the Agent Architecture Factory output (`coordination_pattern`, `recommended_agents`, or verified `reuse_blueprint_id`).

Retrieve concise `VERIFIED` context via `knowledge-retrieval` and pass scoped handoff snippets rather than broadcasting full conversation history.

## Step 2 — Capability-Aware Model Routing
Match `Model` in `invoke_subagent` explicitly to task capability (`PreToolUse` denies omitted/`inherit` on lightweight tasks):
- `Model: "flash_lite"`: classification, metadata extraction, log scanning.
- `Model: "flash"`: reading/summarizing docs, preliminary review, knowledge curation, browser UI.
- `Model: "inherit"` or `"pro"`: `planner-architect`, `security-reviewer`, complex debugging, multi-file `software-developer` or `network-engineer` implementation.

## Step 3 — Pattern Execution, Reuse & Bounded Parallelism
1. Execute according to selected coordination pattern (`pipeline`, `fan_out_fan_in`, `expert_pool`, `producer_reviewer`, `supervisor`, `hierarchical`).
2. Keep concurrent workers `<= 3` (`max_concurrent_subagents`) and total subagents `<= 6` (`max_subagent_calls`). Assign strict non-overlapping file ownership (`Workspace: "share"` or `"branch"` for parallel writers; `"inherit"` for read-only roles).
3. Reuse active subagents via `send_message` instead of calling `invoke_subagent` twice for the same role.
4. **Smart Debate (On-Demand Only)**: Trigger only on competing viable architectures, high security risk, or conflicting evidence; cap at 2 rounds and arbitrate strictly by observed evidence, never blind majority vote.

## Step 4 — Verification Engine & Completion Gate
Never accept a producer's self-reported completion without domain evidence. Run local tests/checks first, escalate to `qa-engineer` / `security-reviewer` for Tier 2/3 or adversarial checks, and record gate status via `cli.py verify-gate` when formal acceptance applies. Persist proven teams via `cli.py blueprints --save-from-task` only after observed passing verification.
