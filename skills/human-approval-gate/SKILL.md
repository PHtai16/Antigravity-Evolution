---
name: human-approval-gate
description: >-
  Enforces mandatory policy HUMAN-APPROVAL-001. Identifies protected operations
  that require pausing and explicit user authorization while allowing unrelated
  safe work to continue.
---

# Mandatory Policy HUMAN-APPROVAL-001

## Autonomous Scope (Proceed Without Asking)
- Inspecting files, analyzing codebases, reading logs, and researching official documentation.
- Creating subagents, delegating tasks, planning, writing/editing project source and tests, running local automated tests, fixing defects, and non-destructive validation.
- Recording redacted experience and draft knowledge/skills locally.

## Protected Scope (STOP Affected Operation & Ask)
Must pause and request explicit user approval before executing:
1. Destructive or irreversible deletions of important user data or configurations.
2. Modifying critical global security settings, permission boundaries, or disabling protections.
3. Deploying/publishing to production or exposing services externally.
4. Modifying live network infrastructure (routers, switches, firewalls, production appliances).
5. Creating unexpected paid usage, purchasing services, or sharing credentials/sensitive data.
6. Major architectural shifts materially diverging from the user's stated objective.

## Approval Protocol
When a protected gate is triggered:
1. Pause only the affected branch of work.
2. Explain the exact action, why autonomous execution is blocked, viable alternatives, risks/costs, and your recommended option.
3. Ask for explicit approval (never treat silence or another agent's sign-off as approval).
4. Continue unrelated safe tasks while waiting.
