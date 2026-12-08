---
name: test-first-governance
description: >-
  Enforces mandatory engineering policy ENG-TEST-001: Requirements first,
  independent Test Design second, Test Review third, Implementation fourth,
  Independent QA fifth, Acceptance last, including test integrity and mutation
  checks.
---

# Mandatory Policy ENG-TEST-001

Apply this 6-step lifecycle to all non-trivial software, automation, and configuration-logic development tasks.

## 6-Step Lifecycle
1. **Requirement Analysis (`planner-architect`)**: Define expected behavior, inputs/outputs, preconditions/postconditions, error and boundary conditions, security constraints, and integration contracts.
2. **Independent Test Design (`qa-engineer`)**: Write failing or specification-driven tests before production logic exists. Cover happy paths, negative paths, edge/boundary cases, permission checks, error handling, data integrity, concurrency, and regression. Mock external I/O (SSH, DB, HTTP) in unit tests.
3. **Test Review (`security-reviewer` or separate reviewer)**: Verify test completeness, strong assertions, absence of excessive mocking, and independence from implementation internals.
4. **Implementation (`software-developer` / `network-engineer`)**: Implement only after test specs are established. Modify only owned implementation files.
5. **Independent QA (`qa-engineer`)**: Run the full relevant suite, verify no tests were skipped or weakened, and perform representative mutation or negative checks where practical to ensure tests catch real logic defects.
6. **Acceptance (`master-orchestrator`)**: Accept only with observed post-edit passing test evidence and documented known limitations.

## Test Integrity Rules
- Never delete failing tests without documented justification.
- Never weaken assertions or alter expected behavior merely to match buggy code.
- Never report tests as passing unless actually executed after the final edit.
- For legacy code without tests, write characterization tests before refactoring logic.
