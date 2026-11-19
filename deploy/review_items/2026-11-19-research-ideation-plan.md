# Research ideation implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task by task.

**Goal:** Retain mechanism descriptions, separate plausibility/exploration reasoning and execution-alignment critiques in the existing research loop.

**Architecture:** A focused ideation module owns schema augmentation, advisory comparisons and alignment validation. Existing proposal/review JSON and scientific memory carry the results; historical contracts remain usable.

**Tech Stack:** Python 3.10, existing jsonschema and pytest; no new dependencies.

**Spec:** 2026-11-19-research-ideation-design.md

## Global constraints

No dataset access, model training, live agent calls, dependency installation or service restart. Preserve normal-only learning, budget gates, frozen plans, ranking weights and confirmation policy. Operator exemption covers only proposal/critic infrastructure and tests. All edits remain in the managed worktree.

## Review focus

Historical proposals missing descriptors must remain readable. Paraphrased mechanisms must not be advertised as reliably recognized. Repeated mechanisms with distinct questions remain valid. New review outputs must survive memory snapshots. Missing original proposals or implementation evidence must not produce invented alignment.

### Task 1: Structured proposal assessment and advisory comparison

**Files:** `schemas/research_ideation.schema.json`, `orchestrator/research_ideation.py`, `orchestrator/planning_contract.py`, `orchestrator/controller.py`, `tests/test_research_ideation.py`.

**Interfaces:** `augment_proposal_schema(schema) -> dict`; `validate_assessment(proposal, known_ids) -> None`; `mechanism_comparisons(proposal, prior) -> dict`.

- [x] Write failing CPU tests for generated-schema requirements, strict provider compatibility, paraphrased claims sharing canonical descriptors, absent historical descriptors, invalid/self prior references and legitimate follow-ups.
- [x] Run the tests and observe expected missing-feature failures.
- [x] Implement the versioned contract and integrate prompts, pre-insertion validation and advisory event persistence without replacing ranking or existing identity checks.
- [x] Run ideation/proposal/provider/planning regression tests.

### Task 2: Original-question audit and persistent memory

**Files:** `orchestrator/research_ideation.py`, `orchestrator/experiment_plan.py`, `orchestrator/model_registry.py`, `agents/researcher.md`, `agents/critic.md`, `tests/test_research_ideation.py`.

**Interfaces:** `augment_review_schema(schema) -> dict`; `validate_alignment(review) -> None`. Critic context includes the stored original proposal, immutable plan and available measured evidence. Memory retains new proposal assessments and review alignment fields.

- [x] Write failing tests for alignment evidence, audit-required new reviews, legacy review compatibility, bounded repair and memory retention.
- [x] Run tests and observe expected failures.
- [x] Implement review augmentation and input/persistence plumbing; document the distinction between local exploration and community availability.
- [x] Run affected suites, then the full offline suite. Review the diff independently and fix material issues with regression tests.

### Completion

Record test results and limitations in the review item. Leave a reviewable worktree without merging or starting research.

## Verification record

Focused pre-change baseline: proposal repair, research decisions and provider-schema tests passed; experiment-plan/research-decision baseline also passed. New tests first failed for the absent ideation module; targeted regression tests additionally reproduced missing historical descriptor handling, empty-descriptor false matches, no-run audit memory loss and incomplete source requests before their fixes.

Final offline suite: `python -m pytest -ra` using the existing source checkout's Python 3.10 virtual environment: **838 passed, 21 skipped in 69.05 seconds**. All 16 new ideation tests passed. Skips cover explicitly gated Bubblewrap/user-namespace integration. `git diff --check` passed. No new dependency, live research call, scientific training run, dataset access or service restart was performed.

Independent static code review found two important issues; both were fixed with failing-then-passing regression tests and the full suite rerun. No deferred review findings. The working copy remains in its managed isolated worktree; integration into the operator's main checkout is a separate action.
