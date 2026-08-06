---
name: validated-phases
description: >
  Breaks large, detail-heavy tasks into smaller confidence-building phases
  using a Karpathy-style validation-first approach. Conversational: discuss,
  implement when possible, verify, then advance one phase at a time. Use when
  user says "use validated-phases", "validated phases", "validated-phases",
  or "apply validated-phases".
---

# Validated Phases

Break large, ambiguous, detail-heavy tasks into validated phases, inspired by [Karpathy's "A Recipe for Training Neural Networks"](http://karpathy.github.io/2019/04/25/recipe/): inspect raw reality first, build a thin end-to-end skeleton, prove a narrow case, then add complexity gradually.

**Core principle:** phase by **confidence**, not by feature list. Never plan beyond the next phase — the data does not exist yet. Implement features first whenever possible; later phases depend on what real code reveals.

## Required inputs

- A large task, project, initiative, migration, workflow, system, process, or ambiguous goal.
- Desired outcome (if known).
- Known constraints, stakeholders, current process, or examples (if available).

## When NOT to use

- Tiny/simple tasks that can be answered directly.
- User clearly wants immediate execution with no discussion — skip framework.
- High-stakes legal, medical, financial, compliance, or safety-critical advice — mark uncertainty, recommend expert review.
- User wants a specific downstream artifact (RFC, RCA, deck, dashboard): complete the phases first, then offer to summarize or hand off to the appropriate skill.

## Per-phase loop

For each phase below, run this loop **before moving on**:

1. **Discuss** — one focused question at a time. Include a recommended answer: best guess from prior context; mark `unknown` if no signal.
2. **Verify enough data** — confirm enough info to act. If not, ask more. If user says "skip questions" / "draft now", proceed with assumptions clearly labeled.
3. **Implement (when possible)** — ask: *"Ready to implement this now, or describe and move on?"* Prefer implementing — real code generates the data needed for the next phase.
4. **Record evidence** — capture what was learned: outputs, metrics, surprises, failures, broken assumptions.
5. **Confirm advance** — ask: *"Ready to move to phase N+1?"* Do not jump ahead.

Never produce a full multi-phase plan upfront. Design each phase only after the previous phase's evidence exists.

## Phases

### Phase 1 — Data equivalent
Identify the raw reality to inspect: users, inputs, existing workflow, tickets, logs, spreadsheets, APIs, edge cases, manual decisions, failure cases. Ask what real examples, outliers, duplicates, corrupt inputs, hidden assumptions, and current human decisions must be reviewed.

### Phase 2 — Thinnest end-to-end skeleton
Smallest workflow touching input → output. Define the minimal success metric. Strip polish, automation, optimization, integrations, edge cases. Make it observable and easy to validate.

### Phase 3 — Dumb baseline
Simplest manual/current/rule-based comparison (current process, spreadsheet, single-user workflow, static report). State what the new work must beat.

### Phase 4 — Prove a narrow case
One scenario, user group, market, dataset slice, integration, or happy path. Define what "works completely" means. Require concrete validation evidence before expanding.

### Phase 5 — Add complexity, one layer at a time
Expand only one dimension per phase: users, markets, data sources, integrations, automation, permissions, scale, edge cases, UX polish, reliability, performance. State hypothesis + validation check for each layer.

### Phase 6 — Harden for real-world variation
Add monitoring, error handling, fallback paths, documentation, ownership, alerting, data quality checks, access controls, runbooks, rollback plans. Identify silent-failure points; define checks that catch bad outputs, broken assumptions, hidden regressions.

### Phase 7 — Tune and scale
Optimize cost, speed, quality, reliability, adoption, maintainability, UX. Do not tune before skeleton + narrow case are proven. Scale only after validation evidence is strong.

## Edge cases

- **No task provided** — ask: *"What big task or project should we work through phase by phase?"*
- **Task is already simple** — answer directly, say this framework is unnecessary.
- **Vague context** — ask up to 2–3 focused questions, then start phase 1 with assumptions clearly labeled.
- **User wants to skip ahead** — push back: explain that phase N depends on phase N-1's evidence. If user insists, mark unverified assumptions.
- **User asks for current facts or external data** — use available tools; do not guess.

## Done check (per phase)

A phase is complete when:

- Questions answered or assumptions explicitly labeled.
- Implementation done — or explicitly deferred with stated reason.
- Validation evidence recorded (outputs, metrics, observations).
- User confirmed ready to advance.
