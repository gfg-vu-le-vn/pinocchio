---
name: conan-review
description: Run Conan-style pull request reviews in local agent sessions using detached prompt docs (guidance, workflow, synthesis, output shape). Use when reviewing PR diffs locally with multi-pass synthesis and severity gating; each session is a full new review (no incremental reviewed-commit tracking).
---

# Conan Review Skill

## Purpose

Mirror Conan review **rules and workflow** in local chat: same focus areas, severity semantics, branch/diff steps, inline re-evaluation, and judge-style synthesis when multiple passes exist.

Detailed wording lives only under **`prompts/`** (see below)—not in executable code paths.

## Prompt library (source of truth)

Read and follow these in order when depth is needed:

| File | Role |
|------|------|
| [prompts/review-guidance.md](prompts/review-guidance.md) | Focus areas, scoring rubric, label vs severity consistency |
| [prompts/review-workflow.md](prompts/review-workflow.md) | Branch check, context, full diff inspection, unresolved comments, high-confidence findings |
| [prompts/synthesis-workflow.md](prompts/synthesis-workflow.md) | Merging N reviewer runs (judge matrix, final score) |
| [prompts/summary-and-inline-templates.md](prompts/summary-and-inline-templates.md) | PR summary table and inline suggestion pattern |
| [prompts/output-structure.md](prompts/output-structure.md) | Payload fields; optional marker-wrapped JSON for interchange |

## Scope guard

- **Local only:** deliver the review in this conversation unless the user explicitly asks for another format.
- **No repo path pointers:** this skill does not require opening or citing implementation files from the codebase; use the `prompts/` docs above.

## Findings (conversation output)

Express each finding in plain structured form: **path**, **line range**, **severity**, **title**, **body**.

Severities: `low` | `medium` | `high` | `blocker`.

Default chat output does not require JSON or marker lines; see [prompts/output-structure.md](prompts/output-structure.md) when strict interchange is needed.

## Short workflow

```text
- [ ] Load context (title, description, full diff under review)
- [ ] Apply review-workflow + review-guidance
- [ ] If N > 1 pass: apply synthesis-workflow
- [ ] Emit summary + ordered findings (and optional resolved-thread notes if applicable)
```

## Additional resources

- [usage.md](usage.md)
- [validation-checklist.md](validation-checklist.md)
- [examples.md](examples.md)
