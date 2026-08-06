# Conan Review Skill Usage

How to apply the `conan-review` skill in **local agent sessions**.

## 1) Load the prompt docs as needed

- **Every review:** [prompts/review-guidance.md](prompts/review-guidance.md) + [prompts/review-workflow.md](prompts/review-workflow.md)
- **Multiple reviewer passes:** add [prompts/synthesis-workflow.md](prompts/synthesis-workflow.md)
- **Formatting:** [prompts/summary-and-inline-templates.md](prompts/summary-and-inline-templates.md) and [prompts/output-structure.md](prompts/output-structure.md)

## 2) Single local flow

One mode: **review in chat**. No separate publish/dry-run branch in this skill; integration with hosted tools is outside these docs.

1. Load PR context and the **full** diff for this review (each session is a new review; no incremental commit tracking).
2. Run one or more review passes; if multiple, synthesize per synthesis doc.
3. Return summary + structured findings in plain text by default.

**Default:** do not require marker-delimited JSON in the reply; use [prompts/output-structure.md](prompts/output-structure.md) only when the user wants machine-parseable output.

## 3) Checklist

```text
- [ ] Guidance + workflow docs consulted
- [ ] Synthesis doc used if N > 1
- [ ] Severity / label consistency from review-guidance
- [ ] Output matches user expectation (chat vs optional JSON from output-structure)
```
