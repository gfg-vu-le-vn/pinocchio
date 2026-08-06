# Conan Review Skill Examples

## Example A: Local review

### User request

“Review this PR diff in Conan style.”

### Expected behavior

1. Apply [prompts/review-guidance.md](prompts/review-guidance.md) and [prompts/review-workflow.md](prompts/review-workflow.md).
2. Reply with summary + findings (path, lines, severity, title, body).

### Example response shape

```text
Summary: One blocker on auth; otherwise small cleanups.

1) [blocker] src/auth/handlers.py (lines 88–92)
   Title: ...
   ...

2) [low] tests/test_auth.py (line 12)
   Title: ...
   ...
```

## Example B: Multiple passes → synthesis

### User request

“I ran two passes; merge into one review.”

### Expected behavior

Follow [prompts/synthesis-workflow.md](prompts/synthesis-workflow.md), then emit one summary and one deduplicated finding list.
