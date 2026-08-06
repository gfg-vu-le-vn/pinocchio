# Review output structure

Describes the canonical **payload shape** for a completed review (findings, summary, scores, resolved threads).

## Local agent chat

For everyday local review in conversation, respond with a **short summary** and a **structured findings list** (path, line range, severity, title, body). You do **not** need marker lines or raw JSON unless the user asks for machine interchange.

## Machine-interchange JSON (optional)

When a strict, parseable payload is required, wrap JSON between these markers:

- Start: `<<<CODE_REVIEW_JSON>>>`
- End: `<<<END_CODE_REVIEW_JSON>>>`

Do not put extra text outside the markers when using this form.

### Example payload shape

```json
{
  "overall_score": {
    "value": 7,
    "label": "<approve|approve_with_suggestions|request_changes|hold>",
    "rationale": "one sentence justifying the score"
  },
  "summary": "short markdown summary for the PR level",
  "findings": [
    {
      "path": "relative/path.py",
      "start_line": 10,
      "end_line": 12,
      "severity": "<low|medium|high|blocker>",
      "title": "brief issue title",
      "body": "markdown explanation; optional suggestion block can follow the inline template"
    }
  ],
  "resolved_inline_comments": [
    {
      "comment_id": 123456,
      "reason": "issue no longer present in the current diff"
    }
  ]
}
```

### Rules

- If there are no findings, `findings` may be an empty array `[]`.
- **`findings`** = **new** findings only; do not duplicate issues already present in existing inline comments.
- **`summary`** should reflect existing inline comments and reviewer outputs where applicable, and can follow [summary-and-inline-templates.md](summary-and-inline-templates.md).
- For **`body`**, the inline comment pattern in [summary-and-inline-templates.md](summary-and-inline-templates.md) applies when suggesting small, exact edits.

### Optional repository guidance

If the repo ships a root **`PR_REVIEW.md`**, treat it as extra review policy (subject to reasonable length). Fold it mentally under “additional repository guidance” when reviewing.
