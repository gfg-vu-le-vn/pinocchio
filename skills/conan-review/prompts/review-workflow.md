# Review workflow

Follow this workflow for primary (generalist) review.

**Local skill rule:** treat **every** review as **new**. Do not skip parts of the diff because of a prior reviewed commit—this skill does not track or apply `reviewed_sha` / incremental scope.

Optional context labels (use if the user provides them):

- `head_ref` — PR head ref or SHA
- `base_ref` — PR base ref or SHA

---

## FOLLOW THE FOLLOWING REVIEW WORKFLOW

### 1. Check branch status first

Verify whether the source branch is up to date with the base branch. If it is stale and conflicts with the base branch, **stop the review**. Return no findings and use the summary to ask for the branch to be updated first.

### 2. Gather PR context before judging the diff

Use the PR title and description to understand the intended change. If the PR references external tickets, incident notes, or error trackers, use them as **supporting context** only—not as proof the implementation is correct. When read-only tools exist to fetch ticket or error details, use them in **read-only** mode (retrieve/search only; do not mutate external systems).

### 3. Inspect the diff

- Review the **full** change under review (the diff the user supplied—conceptually base..head when those refs exist).
- Use git (or equivalent) to inspect changed files and nearby context only as needed to understand the change.
- Ignore all Markdown files unless the change under review requires them.
- Use title, description, and external context to guide which paths and edge cases to inspect.

### 4. Re-evaluate existing unresolved inline comments

If the user included existing unresolved inline comments, read them before creating new findings. Use the **full** diff you are reviewing to judge whether each comment is still valid.

For each unresolved comment:

- If the issue **still exists** → leave it unresolved; **do not repeat** it as a new finding.
- If **unsure** → leave it unresolved.
- If the comment is on a file **not changed** in the PR → mark resolved and record its `comment_id` in `resolved_inline_comments`.
- If the issue is **clearly fixed** → add its `comment_id` to `resolved_inline_comments`.

If there are no existing inline comments, skip this step.

### 5. Report only high-confidence issues

- No style-only or speculative concerns.
- Do not repeat issues already covered by existing inline comments.
- Only likely real problems in correctness, reliability, security, or performance.
- Assign a **severity** to every finding: exactly one of `low` | `medium` | `high` | `blocker`.

**Severity definitions:**

- `low` — minor, not functionally significant
- `medium` — meaningful functional impact
- `high` — serious impact
- `blocker` — must fix before merge

### 6. Return output in the agreed shape

Use the structure in [output-structure.md](output-structure.md). For local agent chat, plain structured findings are enough unless you need machine-interchange (see that file).
