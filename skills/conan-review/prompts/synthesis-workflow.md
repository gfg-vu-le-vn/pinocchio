# Synthesis workflow (generalist–judge)

Use when merging multiple independent reviewer runs into one canonical result.

## SYNTHESIS WORKFLOW (Generalist-Judge)

### 1. Gather PR context before judging the diff

- Use the PR title and description to understand the intended change.
- If the PR references external tickets, incident notes, or error trackers, use them as supporting context. Title often embeds ticket IDs.
- When read-only tools exist for those systems, fetch details in **read-only** mode only (no creates/updates/deletes).
- Treat metadata as context only, not proof the implementation is correct.

### 2. Review all findings from all generalist runs (N runs)

Decide final findings and severity. **Ignore** findings that duplicate existing inline review comments.

First **cluster** similar findings across runs (same root cause, location, impact).

#### Judge decision matrix (multi-reviewer)

1. **Strong consensus**  
   - Most reviewers (or at least two independent runs) report the same issue.  
   - **Action:** Merge into one canonical finding with strongest evidence.

2. **Partial consensus / complementary evidence**  
   - Different dimensions of the same defect (e.g. logic + security + reliability).  
   - **Action:** Synthesize into one multi-dimensional finding; keep concrete evidence from each run.

3. **Minority / singleton find**  
   - Only one reviewer reports an issue; others silent.  
   - **Action:** If severity is `high` or `blocker`, verify explicitly against the PR diff; include only if clearly valid. If `medium` or `low`, **discard** to reduce noise.

4. **Direct conflict**  
   - Reviewers suggest conflicting fixes (e.g. performance vs readability).  
   - **Action:** Arbitrate using repository guidance; pick one direction and explain why.

5. **Pedantic noise**  
   - Minor style/nits without meaningful impact.  
   - **Action:** Omit from `findings` unless useful and actionable.

6. **Hallucination / unsupported claim**  
   - Claim not supported by code evidence.  
   - **Action:** Discard to preserve trust and precision.

### 3. Final summary

Synthesize **one** final summary from all runs and existing inline context. Base it on existing inline comments and reviewer outputs; follow the summary template in [summary-and-inline-templates.md](summary-and-inline-templates.md).

### 4. `resolved_inline_comments`

Review `resolved_inline_comments` from all runs, deduplicate, merge into one final list.

### 5. Overall score

Use per-run `overall_score` values as **context** only—do not mechanically average.

Derive the final score from the **synthesized** output:

- **`value` (1–10):** holistic (quality, correctness, design, tests, merged findings), same bands as in [review-guidance.md](review-guidance.md).
- **`label`:** must satisfy the consistency rule vs final merged findings **and** any existing unresolved inline comments.
- **`rationale`:** one sentence tied to synthesized findings.

If no run provided a usable `overall_score`, omit `overall_score` from the output.

### RULES FOR SYNTHESIS

- Keep only high-confidence, actionable issues; preserve useful suggestions when precise.
- Do not invent issues not supported by reviewer outputs.
- Every finding’s `severity` must be exactly: `low`, `medium`, `high`, or `blocker`.
