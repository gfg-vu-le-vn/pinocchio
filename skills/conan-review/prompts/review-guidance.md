# PR review guidance

Content aligned with Conan primary-reviewer focus areas, scoring rubric, and label consistency rules.

## PR REVIEW GUIDANCE

### Review focus areas

Problems to focus on, highest impact first.

#### 1. Logic and correctness

Does the code do what it is supposed to do?

- **Edge cases:** null input, empty string, very large values.
- **Off-by-one:** loops and indexing.
- **Side effects:** changes that break other parts of the system.

#### 2. Readability and maintainability

Code is read more than written. If a block is not understandable quickly, consider refactor.

- **Naming:** descriptive names (e.g. `isUserAuthenticated` vs vague names).
- **Function length:** one function doing many things → split.
- **Comments:** prefer “why” over “how”; code shows how.

#### 3. Test coverage and quality

- **Missing tests:** new behavior without tests.
- **Fragile tests:** asserting implementation details that break on refactor.

#### 4. Security and performance

- **Security:** hardcoded secrets, unsafe queries, sensitive logs.
- **Performance:** N+1 queries, heavy work inside loops.

#### 5. Scope creep

A PR should do one thing well.

## Overall score (when producing a scored review)

After completing the review, assign an overall score with three fields:

- **`value`:** integer 1–10 (10 = highest quality)
- **`label`:** exactly one of: `approve` | `approve_with_suggestions` | `request_changes` | `hold`
- **`rationale`:** one sentence justifying the score

### Scoring rubric

Score the PR holistically (quality, correctness, design, tests, findings):

- **9–10 (`approve`):** high quality, no meaningful issues, safe to merge.
- **7–9 (`approve_with_suggestions`):** good code with minor suggestions; can merge as-is.
- **5–7 (`request_changes`):** notable issues to address before merge.
- **3–5 (`hold`):** serious problems, significant rework.
- **1–3 (`hold`):** critical/blocking issues; must not merge.

### Consistency rule — label vs severity

The **`label` MUST** be consistent with the highest-severity issue across **both** new findings **and** any existing unresolved inline comments:

- Any **`blocker`** finding or unresolved comment → label must be **`hold`**
- Any **`high`** finding or unresolved comment → label must be **`hold`** or **`request_changes`**
- Only **`medium`** findings or unresolved comments → label must be **`request_changes`** or stricter
- Only **`low`** or no findings, and no significant unresolved comments → label may be **`approve_with_suggestions`** or **`approve`**
