# Conan Review Skill Validation Checklist

## Prompt coverage

- [ ] [prompts/review-guidance.md](prompts/review-guidance.md) — focus areas + score + label consistency
- [ ] [prompts/review-workflow.md](prompts/review-workflow.md) — branch gate, diff scope, unresolved comments, severities
- [ ] [prompts/synthesis-workflow.md](prompts/synthesis-workflow.md) — judge matrix when N > 1
- [ ] [prompts/summary-and-inline-templates.md](prompts/summary-and-inline-templates.md) — summary table + inline pattern
- [ ] [prompts/output-structure.md](prompts/output-structure.md) — fields + optional markers

## Local / agent behavior

- [ ] Default reply is structured chat text, not mandatory JSON
- [ ] Optional JSON + markers documented only in output-structure
- [ ] SKILL does not point at repository implementation files

## Quality

- [ ] Full diff reviewed for the session (no skipped “already reviewed” regions)
- [ ] No duplicate findings for issues already in existing inline comments (per workflow)

## Usability

- [ ] `SKILL.md` links all `prompts/` files
- [ ] Supporting docs link `prompts/` where relevant
