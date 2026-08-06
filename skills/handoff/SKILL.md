---
name: handoff
description: >-
  Compact the current conversation into a research doc so a fresh agent can
  continue the work. Use when the user says "handoff", "/handoff", "create
  handoff doc", or passes a next-session focus like "handoff: fix the search
  bug".
argument-hint: "What will the next session focus on?"
---

# Handoff Skill

Produce a `docs/xxx-name.md` research doc that gives a fresh agent everything
it needs to continue the work. Follow the **mini research template** structure —
all handoff context is packed into its three sections.

---

## Step 0 — Determine the doc path

1. Shell: `ls docs/ | grep -E '^[0-9]' | sort -n | tail -1` to find the
   highest existing number.
2. Increment by 1 → `NNN`.
3. Derive a short slug (2-4 words, kebab-case) from:
   - The argument the user passed, **OR**
   - The main topic of the conversation if no argument was given.
4. Target path: `docs/NNN_<slug>.md`

---

## Step 1 — Write the doc

Write the file immediately — do NOT summarise in chat and wait for approval.
Use the mini research template as the exact structure. Fill each sub-section
with handoff-specific content as described below.

---

```
# <Title — what the next session is about>

> **Handoff doc** — created <date>. Next session focus: <argument or inferred topic>
>
> **Artifacts from this session** (do not duplicate — reference only):
> - Files changed: <list paths or "none">
> - Commits / PRs / issues: <URLs or "none">
> - Suggested skills for next session: <skill names or "none">

---

## 1. Background

> **Done when:** A fresh agent reads this cold and knows where things stand.

### Current State
<!-- What exists now: decisions made, code state, features in place -->

### Trigger
<!-- What the user asked for / what prompted this conversation -->

### Current Flow
<!-- ASCII diagram or step-by-step of the flow touched this session -->

### What Has Been Tried or Ruled Out
<!-- Approaches decided on, dead ends found, options eliminated -->

---

## 2. Problem Statement

> **Done when:** The next agent has a clear, unambiguous mandate.

### What are we solving?
<!-- One sentence: what the next session must accomplish -->

### Why does this matter?
<!-- What breaks or stays broken if left alone -->

### Success Criteria
<!-- Observable, verifiable — how the next agent knows it is done -->

---

## 3. Recommended Solution

> **Done when:** One solution, filtered through all four Karpathy lenses,
> traces directly to section 2.
> Leave blank (see note below) if this session did not reach a solution.

### Karpathy Filter

| Lens | Question | Answer |
|------|----------|--------|
| Think Before Writing | What assumption am I making? What is the tradeoff? | |
| Simplicity First | What is the minimum change that satisfies the requirement? | |
| Surgical Changes | Which lines/functions must change — and which must NOT? | |
| Goal-Driven | How does this directly solve the problem in section 2? | |

### Recommended Solution
<!-- One solution only. If blank, see open questions below. -->

### Open Questions / Blockers
<!-- Things the next agent must resolve before writing code -->
```

---

## Step 2 — After writing

Tell the user in one line: path to the doc + the next-session focus you
captured.

Then check: **is Section 3 empty?**

- **Yes (no solution reached):** Ask the user — _"Section 3 is empty — the
  session didn't reach a solution yet. Want to work through it now before
  handing off?"_
- **No (solution present):** Stop. The doc is complete.

---

## Rules

- **Reference, don't duplicate.** Commits, PRs, ADRs, plans already exist —
  put their paths/URLs in the artifacts block, not their content.
- **One solution in Section 3.** If multiple were discussed, pick the one that
  was agreed on or the strongest candidate and note the others were ruled out
  in Section 1.
- **Slug from the argument.** If the user passed an argument (e.g. "handoff:
  fix the search bug"), the slug and Section 2 title must reflect that focus,
  not the full conversation history.
- **Never bulk-summarise in chat.** Write to the doc first; chat gets one line.
