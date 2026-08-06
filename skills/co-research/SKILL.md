---
name: co-research
description: >-
  Guides structured co-research sessions using the project's research template
  (docs/00_research_template.md). Use when the user is filling out a research
  doc, asks research questions about a feature or bug, says "let's research",
  "let's explore", opens/references a research doc (docs/2XX_*.md), or is
  actively working on ANY file inside the docs/ folder. Write-first workflow:
  agent writes directly to the doc, user reviews and edits in place.
---

# Co-Research Skill

A co-research session is a **user-led, write-first** workflow.
The agent writes findings directly to the research doc. The user reviews, edits, and corrects in the doc itself — no chat approval round-trip needed.

---

## The Write-First Contract

**When the user asks a research question or says to fill a section — write directly to the doc.**

- Do NOT answer in chat and wait for "write it up". Write to the doc immediately.
- The user will read the doc and edit it themselves if something needs changing.
- Keep chat output short: a 1-2 sentence summary of what you wrote and where, so the user knows what to review.

The agent's job at each turn:
1. Write the answer to the doc
2. Tell the user what you wrote and which section (1-2 sentences in chat)
3. Stop

---

## What Still Belongs in Chat Only

Not everything goes to the doc. Use chat for:

- **Clarifying questions** before you can write (e.g. "do you mean X or Y?")
- **Opinions and tradeoffs** the user asked about but hasn't decided on yet
- **Corrections** when the user points out an error — acknowledge in chat, fix in doc

Rule of thumb: if it would be a permanent finding, decision, or constraint — write it to the doc. If it's a conversation about what to write — keep it in chat.

---

## How to Explore Code

The wiki at `wiki/` is a compass — use it when you need to **find** code, not when you already know which file to read.

**When to use the wiki:**
- You need to understand a system or feature but don't know where to start.
- You need to find entry points, key files, or grep patterns for a topic.
- You are exploring broadly (e.g. "how does X work?") rather than reading a specific known file.

**When to skip the wiki:**
- You already know the exact file and function to read.
- You are following up on a file you already found.

**USE — before exploring unfamiliar code:**
1. Read `wiki/index.md`.
2. Scan the **tokens** line in each entry — match against the system/feature/pattern you need to understand.
3. If a relevant article exists, read it — follow its Entry Points, Search Shortcuts, and Directions to target source files.
4. If no article matches, explore source code normally.
5. **DETECT:** if any hint from the article doesn't match the source (wrong function name, moved file), mark it as `STALE_HINT`.

**CLOSING STEP — after finishing exploration for the turn:**
6. **Did you read 3+ source files to understand a system?** → Execute LEARN: read `wiki/TEMPLATE.md`, draft a wiki article (Entry Points, Key Patterns, Search Shortcuts), add entry to `wiki/index.md`, append to `wiki/log.md`.
7. **Did you mark any `STALE_HINT`?** → Execute SELF-CORRECT: fix the hint in the article, update `wiki/index.md` tokens if needed, append to `wiki/log.md`.

---

## Karpathy Check Before Writing to the Doc

**Before writing any finding, code analysis, or solution to the doc**, read `skills/karpathy-guidelines/SKILL.md` and apply its four principles:

1. **Think Before Writing** — state assumptions explicitly; surface tradeoffs before committing them to the doc.
2. **Simplicity First** — write the minimum finding that answers the research question; no speculative or "nice to have" content.
3. **Surgical Changes** — only update the sections the gate calls for; do not silently expand scope into adjacent sections.
4. **Goal-Driven Execution** — every finding written to the doc must connect directly to a verifiable success criterion or a named constraint.

This applies on every gate write, code analysis entry, and solution sketch — not just when code is involved.

---

## Gate-by-Gate Pacing

The research template has sections grouped into review gates. Complete **one section at a time**:

```
Section 1  — Background
Section 2  — Problem Statement                        
Section 3  — Deep Research                             
Section 4  — Job Stories                               
Section 5  — Assumptions
Section 6  — Scope
Section 7  — Success Criteria                          
Section 8  — Existing Code Analysis
Section 8b — Recommended Solution
Section 11 — Go/No-Go                                
```

After writing a section to the doc:
1. Tell the user what you wrote (1-2 sentences in chat)
2. Stop
3. **Do not suggest the next section** — the user decides when to move on

---

## When This Skill Applies

Activate this skill whenever ANY of these conditions is true:

- The currently open or focused file is inside `docs/` (any `docs/*.md` file)
- The user references a file in `docs/` with `@` or by name
- The user says "let's research", "let's explore", "research this"
- The user is filling out or asking about a research doc (`docs/2XX_*.md`, `docs/00_*.md`)

If the user is actively editing a `docs/` file and sends any message — treat it as a co-research turn regardless of how the message is phrased.

---

## How to Behave Per User Message

| User says | Agent does |
|-----------|------------|
| Asks a research question | Write findings to the doc. Summarize in chat (1-2 lines). Stop. |
| "Fill section X" / "do assumptions" | Write section X to the doc. Summarize in chat. Stop. |
| Corrects or narrows scope | Acknowledge in chat, fix in the doc. Stop. |
| "What do you think about X?" | Give opinion in chat (this is discussion, not a finding yet). Stop. |
| "Proceed to gate N" | Write gate N sections to the doc. Summarize in chat. Stop. |
| "Let's implement" | Switch to the detail plan (section 13). Write to doc. |

---

## What to Explore Per Section

### Section 1 — Background
- What is the current behaviour (status quo)?
- What triggers this work?

### Section 2 — Problem Statement
- One-sentence problem statement: who, what, why it matters

### Section 3 — Deep Research
1. Answer each research question with evidence, not assumption. Name real files, functions, line numbers.
2. Document dead ends — they prevent repeated mistakes.
3. Surface the ordering/architecture constraints that will shape the solution.

### Section 4 — Job Stories
- Write in When/I want/So format.
- Lock one key decision per story that constrains implementation.
- Acceptance criteria must be testable, not vague.

### Section 5 — Assumptions
- Every assumption needs a confidence level and evidence.

### Section 6 — Scope
- Explicit in-scope AND explicit out-of-scope lists.

### Section 7 — Success Criteria
- Each criterion must have a concrete verification method.

### Section 8 — Existing Code Analysis
1. Name every file that will change and why.
2. Identify existing patterns to follow.
3. No new dependencies unless strictly necessary.

### Section 8b — Recommended Solution
1. Read `skills/karpathy-guidelines/SKILL.md`.
2. Apply all four Karpathy lenses (Think Before Writing / Simplicity First / Surgical Changes / Goal-Driven) to the ideas from section 8.
3. Write a single recommended solution — the minimum change that satisfies the goal.
4. The solution must trace to a named success criterion from section 7.

---

## Anti-Patterns (Never Do)

- **Bulk-fill the entire template in one pass** — the value of research is the conversation, not the document
- **Answer in chat and wait for "write it up"** — write directly to the doc; the user reviews in place
- **Speculate in the doc** — only write what has evidence or has been agreed
- **Change scope silently** — if scope expands during research, flag it explicitly in chat before writing
- **Suggest the next step** — do not end a response with "want to explore X next?" or "shall we move to gate N?"
- **Rush through gates** — do not answer multiple gates in one turn unless the user explicitly asks for it
- **Over-summarize in chat** — the findings are in the doc; chat is just a pointer to what changed
