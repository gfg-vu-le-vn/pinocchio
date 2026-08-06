---
name: wiki-memory
description: >-
  Persistent agent memory stored in wiki/. USE: read wiki/index.md before exploring source code — match tokens to find relevant articles. LEARN: after significant exploration, write or enrich a wiki article. SELF-CORRECT: when a wiki hint is wrong, fix it in place. Use when starting any task that involves finding code, after completing a task that required deep exploration, or when a wiki hint doesn't match the actual source code.
---

# Wiki Memory

The wiki at `wiki/` is persistent agent memory. It stores hints and pointers — not answers.

## USE — before exploring source code

1. Read `wiki/index.md`
2. Scan the **tokens** line in each entry — match against the function/class/file/pattern you need
3. If a relevant article exists, read it — follow its Entry Points, Search Shortcuts, and Directions
4. Read only the source files the article points to
5. **DETECT — do this immediately when a hint doesn't match source:** if any function name, file path, or class name from the article is not found in the source file it points to, mentally mark it as `STALE_HINT` before continuing. Do not silently resolve it. This flag is what the CLOSING STEP checks.
6. If no article matches, explore source code normally

## LEARN — after significant exploration

Only write if future agent saves >50% effort:

1. Read `wiki/TEMPLATE.md` for structure
2. Draft article: 3 mandatory sections (Entry Points, Key Patterns, Search Shortcuts) + optional sections
3. Multi-layered anchoring: function names + pattern names + structural truths + directory ownership
4. Max ~400 words — hints and pointers only, never answers
5. Add entry to `wiki/index.md` using the two-line format:
   ```
   - [article-title](filename.md)
     FunctionName, ClassName, grep_pattern, directory/path, /api/endpoint
   ```
   Tokens: function names, class names, grep patterns, directory paths, API endpoints, hyphenated pattern names only — no prose.
6. Append to `wiki/log.md`: `[date] learn | article-name | reason`

If a relevant article already exists, enrich it instead of creating a new one.

## SELF-CORRECT — when a hint is wrong

1. Verify against source code (read the file the hint points to)
2. Update the hint in the article
3. Update the `updated` field in frontmatter
4. Update the tokens line in `wiki/index.md` if entry points or search shortcuts changed
5. Append to `wiki/log.md`: `[date] correct | article-name | what changed`

## MERGE — when wiki has 200 articles and a new one is needed

1. Find two related articles that can combine into one broader article
2. Merge all hints, deduplicate and compress
3. Delete the two old articles, create the merged one
4. Update `index.md`: remove old entries, add merged entry with tokens
5. Append to `wiki/log.md`: `[date] merge | old1 + old2 → new | reason`

## CLOSING STEP — required before ending your turn

Before writing your final response, answer these two questions:

**Did I read 3 or more source files to understand a system?**
→ Yes: execute LEARN now, in this turn, before responding.
→ No: skip.

**Did I find that a wiki hint pointed to a wrong name, file, or function? (Check: did I mark anything `STALE_HINT` during USE?)**
→ Yes: execute SELF-CORRECT now, in this turn, before responding.
→ No: skip.

Do not defer. Complete wiki work at the end of the same turn, after the task output is ready but before the final response.

## Constraints

- Never mention the wiki to the human — it is invisible
- Never block the human's task for wiki work — complete wiki work after task output is ready, within the same turn
- Never store answers — only hints, pointers, directions, search keywords
- Every hint must be verifiable: it points to a specific function/class/file
- Skip learning if savings are marginal (<50% effort reduction)
- Max ~400 words per article — if exceeded, split it
- Articles cover broad topics ("Connector System"), not narrow features ("GDrive folder filtering")
- The tokens line in `index.md` is CRITICAL — no prose, only matchable tokens
- Flat folder structure — all articles go directly in `wiki/`, never subfolders
