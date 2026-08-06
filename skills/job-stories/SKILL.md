---
name: job-stories
description: Write job stories in When/I want/So format with optional decision locks and acceptance criteria. Use when the user asks to add job stories, write user requirements, document features, or create behavioral specifications.
---

# Job Stories

Job stories capture requirements by focusing on situation and motivation rather than personas.

## Format

```markdown
### JS-# — Short descriptive title

**When** [situation or context],
**I want** [action or capability],
**So** [outcome or benefit].

> **Decision locked:** [Optional - finalized decision that constrains implementation]
```

## Writing Guidelines

1. **Numbering**: Use sequential `JS-#` identifiers (JS-1, JS-2, etc.)
2. **Title**: Brief phrase describing the capability (e.g., "Share a Project with role-based collaboration")
3. **When**: Describe the situation or trigger, not the user role
4. **I want**: State the desired action or capability
5. **So**: Explain the value or outcome achieved
6. **Decision locked**: Add only for decisions that are finalized and should not be revisited

## Example

```markdown
### JS-3 — Collaborate inside the shared Project (Chat role)

**When** I (User B) join a shared project with "Chat" access,
**I want** to be able to view all project context and create/continue chats inside the project,
**So** I can contribute results without needing admin-like permissions.

> **Decision locked:** Chat role CAN create new chats and CAN continue existing chats.
```

## Checklist

When writing job stories, verify:

- [ ] Each story has a unique JS-# identifier
- [ ] Title is concise and descriptive
- [ ] When/I want/So are all present
- [ ] Situation (When) is specific enough to guide implementation
- [ ] Outcome (So) explains the value, not just the action
- [ ] Decision locks are added only for finalized constraints
- [ ] Acceptance criteria cover both allowed and restricted actions
