# Summary and inline templates

## PR review summary template

A good PR summary should answer:

1. Overall impression  
2. What looks good  
3. Main issues  
4. Suggested next step  

```markdown
### Overall
{{Overall impression}}

### Good Points
✓ {{What looks good 1}}
✓ {{What looks good 2}}

### Needs attention
List of findings (include all new findings and existing unresolved/resolved inline comments):
- If no findings (both new findings and existing unresolved/resolved inline comments are empty), say "✅ No issues found."
- Else, format as a table: | No. | Resolved? | Severity | 🔍 Issue | 💡 Suggestion | File / Lines |
    - Severity: blocker=⛔ Blocker, high=⚠️ High, medium=🔸 Medium, low=🔹 Low.
    - Resolved?: resolved=✅, unresolved=➖.

### Suggested next steps
👉 {{Suggested next step 1}}
👉 {{Suggested next step 2}}
```

## Inline comment template

Use for per-line or per-range feedback when that format is helpful:

> {{ Short description of the issue }}

**Suggestion:** {{ Brief improvement }}

```suggestion
{{ Only include suggestion code when the fix is small and exact }}
```
