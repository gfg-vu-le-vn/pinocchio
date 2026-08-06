---
name: opensrc
description: Fetch dependency source code via git for deeper implementation context. Use when needing to understand how a library works internally, debug unexpected behavior, or read actual source beyond types and docs. Triggers on "fetch source for", "read the source of", "how does X work internally", "clone repo".
allowed-tools: Bash(git:*)
---

# Source Code Fetching with git

Cache location: `opensrc/<owner>/<repo>/` (gitignored).

## Fetch or Update

```bash
# Clone or pull latest in one step
src() {
  local dest="opensrc/$1"
  if [ -d "$dest" ]; then
    git -C "$dest" pull --ff-only
  else
    mkdir -p "$(dirname "$dest")"
    git clone --depth=1 "https://github.com/$1" "$dest"
  fi
  echo "$dest"
}

# Usage
src owner/repo

# Specific tag
git clone --depth=1 --branch v3.22.0 https://github.com/owner/repo opensrc/owner/repo
```

## Explore

```bash
rg "symbol" opensrc/owner/repo
cat opensrc/owner/repo/src/types.ts
find opensrc/owner/repo -name "*.ts" | head -20
```

## Manage

```bash
git -C opensrc/owner/repo pull --ff-only  # update
rm -rf opensrc/owner/repo                 # remove one
rm -rf opensrc/                           # clear all
```

## When to use

Fetch source when types/docs don't reveal internal behavior. Skip for simple API questions docs can answer.
