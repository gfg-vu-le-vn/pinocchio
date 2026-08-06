---
name: review-research
description: Review and score a research document or file. Use when the user asks you to view, read, review, or score a research file.
---

# Review Research

## Quick Start

When the user asks you to view, review, or score a research file, you MUST follow these steps before proceeding with your review:

### Step 1: Read the Prerequisites
Before analyzing the research file, you must read and internalize two core skill philosophies. Use your `Read` tool to read the following:

1. **Karpathy Guidelines**: Read the skill located at `skills/karpathy-guidelines/SKILL.md`.
2. **Reality First**: Read the skill located at `skills/reality-first-learning/SKILL.md`.

### Step 2: Read the Research File
Read the target research document specified by the user using the `Read` tool.

### Step 3: Conduct the Review & Calculate the Score
Evaluate the document strictly through the lenses of the two prerequisite skills, and calculate a score out of 100 points based on the following rubric:

- **Simplicity (25 points)**: Does the research avoid over-engineering and speculative abstractions? Does it propose the simplest possible solution?
- **Surgical Precision (25 points)**: Are the proposed changes localized and minimal? Does the plan touch only what is strictly necessary?
- **Verifiability / Goal-Driven (25 points)**: Are the success criteria strictly defined as binary pass/fail? Does it design the smallest evidence-producing task to verify the result?
- **Reality Check (25 points)**: Does the document use real, existing codebase references (actual file paths, functions, and imports) instead of abstract pseudocode?

### Step 4: Provide Feedback and Score
Present your findings to the user clearly. You must include:
1. **The Final Score**: E.g., `Score: 85/100` along with a breakdown of points awarded per category.
2. **Qualitative Feedback**: Surface any confusion, tradeoffs, scope creep, or blocking questions based on your evaluation against the guidelines. 
3. **Actionable Recommendations**: Recommend 1-2 small, verifiable experiments or surgical edits if the current plan lacks them.
