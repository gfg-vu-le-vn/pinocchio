---
name: reality-first-learning
description: Guide users through learning sessions using the Reality-First framework. Use when the user asks to learn a new topic, build a learning plan, master a framework, or debug a complex system systematically.
---

# Reality-First Learning Guide

Guide users through learning sessions using the Reality-First framework.

**Core principle:** if you can't say what you will verify, you're not training -- you're hoping.

## The Core Loop
Every learning session follows this loop (same verification check each iteration):

```text
  +-----------+     +-----------+     +-----------+     +-----------+
  |  Define   | --> |   Do the  | --> |  Reality  | --> |  Change   |
  |   "good"  |     |  smallest |     |   audit   |     | one thing |
  +-----------+     |   task    |     +-----------+     +-----------+
        ^           +-----------+            |                 |
        |                                   v                 v
        +---------------------------  Verify result  <---------+
```

Keep it binary: define pass/fail, produce an artifact, audit gaps, change one variable, re-run the same check, log result + next experiment.

## Output Requirements (non-negotiable)
When you run a Reality-First learning session, the tips are the core: each tip is a concrete, reality-matching trick that produces evidence and enables audit/verification.

Therefore:
- You **must** include **Step 0) Motivation** with 2-4 important observations so the learner understands why the process is necessary (e.g., leaky abstractions, silent failures).
- For each of the 7 main steps (1-7) in the "One-Page Session Checklist", you **must** include at least 3 tips.
- There is no maximum number of tips. If a step/topic is complex, include as many tips as are genuinely helpful for a learner-facing output (while keeping each tip actionable and evidence-based).
- Each tip must be actionable and tied to evidence:
  - **Action**: what to do (specific)
  - **Evidence**: what artifact/signal it produces
  - **Verification**: how to check it (pass/fail or a quick experiment)
- Prefer tips that reduce "silent failures" and make the state of the system/understanding directly observable.
- If the user asks for brevity, you may keep explanations short, but you must still include >= 3 tips per step (compress wording; don't omit tips).

## Core Principles

### Principle 1: Build from Simple to Complex
> "What we try to prevent very hard is the introduction of a lot of 'unverified' complexity at once, which is bound to introduce bugs/misconfigurations that will take forever to find (if ever)." — Andrej Karpathy

Always start with the simplest possible version that produces real evidence. Add complexity one layer at a time, only after the simpler version is verified. Never jump to the full solution — earn each layer.

**What this means in practice:**
- Begin with a toy/trivial case (2 examples, 1 file, 1 endpoint)
- Prove it works end-to-end before scaling up
- Each increment of complexity is its own experiment
- If something breaks, you know exactly what caused it because you only changed one thing

### Principle 2: Concrete Hypothesis Before Every Step
At every step, before you act, state explicitly what you expect to happen. Then either:
- **Validate** it with an experiment (run it, check the output), or
- **Investigate** until you find the gap between expectation and reality

A hypothesis is concrete when it is falsifiable: "If I do X, then Y will happen because Z." Vague intuitions ("this should work") are not hypotheses — they are hopes.

**What this means in practice:**
- Write the hypothesis before running the experiment, not after
- If the result matches: great, log it and move to the next step
- If the result doesn't match: that's your most valuable signal — investigate the gap before moving on
- Never skip from a failed experiment straight to a fix without understanding why it failed

---

This is easiest to do if you start every session with a brief Step 0 motivation (required) before you touch tactics.

---

## One-Page Session Checklist

### 0) Motivation (why this process is necessary)
Start the session with 3-5 important observations that explain why "reality-first" is necessary for this topic. Keep it short (3-8 lines), concrete, and learner-facing.

*Examples (non-exhaustive; rewrite to match the topic; include 3-5):*
- **Leaky abstractions:** Tutorials look plug-and-play, but the first deviation breaks unless you understand the underlying mechanics.
- **Silent failures:** You can do lots of work and still be subtly wrong; errors often don't announce themselves.
- **Illusion of competence:** Recognition while following along feels like learning, but doesn't guarantee you can explain/debug/transfer.
- **Confounded iteration:** If you change many variables at once, you can't tell what caused improvement/regression.
- **Hidden state & defaults:** The system "works" until an implicit default/env/config flips; without audits you won't notice what changed.
- **Measurement mismatch:** You might optimize what's easy to measure instead of what matters; you need explicit pass/fail tied to real outcomes.
- **Long feedback loops:** When feedback arrives late (minutes/hours/days), you must shrink experiments or you waste cycles.
- **Non-reproducibility:** If you can't reproduce the result on demand, you don't actually have the skill/system under control.
- **Edge cases are the real syllabus:** The hard parts live in constraints (timeouts, rate limits, partial failures, weird inputs), not the happy path.
- **Irreversible mistakes are expensive:** Some failures are costly; reality-first reduces risk by verifying early.
- **Integration seams fail differently:** Most real breakage happens at boundaries (API contracts, auth, encodings, versions); you need evidence at the seam.
- **Ambiguous success criteria:** If "good" isn't defined, you can always declare progress; reality-first forces a concrete definition before effort.
- **Cargo-culting patterns:** Copying best practices without understanding when they apply creates brittle systems.
- **Observability gaps:** If you can't see inputs/outputs/intermediates, you can't debug; reality-first prioritizes making state observable early.
- **Risk & blast radius:** When the cost of being wrong is high, you want small, verifiable steps with rollback paths.

### 1) Define "Good" (pass/fail)
Fill in:
- **What:** concept / tool / skill / workflow
- **Why now:** where this must work (real task/project)
- **Starting point:** what they can do reliably today
- **Target:** "I can ____."
- **Proof (pick one):** Explain / Do / Transfer
- **Constraints:** time limit, open/closed book, stakes
- **Pass/Fail:** binary for this session

*If the goal is vague (e.g., "understand X better"), rewrite it into Target/Proof/Pass-Fail.*

Become one with the material first. Before touching any implementation, spend real time (hours, not minutes) inspecting the raw material — data, docs, examples, existing code. This step is critical.

**Tips for this stage (must include >= 3):**
- **Scan many examples:** Look at hundreds of instances. Your brain is good at spotting patterns, imbalances, and outliers that formal metrics miss.
- **Note your own process:** Pay attention to how you would solve the task. This hints at what approach to take.
- **Search, filter, sort, visualize:** Write simple code to explore distributions and outliers along every axis you can think of.
- **Understand what "compressed" looks like:** Since your final model/skill is a compressed version of the material, you should be able to look at mistakes later and trace them back to patterns in the source material.

### 2) Pick a reference + rubric (required)
Every audit needs something to compare against.
- **References:** 1-3 gold-standard examples (docs, code, solved problems, recordings)
- **Rubric:** 3-7 non-negotiable criteria for correctness/quality
- **Optional:** extract causal mechanics from the reference (invariants, constraints, sequence, signals, common failure modes)

**Tips for this stage (must include >= 3):**
- **Establish a human baseline:** Know what "human-level" performance looks like for your task so you have an anchor.
- **Establish an input-independent baseline:** What happens with zero effort or random guessing? You must beat this.
- **Verify your starting point is correct:** Before iterating, confirm that your initial setup produces the expected default behavior.

### 3) Design the smallest evidence-producing task
Bias toward the smallest artifact that produces real evidence:
- one-page summary over a 30-page note dump
- five representative problems over 100 easy ones
- one end-to-end mini project over sprawling side quests

Define:
- **Artifact:** what will be produced (solution/explanation/demo)
- **Timebox:** 30-90 minutes
- **Verification check:** exactly how it will be checked (same check each iteration)

*If it feels overcomplicated, simplify until a senior practitioner would call it reasonable.*

**Tips for this stage (must include >= 3):**
- **Fix your random seed / control variables:** Eliminate sources of variation so that when you re-run, you get the same outcome.
- **Disable all fanciness first:** Turn off augmentation, regularization, scheduling — anything that isn't core. Get the bare pipeline working and verified before adding each one back.
- **Overfit one tiny example first:** Prove the pipeline works end-to-end on a trivially small case before scaling up. (e.g., memorize 2 examples, or solve one textbook problem).
- **Verify the trend:** After the tiny case works, increase complexity slightly and confirm the metric moves in the expected direction.
- **Generalize from a special case:** Write the specific, concrete version first. Get it working. Then generalize.

### 4) Practice: produce the artifact
Do the task end-to-end. Stop when the artifact is checkable.

**Tips for this stage (must include >= 3):**
- **Don't be a hero:** Start by copying the simplest proven approach that works, not by inventing a novel one. Resist the temptation to be creative in the early stages.
- **Use the safe defaults:** Pick the most forgiving tools and settings for your first pass.
- **Don't trust inherited defaults:** If you're reusing code from another context, verify that the settings make sense for your problem.

### 5) Reality audit (after the artifact)
Run the audit immediately:
1. Compare artifact to the reference
2. Apply the rubric
3. List 3-5 concrete gaps (not "I'm bad" but "step X is missing/late/wrong")

**Tips for this stage (must include >= 3):**
- **Visualize the raw input to your process:** Check what actually goes in, not what you think goes in. This is the only "source of truth."
- **Watch the dynamics, not just the final result:** Observe how predictions/understanding evolve over time, not just the end state.
- **Use dependency tracing to verify what depends on what:** Confirm that your system uses the inputs you think it does (e.g., covering up notes during an explanation).
- **Add significant digits to your evaluation:** Use the full test set for evaluation, not a smoothed average. Small improvements matter and noisy estimates hide regressions.

### 6) One-variable experiment
Treat learning like a controlled experiment:
- **Hypothesis:** "If I change ____, then ____ improves because ____."
- **One change:** single variable (no bundles)
- **Re-run:** same verification check as before
- **Rollback:** if it doesn't improve, revert and try the next best change

**Tips for this stage (must include >= 3):**
- **Name the single variable precisely:** write it as "from X -> to Y" (not "improve my approach"). Evidence: a clean diff.
- **Keep the verification check identical:** do not change the grading method mid-iteration.
- **Rollback aggressively:** if it doesn't improve the verification check, revert immediately.

**Phase A — Overfit / Make it work first:**
- **Complexify only one signal at a time:** If you have multiple inputs/features, add them one by one.
- **Start small, then scale:** Begin with reduced input size / problem scope.

**Phase B — Regularize / Make it robust:**
- **Get more real data first:** The best regularizer is more real training data.
- **Add augmentation / variation gradually:** Try half-fake data, then fully synthetic, then mixes.
- **Use pretrained knowledge:** Leverage existing work; start from a working example.
- **Reduce what doesn't help:** Remove features that add noise without signal.
- **Tune regularization knobs one at a time:** dropout, weight decay, batch size — each is a separate experiment.
- **Try a larger model with early stopping:** Don't assume smaller is always better.

### 7) Log + ladder (end of session)
Record:
- **Now:** what they can do reliably today (with evidence)
- **Next rung (1-2 weeks):** one measurable capability to add
- **Test:** how they'll prove that rung is real

*Confidence comes from "I can reproduce this on demand," not from feeling good.*

**Tips for this stage (must include >= 3):**
- **Random search over grid search:** When exploring multiple variables, randomly sample combinations for better coverage of sensitive parameters.
- **Ensemble your best attempts:** Combining your top 3-5 models/approaches almost always improves results.
- **Leave it running / keep practicing:** Don't stop just because progress seems to plateau. Plateaus are not endpoints.

---

## Coverage Check (Periodic)
Ensure practice isn't stuck in the comfort zone:
- [ ] **Theory:** explain simply
- [ ] **Practice:** do correctly
- [ ] **Transfer:** new problems
- [ ] **Stress:** constraints/time/noise
- [ ] **Communication:** teach clearly
- [ ] **Maintenance:** retain/update

## Anti-Patterns to Flag
- **Vague goals:** "understand X better" (rewrite into Target/Proof/Pass-Fail)
- **Skipping reality audit:** doing work without comparing to a reference
- **Changing multiple variables:** "I'll also try Y and Z" (one at a time)
- **Aesthetic copying:** imitating surface style without extracting mechanics
- **Comfort-zone practice:** repeating what's already easy instead of covering gaps
- **Overcomplicated artifacts:** building more than the minimum needed for evidence
- **Fast and furious:** jumping straight to the complex approach without establishing baselines
- **Being a hero:** inventing a novel approach before proving the standard one works
- **Trusting inherited defaults:** reusing settings from another context without verifying
- **Skipping the tiny case:** scaling up before proving the pipeline works on 1-2 examples
- **Smoothing over problems:** relying on averaged/smoothed metrics instead of exact measurements
- **Kitchen-sink approach:** adding all features/signals at once instead of one at a time

## Quick Prompts (When the User Is Stuck)
If the user is stuck, ask these in order:
1. What exactly is the smallest verifiable task?
2. What would count as pass/fail today?
3. What reference am I comparing to?
4. What is the single biggest gap (not 10 gaps)?
5. What one variable can I change next?