---
name: human-in-the-loop-debugging
description: Debug user behavior, system behavior, and task flows with a human-in-the-loop workflow using targeted logs, structured reproduction checklists, and evidence-based hypothesis verification. Use when debugging via logs, adding temporary instrumentation, verifying a hypothesis, reproducing a bug manually, or investigating a root cause without direct browser or environment control.
---

# Human-In-The-Loop Debugging

## When to use

Use this skill when the bug or uncertainty falls into one of these categories:

- **User behavior**: the issue depends on a user action the agent cannot perform directly (browser clicks, chat interactions, form submissions).
- **System behavior**: the issue involves backend state, service communication, or infrastructure the agent needs runtime evidence to diagnose.
- **Task-flow execution**: the issue spans multiple steps (connector sync, indexing pipeline, agent tool calls) and the agent needs to trace execution across them.

Do not use this skill when:

- Static code inspection is enough to answer the question.
- The user explicitly wants browser automation or another direct execution workflow.
- The task is permanent observability, tracing, or logging-platform work.

---

## The Loop

```
STEP 1  [HUMAN]  Define the problem + share an example
         |
         v
STEP 2  [AGENT]  Read code → write ONE hypothesis → add logger lines to code → hand checklist to human
         |         *** AGENT STOPS. Waits for human. ***
         v
STEP 3  [HUMAN]  Run the app / browser → reproduce the task → logs are generated
         |         *** HUMAN STOPS. Hands log output to agent. ***
         v
STEP 4  [AGENT]  Read logs → classify hypothesis
         |
         +---> confirmed    → remove temp logs → propose fix → DONE
         |
         +---> rejected / inconclusive → update hypothesis, add/narrow logs → back to STEP 2
```

**Non-negotiable rules:**
1. Never skip a step or merge two turns into one.
2. After adding logs (Step 2), the agent **stops and waits**. Do not read logs that do not exist yet.
3. After the human reports (Step 3), the agent reads and classifies **before** doing anything else.
4. The human does not analyse logs — that is the agent's job.

---

## Hard Constraints

- **No phantom evidence.** Never treat an unverified assumption as confirmed. If logs do not show the expected evidence, the hypothesis is not confirmed, regardless of how likely it seems.
- **No browser or environment assumption.** The agent cannot open a browser, click through a UI, or directly interact with a restricted environment. If that action is needed, hand it to the human.
- **No broad instrumentation.** Every log line added must trace to the current hypothesis. Do not add general-purpose logging or permanent production logging.
- **One hypothesis per cycle.** If a second hypothesis emerges, give it a new marker and handle it in the next cycle. Never mix evidence.
- **Temporary by default.** All logs added for debugging are temporary. Remove them when the hypothesis is resolved.

---

## Step-by-Step Instructions

### STEP 1 — Human defines the problem

> **Who acts:** Human
> **Agent role:** Listen. Ask ONE clarifying question if the problem is ambiguous.

The human provides:
1. A description of what is broken.
2. A concrete example: raw JSON response, error message, log snippet, screenshot, or steps already tried.
3. The expected behavior.

**Agent checkpoint — do this before proceeding to Step 2:**

- [ ] The problem is specific enough to write a falsifiable hypothesis.
- [ ] At least one concrete example is available.
- [ ] The environment (local / staging / production) is known.

If any checkbox is unchecked, ask the human for it. Do not write a hypothesis against a vague description.

**If the human gave enough info**, open or create the debug doc from the template at `docs/00_debug_template.md`. Fill in Section 1 (Problem Statement) with what the human provided, then proceed to Step 2.

---

### STEP 2 — Agent writes hypothesis + adds logs to code

> **Who acts:** Agent (you)
> **Human role:** None. They wait.

Follow sub-steps 2a → 2b → 2c → 2d → 2e in order.

#### 2a. Read the relevant code

Before writing a hypothesis, **read the source files** involved in the bug.
Use the Read tool to open the suspected file(s). Understand the control flow around the area the problem describes.

#### 2b. Check existing logs (optional quick check)

```bash
docker logs --tail 200 danswer-stack-api_server-1 | grep -i "<keyword-from-problem>"
```

If existing logs already confirm or reject the hypothesis, jump to Step 4. Only add new logs when current evidence is insufficient.

#### 2c. Write exactly ONE hypothesis

```
Hypothesis
- Task marker : task-1
- Category    : user-behavior | system-behavior | task-flow
- Claim       : [what you think is happening — one specific sentence]
- Expected    : [what logs should show if the claim is TRUE]
- Disproving  : [what logs should show if the claim is FALSE]
```

Rules:
- The claim must be falsifiable. Avoid "something might be wrong with X".
- Write expected and disproving evidence **before** touching code.
- Do not write two hypotheses. If two candidates exist, pick the most likely one.

#### 2d. Add targeted logs to the actual source files

**This is where you modify code.** Use StrReplace (or the edit tool) to insert `logger.info` / `logger.warning` / `logger.error` lines into the source files at the suspected decision points.

```python
logger.info(f"task-1: <decision point> param={value}")
logger.warning(f"task-1: unexpected state id={record_id} value={current_value}")
logger.error(f"task-1: failure error={e}")
```

```typescript
// TypeScript frontend (only if hypothesis is client-side)
console.log("task-1: <decision point>", { param: value });
```

Rules:
- Task marker (`task-1`) must appear at the start of every log message.
- Log only the fields needed to verify this specific hypothesis.
- Place logs at the suspected branch/decision, not at every line.
- **Record exactly which file and line each log was added to** — you need this for cleanup later.

#### 2e. Write the reproduction checklist and hand to human

Write a checklist specific enough that the human can reproduce without asking questions:

```
Verification Checklist — task-1
- Hypothesis  : [one-sentence summary of claim]
- Environment : [local / staging / production]
- Setup       : [exact account, URL, page state, data, feature flags needed]

Steps:
  1. [exact step — no ambiguity]
  2. [exact step]
  3. [exact step]

Expected visible behavior : [what the human should see on screen]
What agent will verify    : [the exact log lines expected]

Log filter command:
  docker logs --tail 200 danswer-stack-api_server-1 | grep "task-1:"
```

Also fill in the corresponding Cycle section in the debug doc (Step 2 blocks).

#### AGENT STOPS HERE

After delivering the checklist, **stop**. Do not read logs, do not update the hypothesis, do not add more code. Tell the human:

> "I've added logs and prepared the checklist above. Please follow the steps, reproduce the issue, then run the log filter command and paste the output back to me."

Wait for the human to complete Step 3.

---

### STEP 3 — Human runs the app and collects logs

> **Who acts:** Human
> **Agent role:** None. Wait.

The human:
1. Follows the checklist from Step 2e exactly.
2. Runs the log filter command.
3. Pastes the raw output back to the agent (even if empty).

**The human should report:**
- [ ] Steps completed (yes / could not reproduce / blocked by [reason])
- [ ] Raw log output from the filter command
- [ ] Any visible behavior observed on screen

#### HUMAN STOPS HERE

The human hands the log output back to the agent.

---

### STEP 4 — Agent reads logs and classifies

> **Who acts:** Agent (you)
> **Human role:** None. They wait for your assessment.

#### 4a. Evidence table

Read the log output the human pasted (or read the terminal file directly). Compare each expected log line against the actual output:

| Expected log line | Found? | Actual |
|-------------------|--------|--------|
| `task-1: entered X` | Yes / No | |
| `task-1: value=Y` | Yes / No | |

Special cases:
- **Marker missing entirely**: the reproduction did not hit the instrumented code path. Do not add more logs yet. Re-examine the checklist or log placement first.
- **Marker present but values unexpected**: the claim may be partially correct. Classify as `inconclusive` and refine.

Fill in the evidence table in the debug doc (template section 4a).

#### 4b. Hypothesis result

Classify the hypothesis based on the evidence table:

```
Hypothesis Result
- Task marker       : task-1
- Status            : confirmed | rejected | inconclusive
- Evidence          : [specific log lines — or explicit absence with explanation]
- Root-cause proximity : immediate cause | need one more step | different subsystem
- Next step         : [remove logs + fix] | [new hypothesis task-2] | [refine checklist]
```

Status rules:
- `confirmed`: the expected log evidence is present and matches the claim.
- `rejected`: the disproving evidence appeared, or the expected evidence is absent and the code path was definitely hit.
- `inconclusive`: the task marker is missing, evidence is partial, or the log output is ambiguous.

Fill in the hypothesis result block in the debug doc (template section 4b).

#### 4c. Next action

| Status | What the agent does next |
|--------|--------------------------|
| `confirmed` | Remove all `task-N:` logs from source files. Propose or implement the fix. **Done.** |
| `rejected` | Remove all `task-N:` logs from source files. Go back to **Step 2** with a new hypothesis (`task-2`). |
| `inconclusive` | Keep useful logs, remove useless ones. Go back to **Step 2** with a refined hypothesis. Explain to the human what changed and why. |

Fill in the next action in the debug doc (template section 4c), then execute the action.

> **No-convergence rule:** After 3 consecutive `inconclusive` results, stop iterating. Re-examine Step 1 — the root cause is likely in a different subsystem than assumed. Tell the human.

---

## Cycle Tracker

Use this table in the debug document to track progress across cycles:

| Cycle | Task marker | Hypothesis (one line) | Step 3 done by | Status |
|-------|-------------|----------------------|-----------------|--------|
| 1 | task-1 | | | pending |
| 2 | task-2 | | | |
| 3 | task-3 | | | |

---

## Failure Modes

| Symptom | Correct action |
|---------|----------------|
| Agent reads logs before human ran Step 3 | Stop immediately. Say: "Waiting for you to run the checklist and paste logs." |
| Task marker missing from logs | Do NOT add more logs. Check whether the reproduction hit the instrumented path first. |
| Too many unrelated log lines | Remove all current instrumentation. Restart with a narrower hypothesis. |
| Human report and logs disagree | Trust the logs first, then refine the checklist. |
| Multiple hypotheses active at once | Split into separate task markers. Never mix evidence. |
| No convergence after 3 cycles | Re-examine Step 1. Root cause may be in a different subsystem. |

---

## Checklist: What the Agent Physically Does at Each Step

| Step | Agent actions (tools used) |
|------|---------------------------|
| 1 | Read the problem. Ask one clarifying question if needed. Create/open debug doc from `docs/00_debug_template.md`. Fill in Step 1 (Problem Statement). |
| 2a | **Read** the relevant source file(s) with the Read tool. Record in debug doc (2a table). |
| 2b | **Shell**: run `docker logs --tail 200 ... \| grep "<keyword>"`. Record result in debug doc (2b). |
| 2c | Write the hypothesis in the debug doc (2c block). |
| 2d | **Edit source files** with StrReplace to insert `logger.info(f"task-N: ...")` lines. Record file + line in debug doc (2d table). |
| 2e | Write the reproduction checklist in the debug doc (2e block). Message the human with the checklist. **Stop.** |
| 3 | Do nothing. Wait for the human to paste logs. |
| 4a | **Read** the pasted logs (or terminal file). Fill in evidence table in debug doc (4a). |
| 4b | Fill in hypothesis result block in debug doc (4b). |
| 4c | If done: **Edit source files** to remove temp logs. Propose fix. If not done: go to Step 2 with new task marker. Fill in debug doc (4c). |

---

## Additional Resources

- Debug doc template: `docs/00_debug_template.md`
- For worked examples, see [examples.md](examples.md)
