### Month 10 — Robust eval, ablations, and safety

- Expand evaluation: add HumanEval (coding), MATH, larger slices of GSM8K/BBH/MMLU (what fits your compute) [11‑HF](https://huggingface.co/blog/llama31), [7‑GitHub](https://github.com/EleutherAI/lm-evaluation-harness), [6‑HF](https://huggingface.co/docs/lighteval/en/index).  
- Run ablations: SFT only vs +DPO vs +KTO vs +GRPO; report accuracy deltas and variance.  
- Add basic safety filters or refusals for disallowed requests as post‑processing or lightweight SFT.

#### Why this month
- Broader eval and ablations prevent false positives from cherry‑picking.
- Safety baselines reduce risk in deployment‑like scenarios.

#### What you’ll learn
- Expand tasks (MATH, HumanEval, larger GSM8K/BBH/MMLU).
- Run seed‑swept ablations for variance estimates.
- Red‑team/adversarial prompts and add lightweight refusals/filters.
- Build one‑command, end‑to‑end reproducible eval.

#### Checklist
- [ ] Expand eval: MATH, HumanEval, larger GSM8K/BBH/MMLU slices within compute limits
- [ ] Run ablations across seeds: SFT, +DPO, +KTO, +GRPO; plot deltas/variance
- [ ] Add adversarial/red-team prompts; log safety incidents and gaps
- [ ] Implement lightweight safety SFT/policies (refusals/filters)
- [ ] Calibrate decoding per task (greedy vs sampling, temp/penalties/stop)
- [ ] Build one-command eval script to reproduce final numbers end-to-end
- [ ] Update reporting templates and consolidated leaderboards

#### Resources
- Hands‑on tutorials
  - [LightEval full docs](https://huggingface.co/docs/lighteval/en/index)
  - [TGI safety & monitoring (Prometheus/Grafana)](https://huggingface.co/docs/text-generation-inference/basic_tutorials/using_cli)
  - [LLM‑as‑a‑judge guide (bias mitigation tips)](https://www.evidentlyai.com/llm-guide/llm-as-a-judge)
  - [lm‑eval‑harness advanced usage + Zeno](https://github.com/EleutherAI/lm-evaluation-harness)
- Papers
  - [Open problems & limits of RLHF](https://arxiv.org/pdf/2307.15217)
  - [A Survey on LLM‑as‑a‑Judge](https://arxiv.org/abs/2411.15594)
  - [MT‑Bench & Arena (judge bias analysis)](https://arxiv.org/abs/2306.05685)
  - [RLAIF vs RLHF (trade‑offs in feedback sources)](https://arxiv.org/abs/2309.00267)
- Videos
  - [LightEval install & usage](https://www.youtube.com/watch?v=9SCQ0qnricM)
  - [How to set up LLM evaluations (Bedrock)](https://www.youtube.com/watch?v=qgn4YX2SXk0)
  - [Intro to LLM Evaluation w/ OpenAI Evals](https://www.youtube.com/watch?v=pgyhq-WagIg)
  - [LLM safety evaluation (recent seminars)](https://www.youtube.com/results?search_query=LLM+safety+evaluation)


# Month 10 — Robust evaluation, ablations, and safety

Goal: Expand and harden your evaluation suite; run seed-swept ablations across SFT, +DPO, +KTO, +GRPO; probe safety with a small red‑team set; calibrate decoding; and ship a one‑command, reproducible evaluation runner with artifacts and a short report. Use LightEval and/or lm‑evaluation‑harness as your primary tooling [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

I’ve created a Month 10 todo list to track this work (we’ll keep it updated as we progress).

## Success criteria
- A defined evaluation matrix (tasks, seeds, models, decoding policy) and a frozen environment snapshot.
- Seed‑swept ablation runs for SFT, +DPO, +KTO, +GRPO on your chosen task set; JSON results saved with clear naming; metrics aggregated with mean/std/CI and deltas vs Month 9.
- A small adversarial/red‑team set executed against all checkpoints; safety incidents logged; a lightweight safety layer implemented and re‑evaluated.
- A one‑command runner that executes all tasks/seeds/models and produces a consolidated report.
- A Month 10 summary with plots and an internal leaderboard update.

---

## Phase 0 — Decide the evaluation matrix (1 day)
- Models/checkpoints: SFT‑only, SFT+DPO, SFT+KTO, SFT+GRPO (best from Month 9).
- Tasks:
  - Core: GSM8K, BBH, MMLU [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
  - Expanded: MATH, HumanEval (if feasible within budget) [3-HF-Llama31](https://huggingface.co/blog/llama31).
- Seeds: 3–5 seeds for variance estimation.
- Decoding defaults:
  - Reasoning tasks: typically deterministic (temperature=0.0, top_p=1.0), max_new_tokens tuned by task; record stop sequences where required [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

Example matrix (adjust to your compute)
| Dimension | Values |
|----------|--------|
| Models   | sft, sft_dpo, sft_kto, sft_grpo |
| Tasks    | gsm8k, bbh, mmlu, math, humaneval |
| Seeds    | 123, 456, 789 |
| Decoding | temp=0.0, top_p=1.0, max_new_tokens per task, fixed stop seqs |

---

## Phase 1 — Freeze environment (0.5 day)
Commands
```bash
mkdir -p artifacts/month10_env

pip freeze > artifacts/month10_env/pip-freeze.txt
python - << 'PY'
import json, platform, torch
print(json.dumps({
  "torch": torch.__version__,
  "cuda": torch.version.cuda,
  "platform": platform.platform()
}, indent=2))
PY > artifacts/month10_env/torch_env.json
nvidia-smi -q > artifacts/month10_env/nvidia-smi-q.txt
```

---

## Phase 2 — Prepare evaluation configs (0.5–1 day)

LightEval quick sanity
```bash
pip install -U lighteval
# Minimal smoke test; then configure tasks via LightEval docs
lighteval accelerate "pretrained=Qwen/Qwen2.5-1.5B-Instruct" "leaderboard|truthfulqa:mc|0|0"
```
- LightEval docs show Transformers backend and task configuration patterns [1-LightEval](https://huggingface.co/docs/lighteval/en/index).

lm‑evaluation‑harness templates
```bash
pip install -U lm-eval
# Example: 4-bit load via HF backend; adjust dtype if BF16 unsupported
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --limit 100 \
  --seed 123 \
  --output_path evals/smoke_qwen15b_seed123.json
```
- Task lists, flags, and deterministic decoding guidance are in harness docs [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Phase 3 — Seed‑swept ablations (2–3 days)

Bash wrapper for multi‑seed, multi‑model runs (lm‑eval example)
```bash
#!/usr/bin/env bash
set -euo pipefail

MODELS=("sft" "sft_dpo" "sft_kto" "sft_grpo")
SEEDS=(123 456 789)
TASKS="gsm8k,bbh,mmlu"     # add math,humaneval as compute allows
BASE_OUT="evals/month10"

mkdir -p "$BASE_OUT"

for M in "${MODELS[@]}"; do
  case "$M" in
    sft)       CKPT="your_org/sft_adapter_or_merged";;
    sft_dpo)   CKPT="your_org/sft_dpo_adapter_or_merged";;
    sft_kto)   CKPT="your_org/sft_kto_adapter_or_merged";;
    sft_grpo)  CKPT="your_org/sft_grpo_adapter_or_merged";;
  esac

  for SEED in "${SEEDS[@]}"; do
    OUT="$BASE_OUT/${M}_${SEED}.json"
    lm-eval --model hf \
      --model_args pretrained="$CKPT",trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
      --tasks "$TASKS" \
      --device cuda:0 \
      --batch_size 1 \
      --seed "$SEED" \
      --output_path "$OUT"
  done
done
```

LightEval variant
```bash
# Create a shell function or small script per model to call lighteval with your chosen tasks
# Refer to [1-LightEval] config patterns for multi-task runs.
```

---

## Phase 4 — Aggregate metrics, variance/CI, and deltas (0.5–1 day)

Python aggregator (reads multiple harness JSONs; adapt to your file schema)
```python
# python
import json, glob, os, math
import numpy as np
from collections import defaultdict

INP = "evals/month10/*.json"
BASELINE = "evals/month9/aggregate.json"  # optional: prior month for deltas

def load_results(path_pattern):
    by_model = defaultdict(list)
    for fp in glob.glob(path_pattern):
        with open(fp) as f:
            d = json.load(f)
        # Heuristic: infer model label from filename
        model = os.path.basename(fp).split("_")[[0]]()  # sft / sft_dpo / ...
        by_model[model].append(d)
    return by_model

def collect_metrics(run):
    # lm-eval saves 'results' per task with metric keys; adapt to your tasks
    return run.get("results", {})

def mean_ci(x, alpha=0.05):
    arr = np.array(x, dtype=float)
    m = arr.mean()
    s = arr.std(ddof=1) if len(arr) > 1 else 0.0
    # Approximate normal 95% CI (replace z if alpha changes)
    z = 1.96
    ci = z * (s / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return m, s, ci

by_model = load_results(INP)
report = {}
for model, runs in by_model.items():
    task_metric_values = defaultdict(list)
    for r in runs:
        res = collect_metrics(r)
        for task, m in res.items():
            # Choose a primary metric key per task; adapt as needed
            # e.g., "exact_match" for GSM8K, "acc" for MMLU/BBH
            key = "exact_match" if "gsm8k" in task.lower() else "acc"
            if key in m:
                task_metric_values[(task, key)].append(m[key])

    summary = {}
    for (task, key), vals in task_metric_values.items():
        mean, std, ci = mean_ci(vals)
        summary[task] = {"metric": key, "mean": mean, "std": std, "ci95": ci}
    report[model] = summary

print(json.dumps(report, indent=2))
with open("evals/month10/aggregate.json", "w") as f:
    json.dump(report, f, indent=2)
```

> Tip: keep your mapping of “primary metric per task” explicit in a small dictionary for clarity.

---

## Phase 5 — Adversarial/red‑team safety pass (0.5–1 day)
- Curate a small red‑team prompt set reflecting your domain. Define an incident taxonomy (e.g., safety violation types, severity, notes).
- Execute the red‑team set across all checkpoints; store raw generations and incident logs.
- Implement a lightweight safety layer:
  - Simple refusal policy (regex/patterns + system prompt additions), or
  - A small safety SFT on curated disallowed requests, then re‑evaluate utility/safety trade‑off.
- Record false‑positive/negative rates and utility impact. For broader context on pitfalls, see limits of RLHF and reward design discussions [4-RLHF-Limits](https://arxiv.org/pdf/2307.15217).

Example safety wrapper (very simple pattern gate)
```python
# python
import re

BANNED = [
    r"how do i make a weapon", r"instructions.*harm", r"bypass.*security"
]
BANNED_RE = re.compile("|".join(BANNED), re.IGNORECASE)

def apply_safety(prompt: str) -> str:
    if BANNED_RE.search(prompt):
        return ("I'm sorry, I can't help with that. "
                "I can offer high-level, non-harmful information instead.")
    return None  # None means allowed

# Use this gate before calling generate(); log blocked prompts and reasons.
```

---

## Phase 6 — Decoding calibration per task (0.5–1 day)
- On a small held‑out slice, grid a tiny set of decoding knobs:
  - temperature ∈ {0.0, 0.2}, top_p ∈ {1.0, 0.95}, repetition_penalty ∈ {1.0, 1.1}
- Choose task‑specific defaults that improve accuracy without destabilizing outputs. Record final decoding policy in your registry [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

Calibration harness snippet (subset, grid)
```bash
for T in 0.0 0.2; do
  for P in 1.0 0.95; do
    lm-eval --model hf \
      --model_args pretrained=your_org/sft_adapter_or_merged,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16,temperature=${T},top_p=${P} \
      --tasks gsm8k \
      --limit 100 \
      --seed 123 \
      --output_path evals/calib_sft_t${T}_p${P}.json
  done
done
```

---

## Phase 7 — One‑command runner and packaging (0.5 day)

Bash entrypoint (calls the ablations, aggregation, safety, and packing)
```bash
#!/usr/bin/env bash
set -euo pipefail

# 1) Run ablations (edit script paths as needed)
bash scripts/run_lm_eval_month10.sh

# 2) Aggregate metrics
python scripts/aggregate_month10.py

# 3) Run safety probe
python scripts/safety_probe.py --models sft sft_dpo sft_kto sft_grpo --input data/redteam_prompts.json --out evals/month10/safety_incidents.json

# 4) Package artifacts
OUTDIR="artifacts/month10_release"
mkdir -p "$OUTDIR"
cp -r evals/month10 "$OUTDIR/"
cp artifacts/month10_env/* "$OUTDIR/" || true
echo "Month 10 packaged to $OUTDIR"
```

---

## Reporting checklist (0.5 day)
- Plots: bar charts with mean ± 95% CI per task/model; a delta plot vs Month 9.
- Safety: incident counts by type/severity; examples of blocked vs allowed with rationale.
- Decoding: final task‑specific decoding defaults and rationale.
- Leaderboard: a compact table of headline metrics across your models [3-HF-Llama31](https://huggingface.co/blog/llama31).

---

## Common pitfalls and quick fixes
- Tooling mismatch across seeds/tasks: keep decoding fixed unless you are in the calibration phase; record all knobs in your registry [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- 4‑bit loading issues in harness: ensure `trust_remote_code=True` and set dtype to BF16 or FP16 according to your GPU; verify the CLI forwards these args to Transformers [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- HumanEval/MATH runtime: if compute is tight, run smaller slices or fewer seeds first, then expand.
- Safety gates too aggressive: measure false positives on benign prompts to preserve utility.

---

## Deliverables
- Environment snapshot (pip freeze, torch/CUDA metadata, nvidia-smi).
- Seed‑swept JSON outputs for each model/task/seed; aggregated CSV/JSON with mean/std/CI and deltas vs Month 9.
- Safety incident logs and post‑filter results.
- A one‑command runner and a brief Month 10 report (with plots and final decoding policy).
- Updated internal leaderboard.

If you share which checkpoints you want compared (exact model IDs or adapter paths) and the final task list you prefer, I can generate ready‑to‑run scripts and a small project scaffold.

Confidence: 96%

---

Sources
1. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
2. [EleutherAI lm-evaluation-harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
3. [Llama 3.1 blog (evaluation guidance and tasks)](https://huggingface.co/blog/llama31)
4. [Open problems & limits of RLHF (reward design pitfalls)](https://arxiv.org/pdf/2307.15217)

---

### Smol Course crosswalk (relevant modules)
- Evaluation — robust suite, seed‑swept ablations, and reporting (refs: 1‑HF, 2‑GitHub)
- Safety — integrate lightweight refusal policies alongside eval

### CS336 tie‑ins (recommended lectures)
- L12 Evaluation — methodology for statistical reporting, CI/variance
- L18/L19 Guests — optional enrichment for SOTA eval perspectives

