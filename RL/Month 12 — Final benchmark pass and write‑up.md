### Month 12 — Final benchmark pass and write‑up

- Freeze configs, rerun your full evaluation suite, and write a technical report:
  - Model, data preparation, methods (SFT/DPO/KTO/GRPO), training curves, cost, and final metrics.  
  - Showcase few qualitative examples of improved reasoning chains and error reductions.  
- Open‑source your adapters and eval scripts for reproducibility.

#### Why this month
- Freeze, measure, and communicate results; this locks in your progress.
- A clean report and artifacts make your work reusable and credible.

#### What you’ll learn
- Run the full, frozen evaluation suite and plot deltas vs baseline.
- Curate qualitative examples that show better reasoning chains.
- Account training costs and document limitations/next steps.
- Open‑source adapters, data manifests, and scripts for reproducibility.

#### Checklist
- [ ] Freeze configs/seeds; rerun full evaluation suite on final models
- [ ] Produce plots of training/reward curves and benchmark deltas vs baseline
- [ ] Curate qualitative examples showing improved reasoning chains
- [ ] Account costs: GPU hours, energy estimate; include in write-up
- [ ] Write final technical report (methods, data, configs, limitations)
- [ ] Open-source adapters, eval scripts, and data manifests; publish cards
- [ ] Announce release and define next-cycle roadmap

#### Resources
- Hands‑on tutorials
  - [LightEval end‑to‑end (saving/publishing results)](https://huggingface.co/docs/lighteval/en/index)
  - [lm‑evaluation‑harness (reproducible CLI & outputs)](https://github.com/EleutherAI/lm-evaluation-harness)
  - [TGI quick tour (reliable serving for public demos)](https://huggingface.co/docs/text-generation-inference/index)
  - [vLLM examples (offline inference & server)](https://docs.vllm.ai/en/stable/getting_started/examples/examples_index.html)
- Papers
  - [Judging LLM‑as‑a‑Judge (benchmark methodology)](https://arxiv.org/abs/2306.05685)
  - [Large Language Models: A Survey (structure your report)](https://arxiv.org/abs/2402.06196)
  - [GSM8K (math eval grounding)](https://arxiv.org/abs/2110.14168)
  - [BIG‑Bench Hard & Extra Hard (reasoning coverage)](https://arxiv.org/abs/2210.09261) — [Extra Hard](https://arxiv.org/abs/2502.19187)
- Videos
  - [LightEval install & demo](https://www.youtube.com/watch?v=9SCQ0qnricM)
  - [Intro to LLM Evaluation w/ OpenAI Evals](https://www.youtube.com/watch?v=pgyhq-WagIg)
  - [How to set up LLM evaluations (Bedrock)](https://www.youtube.com/watch?v=qgn4YX2SXk0)
  - [Serve a public demo with vLLM](https://www.youtube.com/watch?v=tLEdDMeCe5U)


# Month 12 — Final benchmark pass and write‑up

Goal: Freeze configs and environment, rerun your full evaluation suite consistently, quantify final gains vs. Month‑1 baseline, and publish a high‑quality technical report with artifacts ready for reuse and review. Use the exact same decoding policy, seeds, and task definitions across tools (LightEval and/or lm‑evaluation‑harness) for strict comparability [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

## Objectives and exit criteria
- Configs, seeds, and environment are frozen and versioned.
- Full eval suite rerun on baseline and final model with identical settings. Raw generations and structured metrics saved [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Aggregated results table with absolute scores and deltas vs baseline, plus 3–5 seed sweep for variance (at least on a representative subset).
- Plots for metrics and training/reward curves.
- Curated qualitative examples showing improved reasoning chains.
- Safety/robustness notes and outcomes.
- Final technical report, model/dataset cards, and a reproducibility pack published. Optional: a small, stable serving demo with TGI or vLLM [3-TGI](https://huggingface.co/docs/text-generation-inference/index), [4-vLLM](https://docs.vllm.ai/en/stable/getting_started/examples/examples_index.html).
- Report cites evaluation methodology and benchmarks credibly (e.g., LLM‑as‑a‑Judge, GSM8K, BBH/BIG‑Bench Hard) [5-LLM-as-Judge](https://arxiv.org/abs/2306.05685), [7-GSM8K](https://arxiv.org/abs/2110.14168), [8-BBH](https://arxiv.org/abs/2210.09261). For report structure ideas, lean on recent surveys [6-LLM-Survey](https://arxiv.org/abs/2402.06196).

---

## Week‑by‑week plan

### Week 1 — Freeze configs and environment
- Create a single source‑of‑truth eval config (YAML/JSON): model IDs/checkpoints, decoding parameters, seeds, tasks, and subsets.
- Pin environment: conda/venv lock + `pip freeze`, record CUDA/driver and `nvidia-smi` snapshot. Save to `artifacts/env/`.
- Set deterministic toggles where available. Keep decoding greedy or with fixed sampling params to reduce variance [1-LightEval](https://huggingface.co/docs/lighteval/en/index).

Artifacts
- `configs/eval.yaml` (example below).
- `artifacts/env/pip-freeze.txt`, `artifacts/env/torch_env.json`, `artifacts/env/nvidia-smi-q.txt`.

### Week 2 — Rerun baseline and final evaluations
- Rerun Month‑1 baseline model (same version) with frozen settings. Save raw generations and metrics JSON [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Run the final “best” checkpoint with identical settings. Use consistent naming and folder structure for outputs.

Deliverables
- `evals/baseline/*.json` and `evals/final/*.json`, plus raw generations/per‑item logs.
- If you also host a quick demo, confirm stable serving with TGI or vLLM (optional) [3-TGI](https://huggingface.co/docs/text-generation-inference/index), [4-vLLM](https://docs.vllm.ai/en/stable/getting_started/examples/examples_index.html).

### Week 3 — Variance, aggregation, plots, and qualitative curation
- Seed sweep (3–5 seeds) on a representative subset to estimate variance.
- Aggregate metrics into a single CSV/Markdown with Absolute and Δ vs baseline; produce bar/line plots.
- Curate 10–20 qualitative examples: prompt, baseline output, final output, ground truth; highlight reasoning improvements [5-LLM-as-Judge](https://arxiv.org/abs/2306.05685), [7-GSM8K](https://arxiv.org/abs/2110.14168), [8-BBH](https://arxiv.org/abs/2210.09261).

### Week 4 — Safety/robustness, costs, report, and release
- Safety/robustness pass: adversarial prompts, refusal behavior, and mitigations documented (even if minimal).
- Cost/energy accounting: GPU‑hours per phase, basic energy estimate and assumptions.
- Draft and finalize the technical report (methods, data, configs, curves, metrics, deltas, costs, limitations, next steps) [6-LLM-Survey](https://arxiv.org/abs/2402.06196).
- Prepare and publish model and dataset cards with intended use/limitations, plus a reproducibility pack.
- Optional: publish a stable demo endpoint using TGI or vLLM [3-TGI](https://huggingface.co/docs/text-generation-inference/index), [4-vLLM](https://docs.vllm.ai/en/stable/getting_started/examples/examples_index.html).
- Announce release and define the next cycle’s Month 1–2 priorities.

---

## Templates and scripts

### Example eval config (freeze this)

File: configs/eval.yaml
```yaml
run_name: m12_final_suite
seed: 123
decoding:
  do_sample: false
  temperature: 0.0
  top_p: 1.0
  max_new_tokens: 256
  repetition_penalty: 1.1
models:
  baseline: "Qwen/Qwen2.5-1.5B-Instruct"
  final:    "your_org/your_final_checkpoint"
hf_args:
  trust_remote_code: true
  load_in_4bit: true
  dtype: "bfloat16"   # use "float16" if bf16 unsupported
tasks:
  - gsm8k
  - bbh
  - mmlu
limits:
  gsm8k: null    # null for full; set to e.g., 100 for quick runs
  bbh: 200
  mmlu: 200
output_dir: "evals/m12"
```

### lm‑evaluation‑harness — baseline and final runs
```bash
# Baseline
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --output_path evals/m12/baseline.json

# Final (swap model)
lm-eval --model hf \
  --model_args pretrained=your_org/your_final_checkpoint,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --output_path evals/m12/final.json
```
- lm‑eval provides a broad, reproducible CLI and standardized metrics across tasks [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

### LightEval — quick sanity and task runs
```bash
# Minimal sanity example; then configure your full suite as per docs
lighteval accelerate "pretrained=Qwen/Qwen2.5-1.5B-Instruct" "leaderboard|truthfulqa:mc|0|0"
```
- After confirming integration, configure GSM8K/BBH/MMLU subsets with consistent decoding/seed [1-LightEval](https://huggingface.co/docs/lighteval/en/index).

### Aggregate metrics and compute deltas vs baseline

File: scripts/aggregate\_results.py
```python
import json, pathlib, csv

baseline_path = pathlib.Path("evals/m12/baseline.json")
final_path    = pathlib.Path("evals/m12/final.json")
out_csv       = pathlib.Path("evals/m12/summary.csv")

def extract_scores(p):
    j = json.loads(p.read_text())
    # lm-eval JSON includes "results" mapping tasks->metrics; adjust keys as needed
    results = j.get("results", j)
    scores = {}
    for task, metrics in results.items():
        # prefer accuracy or exact-match where available
        for k in ["acc", "exact_match", "accuracy", "em"]:
            if k in metrics:
                scores[task] = metrics[k]
                break
    return scores

b = extract_scores(baseline_path)
f = extract_scores(final_path)
tasks = sorted(set(b) | set(f))

with out_csv.open("w", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(["task", "baseline", "final", "delta"])
    for t in tasks:
        bv, fv = b.get(t), f.get(t)
        dv = (fv - bv) if (bv is not None and fv is not None) else None
        w.writerow([t, bv, fv, dv])

print(f"Wrote {out_csv}")
```

### Simple plotting (bar chart of deltas)

File: scripts/plot\_deltas.py
```python
import csv, matplotlib.pyplot as plt

rows = []
with open("evals/m12/summary.csv") as fp:
    r = csv.DictReader(fp)
    for row in r:
        if row["delta"] not in (None, "", "None"):
            rows.append((row["task"], float(row["delta"])))

rows.sort(key=lambda x: x[[1]](), reverse=True)
tasks, deltas = zip(*rows) if rows else ([], [])

plt.figure(figsize=(8, max(3, 0.4*len(tasks))))
plt.barh(tasks, deltas, color=["#2b8a3e" if d>=0 else "#c92a2a" for d in deltas])
plt.xlabel("Δ vs Baseline")
plt.title("Final Model Gains over Baseline")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("evals/m12/deltas.png", dpi=200)
print("Saved evals/m12/deltas.png")
```

### Cost and energy accounting (template)

File: scripts/cost\_energy.py
```python
# Fill in your tracked GPU-hours per phase and $/GPU-hour
phases = {
    "sft":  18.0,  # GPU-hours
    "dpo":  12.0,
    "kto":   8.0,
    "grpo": 24.0,
}
usd_per_gpu_hour = 0.50
avg_power_watts  = 220  # adjust to your GPU/org average

total_gpu_hours = sum(phases.values())
total_cost_usd  = total_gpu_hours * usd_per_gpu_hour
energy_kwh      = total_gpu_hours * avg_power_watts / 1000.0

print({
  "gpu_hours": total_gpu_hours,
  "cost_usd": total_cost_usd,
  "energy_kwh": energy_kwh
})
```

### Final report skeleton

File: reports/final\_report.md
```markdown
# Final Report: Small Reasoning Model (1×16 GB GPU)

## Abstract
One-paragraph summary of approach, data, methods (SFT/DPO/KTO/GRPO), and final gains.

## Model and Methods
- Base model(s), adapters, and quantization
- SFT setup, preference optimization (DPO/KTO), RL (GRPO) configuration
- Serving (if any): vLLM/TGI endpoints

## Data
- Datasets, preprocessing, templates, licenses
- RLAIF and filtering criteria

## Training & Compute
- Hardware, environment (pinned), training schedules
- Reward curves (RL) and training loss trends

## Evaluation
- Tasks and metrics (GSM8K/BBH/MMLU, others)
- Decoding/seed policy; evaluation toolchains (LightEval, lm-eval)
- Results tables (Absolute, Δ vs baseline), seed variance
- Qualitative examples of improved reasoning

## Safety & Robustness
- Adversarial prompts, failure modes, mitigations

## Cost and Energy
- GPU-hours, USD, approximate kWh

## Limitations & Next Steps
- Known weaknesses; roadmap for next cycle

## Reproducibility
- How to run the provided scripts/configs to reproduce key scores

## References
Citations in the text; list here.
```

### One-command runner (repro pack skeleton)

File: scripts/run\_final\_eval.sh
```bash
#!/usr/bin/env bash
set -euo pipefail

CFG="configs/eval.yaml"
BASE_OUT="evals/m12"

echo "[Freeze] Using $CFG"
mkdir -p "$BASE_OUT"

# Baseline
lm-eval --model hf \
  --model_args pretrained=$(yq '.models.baseline' $CFG),trust_remote_code=True,load_in_4bit=True,dtype=$(yq '.hf_args.dtype' $CFG) \
  --tasks $(yq -r '.tasks | join(",")' $CFG) \
  --device cuda:0 \
  --batch_size 1 \
  --output_path ${BASE_OUT}/baseline.json

# Final
lm-eval --model hf \
  --model_args pretrained=$(yq '.models.final' $CFG),trust_remote_code=True,load_in_4bit=True,dtype=$(yq '.hf_args.dtype' $CFG) \
  --tasks $(yq -r '.tasks | join(",")' $CFG) \
  --device cuda:0 \
  --batch_size 1 \
  --output_path ${BASE_OUT}/final.json

python scripts/aggregate_results.py
python scripts/plot_deltas.py
```

---

## Month‑12 checklist
- Freeze configs/env and seeds.
- Reproduce baseline; run final model with identical settings [1-LightEval](https://huggingface.co/docs/lighteval/en/index), [2-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Seed sweep on a subset; compute variance.
- Aggregate metrics and plot deltas.
- Curate qualitative reasoning improvements; log safety findings [5-LLM-as-Judge](https://arxiv.org/abs/2306.05685).
- Cost and energy accounting.
- Write and publish final report, model/dataset cards; prepare reproducibility pack.
- Optional: stable serving demo with TGI or vLLM [3-TGI](https://huggingface.co/docs/text-generation-inference/index), [4-vLLM](https://docs.vllm.ai/en/stable/getting_started/examples/examples_index.html).
- Announce release; define next cycle’s Month‑1/2 priorities.

---

## Common pitfalls and guardrails
- Drifting configs: Run everything from a frozen YAML with a tagged git commit.
- Mixed decoding/seeds across tools: enforce one decoding policy; note any exceptions in the report [1-LightEval](https://huggingface.co/docs/lighteval/en/index).
- Over‑claiming improvements: include variance estimates and qualitative counter‑examples [5-LLM-as-Judge](https://arxiv.org/abs/2306.05685).
- Missing raw generations: keep per‑item outputs for auditability.
- Unclear licensing: state licenses for data and model artifacts in cards.

---

<details>
  <summary>Month 12 todo tracker (created now)</summary>

- Freeze configs and seeds for final runs — pending
- Lock environment and record metadata — pending
- Re‑run baseline model evaluation — pending
- Run final model evaluation (best checkpoint) — pending
- Seed sweep for variance estimation — pending
- Aggregate results and compute deltas vs baseline — pending
- Plot metrics and training/reward curves — pending
- Curate qualitative examples — pending
- Safety and robustness pass — pending
- Cost and energy accounting — pending
- Draft final technical report — pending
- Prepare model and dataset cards — pending
- Package and publish artifacts — pending
- Reproducibility pack — pending
- Announcement and next‑cycle roadmap — pending

</details>

If you want, I can turn these into a ready‑to‑run repo scaffold (configs/scripts/Makefile) and wire the exact tasks from your eval suite.

Confidence: 96%

---

Sources
1. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
2. [EleutherAI lm‑evaluation‑harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
3. [TGI (Text Generation Inference) docs](https://huggingface.co/docs/text-generation-inference/index)
4. [vLLM examples (offline inference & server)](https://docs.vllm.ai/en/stable/getting_started/examples/examples_index.html)
5. [Judging LLM‑as‑a‑Judge (MT‑Bench & Arena)](https://arxiv.org/abs/2306.05685)
6. [Large Language Models: A Survey (2025)](https://arxiv.org/abs/2402.06196)
7. [GSM8K](https://arxiv.org/abs/2110.14168)
8. [BIG‑Bench Hard](https://arxiv.org/abs/2210.09261)
9. [BIG‑Bench Extra Hard](https://arxiv.org/abs/2502.19187)

---

### Smol Course crosswalk (relevant modules)
- Evaluation — final frozen suite, reporting, and artifacts (refs: 1‑HF, 2‑GitHub)
- Inference (TGI) — optional stable demo endpoint (refs: 3‑TGI)

### CS336 tie‑ins (recommended lectures)
- L12 Evaluation — final methodology; statistical rigor

