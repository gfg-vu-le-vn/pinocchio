### Month 3 — Evaluation discipline and error analysis

- Automate evaluation on a small suite (GSM8K subset, BBH subset, MMLU slices) with fixed seeds and decoding settings.  
- Build an error log (categories: math steps, factuality, format, verbosity). Create a small regression set of ~200 prompts you’ll use every month.

#### Why this month
- Without consistent evaluation, you can’t tell if changes help or hurt.
- Error categorization drives targeted improvements.

#### What you’ll learn
- Automate eval across GSM8K/BBH/MMLU slices with fixed seeds.
- Build a 200‑prompt regression set for monthly snapshots.
- Categorize failures (math steps, factuality, formatting, verbosity).
- Standardize decoding and reporting for comparability.

#### Checklist
- [ ] Script a reproducible eval pipeline (LightEval/lm-eval) with fixed seeds/decoding and metadata logging
- [ ] Build a 200-prompt regression set covering math, logic, instruction-following, formatting
- [ ] Run eval for base + SFT; store per-item generations for audit
- [ ] Tag and tally errors (math steps, factuality, formatting, verbosity) into a tracker
- [ ] Standardize decoding defaults and stop sequences per task
- [ ] Create simple dashboards/plots for trend tracking across months
- [ ] Select top 3 failure modes to target with DPO next month

#### Resources
- Hands‑on tutorials
  - [LightEval CLI + transformers backend](https://huggingface.co/docs/lighteval/en/index)
  - [lm‑evaluation‑harness usage and tasks](https://github.com/EleutherAI/lm-evaluation-harness)
  - [LLM‑as‑a‑judge (practical guide)](https://www.evidentlyai.com/llm-guide/llm-as-a-judge)
  - [Zeno visualization for lm‑eval outputs](https://github.com/EleutherAI/lm-evaluation-harness#visualizing-results)
- Papers
  - [MT‑Bench & Chatbot Arena (LLM‑as‑a‑judge)](https://arxiv.org/abs/2306.05685)
  - [AlpacaEval 2.0 (length‑controlled benchmark) paper page](https://github.com/tatsu-lab/alpaca_eval)
  - [A Survey on LLM‑as‑a‑Judge (2024)](https://arxiv.org/abs/2411.15594)
  - [Helpful, harmless, honest? Limits of RLHF (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12137480/)
- Videos
  - [Install LightEval locally](https://www.youtube.com/watch?v=9SCQ0qnricM)
  - [Intro to LLM Evaluation w/ OpenAI Evals](https://www.youtube.com/watch?v=pgyhq-WagIg)
  - [How to set up LLM evaluations (Bedrock)](https://www.youtube.com/watch?v=qgn4YX2SXk0)
  - [vLLM quick install & serve locally](https://www.youtube.com/watch?v=9gX5bgtvuUU)


# Month 3 — Evaluation discipline and error analysis

Goal: Automate a consistent, reproducible evaluation workflow; build a 200‑prompt regression set; tag failures into actionable categories; and pick the top 3 failure modes to target with Month‑4 DPO. Use LightEval and lm‑evaluation‑harness with fixed seeds and decoding for comparability over time [1‑LightEval](https://huggingface.co/docs/lighteval/en/index), [2‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).

I’ve created a Month‑3 todo tracker for you and will keep it updated as you progress.

## Success criteria (end of Month 3)
- A frozen decoding policy (seed and generation params) used across all evaluations [1‑LightEval](https://huggingface.co/docs/lighteval/en/index), [2‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).
- Automated evaluation runs for base and Month‑2 SFT models on small slices of GSM8K/BBH/MMLU, with per‑item outputs persisted and versioned [2‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).
- A 200‑prompt regression set (JSONL) spanning math, logic, instruction‑following, and formatting, with a deterministic runner script.
- Error tagging into categories (math steps, factuality, formatting, verbosity) and summary plots/tables, plus top‑3 failure modes selected to drive DPO data/design in Month 4.
- Artifacts archived: metrics JSONs, per‑item generations, environment snapshot, and a concise Month‑3 report.

---

## Week 1 — Freeze decoding policy and wire up tools

Objectives
- Freeze one decoding policy and seed for consistent, comparable runs.
- Confirm LightEval and lm‑eval‑harness work locally.

Make folders
```bash
mkdir -p evals/month3/{runs,outputs,logs} artifacts/month3 configs data
```

Freeze decoding policy

File: configs/decoding.yaml
```yaml
seed: 123
temperature: 0.0
top_p: 1.0
max_new_tokens: 256
repetition_penalty: 1.1
stop: []
```

Install/upgrade tools and sanity‑check
```bash
pip install -U lighteval lm-eval

# LightEval quick sanity (uses Transformers backend)
lighteval accelerate "pretrained=Qwen/Qwen2.5-1.5B-Instruct" "leaderboard|truthfulqa:mc|0|0"  # [1-LightEval]

# lm-eval-harness sanity (limit small for speed)
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks hellaswag \
  --device cuda:0 \
  --seed 123 \
  --batch_size 1 \
  --limit 50 \
  --output_path evals/month3/outputs/sanity_hellaswag.json  # [2-lm-eval-harness]
```

---

## Week 2 — Build the 200‑prompt regression set and deterministic runner

Objectives
- Curate 200 prompts across domains with expected formats.
- Create a deterministic runner that logs per‑item generations and metadata.

Regression set schema (JSONL)
```json
{"id":"r001","domain":"math","prompt":"Compute 23 × 17. Show steps, then final answer as 'Answer: <num>'","expected_format":"Answer: ","expected_regex":"Answer:\\s*391"}
{"id":"r045","domain":"formatting","prompt":"Follow exactly:\nAnswer:\nReason:\nQuestion: What is 81/9?","expected_format":"Answer:\nReason:"}
{"id":"r120","domain":"logic","prompt":"If all bloops are razzles and some razzles are glim, must some bloops be glim? Explain briefly."}
```

Deterministic regression runner (supports base or SFT)

File: scripts/run\_regression.py
```python
import argparse, json, time, random, numpy as np, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed

def load_model(model_id, peft_path=None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    if peft_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, peft_path)
    model.eval()
    return tok, model

def generate(model, tok, prompt, max_new_tokens, temp, top_p, rep_penalty, stop=None):
    stop = stop or []
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    start = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs, do_sample=False, temperature=temp, top_p=top_p,
            max_new_tokens=max_new_tokens, repetition_penalty=rep_penalty
        )
    latency = time.time() - start
    text = tok.decode(out[[0]](), skip_special_tokens=True)
    for s in stop:
        if s in text:
            text = text.split(s)[[0]]()
            break
    return text, latency

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--peft", default=None)
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--rep_penalty", type=float, default=1.1)
    ap.add_argument("--stop", nargs="*", default=[])
    args = ap.parse_args()

    set_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    tok, model = load_model(args.model_id, args.peft)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.input_jsonl) as f_in, open(out_path, "w") as f_out:
        for line in f_in:
            ex = json.loads(line)
            text, latency = generate(model, tok, ex["prompt"], args.max_new_tokens, args.temp, args.top_p, args.rep_penalty, args.stop)
            rec = {
                "id": ex.get("id"), "domain": ex.get("domain"), "prompt": ex["prompt"],
                "generation": text, "latency_s": latency, "seed": args.seed,
                "params": {"temp": args.temp, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens, "rep_penalty": args.rep_penalty, "stop": args.stop},
                "expected_format": ex.get("expected_format"), "expected_regex": ex.get("expected_regex"),
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
```

Example run
```bash
python scripts/run_regression.py \
  --model_id Qwen/Qwen2.5-1.5B-Instruct \
  --input_jsonl data/regression_set.jsonl \
  --output_jsonl evals/month3/outputs/base_regression.jsonl \
  --seed 123 --temp 0.0 --top_p 1.0 --max_new_tokens 256 --rep_penalty 1.1
```

If your model expects a chat template, render messages first using `tokenizer.apply_chat_template` per the model card [3‑Transformers Chat Templates](https://huggingface.co/docs/transformers/main/en/chat_templating).

---

## Week 3 — Automated suite runs, per‑item outputs, error tagging

Objectives
- Run lm‑eval‑harness for base and SFT models on slice tasks; persist metrics and (where possible) generations.
- Parse regression outputs and tag errors into your categories.

Harness runs (base vs SFT)
```bash
# Base
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --seed 123 --batch_size 1 --limit 100 \
  --output_path evals/month3/outputs/base_gbm.json

# SFT (Month-2 adapters)
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16,peft=runs/sft_qwen15b_lora \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --seed 123 --batch_size 1 --limit 100 \
  --output_path evals/month3/outputs/sft_gbm.json
```
LightEval can be used for a cross‑check on one or two tasks [1‑LightEval](https://huggingface.co/docs/lighteval/en/index).

Heuristic error tagging for regression runs

File: scripts/tag\_errors.py
```python
import re, json, sys
from pathlib import Path
import pandas as pd

def tag(record):
    gen = record["generation"]
    tags = []

    # Formatting: required prefix or structure
    fmt = record.get("expected_format")
    if fmt and fmt not in gen:
        tags.append("formatting")

    # Accuracy via regex (when provided)
    pat = record.get("expected_regex")
    if pat and not re.search(pat, gen, flags=re.IGNORECASE | re.MULTILINE):
        tags.append("accuracy/math")

    # Verbosity heuristic
    if len(gen) > 1200 or gen.count("\n") > 50:
        tags.append("verbosity")

    # Math steps heuristic (expected 'Step'/'Reason' cues)
    if record.get("domain") == "math" and ("Step" not in gen and "Reason" not in gen):
        tags.append("math_steps")

    return tags or ["ok"]

def main(inp, out_csv):
    rows = []
    with open(inp) as f:
        for line in f:
            rec = json.loads(line)
            t = tag(rec)
            rows.append({"id": rec["id"], "domain": rec.get("domain"), "tags": ";".join(t)})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

if __name__ == "__main__":
    main(sys.argv[[1]](), sys.argv[[2]]())
```

Run tagging and produce summaries
```bash
python scripts/tag_errors.py evals/month3/outputs/base_regression.jsonl evals/month3/outputs/base_tags.csv
python scripts/tag_errors.py evals/month3/outputs/sft_regression.jsonl  evals/month3/outputs/sft_tags.csv
```

Quick plots

File: scripts/plot\_errors.py
```python
import sys, pandas as pd, matplotlib.pyplot as plt
base_csv, sft_csv, out_png = sys.argv[[1]](), sys.argv[[2]](), sys.argv[[3]]()
b = pd.read_csv(base_csv); s = pd.read_csv(sft_csv)
def explode(df): return df.assign(tag=df["tags"].str.split(";")).explode("tag")
b_e, s_e = explode(b), explode(s)
counts = (b_e["tag"].value_counts().rename("base")
          .to_frame().join(s_e["tag"].value_counts().rename("sft"), how="outer").fillna(0))
ax = counts.plot(kind="bar", figsize=(8,4), title="Error tags (count)")
plt.tight_layout(); plt.savefig(out_png)
```

---

## Week 4 — Pick top failure modes, standardize, and archive

Objectives
- Select the top 3 failure modes to target in Month 4 (e.g., formatting misses, verbosity, math steps).
- Standardize task‑specific stop sequences if needed (e.g., to prevent trailing chat boilerplate).
- Archive artifacts and write a short Month‑3 report.

Example stop‑sequences config

File: configs/stop\_sequences.yaml
```yaml
default: []
gsm8k: ["\n\nQuestion:"]
bbh: ["\n\n---"]
```

Archive and snapshot
```bash
pip freeze > artifacts/month3/pip-freeze.txt
python -c "import torch, json, platform; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'platform': platform.platform()}, indent=2))" > artifacts/month3/torch_env.json
nvidia-smi -q > artifacts/month3/nvidia-smi-q.txt
tar -czf artifacts/month3/evals_bundle.tgz evals/month3
```

Report outline
```text
Month-3 Evaluation Report
- Decoding policy and seeds
- Tasks, limits, and hardware
- Baseline vs SFT metrics (GSM8K/BBH/MMLU slices)
- Regression set methodology
- Error analysis (tables/plots)
- Top-3 failure modes selected for Month-4 DPO
- Risks and next steps
```

---

## Common pitfalls and quick fixes
- Non‑determinism: set global seeds; use temperature=0; call `model.eval()`; ensure single‑GPU; avoid dropout at inference [2‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).
- Mismatched chat formatting: if your model expects a chat template, render prompts with `apply_chat_template` first [3‑Transformers Chat Templates](https://huggingface.co/docs/transformers/main/en/chat_templating).
- Inconsistent stop tokens: define per‑task stop sequences to avoid trailing artifacts in generations.
- Interpreting results: consider LLM‑as‑a‑judge guidance to design rubrics and reduce subjective bias when doing manual tagging or RLAIF later [4‑LLM‑as‑a‑Judge guide](https://www.evidentlyai.com/llm-guide/llm-as-a-judge).

---

## What you’ll hand off at the end of Month 3
- Scripted, one‑command evaluation for base and SFT models (metrics JSONs and per‑item generations) [1‑LightEval](https://huggingface.co/docs/lighteval/en/index), [2‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).
- A 200‑prompt regression set with deterministic runs and archived outputs.
- Error tags, summary plots, and top‑3 failure modes chosen to drive Month‑4 DPO data and hyperparameters.
- A concise Month‑3 report and an artifacts bundle for reproducibility.

If you want, I can package these scripts and configs into a repo skeleton and tailor the regression set to your domain mix.

Confidence: 96%

---

Sources
1. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
2. [EleutherAI lm-evaluation-harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
3. [Transformers — Chat templating](https://huggingface.co/docs/transformers/main/en/chat_templating)
4. [LLM-as-a-judge practical guide (EvidentlyAI)](https://www.evidentlyai.com/llm-guide/llm-as-a-judge)

---

### Smol Course crosswalk (relevant modules)
- Evaluation (LightEval) — standard and custom benchmarking (refs: 1‑HF, 2‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L12 Evaluation — core methodology for harnesses and metrics
- L9/L11 Scaling laws — trend tracking; planning ablations and variance analysis

