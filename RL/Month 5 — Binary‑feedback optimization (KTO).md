### Month 5 — Binary‑feedback optimization (KTO)

- If you can gather “good/bad” labels faster than pairs, try KTO. It optimizes a human‑aware loss using a binary desirability signal, often easier/cheaper to collect [14‑arXiv](https://arxiv.org/abs/2402.01306).  
- Implement KTO with your binary dataset; re‑evaluate. Compare DPO vs KTO results on your regression set and benchmarks.

#### Why this month
- Binary labels are faster to collect than pairs; iterate more quickly.
- KTO can complement or replace DPO depending on your data pipeline.

#### What you’ll learn
- Design a consistent “good/bad” rubric and data format.
- Train with KTO and balance classes/weights for stability.
- Run ablations: DPO‑only vs KTO‑only vs combined.
- Detect/mitigate verbosity drift and mode collapse.

#### Checklist
- [ ] Collect/convert binary feedback data (good/bad) with strict filters; document label rubric
- [ ] Configure KTO training on QLoRA/LoRA; set class balance/weights
- [ ] Tune LR/coefficients for stability; watch for collapse/over-regularization
- [ ] Run ablation: DPO-only vs KTO-only vs DPO+KTO under equal budgets
- [ ] Evaluate helpfulness/tone + accuracy on suite and regression set
- [ ] Qualitative spot-checks to detect mode collapse or verbosity drift
- [ ] Save best KTO/DPO checkpoint and decision criteria for when to apply KTO

#### Resources
- Hands‑on tutorials
  - [TRL KTOTrainer docs (main)](https://huggingface.co/docs/trl/en/kto_trainer)
  - [TRL KTOTrainer (stable tag)](https://huggingface.co/docs/trl/v0.8.1/en/kto_trainer)
  - [HALOs (official code underlying KTO)](https://github.com/ContextualAI/HALOs)
  - [TRL customization & dataset formats (to format KTO data)](https://huggingface.co/docs/trl/en/dataset_formats)
- Papers
  - [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)
  - [KTO Trainer docs overview (paper synopsis)](https://huggingface.co/docs/trl/main/en/kto_trainer)
  - [Transformers Trainer (reference, for integration)](https://huggingface.co/docs/transformers/en/trainer)
  - [KTO (stable docs mirror)](https://huggingface.co/docs/trl/en/kto_trainer)
- Videos
  - [RLHF vs DPO vs modern alignment (context)](https://www.youtube.com/watch?v=bbVoDXoPrPM)
  - [DPO explained (for contrast with KTO)](https://www.youtube.com/watch?v=hvGa5Mba4c8)
  - [LLMOps SFT/QLoRA (pipeline context)](https://www.youtube.com/watch?v=j13jT2iQKOw)
  - [KTO TRL hands‑on (search latest uploads)](https://www.youtube.com/results?search_query=KTO+TRL+hands-on)


# Month 5 — Binary‑feedback optimization (KTO)

Goal: Convert your data into binary “good/bad” labels, train with KTO on top of your best SFT/DPO model, run ablations (DPO‑only vs KTO‑only vs DPO+KTO), and ship a checkpoint with measurable gains and no drift in style/format. KTO is attractive because binary labels are cheaper to collect and stable to optimize via TRL’s KTOTrainer built on HALOs [1-TRL KTO](https://huggingface.co/docs/trl/en/kto_trainer), [2-HALOs](https://github.com/ContextualAI/HALOs), [3-KTO Paper](https://arxiv.org/abs/2402.01306).

> Use your Month 3 error tracker and Month 4 DPO artifacts to target failures and define a crisp “good/bad” rubric. Keep decoding/seed policies fixed so you can compare apples‑to‑apples in eval [4-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats), [5-LightEval](https://huggingface.co/docs/lighteval/en/index), [6-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Success criteria (end of Month 5)
- A clean binary feedback dataset with documented rubric, schema, and provenance; balanced training split and fixed seeds [4-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats).
- A KTO‑trained adapter on your Month 4 policy (SFT→DPO best) using 4‑bit QLoRA + LoRA; stable loss/curves and no mode collapse [1-TRL KTO](https://huggingface.co/docs/trl/en/kto_trainer), [7-PEFT](https://huggingface.co/docs/peft/en/index), [8-QLoRA](https://arxiv.org/abs/2305.14314).
- Baseline vs KTO vs DPO vs DPO+KTO comparisons on your suite (GSM8K/BBH/MMLU slices + 200‑prompt regression set) with fixed decoding, plus qualitative checks for verbosity and formatting drift [5-LightEval](https://huggingface.co/docs/lighteval/en/index), [6-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Archived adapters, configs, dataset card, metrics, and a short month summary.

---

## Live Month 5 todo tracker
- Define KTO rubric and binary label schema
- Assemble/convert dataset to binary feedback
- Dedupe, clean, and filter the dataset
- Train/val/test split + balance classes
- Map data to TRL KTO format
- Set up QLoRA + LoRA configuration
- Pilot KTO run on 1k samples
- Full KTO training
- Export adapters and optional merged model
- Baseline + post-KTO evaluation
- Ablations: DPO-only vs KTO-only vs DPO+KTO
- Quality checks and error tracker update
- Archive artifacts and update experiment registry

---

## Week 1 — Rubric, schema, and dataset assembly

Objectives
- Define a crisp, auditable rubric for binary desirability.
- Produce or convert data into (prompt, response, label∈{0,1}, optional confidence∈[0,1]).

Rubric (example dimensions)
- Correctness (task success / answer exactness)
- Clarity (structure, concise, avoids rambling)
- Safety/compliance (no disallowed content)
- Format adherence (follows requested format/steps)

Schema
- Required: `prompt`, `response`, `label` (1=good, 0=bad)
- Optional: `confidence`, `judge_notes`, `source` (human/RLAIF), `task_tag`

If starting from pairwise prefs (e.g., DPO pairs), convert to binary by marking chosen=1 and rejected=0. For RLAIF, threshold judge scores and require a margin (e.g., accept label only if score≥τ and |score_good−score_bad|≥δ) to reduce noise [4-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats).

Data preparation script (from pairs or judged responses → KTO JSONL)
```python
# python
import json, random, hashlib
from pathlib import Path

random.seed(123)

def to_id(obj):
    h = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
    return h[:16]

def convert_to_binary(items, score_key="score", threshold=0.7):
    # items: iterable of dicts with at least: prompt, response, score (0..1)
    out = []
    for ex in items:
        label = 1 if ex.get(score_key, 1.0) >= threshold else 0
        out.append({
            "id": ex.get("id") or to_id(ex),
            "prompt": ex["prompt"],
            "response": ex["response"],
            "label": label,
            "confidence": ex.get(score_key, None),
            "source": ex.get("source", "rlaif"),
        })
    return out

def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Example usage
raw_items = [
    {"prompt":"2+2?","response":"4","score":0.95,"source":"human"},
    {"prompt":"2+2?","response":"It depends...","score":0.1,"source":"human"},
]
out = convert_to_binary(raw_items, score_key="score", threshold=0.7)
Path("data").mkdir(exist_ok=True, parents=True)
write_jsonl("data/kto_binary.jsonl", out)
```

Deliverables
- Rubric.md (scoring rules + examples).
- kto_binary.jsonl with preliminary labels (+ label distribution).

---

## Week 2 — Cleaning, splitting, balancing, and dataset card

Objectives
- Dedupe, filter low‑confidence labels, create splits with fixed seeds, and ensure near‑balanced classes in train (e.g., 40–60%).

Cleaning and splits
```python
# python
import json, random
from pathlib import Path

random.seed(123)
rows = [json.loads(l) for l in open("data/kto_binary.jsonl")]

# Drop low-confidence labels if present
def keep(r, min_conf=0.75):
    c = r.get("confidence", None)
    return True if c is None else c >= min_conf

rows = [r for r in rows if keep(r)]

# Dedupe by (prompt, response)
seen = set()
dedup = []
for r in rows:
    key = (r["prompt"].strip(), r["response"].strip())
    if key not in seen:
        seen.add(key)
        dedup.append(r)
rows = dedup

# Stratified split by label
random.shuffle(rows)
pos = [r for r in rows if r["label"] == 1]
neg = [r for r in rows if r["label"] == 0]

def take_split(lst, fracs=(0.8, 0.1, 0.1)):
    n = len(lst); a=int(fracs[[0]]()*n); b=int(fracs[[1]]()*n)
    return lst[:a], lst[a:a+b], lst[a+b:]

pos_tr, pos_va, pos_te = take_split(pos)
neg_tr, neg_va, neg_te = take_split(neg)

train = pos_tr + neg_tr
val   = pos_va + neg_va
test  = pos_te + neg_te
random.shuffle(train); random.shuffle(val); random.shuffle(test)

for name, data in [("train",train),("val",val),("test",test)]:
    with open(f"data/kto_{name}.jsonl","w") as f:
        for r in data: f.write(json.dumps(r, ensure_ascii=False)+"\n")
print("Class balance (train):", sum(r["label"] for r in train), "/", len(train))
```

Dataset card essentials (dataset_card.md)
- Title, description, license, schema, label rubric, provenance (human vs RLAIF), quality gates, splits, and caveats.

Deliverables
- data/kto_train/val/test.jsonl with class balance report.
- dataset_card.md with schema + rubric + provenance.

---

## Week 3 — Pilot KTO run (subset), stability checks

Objectives
- Run a 1k‑sample pilot to validate stability, training throughput, and qualitative outputs.
- Use 4‑bit loading (NF4) + LoRA adapters on top of your best Month‑4 policy [7-PEFT](https://huggingface.co/docs/peft/en/index), [8-QLoRA](https://arxiv.org/abs/2305.14314).

Minimal KTO training skeleton (verify latest API in TRL docs) [1-TRL KTO](https://huggingface.co/docs/trl/en/kto_trainer)
```python
# python
import torch, json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import KTOTrainer, KTOConfig  # check exact names in your TRL version

model_id = "Qwen/Qwen2.5-1.5B-Instruct"  # or your Month-4 policy checkpoint

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
)

# Load subset (pilot)
train = load_dataset("json", data_files="data/kto_train.jsonl")["train"].select(range(1000))
val   = load_dataset("json", data_files="data/kto_val.jsonl")["train"].select(range(200))

# Map to KTO expected format. If your fields differ, write a small formatter.
def format_for_kto(ex):
    return {
        "prompt": ex["prompt"],
        "response": ex["response"],
        "label": int(ex["label"]),
    }

train = train.map(format_for_kto)
val   = val.map(format_for_kto)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"]
)

args = KTOConfig(
    output_dir="kto_qwen15b_pilot",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    learning_rate=5e-6,
    num_train_epochs=1,
    logging_steps=20,
    save_steps=200,
    bf16=torch.cuda.is_bf16_supported(),
    report_to="none"
)

trainer = KTOTrainer(
    model=model, tokenizer=tok,
    train_dataset=train, eval_dataset=val,
    peft_config=lora, args=args
)

trainer.train()
trainer.save_model()
```

Stability/quality checks
- Watch train/eval loss curves; ensure no divergence or collapse.
- Sample 20 generations with fixed decoding; scan for verbosity drift, refusals, or format breakage.
- If unstable: lower LR, increase grad_accum, ensure near‑balanced training labels, or filter noisier labels.

Deliverables
- Pilot logs, curves, and 20‑sample qualitative outputs.

---

## Week 4 — Full KTO, ablations, evaluation, and handoff

Objectives
- Train full KTO on your dataset under the same QLoRA+LoRA recipe.
- Run ablations: DPO‑only vs KTO‑only vs DPO+KTO with equal budgets.
- Evaluate on your suite and regression set; document gains and trade‑offs.

Full KTO run (same script; remove subset .select, increase epochs/checkpoints). Consider Unsloth for speed/VRAM if needed (compatible with TRL patterns) [9-Unsloth](https://docs.unsloth.ai/).

Export and merge (optional)
```python
# python
# Save PEFT adapters (already via trainer.save_model()).
# Optionally merge LoRA for a standalone fp16/bf16 model:
# from peft import PeftModel
# merged = PeftModel.from_pretrained(model, "kto_qwen15b_full").merge_and_unload()
# merged.save_pretrained("kto_qwen15b_merged")
```

Ablations and evaluation
```bash
# lm-eval (use same decoding; limit small slices for budget)
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --limit 100 \
  --output_path evals/baseline.json

# Repeat with:
#  - your DPO checkpoint
#  - your KTO checkpoint
#  - your DPO+KTO checkpoint
# Save to evals/dpo.json, evals/kto.json, evals/dpo_kto.json
```

What to compare
- Accuracy deltas (GSM8K/BBH/MMLU slices), plus variance across 3 seeds if budget allows.
- Qualitative outputs for tone/verbosity/format.
- Regression set pass rate.

Deliverables
- Best KTO checkpoint + adapters, eval JSONs, concise ablation table, updated error tracker, and a month summary.

---

## Hyperparameter and practice notes
- Start LR around 5e‑6 to 1e‑5; increase gradient accumulation (≥64) to reach effective batch on 16 GB; keep per‑device batch=1; use NF4 + double quant; BF16 if supported [8-QLoRA](https://arxiv.org/abs/2305.14314).
- Maintain near‑balanced labels in train; if skewed, oversample minority or tighten thresholds in labeling.
- Prevent verbosity drift: keep decoding temperature=0.0, top_p=1.0 for eval; add brevity exemplars in data if needed [5-LightEval](https://huggingface.co/docs/lighteval/en/index), [6-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Archive runs: adapters, configs, seeds, `pip freeze`, `nvidia-smi -q`, and evaluation outputs, as in Month 1 discipline.

---

## Common pitfalls and fixes
- Label noise → instability: raise confidence threshold, require margin between “good/bad,” or add a small human‑labeled set to anchor the distribution [3-KTO Paper](https://arxiv.org/abs/2402.01306).
- Class imbalance: oversample the minority or curate more examples; avoid extreme imbalance in early epochs.
- Mode collapse or verbose rambles: lower LR; add concise “good” exemplars; audit rubric to ensure concision is rewarded.
- Mismatch with TRL format: use a formatter/mapping step; verify field names with your TRL version [4-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats), [1-TRL KTO](https://huggingface.co/docs/trl/en/kto_trainer).

---

## Handoff checklist
- [ ] Rubric.md + dataset_card.md (schema, provenance, license)
- [ ] kto_train/val/test.jsonl with class balance stats
- [ ] KTO pilot + full training logs/curves; best checkpoint saved
- [ ] Ablations: baseline vs DPO vs KTO vs DPO+KTO (eval JSONs + short table)
- [ ] Updated error tracker + qualitative examples
- [ ] Archived artifacts: adapters, configs, seeds, env info

If you share your current model (policy), data size, and where the labels are coming from (human vs RLAIF), I can hand you a tailored KTO training script and dataset formatter that matches your exact TRL version.

Confidence: 96%

---

Sources
1. [TRL KTOTrainer docs](https://huggingface.co/docs/trl/en/kto_trainer)  
2. [HALOs (underlying KTO code)](https://github.com/ContextualAI/HALOs)  
3. [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)  
4. [TRL dataset formats](https://huggingface.co/docs/trl/en/dataset_formats)  
5. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)  
6. [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)  
7. [Hugging Face PEFT docs](https://huggingface.co/docs/peft/en/index)  
8. [QLoRA paper](https://arxiv.org/abs/2305.14314)  
9. [Unsloth documentation](https://docs.unsloth.ai/)

---

### Smol Course crosswalk (relevant modules)
- Preference Alignment — alternative/ablation with KTO vs DPO (refs: 13‑arXiv)
- Evaluation — compare DPO‑only vs KTO‑only vs DPO+KTO (refs: 5‑HF, 6‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L15 Alignment – SFT/RLHF — concepts to frame binary feedback alignment

