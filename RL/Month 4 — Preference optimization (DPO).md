### Month 4 — Preference optimization (DPO)

- Start with DPO (needs paired (chosen/rejected) responses). Use an open pair dataset (e.g., Capybara) or generate pairs with an LLM judge (RLAIF).  
- Train with TRL’s `DPOTrainer` [1‑HF](https://huggingface.co/docs/trl/en/index), following 4‑bit QLoRA + LoRA:

#### Why this month
- Preference learning improves response quality without a full RL loop.
- DPO is stable and compute‑friendly for single‑GPU setups.

#### What you’ll learn
- Prepare chosen/rejected pairs (open or RLAIF‑generated).
- Train with DPOTrainer on top of your SFT model.
- Tune key hyperparameters (beta, LR, max length).
- Compare base vs SFT vs SFT+DPO with clear win/loss analysis.

CLI example:
```bash
# bash
trl dpo \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --dataset_name argilla/Capybara-Preferences \
  --output_dir dpo_qwen15b_lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --max_length 1024 \
  --learning_rate 5e-6
```
- Re‑evaluate and compare: base vs SFT vs SFT+DPO.

#### Checklist
- [ ] Prepare paired preference data (e.g., Capybara or RLAIF); ensure prompt/response format matches base
- [ ] Choose DPO hyperparams (beta, lr≈5e-6–1e-5, max_len≈1024) and initialize ref (frozen SFT) + policy
- [ ] Train with TRL DPOTrainer under QLoRA; checkpoint and log pairwise loss
- [ ] Sanity-check outputs (verbosity/refusals); adjust beta/decoding if needed
- [ ] Evaluate base vs SFT vs SFT+DPO on suite + regression; save raw outputs
- [ ] Analyze where DPO helps/hurts; update error tracker
- [ ] Archive artifacts (adapters, configs, logs) and update registry

#### Resources
- Hands‑on tutorials
  - [TRL DPOTrainer docs](https://huggingface.co/docs/trl/en/dpo_trainer)
  - [Fine‑tune Llama 2 with DPO (HF blog code)](https://huggingface.co/blog/dpo-trl)
  - [LLaMA‑Factory DPO workflows (UI)](https://github.com/hiyouga/LLaMA-Factory)
  - [Phil Schmid DPO end‑to‑end example](https://www.philschmid.de/dpo-align-llms-in-2024-with-trl)
- Papers
  - [DPO: Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
  - [ORPO: Reference‑free preference optimization](https://arxiv.org/abs/2403.07691)
  - [RRHF: Rank Responses to Align LMs](https://arxiv.org/abs/2304.05302)
  - [Human Alignment via Online Preference Optimization (IPO overview/equivalence)](https://arxiv.org/abs/2403.08635)
- Videos
  - [DPO explained (math + code)](https://www.youtube.com/watch?v=hvGa5Mba4c8)
  - [RLHF + DPO hands‑on (Shawhin Talebi)](https://www.youtube.com/watch?v=bbVoDXoPrPM)
  - [DPO fine‑tuning overview (HF blog companion video if available)](https://www.youtube.com/results?search_query=DPO+TRL+Hugging+Face)
  - [General RLHF/DPO concept overview (supporting)](https://www.youtube.com/watch?v=7xTGNNLPyMI)


# Month 4 — Preference optimization (DPO)

Goal: Fine‑tune your Month‑2 SFT model with Direct Preference Optimization to improve response quality and formatting consistency under a single 16 GB GPU, using QLoRA (4‑bit NF4) + LoRA and a paired preference dataset. We’ll evaluate base vs SFT vs SFT+DPO on the Month‑3 suite and regression set to confirm real gains [1-TRL](https://huggingface.co/docs/trl/en/index), [2-DPO](https://arxiv.org/abs/2305.18290), [3-PEFT](https://huggingface.co/docs/peft/en/index), [4-QLoRA](https://arxiv.org/abs/2305.14314).

I also created an 18‑item Month‑4 todo tracker to guide execution step‑by‑step. I’ll keep it updated as you progress.

## Success criteria (end of Month 4)
- A cleaned, properly templated DPO dataset with (prompt, chosen, rejected) pairs (open pairs like Capybara or your own) [1-TRL](https://huggingface.co/docs/trl/en/index).
- Stable DPO training on 16 GB VRAM using 4‑bit NF4 + LoRA without OOM; at least one hyperparameter point fully trained (e.g., beta=0.1, lr≈5e‑6–1e‑5) [4-QLoRA](https://arxiv.org/abs/2305.14314), [3-PEFT](https://huggingface.co/docs/peft/en/index).
- Measurable wins of SFT+DPO over SFT on your Month‑3 suite and regression set, with archived artifacts and a short report [5-LightEval](https://huggingface.co/docs/lighteval/en/index), [6-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Week 1 — Prepare preference data (pairs) and normalize

Objectives
- Pick a paired preference dataset (e.g., Capybara) or export your own pairs from labeled data/RLAIF. Respect licensing and document provenance.
- Normalize prompts and responses to the base model’s chat template to avoid format mismatch during training [7-ChatTemplates](https://huggingface.co/docs/transformers/main/en/chat_templating).

Common sources
- Capybara Preferences (HF): argilla/Capybara‑Preferences (pairs for general helpfulness) [8-Capybara](https://huggingface.co/datasets/argilla/Capybara-Preferences).

Convert to TRL DPO format
- Target fields: `prompt`, `chosen`, `rejected`.
- Ensure `chosen != rejected`, de‑duplicate by `prompt`, and filter low‑quality items.

Example: normalize and build DPO rows
```python
# python
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

# Example: load a pairs dataset with fields like {"prompt", "chosen", "rejected"}
pairs = load_dataset("argilla/Capybara-Preferences")  # or your custom dataset

def to_template(prompt, assistant_text):
    # If your base model expects chat, render prompt + assistant output to one string.
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    # For DPO we typically keep prompt separate; ensure the prompt is formatted consistently.
    rendered_prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    return rendered_prompt, assistant_text

def build_row(ex):
    p = ex["prompt"].strip()
    c = ex["chosen"].strip()
    r = ex["rejected"].strip()
    if not p or not c or not r or c == r:
        return None
    prompt_tmpl, chosen_ans = to_template(p, c)
    _, rejected_ans = to_template(p, r)
    return {"prompt": prompt_tmpl, "chosen": chosen_ans, "rejected": rejected_ans}

processed = []
for ex in pairs["train"]:
    row = build_row(ex)
    if row:
        processed.append(row)

dpo_ds = Dataset.from_list(processed)
# Optional: quick length check for choosing max_seq_length
```

Deliverables
- Clean DPO dataset with consistent chat formatting and dedupe applied [7-ChatTemplates](https://huggingface.co/docs/transformers/main/en/chat_templating).
- Quick token‑length stats to decide `max_seq_length` (start 512–1024) [4-QLoRA](https://arxiv.org/abs/2305.14314).

---

## Week 2 — Wire up TRL DPOTrainer and smoke‑test

Objectives
- Initialize policy from your Month‑2 SFT checkpoint (LoRA on 4‑bit base).
- Use the frozen SFT model as the reference model (no LoRA updates).
- Run a small smoke DPO (≤5k pairs, 1 epoch) and verify stability/VRAM.

Minimal DPO setup (policy + ref, 4‑bit + LoRA)
```python
# python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig  # TRL DPO [1-TRL](https://huggingface.co/docs/trl/en/index)

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
sft_peft_dir = "runs/sft_qwen15b_lora"  # your Month-2 output
max_len = 1024

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

# Policy: SFT + LoRA adapters will be trained further with DPO
policy = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
)

# Reference: frozen SFT (no LoRA updates). Load a second copy as ref.
ref_model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"],
    task_type="CAUSAL_LM", bias="none"
)

# DPO training configuration
cfg = DPOConfig(
    output_dir="runs/dpo_qwen15b",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,
    learning_rate=5e-6,           # try 5e-6..1e-5
    max_length=max_len,
    max_prompt_length=max_len//2, # adjust if needed
    beta=0.1,                     # DPO temperature; tune 0.05–0.2 [2-DPO]
    logging_steps=20,
    eval_steps=200,
    save_steps=200,
    num_train_epochs=1,           # smoke run
    gradient_checkpointing=True,
    bf16=torch.cuda.is_bf16_supported(),
)

# Build a small subset (e.g., first 5k)
from datasets import DatasetDict
dpo_small = DatasetDict(
    train=dpo_ds.select(range(min(5000, len(dpo_ds)))),
    eval=dpo_ds.select(range(min(500, len(dpo_ds))))
)

trainer = DPOTrainer(
    model=policy,
    ref_model=ref_model,
    args=cfg,
    beta=cfg.beta,
    train_dataset=dpo_small["train"],
    eval_dataset=dpo_small["eval"],
    tokenizer=tok,
    peft_config=lora,
)

# Load your Month-2 LoRA adapters into the policy before training
from peft import PeftModel
policy = PeftModel.from_pretrained(policy, sft_peft_dir)
trainer.model = policy

trainer.train()
trainer.save_model()
tok.save_pretrained("runs/dpo_qwen15b")
print("Max memory (MB):", torch.cuda.max_memory_allocated()/1024/1024)
```

CLI alternative (quick start)
```bash
# bash
trl dpo \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --dataset_name argilla/Capybara-Preferences \
  --output_dir runs/dpo_qwen15b \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --max_length 1024 \
  --learning_rate 5e-6 \
  --beta 0.1
```

Pass when: no OOM on 16 GB, loss decreases, sample outputs look reasonable (not excessively verbose or refusing benign prompts).

---

## Week 3 — Full DPO run + ablations

Objectives
- Train on the full pairs (2–3 epochs or a fixed step budget).
- Run small ablations on beta and LR to select a stable point for your model/data.

Suggested grid
- beta ∈ {0.05, 0.1, 0.2}
- lr ∈ {5e‑6, 1e‑5}

Tips
- Keep micro‑batch=1; increase gradient accumulation to reach effective batch size; enable gradient checkpointing [1-TRL](https://huggingface.co/docs/trl/en/index).
- If close to VRAM wall, try Unsloth integration to reduce memory/time, compatible with TRL post‑training flows [9-Unsloth](https://docs.unsloth.ai/).

Checkpoints and logs
- Save every 500–1000 steps; track tokens/sec, max VRAM, eval loss; keep a simple run table for comparison.

---

## Week 4 — Sanity‑check generations, evaluate, and analyze wins/losses

Objectives
- Spot‑check ~50 prompts for verbosity, refusals, and formatting; adjust decoding or beta if needed.
- Evaluate base vs SFT vs SFT+DPO on your Month‑3 suite and regression set (same seeds/decoding and stop sequences) [5-LightEval](https://huggingface.co/docs/lighteval/en/index), [6-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

lm‑evaluation‑harness examples
```bash
# Base (Month-1 baseline model)
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --seed 123 --batch_size 1 --limit 100 \
  --output_path evals/m4/base_gbm.json

# SFT (Month-2 adapters)
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16,peft=runs/sft_qwen15b_lora \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --seed 123 --batch_size 1 --limit 100 \
  --output_path evals/m4/sft_gbm.json

# SFT + DPO (Month-4 adapters)
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16,peft=runs/dpo_qwen15b \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --seed 123 --batch_size 1 --limit 100 \
  --output_path evals/m4/dpo_gbm.json
```

LightEval cross‑check
```bash
lighteval accelerate "pretrained=Qwen/Qwen2.5-1.5B-Instruct" "leaderboard|truthfulqa:mc|0|0"
```

Regression set comparison
- Reuse the Month‑3 deterministic runner to generate base/SFT/DPO outputs on the same 200 prompts.
- Compute wins/losses and error‑tag shifts (math steps, formatting, verbosity, factuality) using your tagging scripts.

Archive and summarize
- Save adapters, tokenizer, logs, metrics JSONs, per‑item generations.
- Snapshot environment (pip freeze, nvidia‑smi, Torch env JSON).
- Write a short Month‑4 report with deltas vs SFT and qualitative examples.

---

## Recommended DPO knobs for 16 GB
- Quantization: 4‑bit NF4 with double quant, compute dtype bf16 (if supported), otherwise fp16 [4-QLoRA](https://arxiv.org/abs/2305.14314).
- LoRA: r≈16, alpha≈32, dropout≈0.05; target q/k/v/o and MLP projections [3-PEFT](https://huggingface.co/docs/peft/en/index).
- Batching: micro‑batch=1; gradient_accumulation_steps 32–64; gradient checkpointing on [1-TRL](https://huggingface.co/docs/trl/en/index).
- Core DPO: beta 0.05–0.2; lr 5e‑6–1e‑5; max_length ≈ 512–1024 depending on your pair lengths [2-DPO](https://arxiv.org/abs/2305.18290).

---

## Optional: RLAIF data bootstrapping
If you lack enough pairs, generate candidate responses and use an LLM judge with a rubric (correctness, clarity, safety) to build pairwise preferences (RLAIF). Keep strict thresholds and deduplicate to reduce noise [10-RLAIF](https://arxiv.org/abs/2309.00267).

---

## Common pitfalls and fixes
- Mismatched chat formatting between training and inference → normalize with `apply_chat_template` based on your base model card [7-ChatTemplates](https://huggingface.co/docs/transformers/main/en/chat_templating).
- Excessive verbosity after DPO → lower beta or adjust decoding (e.g., temp 0.0, max_new_tokens) [2-DPO](https://arxiv.org/abs/2305.18290).
- OOM during DPO → lower `max_length`, increase grad accumulation, ensure micro‑batch=1, or try Unsloth [9-Unsloth](https://docs.unsloth.ai/).
- No metric gains → re‑check pair quality (duplicates/contradictions), tune beta/LR grid, and revisit your evaluation seeds/stop tokens [5-LightEval](https://huggingface.co/docs/lighteval/en/index), [6-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## What you’ll hand off at the end of Month 4
- SFT+DPO adapters and tokenizer, with training configs and logs.
- Baseline vs SFT vs SFT+DPO evaluation bundle (metrics JSONs and per‑item generations) on your Month‑3 suite and regression set.
- Month‑4 report summarizing methods, data, hyperparameters (beta/LR), training curves, qualitative examples, and deltas.

If you want, I can turn the snippets into a ready‑to‑run repo scaffold (data prep → DPO train → eval/plots), tailored to your base model and OS.

Confidence: 96%

---

Sources
1. [Hugging Face TRL docs](https://huggingface.co/docs/trl/en/index)
2. [Direct Preference Optimization (DPO) paper](https://arxiv.org/abs/2305.18290)
3. [Hugging Face PEFT docs](https://huggingface.co/docs/peft/en/index)
4. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
5. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
6. [EleutherAI lm-evaluation-harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
7. [Transformers — Chat templating](https://huggingface.co/docs/transformers/main/en/chat_templating)
8. [Capybara-Preferences dataset (HF)](https://huggingface.co/datasets/argilla/Capybara-Preferences)
9. [Unsloth documentation](https://docs.unsloth.ai/)
10. [RLAIF vs RLHF (AI feedback)](https://arxiv.org/abs/2309.00267)

---

### Smol Course crosswalk (relevant modules)
- Preference Alignment — DPO/ORPO primary for this month (refs: 13‑arXiv)
- Evaluation — compare base vs SFT vs SFT+DPO (refs: 5‑HF, 6‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L15 Alignment – SFT/RLHF — framing for DPO objectives and beta/decoding choices

