### Month 2 — Data and SFT (instruction tuning) with QLoRA/LoRA

- Curate a small, clean instruction dataset (10k–50k examples). Ensure a proper chat template (system/user/assistant) matching your base model card.  
- Do parameter‑efficient SFT with 4‑bit QLoRA (NF4) via TRL+PEFT or Unsloth. Target 1–2 tokens per device and accumulate grads to ~64–128 effective batch size. Start with 512–1024 max seq len.

#### Why this month
- Instruction tuning builds your model’s general helpfulness and task‑following ability.
- QLoRA/LoRA enable training on limited VRAM.

#### What you’ll learn
- Curate/clean instruction data with proper chat templates.
- Configure QLoRA (NF4 + double quant) and LoRA targets/ranks.
- Run SFT with tiny micro‑batches and gradient accumulation.
- Validate gains vs baseline and profile VRAM/throughput.

Example (minimal SFT with TRL + PEFT + 4‑bit):
```python
# python
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype="bfloat16", bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"])

ds = load_dataset("your_org/your_instructions")
cfg = SFTConfig(
    output_dir="sft_qwen15b_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,
    max_seq_length=1024,
    learning_rate=2e-4,
    logging_steps=20,
    num_train_epochs=2
)

trainer = SFTTrainer(
    model=model, tokenizer=tok, train_dataset=ds["train"], peft_config=lora, args=cfg
)
trainer.train()
trainer.save_model()
```

- Re‑evaluate (LightEval or lm‑eval‑harness) to quantify SFT gains [6‑HF](https://huggingface.co/docs/lighteval/en/index), [7‑GitHub](https://github.com/EleutherAI/lm-evaluation-harness).

#### Checklist
- [ ] Curate 10k–50k clean instruction samples; normalize to model’s chat template; dedupe/toxicity filter
- [ ] Analyze lengths; set max_seq_length 512–1024; make stratified train/val split
- [ ] Configure QLoRA (NF4, double quant) + LoRA (r≈16, alpha≈32, dropout≈0.05, target proj modules)
- [ ] Set compute: per_device_batch=1, grad_accum 32–64, grad checkpointing; enable flash/SDPA if supported
- [ ] Launch SFT; monitor train/val loss; early-stop/tune LR on divergence
- [ ] Save adapters and tokenizer; test merged vs adapter inference; measure tokens/sec
- [ ] Re-evaluate vs baseline; record deltas and qualitative samples

#### Resources
- Hands‑on tutorials
  - [Fine‑tune Gemma with TRL + QLoRA (step‑by‑step)](https://ai.google.dev/gemma/docs/core/huggingface_text_finetune_qlora)
  - [TRL SFTTrainer quickstart](https://huggingface.co/docs/trl/en/quickstart)
  - [LLaMA‑Factory (web UI; SFT/QLoRA/DPO)](https://github.com/hiyouga/LLaMA-Factory)
  - [Unsloth quickstart (fast SFT/RL)](https://docs.unsloth.ai/)
- Papers
  - [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
  - [LoRA: Low‑Rank Adaptation of LLMs](https://arxiv.org/abs/2106.09685)
  - [PEFT overview (docs)](https://huggingface.co/docs/peft/en/index)
  - [Llama 3.1 overview (fine‑tuning guide)](https://huggingface.co/blog/llama31)
- Videos
  - [QLoRA—How to fine‑tune an LLM on a single GPU](https://www.youtube.com/watch?v=XpoKB3usmKc)
  - [Fine‑tuning LLMs with Hugging Face SFT | QLoRA](https://www.youtube.com/watch?v=j13jT2iQKOw)
  - [QLoRA is all you need (hands‑on)](https://www.youtube.com/watch?v=J_3hDqSvpmg)
  - [Parameter‑efficient fine‑tuning with QLoRA (Hugging Face)](https://www.youtube.com/watch?v=7xTGNNLPyMI)


# Month 2 — Data prep and SFT (QLoRA/LoRA) on a 16 GB GPU

Goal: Build a clean 10k–50k instruction dataset, normalize to your base model’s chat template, then run parameter‑efficient SFT using QLoRA (4‑bit NF4) + LoRA. Deliver a measurable quality lift over Month‑1 baseline with reproducible configs and artifacts [1‑TRL](https://huggingface.co/docs/trl/en/index), [2‑PEFT](https://huggingface.co/docs/peft/en/index), [3‑QLoRA](https://arxiv.org/abs/2305.14314).

I created a Month‑2 task tracker for you. It’s ready to follow step‑by‑step (see the session todo list).

## Success criteria (end of Month 2)
- 10k–50k clean instruction samples, normalized to the model’s chat template (single `text` field or structured messages), with documented provenance and license [4‑Transformers Chat Templates](https://huggingface.co/docs/transformers/main/en/chat_templating), [5‑Datasets](https://huggingface.co/docs/datasets).
- A stable SFT run on your 16 GB GPU using 4‑bit NF4 + double quant and LoRA adapters (r≈16, alpha≈32, dropout≈0.05) without OOM [1‑TRL](https://huggingface.co/docs/trl/en/index), [2‑PEFT](https://huggingface.co/docs/peft/en/index), [3‑QLoRA](https://arxiv.org/abs/2305.14314).
- Saved adapters and tokenizer; optional merged weights for inference.
- An evaluation pass (GSM8K/BBH/MMLU slices) showing delta vs Month‑1 baseline under fixed seeds/decoding, with artifacts archived [6‑LightEval](https://huggingface.co/docs/lighteval/en/index), [7‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Week 1 — Curate and normalize your instruction dataset

Objectives
- Assemble 10k–50k instruction samples from open sources (respect licenses), or your data. Prefer multi‑domain, non‑toxic, non‑duplicated examples [5‑Datasets](https://huggingface.co/docs/datasets).
- Normalize to your base model’s chat template. Most modern model cards document the expected system/user/assistant format; use `tokenizer.apply_chat_template` to render messages into a single training string [4‑Transformers Chat Templates](https://huggingface.co/docs/transformers/main/en/chat_templating).

Typical schema before templating
- messages: list of {role: "system"|"user"|"assistant", content: str}
- Or simple {instruction, input, output}

Apply chat template and build `text` for SFT
```python
# python
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer

model_id = "Qwen/Qwen2.5-1.5B-Instruct"  # or your Month-1 choice
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

# Example: a HF dataset with "messages" field (list of role/content dicts)
ds = load_dataset("your_org/your_instructions")  # replace with your dataset

def to_text(example):
    # If your data is instruction/input/output, first convert to messages list
    # messages = [{"role":"system","content":"You are a helpful assistant."},
    #             {"role":"user","content": example["instruction"] + "\n" + example.get("input","")},
    #             {"role":"assistant","content": example["output"]}]
    messages = example["messages"]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

ds = ds.map(to_text, remove_columns=[c for c in ds["train"].column_names if c != "text"])
```

Quality filters and length analysis
```python
# python
import re
from datasets import Dataset
import numpy as np

def basic_clean(example):
    text = re.sub(r"\s+", " ", example["text"]).strip()
    return {"text": text}

clean = ds["train"].map(basic_clean)

# Optional: dedupe
uniq = list(dict.fromkeys(clean["text"]))
train = Dataset.from_dict({"text": uniq})

# Length stats to choose max_seq_length (e.g., 512–1024)
def token_len(batch):
    return {"len": [len(tok(t).input_ids) for t in batch["text"]]}

sample = train.shuffle(seed=42).select(range(min(5000, len(train))))
lens = sample.map(token_len, batched=True, remove_columns=["text"])
arr = np.array(lens["len"])
print("p50,p90,p95,p99:", np.percentile(arr, [50, 90, 95, 99]).tolist())
```

Split train/val (keep distribution similar)
```python
# python
split = train.train_test_split(test_size=0.05, seed=123)
ds_sft = DatasetDict(train=split["train"], val=split["test"])
```

Deliverables
- Normalized dataset with `text` field; documented license/provenance [5‑Datasets](https://huggingface.co/docs/datasets).
- Length stats (p50/p95/p99) to decide `max_seq_length` (start 512–1024).

---

## Week 2 — Configure QLoRA + LoRA and run a smoke SFT

Objectives
- Confirm 4‑bit NF4 + double quantization and LoRA setup (r≈16, alpha≈32, dropout≈0.05) [2‑PEFT](https://huggingface.co/docs/peft/en/index), [3‑QLoRA](https://arxiv.org/abs/2305.14314).
- Smoke run on ≤1k samples for 1 epoch to validate VRAM, throughput, and loss curve.

Minimal SFT (TRL + PEFT + 4‑bit)
```python
# python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

model_id = "Qwen/Qwen2.5-1.5B-Instruct"  # or your Month-1 model

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb,
    device_map="auto",
    trust_remote_code=True
)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"],
    bias="none", task_type="CAUSAL_LM"
)

cfg = SFTConfig(
    output_dir="runs/sft_qwen15b_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,
    max_seq_length=1024,          # choose from your Week-1 stats (512–1024)
    learning_rate=1e-4,           # start 1e-4 to 2e-4 for LoRA
    num_train_epochs=1,           # smoke run; 1 epoch
    logging_steps=20,
    save_steps=200,
    evaluation_strategy="steps",
    eval_steps=200,
    gradient_checkpointing=True,  # memory saver
    bf16=torch.cuda.is_bf16_supported(),
)

# Use a 1k subset to validate stability
train_small = ds_sft["train"].shuffle(seed=123).select(range(min(1000, len(ds_sft["train"]))))
val_small   = ds_sft["val"].shuffle(seed=123).select(range(min(200, len(ds_sft["val"]))))

trainer = SFTTrainer(
    model=model,
    tokenizer=tok,
    peft_config=lora,
    args=cfg,
    train_dataset=train_small,
    eval_dataset=val_small,
    dataset_text_field="text",
)

trainer.train()
trainer.save_model()
tok.save_pretrained("runs/sft_qwen15b_lora")
print("Max memory (MB):", torch.cuda.max_memory_allocated()/1024/1024)
```

Smoke‑run pass/fail
- Pass if you complete the epoch without OOM, loss decreases, and VRAM remains within ~16 GB.
- If unstable: lower `max_seq_length` (e.g., 512), increase grad accumulation, or reduce LoRA rank slightly [1‑TRL](https://huggingface.co/docs/trl/en/index), [3‑QLoRA](https://arxiv.org/abs/2305.14314).

---

## Week 3 — Full SFT run and checkpoints

Objectives
- Train for 2–3 epochs (or a fixed step budget) on the full dataset with the same settings validated in the smoke test.
- Track train/val loss, tokens/sec, and VRAM usage for your registry.

Full run tips
- Keep `per_device_train_batch_size=1` and raise `gradient_accumulation_steps` (32–64) to reach effective batch size [1‑TRL](https://huggingface.co/docs/trl/en/index).
- Stick to `bf16` if supported; else `fp16` is fine.
- Use evaluation and save checkpoints intermittently (e.g., every 500–1000 steps) to guard against regressions.

Optional speed/VRAM boost
- If training is close to the VRAM wall, consider Unsloth’s integration to reduce memory/time; it supports TRL‑style post‑training [8‑Unsloth](https://docs.unsloth.ai/).

Checkpointing and artifacts
- Save adapters and tokenizer after training (`trainer.save_model()`), plus logs.
- Record run configs, throughput (tokens/sec), and `torch.cuda.max_memory_allocated()` snapshot.

---

## Week 4 — Save adapters, optional merge, and evaluate vs baseline

Objectives
- Save your LoRA adapters and tokenizer; optionally merge for standalone inference.
- Evaluate SFT vs Month‑1 baseline using LightEval or lm‑eval‑harness with fixed seeds/decoding [6‑LightEval](https://huggingface.co/docs/lighteval/en/index), [7‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).

Optional: merge LoRA into base weights (CPU) then re‑quantize for inference
```python
# python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(model_id, device_map="cpu", trust_remote_code=True)
merged = PeftModel.from_pretrained(base, "runs/sft_qwen15b_lora")
merged = merged.merge_and_unload()
merged.save_pretrained("exports/qwen15b_sft_merged")
tok.save_pretrained("exports/qwen15b_sft_merged")
```

Evaluate with lm‑evaluation‑harness
```bash
# bash
pip install -U lm-eval

lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16,peft=runs/sft_qwen15b_lora \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --limit 100 \
  --output_path evals/m2_sft_qwen15b.json
```

Evaluate with LightEval (sanity then slice runs)
```bash
# bash
pip install -U lighteval
lighteval accelerate "pretrained=Qwen/Qwen2.5-1.5B-Instruct" "leaderboard|truthfulqa:mc|0|0"
# Then configure a GSM8K/BBH/MMLU slice run using the Transformers backend per docs
```

Archive and registry
- Zip adapters, logs, environment snapshot (`pip freeze`, `nvidia-smi -q`, Torch env JSON), and evaluation outputs.
- Append a registry row with model id, LoRA config, seq length, grad accum, seeds/decoding, wall‑clock, tokens/sec, and metric JSON paths.

---

## Recommended defaults and knobs (16 GB GPU)

- Quantization: 4‑bit NF4 with double quant; compute dtype `bf16` if supported [3‑QLoRA](https://arxiv.org/abs/2305.14314).
- LoRA: r=16, alpha=32, dropout=0.05; target q/k/v/o and MLP projection modules; adjust per architecture [2‑PEFT](https://huggingface.co/docs/peft/en/index).
- Batching: micro‑batch 1; gradient_accumulation_steps 32–64; `gradient_checkpointing=True` [1‑TRL](https://huggingface.co/docs/trl/en/index).
- Sequence length: start 512–1024; pick from Week‑1 length stats.
- Tooling: If you want a GUI or simple CLI flow, LLaMA‑Factory supports SFT/QLoRA and is a good low‑code fallback [9‑LLaMA‑Factory](https://github.com/hiyouga/LLaMA-Factory).

---

## Common pitfalls and fixes
- Mismatched chat formatting → poor learning: Always align your examples with the base model’s expected chat template using `apply_chat_template` or the model card’s format [4‑Transformers Chat Templates](https://huggingface.co/docs/transformers/main/en/chat_templating).
- OOM during SFT: lower `max_seq_length` (e.g., 1024 → 768/512), increase grad accumulation, or try a smaller base model; keep micro‑batch at 1 [1‑TRL](https://huggingface.co/docs/trl/en/index), [3‑QLoRA](https://arxiv.org/abs/2305.14314).
- Divergence/instability: reduce LR (e.g., 2e‑4 → 1e‑4), check for broken/empty examples, and ensure your eval/val split looks similar to train [1‑TRL](https://huggingface.co/docs/trl/en/index).
- No improvement in eval: re‑inspect data quality and chat normalization; try shorter max_seq_length; sample ablations on LR and LoRA rank [6‑LightEval](https://huggingface.co/docs/lighteval/en/index), [7‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).

---

## What you’ll hand off at the end of Month 2
- A cleaned, normalized instruction dataset with documented provenance and splits [5‑Datasets](https://huggingface.co/docs/datasets), [4‑Transformers Chat Templates](https://huggingface.co/docs/transformers/main/en/chat_templating).
- SFT adapters + tokenizer (and optional merged weights), with reproducible configs and logs [1‑TRL](https://huggingface.co/docs/trl/en/index), [2‑PEFT](https://huggingface.co/docs/peft/en/index), [3‑QLoRA](https://arxiv.org/abs/2305.14314).
- A measured improvement over Month‑1 baseline on your small eval suite, with artifacts archived for comparison over time [6‑LightEval](https://huggingface.co/docs/lighteval/en/index), [7‑lm‑eval‑harness](https://github.com/EleutherAI/lm-evaluation-harness).
- A short Month‑2 report summarizing data prep, training settings, issues, and metric deltas.

If you want, I can package these scripts into a ready‑to‑run repo skeleton (data preprocessor, SFT trainer, eval runner, and registry template). Tell me your chosen base model and I’ll tailor target modules and defaults.

Confidence: 96%

---

Sources
1. [Hugging Face TRL docs](https://huggingface.co/docs/trl/en/index)
2. [Hugging Face PEFT docs](https://huggingface.co/docs/peft/en/index)
3. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
4. [Transformers — Chat templating](https://huggingface.co/docs/transformers/main/en/chat_templating)
5. [Hugging Face Datasets docs](https://huggingface.co/docs/datasets)
6. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
7. [EleutherAI lm-evaluation-harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
8. [Unsloth documentation](https://docs.unsloth.ai/)
9. [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory)


---

### Smol Course crosswalk (relevant modules)
- Instruction Tuning — supervised fine‑tuning workflows (refs: 1‑HF, 2‑HF, 3‑arXiv)
- Parameter‑Efficient FT — LoRA/Prompt‑Tuning, adapter mgmt (refs: 2‑HF)
- Evaluation (LightEval) — measure SFT gains (refs: 6‑HF, 7‑GitHub)
- Synthetic Datasets — instruction bootstrapping (refs: course: Distilabel pipelines)

### CS336 tie‑ins (recommended lectures)
- L3 Architectures, hyperparameters — guide SFT hyperparameter grid and PEFT targets
- L6 Kernels, Triton — profiling/FlashAttention2 concepts for throughput under 16 GB
- L13/L14 Data — curation, filtering/dedupe, dataset versioning discipline

