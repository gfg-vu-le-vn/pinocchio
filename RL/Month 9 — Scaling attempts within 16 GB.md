### Month 9 — Scaling attempts within 16 GB

- Consider stepping up to Qwen2.5‑7B‑Instruct or Llama‑3.1‑8B with QLoRA/Unsloth if your earlier 1.5–3.8B tops out [8‑Qwen](https://qwenlm.github.io/blog/qwen2.5/), [11‑HF](https://huggingface.co/blog/llama31), [4‑Unsloth](https://docs.unsloth.ai/).  
- Tighten memory: low micro‑batch (1), higher grad accumulation (≥64), 4‑bit quant, gradient checkpointing, sequence length tuning, and flash‑attention variants (where compatible).

#### Why this month
- If smaller models plateau, carefully try larger ones with tight configs.
- Learn to trade sequence length, batch, and speed under VRAM limits.

#### What you’ll learn
- Use Unsloth/Flash/SDPA, grad checkpointing, 4‑bit quant.
- Stabilize larger models with SFT warm‑up, then DPO/KTO.
- Pilot minimal GRPO while avoiding OOM spikes.
- Decide whether to keep large or plan to distill back down.

#### Checklist
- [ ] Trial Qwen2.5-7B or Llama 3.1 8B with Unsloth + QLoRA; confirm micro-batch=1 fit
- [ ] Enable memory savers: grad checkpointing, paged/flash/SDPA; profile VRAM and throughput
- [ ] Tune seq length vs grad_accum for stability/speed; set realistic training budget
- [ ] Port best adapters; run quick SFT warm-up to stabilize
- [ ] Do short DPO/KTO to restore alignment; monitor regressions
- [ ] Attempt minimal GRPO; watch VRAM spikes/oom; adjust configs
- [ ] Compare gains vs cost; decide whether to keep large or plan distillation

#### Resources
- Hands‑on tutorials
  - [Unsloth docs (VRAM/time reductions)](https://docs.unsloth.ai/)
  - [TRL × Unsloth integration](https://huggingface.co/docs/trl/en/unsloth_integration)
  - [vLLM quickstart (serve bigger models efficiently)](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)
  - [TGI (Text Generation Inference) quick tour](https://huggingface.co/docs/text-generation-inference/index)
- Papers
  - [QLoRA](https://arxiv.org/abs/2305.14314)
  - [vLLM (PagedAttention)](https://arxiv.org/pdf/2309.06180.pdf)
  - [Llama 3.1 tuning guide (HF blog)](https://huggingface.co/blog/llama31)
  - [Unsloth release notes (optimization notes)](https://github.com/unslothai/unsloth/releases)
- Videos
  - [Serve any HF model with vLLM (hands‑on)](https://www.youtube.com/watch?v=tLEdDMeCe5U)
  - [Install vLLM & serve locally (step‑by‑step)](https://www.youtube.com/watch?v=9gX5bgtvuUU)
  - [vLLM on CPU (for dev boxes)](https://www.youtube.com/watch?v=szB1efupeFQ)
  - [What is vLLM (IBM)](https://www.youtube.com/watch?v=McLdlg5Gc9s)


# Month 9 — Scaling attempts within 16 GB

Goal: Carefully step up to a 7B/8B base (Qwen2.5‑7B or Llama‑3.1‑8B) using QLoRA + Unsloth/Transformers optimizations, stabilize with a short SFT warm‑up, restore alignment via a short DPO/KTO pass, pilot minimal GRPO for reasoning, and decide whether the larger model’s gains justify its cost on a single 16 GB GPU.

## Success criteria (end of Month 9)
- You can load and run inference on a 7B/8B instruct model in 4‑bit without OOM, with memory savers enabled [1-TRL](https://huggingface.co/docs/trl/en/index), [2-PEFT](https://huggingface.co/docs/peft/en/index), [3-QLoRA](https://arxiv.org/abs/2305.14314), [4-Unsloth](https://docs.unsloth.ai/).
- You complete a short SFT warm‑up (QLoRA+LoRA) and a quick DPO pass (and/or KTO) that restores alignment, with measurable improvements on your suite [1-TRL](https://huggingface.co/docs/trl/en/index).
- You pilot a minimal GRPO loop on a small GSM8K slice without OOM, keeping KL stable [1-TRL](https://huggingface.co/docs/trl/en/index), [4-Unsloth](https://docs.unsloth.ai/).
- You produce a cost/quality comparison vs your smaller model and a decision note about keeping the large adapters or planning to distill back down in Month 11 [5-Qwen](https://qwenlm.github.io/blog/qwen2.5/), [6-Llama31](https://huggingface.co/blog/llama31).

---

## Week-by-week plan

### Week 1 — Pick model, optimize memory, smoke tests

Objectives
- Choose your large model (prefer same family for template compatibility).
- Load in 4‑bit (QLoRA style) and validate memory/latency.
- Turn on memory savers (grad checkpointing, SDPA/Flash, micro‑batch 1).

Recommended candidates
- Qwen/Qwen2.5‑7B‑Instruct [5-Qwen](https://qwenlm.github.io/blog/qwen2.5/)
- Llama‑3.1‑8B‑Instruct [6-Llama31](https://huggingface.co/blog/llama31)

Python: 4‑bit load + memory check
```python
# python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "Qwen/Qwen2.5-7B-Instruct"  # or a Llama-3.1-8B Instruct variant

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # QLoRA’s NF4
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token

# Prefer SDPA; use flash_attention_2 if you’ve installed it and your GPU supports it
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",  # change to "flash_attention_2" if installed
)
# Enable grad checkpointing for later training
model.config.use_cache = False
model.gradient_checkpointing_enable()

prompt = "Give a concise plan (3 bullets) to evaluate a math reasoning model."
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, do_sample=False, temperature=0.0, max_new_tokens=200)
print(tok.decode(out[[0]](), skip_special_tokens=True))
print("Peak memory (MB):", torch.cuda.max_memory_allocated()/1024/1024)
```

Quick tips
- Keep `per_device_train_batch_size=1` for any training; scale with `gradient_accumulation_steps`.
- If you hit OOM, verify no other GPU processes, reduce `max_new_tokens`, and prefer Qwen‑7B before Llama‑8B.

Deliverables
- A successful 4‑bit load and generation for your chosen 7B/8B.
- A short note recording peak VRAM and latency.

---

### Week 2 — Short SFT warm‑up and baseline eval

Objectives
- Stabilize the large model with a brief SFT warm‑up using your Month‑2 instruction dataset.
- Re‑run your baseline evaluation suite to quantify initial gains/regressions [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness), [8-LightEval](https://huggingface.co/docs/lighteval/en/index).

Python: SFT warm‑up (QLoRA + LoRA) with TRL
```python
# python
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

model_id = "Qwen/Qwen2.5-7B-Instruct"
ds_name = "your_org/your_instructions"  # reuse Month-2 dataset

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True, attn_implementation="sdpa"
)
model.config.use_cache = False
model.gradient_checkpointing_enable()

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"]
)

cfg = SFTConfig(
    output_dir="sft_warmup_7b_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,   # increase if needed to fit VRAM
    max_seq_length=1024,
    learning_rate=2e-4,
    logging_steps=20,
    num_train_epochs=1,               # brief warm-up
    bf16=torch.cuda.is_bf16_supported(),
)

ds = load_dataset(ds_name)
trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds["train"], peft_config=lora, args=cfg)
trainer.train()
trainer.save_model()
```

Baseline eval (subset) with lm‑eval‑harness
```bash
pip install -U lm-eval

lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-7B-Instruct,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --limit 100 \
  --output_path evals/large_baseline.json
```

Deliverables
- SFT warm‑up adapters saved.
- Baseline eval JSON + short summary vs your smaller model.

---

### Week 3 — Alignment quick pass (DPO/KTO) + minimal GRPO pilot

Objectives
- Restore/improve alignment with a small DPO pass and/or KTO if you have binary labels [1-TRL](https://huggingface.co/docs/trl/en/index).
- Pilot minimal GRPO on a tiny GSM8K slice to check stability under RL [1-TRL](https://huggingface.co/docs/trl/en/index), [4-Unsloth](https://docs.unsloth.ai/).

DPO quick pass (TRL)
```python
# python
from trl import DPOTrainer, DPOConfig
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig

policy_id = "Qwen/Qwen2.5-7B-Instruct"  # load your SFT warm-up checkpoint if you merged adapters
ref_id    = "Qwen/Qwen2.5-7B-Instruct"  # frozen reference (SFT warm-up or base)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(policy_id, use_fast=True)
tok.pad_token = tok.eos_token

policy = AutoModelForCausalLM.from_pretrained(policy_id, quantization_config=bnb, device_map="auto", trust_remote_code=True, attn_implementation="sdpa")
ref    = AutoModelForCausalLM.from_pretrained(ref_id,    quantization_config=bnb, device_map="auto", trust_remote_code=True, attn_implementation="sdpa")

policy.config.use_cache = False
policy.gradient_checkpointing_enable()
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"])

dpo_cfg = DPOConfig(
    output_dir="dpo_7b_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    learning_rate=5e-6,
    max_length=1024,
    beta=0.1,
    logging_steps=20,
    bf16=True,
)
# Format your dataset as chosen/rejected pairs per TRL docs
dpo_train = ...  # your paired preference dataset

trainer = DPOTrainer(model=policy, ref_model=ref, tokenizer=tok, peft_config=lora, args=dpo_cfg, train_dataset=dpo_train)
trainer.train()
trainer.save_model()
```

Optional KTO pass (binary labels)
```python
# python
from trl import KTOTrainer, KTOConfig
kto_cfg = KTOConfig(
    output_dir="kto_7b_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    learning_rate=5e-6,
    max_length=1024,
    logging_steps=20,
    bf16=True,
    # set class weights/imbalance controls per your data
)
kto_train = ...  # your "good/bad" formatted dataset
kto_trainer = KTOTrainer(model=policy, tokenizer=tok, peft_config=lora, args=kto_cfg, train_dataset=kto_train)
kto_trainer.train()
kto_trainer.save_model()
```

Minimal GRPO pilot (tiny GSM8K slice)
```python
# python
from trl import GRPOTrainer, GRPOConfig

def reward_fn(prompt, completion):
    # Example: exact-answer reward + structure bonus
    # Implement your exact-match check here
    return 1.0 if "Final Answer:" in completion else 0.0

grpo_cfg = GRPOConfig(
    output_dir="grpo_7b_pilot",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    learning_rate=1e-6,
    kl_coeff=0.03,
    rollout_batch_size=2,        # keep very small
    bf16=True,
    logging_steps=10,
    max_prompt_length=512,
    max_completion_length=256,
)
gsm8k_small = ...  # tiny slice for pilot

ref_model = ref  # from DPO block or a frozen SFT checkpoint
grpo_trainer = GRPOTrainer(
    model=policy, ref_model=ref_model, tokenizer=tok,
    args=grpo_cfg, dataset=gsm8k_small, reward_fn=reward_fn
)
grpo_trainer.train()
```

Deliverables
- Short DPO/KTO adapters and logs.
- GRPO pilot logs showing stable KL/reward curves (even if brief).
- Updated eval JSONs for your suite.

---

### Week 4 — Serving smoke test, cost/quality comparison, decision

Objectives
- Check basic throughput with a serving stack (or Transformers generate loop).
- Compare quality/cost vs your smaller model and decide whether to keep large adapters or plan to distill in Month 11 [9-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html), [10-TGI](https://huggingface.co/docs/text-generation-inference/index).

Serving smoke options
- Transformers generate (simple, supports 4‑bit).
- TGI (preferred for production‑like serving; 8‑bit/fp16 common) [10-TGI](https://huggingface.co/docs/text-generation-inference/index).
- vLLM (high throughput; quantization support varies—if 4‑bit isn’t available for your model, do fp16/8‑bit or keep this as an offline check) [9-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html).

Example: simple throughput script (Transformers)
```python
# python
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "Qwen/Qwen2.5-7B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True, attn_implementation="sdpa")

prompt = "Summarize GSM8K-style solution steps for 128/16 + 7."
inputs = tok([prompt]*8, return_tensors="pt", padding=True).to(m.device)
t0 = time.time()
with torch.inference_mode():
    out = m.generate(**inputs, do_sample=False, temperature=0.0, max_new_tokens=128)
dt = time.time() - t0
print("Batch gen time:", dt, "s")
print("Peak memory (MB):", torch.cuda.max_memory_allocated()/1024/1024)
```

Decision memo (keep large or distill?)
- Compare: accuracy deltas on your suite, stability, VRAM headroom, wall‑clock time per epoch, and serving throughput.
- If wins are consistent and meaningful, keep large adapters and proceed; otherwise, plan to distill back to 1.5–3B in Month 11.

Deliverables
- Throughput/memory notes (serving and generate loop).
- Side‑by‑side quality/cost/latency summary and a one‑paragraph decision.

---

## Memory/speed configuration checklist (single 16 GB GPU)
- 4‑bit QLoRA (NF4 + double quant) + LoRA ranks 8–32; `lora_alpha` 16–64; `lora_dropout` 0.05 [3-QLoRA](https://arxiv.org/abs/2305.14314), [2-PEFT](https://huggingface.co/docs/peft/en/index).
- `per_device_train_batch_size=1`; raise `gradient_accumulation_steps` to reach effective batch 64–128.
- Enable gradient checkpointing; set `model.config.use_cache=False`.
- Prefer SDPA; use Flash‑Attention 2 only if installed and supported.
- Consider Unsloth for additional VRAM/time reductions and GRPO support on consumer GPUs [4-Unsloth](https://docs.unsloth.ai/).

---

## Common pitfalls and fixes
- OOM spikes during GRPO/DPO:
  - Reduce `max_length`/`max_completion_length`, smaller rollout batch, ensure micro‑batch=1.
- Unstable alignment after SFT:
  - Run a short DPO pass first; tune `beta` and decoding (temperature=0) to reduce verbosity drift [1-TRL](https://huggingface.co/docs/trl/en/index).
- Flash‑Attention import errors:
  - Fall back to `attn_implementation="sdpa"`; SDPA is reliable across PyTorch 2.x.
- Serving doesn’t support your quantization:
  - Use Transformers generate for throughput smoke tests, or 8‑bit/fp16 in TGI/vLLM [9-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html), [10-TGI](https://huggingface.co/docs/text-generation-inference/index).

---

## Artifacts to archive this month
- Model choices and rationale, SFT/DPO/KTO/GRPO configs and logs.
- Eval JSONs for base vs SFT vs DPO/KTO vs GRPO runs.
- Throughput/memory notes and decision memo.
- Updated experiment registry entry.

---

## Month 9 task tracker (created)
- Pick large-model candidate (Qwen2.5-7B or Llama-3.1-8B) and download
- Upgrade/install tooling for scaling
- Trial 4-bit NF4 load of 7B/8B + memory/speed check
- Enable memory savers and re-test
- Baseline eval of the larger model
- SFT warm-up on prior Month-2 dataset
- Quick DPO pass to restore alignment
- Optional KTO pass (if binary labels available)
- Minimal GRPO attempt for reasoning
- Throughput/latency measurement and serving smoke test
- Compare large vs small model cost/quality
- Decision: keep large adapters or distill later
- Archive artifacts and update registry

If you want, I can turn these into ready-to-run scripts and a small folder layout for Month 9.

Confidence: 96%

---

Sources
1. [TRL — Hugging Face Docs](https://huggingface.co/docs/trl/en/index)
2. [PEFT — Hugging Face Docs](https://huggingface.co/docs/peft/en/index)
3. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
4. [Unsloth Documentation](https://docs.unsloth.ai/)
5. [Qwen2.5 announcement](https://qwenlm.github.io/blog/qwen2.5/)
6. [Llama 3.1 overview + tuning guide](https://huggingface.co/blog/llama31)
7. [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
8. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
9. [vLLM quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)
10. [Text Generation Inference (TGI)](https://huggingface.co/docs/text-generation-inference/index)

---

### Smol Course crosswalk (relevant modules)
- Parameter‑Efficient FT — adapter management while scaling to 7B/8B (refs: 2‑HF)
- Vision‑Language Models — optional track if moving to multi‑modal at larger scale
- Evaluation — baseline vs scaled model comparisons (refs: 8‑HF, 7‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L5 GPUs — constraints/trade‑offs at larger scales
- L6 Kernels/Triton — throughput tuning; FlashAttention2/SDPA awareness
- L7/L8 Parallelism — mental models for scaling within VRAM limits
- L9/L11 Scaling laws — plan capacity exploration and regressions

