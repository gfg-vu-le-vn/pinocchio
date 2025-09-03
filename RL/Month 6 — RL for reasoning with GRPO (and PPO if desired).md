### Month 6 — RL for reasoning with GRPO (and PPO if desired)

- Move to GRPO for math/step‑by‑step reasoning. TRL and Unsloth both support it [1‑HF](https://huggingface.co/docs/trl/en/index), [4‑Unsloth](https://docs.unsloth.ai/).  
- Start on GSM8K and add chain‑of‑thought (CoT) targets where appropriate. With Unsloth, GRPO on 8B models can fit near 15 GB VRAM with careful configs [12‑GitHub](https://github.com/unslothai/unsloth/releases).

#### Why this month
- RL can boost multi‑step reasoning and format adherence beyond PO.
- GRPO offers PPO‑like benefits with strong math/logic outcomes.

#### What you’ll learn
- Implement rewards (exact answer, structure bonus, penalties).
- Configure policy/ref models, KL control, rollout generation.
- Use curriculum within RL (short to long problems).
- Track reward curves, stability, and real metric lifts.

Pseudocode (conceptual GRPO loop):
```python
# python (conceptual)
from trl import GRPOTrainer, GRPOConfig
# supply: policy (LoRA QLoRA), ref model, reward_fn (e.g., correctness/judge scoring)
cfg = GRPOConfig(learning_rate=1e-6, kl_coeff=0.03, per_device_train_batch_size=1, gradient_accumulation_steps=32)
trainer = GRPOTrainer(model=policy, ref_model=ref_model, reward_fn=reward_fn, args=cfg, tokenizer=tok, dataset=gsm8k_train)
trainer.train()
```

#### Checklist
- [ ] Prepare GSM8K/CoT datasets; implement reward_fn (exact-match + structure/format bonuses)
- [ ] Set policy (SFT+DPO/KTO) and ref models with LoRA on QLoRA; verify VRAM fit
- [ ] Configure GRPO hyperparams (KL≈0.03, lr≈1e-6, rollout/batch sizes, grad_accum)
- [ ] Optimize rollouts/generation (e.g., batched generation or lightweight serving) to speed training
- [ ] Train with curriculum from shorter to longer problems; watch rewards/KL stability
- [ ] Evaluate reasoning (success rates, CoT quality); update regression set with tricky items
- [ ] Log and archive checkpoints, rewards, and training curves

#### Resources
- Hands‑on tutorials
  - [TRL GRPOTrainer docs](https://huggingface.co/docs/trl/en/grpo_trainer)
  - [HF Cookbook: Post‑training with GRPO in TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl)
  - [Unsloth reasoning GRPO/PPO notebooks](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo)
  - [Oumi: Run GRPO with TRL or VERL](https://oumi.ai/blog/posts/grpo-trl-verl)
- Papers
  - [DeepSeekMath (introduces GRPO)](https://arxiv.org/abs/2402.03300)
  - [GRPO tutorial/mini‑R1 write‑ups](https://www.philschmid.de/mini-deepseek-r1)
  - [RLAIF vs RLHF (context for rewards)](https://arxiv.org/abs/2309.00267)
  - [Open problems & limits of RLHF (reward design pitfalls)](https://arxiv.org/pdf/2307.15217)
- Videos
  - [GRPO crash course (code + math)](https://www.youtube.com/watch?v=8bIeSJ1WnC0)
  - [GRPO formula + code walk‑through](https://www.youtube.com/watch?v=Yi1UCrAsf4o)
  - [Unsloth GRPO notebooks (walkthroughs)](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo)
  - [General RLHF with PPO/GRPO comparisons](https://www.youtube.com/results?search_query=GRPO+TRL)

# Month 6 — RL for reasoning with GRPO (single 16 GB GPU)

Goal: Use GRPO to improve multi‑step reasoning (e.g., GSM8K) on top of your best Month‑5 policy, with reproducible rollouts, stable training (KL‑regularized), a clear reward function, and measurable lifts on your evaluation suite. Prefer TRL’s GRPOTrainer; use Unsloth if you need extra VRAM/time savings [1-TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [2-HF Cookbook GRPO](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl), [3-Unsloth GRPO](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo), [4-DeepSeekMath](https://arxiv.org/abs/2402.03300), [5-TRL×Unsloth](https://huggingface.co/docs/trl/en/unsloth_integration).

> Keep your Month‑1/3 discipline: fixed seeds and decoding; save raw generations, rewards, and configs so runs are comparable across months [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Success criteria (end of Month 6)
- A working GRPO training loop with a clear reward_fn: exact‑match answer + structure bonus + invalid/format penalties; monitored reward, KL, and losses [1-TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [2-HF Cookbook GRPO](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl).
- Stable pilot and full runs on GSM8K (or equivalent) without OOM on a 16 GB GPU using QLoRA+LoRA; documented hyperparameters and VRAM usage [3-Unsloth GRPO](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo), [5-TRL×Unsloth](https://huggingface.co/docs/trl/en/unsloth_integration).
- Lift on your suite (GSM8K/BBH/MMLU slices + regression set) vs Month‑5 policy, with unchanged decoding/seed policies and archived artifacts [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Live Month 6 TODOs
- Prepare reasoning datasets (GSM8K focus) with gold answers and optional CoT
- Implement reward_fn v1 (exact match + structure bonus + invalid penalty)
- Build policy/ref loaders with QLoRA+LoRA
- Configure GRPOTrainer and hyperparams
- Dry‑run rollouts (generation only) to validate memory/time
- Pilot GRPO training (short run)
- Tune stability knobs
- Add curriculum (short → long problems)
- Optimize rollouts speed
- Full GRPO training run
- Evaluate baseline vs +GRPO on suite + regression set
- Run ablations (DPO‑only, KTO‑only, GRPO‑only, DPO+KTO+GRPO)
- Update error tracker and regression set
- Archive artifacts & registry
- Write Month 6 summary

I’ve added these as a session todo list so we can track progress.

---

## Prerequisites
- A Month‑5 “best policy” checkpoint (SFT→DPO/KTO) and its tokenizer.
- Your Month‑3 regression set and small evaluation suite.
- Environment from Month‑1 with TRL/PEFT/BitsAndBytes; optionally Unsloth [2-HF Cookbook GRPO](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl), [3-Unsloth GRPO](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo).

---

## Week 1 — Data prep + reward function

Objectives
- Prepare GSM8K‑style data with gold final answers (+ optional CoT).
- Implement `reward_fn`: exact answer match (+1), structure bonus (+0.1), invalid/empty penalty (−0.2). Make all weights configurable.

Data schema
- Fields: `prompt`, `gold_answer`, optional `cot_hint`/`rationale`.
- You’ll parse the model’s output to extract a final numeric/string answer and compare to `gold_answer`.

Answer extraction + reward function
```python
# python
import re
from typing import List, Dict

def normalize_ans(s: str) -> str:
    s = s.strip().lower()
    s = s.replace(",", "")
    s = re.sub(r"\s+", " ", s)
    return s

def extract_final_answer(text: str) -> str | None:
    # Heuristics for GSM8K/CoT styles
    # 1) Look for '#### <ans>' (common in GSM8K)
    m = re.search(r"####\s*([^\n]+)", text)
    if m: return m.group(1).strip()
    # 2) Look for 'final answer' / 'answer:'
    m = re.search(r"(final answer|answer)\s*[:\-]\s*([^\n]+)", text, flags=re.I)
    if m: return m.group(2).strip()
    # 3) Fallback: last number in text
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if nums: return nums[-1]
    return None

def exact_match(pred: str | None, gold: str) -> bool:
    if pred is None: return False
    p, g = normalize_ans(pred), normalize_ans(gold)
    # Simple exact; extend if you need fraction → decimal, etc.
    return p == g

def structure_bonus(text: str) -> float:
    bonus = 0.0
    if re.search(r"(final answer|answer)\s*[:\-]", text, flags=re.I):
        bonus += 0.1
    if re.search(r"(step|reason|therefore|thus)", text, flags=re.I):
        bonus += 0.05  # optional: small bonus for structured reasoning tokens
    return bonus

def invalid_penalty(text: str) -> float:
    # Penalize empty/malformed outputs
    if text is None or len(text.strip()) == 0:
        return -0.2
    return 0.0

# TRL GRPO passes prompts/completions to reward function; verify your TRL version’s signature [1-TRL GRPO]
def reward_fn(prompts: List[str], completions: List[str], metas: List[Dict] | None = None) -> List[float]:
    rewards = []
    for i, out in enumerate(completions):
        gold = metas[i]["gold_answer"] if metas and "gold_answer" in metas[i] else ""
        r = 0.0
        if exact_match(extract_final_answer(out), gold):
            r += 1.0
        r += structure_bonus(out)
        r += invalid_penalty(out)
        rewards.append(r)
    return rewards
```

Tips
- Keep rewards small and bounded; add a KL penalty via the trainer to avoid drift [1-TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer).
- If answers are not strictly numeric, augment `exact_match` with task‑specific normalization.

Deliverables
- `reward_fn.py` with tests on 20 sampled outputs.
- A cleaned GSM8K split with `gold_answer` and optional `cot_hint`.

---

## Week 2 — Policy/ref setup, rollouts dry‑run, pilot GRPO

Objectives
- Load policy and reference models (policy: Month‑5 best; ref: frozen SFT/DPO).
- Confirm 4‑bit NF4 load with LoRA fits VRAM; run a dry‑run generation batch.
- Execute a short pilot (e.g., 500–2k steps) to validate stability and reward shaping.

Policy/ref + GRPO skeleton
```python
# python
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import GRPOTrainer, GRPOConfig  # verify names in your TRL version [1-TRL GRPO]
from reward_fn import reward_fn

seed = 123
torch.manual_seed(seed)

model_id_policy = "your-org/your-month5-policy"   # PEFT adapter on top of a base model
model_id_ref    = "your-org/your-month4-sft"      # frozen reference

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
)

tok = AutoTokenizer.from_pretrained(model_id_policy, use_fast=True)
tok.pad_token = tok.eos_token

policy = AutoModelForCausalLM.from_pretrained(
    model_id_policy, quantization_config=bnb, device_map="auto", trust_remote_code=True
)
ref = AutoModelForCausalLM.from_pretrained(
    model_id_ref, quantization_config=bnb, device_map="auto", trust_remote_code=True
)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"]
)

# Load GSM8K-style dataset. Provide gold answers in 'gold_answer' for reward_fn metas.
ds = load_dataset("json", data_files={"train": "data/gsm8k_train.jsonl", "val":"data/gsm8k_val.jsonl"})

def map_to_fields(ex):
    # Ensure these keys exist in your data
    return {
        "prompt": ex["prompt"],
        "gold_answer": ex["gold_answer"]
    }

train = ds["train"].map(map_to_fields)
val   = ds["val"].map(map_to_fields)

cfg = GRPOConfig(
    output_dir="grpo_reasoning_pilot",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    learning_rate=1e-6,
    kl_coeff=0.03,
    max_new_tokens=384,                # adjust with Week 3 curriculum
    logging_steps=20,
    save_steps=200,
    bf16=torch.cuda.is_bf16_supported(),
    report_to="none",
    seed=seed
)

# Note: Some TRL versions pass 'reward_funcs' or expect a specific signature; check the docs and adapt [1-TRL GRPO], [2-HF Cookbook GRPO]
trainer = GRPOTrainer(
    model=policy,
    ref_model=ref,
    tokenizer=tok,
    args=cfg,
    train_dataset=train,
    eval_dataset=val,
    peft_config=lora,
    reward_fn=reward_fn
)

# Dry-run: generation only (if supported) or very short train
trainer.train(max_steps=500)
trainer.save_model()
```

Dry‑run checks
- Verify VRAM headroom, throughput (tokens/sec), and output adherence to your answer format.
- If OOM: reduce `max_new_tokens`, enable gradient checkpointing, or switch to Unsloth [3-Unsloth GRPO](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo), [5-TRL×Unsloth](https://huggingface.co/docs/trl/en/unsloth_integration).

Deliverables
- Pilot logs (reward, KL, losses), 20 qualitative generations, and a short stability note.

---

## Week 3 — Curriculum + rollout speedups

Objectives
- Introduce a curriculum: start with short problems, then increase length/complexity.
- Optimize rollout generation for speed/VRAM.

Curriculum bucketing
```python
# python
import numpy as np
from datasets import DatasetDict

def add_len(ex):
    ex["prompt_len"] = len(ex["prompt"].split())
    return ex

train = train.map(add_len)
buckets = {
    "short": train.filter(lambda ex: ex["prompt_len"] <= 60),
    "mid":   train.filter(lambda ex: 60 < ex["prompt_len"] <= 120),
    "long":  train.filter(lambda ex: ex["prompt_len"] > 120)
}

schedule = [("short", 0.4), ("mid", 0.4), ("long", 0.2)]
# You can iterate over buckets, increasing max_new_tokens as you progress.
```

Speed/VRAM tips
- Batched generation, gradient checkpointing, Flash/SDPA attention if your stack supports it.
- Unsloth often provides large speed/VRAM wins with TRL GRPO integration; follow their setup notes [3-Unsloth GRPO](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo), [5-TRL×Unsloth](https://huggingface.co/docs/trl/en/unsloth_integration).
- If you serve rollouts through a lightweight generation server, vLLM can help; measure end‑to‑end budget vs complexity [8-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html).

Stability knobs (adjust only if needed)
- Lower LR; increase grad_accum.
- Adjust `kl_coeff` upward if the policy drifts from ref.
- Cap `max_new_tokens` and expand later with curriculum.

Deliverables
- Curriculum schedule, revised cfg, and a brief throughput/VRAM profile.

---

## Week 4 — Full GRPO run, evaluation, ablations, handoff

Objectives
- Run full GRPO to your budget; checkpoint and archive artifacts.
- Evaluate: baseline vs +GRPO; then ablations vs DPO, KTO, and combined.

Evaluation (same decoding + seeds)
```bash
# bash
# Baseline (pre-GRPO)
lm-eval --model hf \
  --model_args pretrained=your-org/month5-policy,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --batch_size 1 --limit 100 \
  --output_path evals/m6_baseline.json

# GRPO checkpoint
lm-eval --model hf \
  --model_args pretrained=grpo_reasoning_full,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --batch_size 1 --limit 100 \
  --output_path evals/m6_grpo.json
```
Repeat for DPO‑only, KTO‑only, and DPO+KTO+GRPO variants (equalize budgets where possible) [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

Deliverables
- Best GRPO adapter (and optional merged model), eval JSONs, short ablation table, updated error tracker, and Month‑6 summary.

---

## Hyperparameter guidance (single 16 GB GPU)
- QLoRA (NF4 + double quant) + LoRA r≈16, alpha≈32, dropout≈0.05; per‑device batch=1, grad_accum≥64; BF16 if supported [2-HF Cookbook GRPO](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl), [3-Unsloth GRPO](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo).
- GRPO knobs: lr≈1e‑6, kl_coeff≈0.03, max_new_tokens 256–512 with curriculum, logging every 20–50 steps [1-TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer).
- Decoding for training rollouts: keep deterministic or minimally stochastic; for evaluation, fix seeds and decoding to your Month‑1 policy.

---

## Common pitfalls and fixes
- Reward hacking (spurious patterns): randomize prompt phrasings; add structure checks; monitor KL and qualitative samples [1-TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer).
- Collapse/verbosity drift: lower LR, increase KL, shorten sequences, or add brevity constraints in reward.
- OOM: reduce `max_new_tokens`, increase grad_accum, enable checkpointing; switch to Unsloth integration [3-Unsloth GRPO](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo).
- Fragile parsing: improve `extract_final_answer` heuristics; log ambiguities and fail open (reward=0) instead of mis‑rewarding.

---

## Handoff checklist
- [ ] `reward_fn.py` with tests and config knobs documented
- [ ] GRPO config + curriculum schedule + pilot and full run logs
- [ ] Best GRPO checkpoint (adapters), optional merged weights
- [ ] Eval JSONs and a short ablation table (baseline vs GRPO; DPO/KTO combos)
- [ ] Updated error tracker and regression prompts
- [ ] Archived artifacts: adapters, configs, seeds, pip freeze, nvidia‑smi, training curves

If you share your current policy checkpoint, GSM8K file paths, and TRL version, I can tailor the GRPOTrainer script and reward function signatures exactly to your setup.

Confidence: 96%

---

Sources
1. [TRL GRPOTrainer docs](https://huggingface.co/docs/trl/en/grpo_trainer)  
2. [HF Cookbook: Post‑training with GRPO in TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl)  
3. [Unsloth reasoning GRPO/PPO docs](https://docs.unsloth.ai/basics/reasoning-grpo-rl-ppo)  
4. [DeepSeekMath: Introducing GRPO](https://arxiv.org/abs/2402.03300)  
5. [TRL × Unsloth integration](https://huggingface.co/docs/trl/en/unsloth_integration)  
6. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)  
7. [EleutherAI lm‑evaluation‑harness](https://github.com/EleutherAI/lm-evaluation-harness)  
8. [vLLM quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)

---

### Smol Course crosswalk (relevant modules)
- Preference Alignment — context for RL vs PO; GRPO builds after DPO/KTO
- Evaluation — fixed decoding and suite comparisons (refs: 6‑HF, 7‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L16/L17 Alignment – RL — stability, reward shaping, KL control for GRPO/PPO

