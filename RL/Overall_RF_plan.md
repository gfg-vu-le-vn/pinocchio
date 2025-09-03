## 12‑month roadmap to train a small reasoning model on 1×16 GB GPU

Below is a pragmatic, compute‑aware plan that gets you from zero to a solid, reproducible RL/PO (preference optimization) pipeline for reasoning on a single 16 GB GPU. It mixes theory, hands‑on, and evaluation, using parameter‑efficient fine‑tuning (LoRA/QLoRA), modern RL/PO trainers, and lightweight open models.

### Timeline‑first summary (1 page)

| Month | Theme | Key outputs |
|---|---|---|
| 1 | Foundations, environment, baseline | Clean GPU env; base model loaded in 4‑bit; baseline eval + registry |
| 2 | Data + SFT (QLoRA/LoRA) | Instruction dataset; SFT adapters; delta vs baseline |
| 3 | Eval discipline | Reproducible eval scripts; 200‑prompt regression set; error taxonomy |
| 4 | Preference optimization (DPO) | DPO adapters; policy vs ref comparisons; win/loss analysis |
| 5 | Binary feedback (KTO) | KTO adapters; ablation (DPO vs KTO vs combo) |
| 6 | RL for reasoning (GRPO) | Reward fn; GRPO runs; reasoning gains; stability logs |
| 7 | RLAIF bootstrapping | AI‑judged prefs/binary labels; filtered datasets; improved checkpoints |
| 8 | Curriculum + multi‑turn | Curriculum and templates; multi‑turn evaluation |
| 9 | Scale within 16 GB | 7B/8B trials with Unsloth/QLoRA; memory profiles; go/no‑go |
| 10 | Robust eval + safety | Seed‑swept ablations; broader benchmarks; basic refusals |
| 11 | Distillation + packaging | Student (1.5–3B) distilled; quantized artifacts; serving |
| 12 | Final pass + report | Frozen suite; final numbers; report; open‑sourced adapters/scripts |

#### Milestones by month (at‑a‑glance)

- **Month 1 — Objectives**: install stack; load 1.5–3.8B in 4‑bit; run baseline eval. — **Deliverables**: env spec, baseline metrics, experiment registry. — **Exit**: no OOM; baseline saved with fixed seeds.
- **Month 2 — Objectives**: curate 10k–50k instructions; run SFT with QLoRA/LoRA. — **Deliverables**: adapters + tokenizer, VRAM/throughput profile. — **Exit**: measurable gains vs Month 1.
- **Month 3 — Objectives**: automate eval; create 200‑prompt regression; tag failures. — **Deliverables**: eval scripts, dashboards. — **Exit**: reproducible, seed‑fixed pipeline.
- **Month 4 — Objectives**: DPO on top of SFT; tune beta/LR/length. — **Deliverables**: DPO adapters; base vs SFT vs SFT+DPO comparisons. — **Exit**: clear win/loss analysis.
- **Month 5 — Objectives**: KTO with binary labels; compare to DPO. — **Deliverables**: KTO adapters; ablations. — **Exit**: decision rules for when to use KTO.
- **Month 6 — Objectives**: GRPO for reasoning on GSM8K; define rewards and KL. — **Deliverables**: reward function, GRPO runs, stability plots. — **Exit**: reasoning lift without collapse.
- **Month 7 — Objectives**: RLAIF to scale labels; strict filtering. — **Deliverables**: versioned datasets; improved checkpoints. — **Exit**: gains on held‑out + adversarial prompts.
- **Month 8 — Objectives**: curriculum + multi‑turn structure. — **Deliverables**: templates, reward shaping, multi‑turn eval. — **Exit**: coherent plan→steps→answer traces.
- **Month 9 — Objectives**: attempt 7B/8B with Unsloth; tight configs. — **Deliverables**: memory/time profiles; quick SFT/DPO stabilization. — **Exit**: keep large or plan distill.
- **Month 10 — Objectives**: broaden eval; add safety. — **Deliverables**: seed‑swept ablations; basic refusal tuning. — **Exit**: one‑command eval for final pass.
- **Month 11 — Objectives**: distill to 1.5–3B; package. — **Deliverables**: student adapters, GGUF/quant, serving. — **Exit**: latency/throughput targets met.
- **Month 12 — Objectives**: freeze + report + publish. — **Deliverables**: final metrics/plots, report, released adapters. — **Exit**: documented, reproducible release.

Use the detailed sections below for step‑by‑step instructions and resource links.

### Core toolchain you’ll use

- Training and RL/PO: Hugging Face TRL (SFT, DPO, GRPO, etc.) [1‑HF](https://huggingface.co/docs/trl/en/index)  
- Parameter‑efficient adapters (LoRA/IA3/etc.): Hugging Face PEFT [2‑HF](https://huggingface.co/docs/peft/en/index)  
- 4‑bit fine‑tuning with QLoRA: QLoRA paper [3‑arXiv](https://arxiv.org/abs/2305.14314)  
- Speed/memory optimizations: Unsloth (fast fine‑tuning + RL) [4‑Unsloth](https://docs.unsloth.ai/)  
- No‑code/low‑code option: LLaMA‑Factory (SFT, PPO/DPO/ORPO, QLoRA, web UI) [5‑GitHub](https://github.com/hiyouga/LLaMA-Factory)

### Evaluation you’ll use

- LightEval (Hugging Face evaluation toolkit; powers Open LLM Leaderboard) [6‑HF](https://huggingface.co/docs/lighteval/en/index)  
- EleutherAI lm‑evaluation‑harness (broad task support, reproducible CLI) [7‑GitHub](https://github.com/EleutherAI/lm-evaluation-harness)

### Small, reasoning‑leaning models that fit your GPU

- Qwen2.5 0.5B/1.5B/3B/7B (dense LLMs; 7B feasible with QLoRA) [8‑Qwen](https://qwenlm.github.io/blog/qwen2.5/), [9‑HF](https://huggingface.co/Qwen/Qwen2.5-7B)  
- Phi‑3 Mini (3.8B) for small, reasoning‑dense use cases [10‑HF](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct)  
- Llama 3.1 8B (great target for QLoRA/LoRA on 16 GB with careful settings) [11‑HF](https://huggingface.co/blog/llama31)  
- Note: Unsloth provides aggressive VRAM savings and supports GRPO; they demonstrate GRPO on Llama‑3.1‑8B with ~15 GB VRAM settings [4‑Unsloth](https://docs.unsloth.ai/), [12‑GitHub](https://github.com/unslothai/unsloth/releases)

### Methods you’ll practice

- DPO (Direct Preference Optimization): RL‑free, stable preference learning [13‑arXiv](https://arxiv.org/abs/2305.18290)  
- KTO (Kahneman‑Tversky Optimization): alignment with binary “good/bad” signal [14‑arXiv](https://arxiv.org/abs/2402.01306)  
- GRPO (Group Relative Policy Optimization): RL scheme used for reasoning tasks; supported in TRL and Unsloth [1‑HF](https://huggingface.co/docs/trl/en/index), [4‑Unsloth](https://docs.unsloth.ai/)

---

## Month‑by‑month plan

### Month 1 — Foundations, environment, baseline
- Read: TRL quickstart and reducing‑memory guides [1‑HF](https://huggingface.co/docs/trl/en/index). Skim QLoRA paper intro [3‑arXiv](https://arxiv.org/abs/2305.14314) and PEFT quicktour [2‑HF](https://huggingface.co/docs/peft/en/index).  
- Install stack: `pytorch`, `transformers`, `datasets`, `trl`, `peft`, `bitsandbytes`, `accelerate`, `unsloth`.  
- Pick a baseline instruct model you can fit comfortably:
  - Qwen2.5‑1.5B/3B‑Instruct [8‑Qwen](https://qwenlm.github.io/blog/qwen2.5/) or Phi‑3‑Mini‑Instruct [10‑HF](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct).  
- Run a quick inference sanity check and save a reference evaluation with LightEval or lm‑eval‑harness on GSM8K subset/BBH‑lite.

#### Why this month
- Establish a clean, reproducible GPU environment to avoid “it works on my machine” issues later.
- Lock in a small, reasoning‑leaning base model that fits 16 GB with 4‑bit loading.
- Capture a baseline so improvements from fine‑tuning are measurable.

#### What you’ll learn
- Install CUDA‑matched PyTorch, core HF tools, and 4‑bit (QLoRA) loading.
- Load/run a 1.5–3.8B instruct model in 4‑bit without OOM.
- Run LightEval/lm‑eval‑harness with fixed seeds and decoding.
- Log configs, metrics, and artifacts for reproducibility.

#### Checklist
- [ ] Choose base model (Qwen2.5-1.5B/3B or Phi-3 Mini) based on 16 GB VRAM headroom
- [ ] Create env (Python 3.10+, CUDA-matched PyTorch); set up conda/venv and pin versions
- [ ] Install core stack: transformers, datasets, trl, peft, bitsandbytes (CUDA), accelerate, unsloth, lighteval, lm-eval
- [ ] Verify GPU + 4-bit: load model with BitsAndBytes NF4, check bfloat16, log VRAM usage
- [ ] Run inference sanity check on 5 prompts with fixed decoding (temp/top_p/max_tokens)
- [ ] Run baseline eval (GSM8K/BBH/MMLU slices) with fixed seeds; save raw outputs
- [ ] Start experiment registry (YAML/CSV) with configs, package versions, and baseline metrics

#### Resources
- Hands‑on tutorials
  - [PyTorch install and CUDA selector (official)](https://pytorch.org/get-started/locally/)
  - [LightEval quickstart](https://huggingface.co/docs/lighteval/en/quickstart)
  - [lm‑evaluation‑harness quick tour + usage](https://github.com/EleutherAI/lm-evaluation-harness)
  - [vLLM quickstart (offline/serving)](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)
- Papers
  - [Large Language Models: A Survey (2025)](https://arxiv.org/abs/2402.06196)
  - [Training Verifiers to Solve Math Word Problems (GSM8K)](https://arxiv.org/abs/2110.14168)
  - [Judging LLM‑as‑a‑Judge with MT‑Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
  - [A Comprehensive Overview of LLMs (2023)](https://arxiv.org/abs/2307.06435)
- Videos
  - [Install Hugging Face LightEval locally](https://www.youtube.com/watch?v=9SCQ0qnricM)
  - [Intro to LLM Evaluation w/ OpenAI Evals (walk‑through)](https://www.youtube.com/watch?v=pgyhq-WagIg)
  - [How to set up LLM evaluations (AWS Bedrock example)](https://www.youtube.com/watch?v=qgn4YX2SXk0)
  - [What is vLLM (IBM)](https://www.youtube.com/watch?v=McLdlg5Gc9s)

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
### Month 7 — Data bootstrapping with AI feedback (RLAIF)
- Use your improved policy (or a stronger open model) as a judge to create:
  - Pairwise prefs for DPO
  - Binary labels for KTO
  - Reward signals for GRPO (e.g., exact answer match + structure bonus)  
- Keep a strict filtering/quality threshold to avoid compounding noise.

#### Why this month
- Scales data creation using LLM judges when human labels are scarce.
- Enables rapid preference/binary datasets for DPO/KTO/GRPO.

#### What you’ll learn
- Choose judge models and scoring rubrics with thresholds.
- Generate and filter pairwise/binary labels at scale.
- Version datasets with cards (provenance, license, schema).
- Re‑train and evaluate to validate RLAIF gains.

#### Checklist
- [ ] Pick judge model and scoring rubric (correctness, clarity, safety) and thresholds
- [ ] Generate candidate responses; derive pairwise and binary labels; dedupe and filter outliers/noise
- [ ] Version datasets with cards (schema, license, provenance); snapshot to Hub/storage
- [ ] Retrain DPO/KTO on augmented data; compare to previous best checkpoints
- [ ] Optionally train a reward model to accelerate RL loops
- [ ] Evaluate on held-out & adversarial prompts to check overfitting
- [ ] Document generation parameters and quality gates for reproducibility

#### Resources
- Hands‑on tutorials
  - [RLAIF vs RLHF (paper + methodology, with code pointers)](https://arxiv.org/abs/2309.00267)
  - [OpenReview RLAIF (ICLR 2024)](https://openreview.net/forum?id=AAxIs3D2ZZ)
  - [AlpacaFarm (simulated preference data framework) paper](https://arxiv.org/abs/2305.14387) — [repo](https://github.com/tatsu-lab/alpaca_eval)
  - [LLM‑as‑a‑judge practical guide](https://www.evidentlyai.com/llm-guide/llm-as-a-judge)
- Papers
  - [Constitutional AI (RLAIF progenitor)](https://arxiv.org/abs/2212.08073)
  - [RLAIF vs RLHF (scaling AI feedback)](https://arxiv.org/abs/2309.00267)
  - [Critical Evaluation of AI Feedback pipelines](https://arxiv.org/abs/2402.12366)
  - [LLM‑as‑a‑Meta‑Judge (self‑improving judging)](https://arxiv.org/abs/2407.19594)
- Videos
  - [Intro to LLM evaluation (judge setups)](https://www.youtube.com/watch?v=pgyhq-WagIg)
  - [How to set up LLM evaluations (Bedrock example)](https://www.youtube.com/watch?v=qgn4YX2SXk0)
  - [General LLM‑as‑a‑judge explainer (recent talks)](https://www.youtube.com/results?search_query=LLM+as+a+judge)
  - [Evaluation deep dive (LightEval install)](https://www.youtube.com/watch?v=9SCQ0qnricM)

### Month 8 — Curriculum + multi‑turn reasoning
- Introduce curriculum: start with short problems, ramp sequence length and complexity.  
- Add multi‑turn tasks that require plan‑step‑answer format. Penalize incoherent or off‑plan steps in reward shaping.

#### Why this month
- Curriculum improves stability; multi‑turn is essential for real tasks.
- Structured formats (plan → steps → answer) increase reliability.

#### What you’ll learn
- Build difficulty/length curricula and multi‑turn datasets.
- Enforce templates and stepwise structure via prompts or light SFT.
- Add reward shaping for coherence and on‑plan behavior.
- Evaluate multi‑turn memory and dialogue consistency.

#### Checklist
- [ ] Build curriculum by difficulty and context length; include multi-turn tasks
- [ ] Enforce plan→steps→answer formats via prompts or light SFT
- [ ] Add reward shaping that penalizes incoherence/off-plan steps (for GRPO)
- [ ] Gradually extend max_seq_length; monitor VRAM/time; tune batch vs length
- [ ] Add tasks with scratchpad/tool-use if infra allows; define stop tokens/templates
- [ ] Evaluate multi-turn coherence and memory retention; collect failure exemplars
- [ ] Update decoding defaults/templates for multi-turn usage

#### Resources
- Hands‑on tutorials
  - [TRL customizing training (curriculum hooks, callbacks)](https://huggingface.co/docs/trl/en/customization)
  - [TRL dataset formats (structure multi‑turn/chat data)](https://huggingface.co/docs/trl/en/dataset_formats)
  - [MT‑Bench‑101 (dialogue benchmark design ideas)](https://arxiv.org/abs/2402.14762)
  - [HF Transformers conversation/chat templates](https://huggingface.co/docs/transformers/en/main_classes/text_generation)
- Papers
  - [MT‑Bench (multi‑turn chat eval)](https://arxiv.org/abs/2306.05685)
  - [MT‑Bench‑101 (fine‑grained multi‑turn)](https://arxiv.org/abs/2402.14762)
  - [GSM‑Symbolic (limits of “reasoning” on math)](https://arxiv.org/abs/2410.05229)
  - [Achieving >97% on GSM8K (prompting to deepen understanding)](https://arxiv.org/abs/2404.14963)
- Videos
  - [Multi‑turn evaluation setup (general eval video)](https://www.youtube.com/watch?v=pgyhq-WagIg)
  - [LightEval install & usage](https://www.youtube.com/watch?v=9SCQ0qnricM)
  - [GRPO crash course (reasoning curriculum ideas)](https://www.youtube.com/watch?v=8bIeSJ1WnC0)
  - [DPO math/logic orientation (for curriculum stepping)](https://www.youtube.com/watch?v=hvGa5Mba4c8)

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

### Month 11 — Distillation and packaging
- If you used 7B/8B for RL, distill back to 1.5–3B with DPO/KTO (teacher‑student pairs) for faster inference.  
- Export:  
  - Merge LoRA (optional) and quantize for CPU/mobile (GGUF, llama.cpp; or keep adapters)  
  - Serve with vLLM/TGI for latency‑sensitive use (TRL, Unsloth, and LLaMA‑Factory provide integrations) [1‑HF](https://huggingface.co/docs/trl/en/index), [5‑GitHub](https://github.com/hiyouga/LLaMA-Factory)

#### Why this month
- Distill from 7B/8B to a fast 1.5–3B model for practical serving.
- Packaging/quantization enables CPU/mobile and low‑latency inference.

#### What you’ll learn
- Teacher‑student setups (pairs, hints, rationales as needed).
- Merge or keep LoRA adapters; quantize (e.g., GGUF) and test.
- Serve with vLLM/TGI; measure latency/throughput/memory.
- Write model cards, licenses, and deployment docs.

#### Checklist
- [ ] Select teacher (best 7B/8B) and student (1.5–3B); choose distillation format (pairs/hints)
- [ ] Prepare distillation dataset/pipeline (DPO/KTO for alignment aspects)
- [ ] Train student; tune for speed/quality trade-off; compare to teacher
- [ ] Export adapters; optionally merge LoRA; quantize (GGUF) and test on CPU/mobile
- [ ] Set up serving (vLLM/TGI); measure latency/throughput/memory
- [ ] Write deployment docs, model cards, licenses, and safety notes
- [ ] Pre-release eval/stability checks; tag release candidates

#### Resources
- Hands‑on tutorials
  - [Quantize any LLM to GGUF with llama.cpp (video)](https://www.youtube.com/watch?v=wxQgGK5K0rE)
  - [GGUF quantization on Mac (llama.cpp)](https://www.youtube.com/watch?v=j7ahltwlFH0)
  - [llama‑cpp‑python (server + chat formats)](https://llama-cpp-python.readthedocs.io/)
  - [vLLM quickstart (serving student model)](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)
- Papers
  - [MiniLLM: Knowledge Distillation of LLMs](https://arxiv.org/abs/2306.08543)
  - [A Survey on Knowledge Distillation of LLMs](https://arxiv.org/abs/2402.13116)
  - [Distilling Step‑by‑Step (rationale distillation)](https://aclanthology.org/2023.findings-acl.507.pdf)
  - [OpenWebMath (math data for training/refresh)](https://arxiv.org/abs/2310.06786)
- Videos
  - [Quantize to GGUF (llama.cpp)](https://www.youtube.com/watch?v=wxQgGK5K0rE)
  - [GGUF quantization on Mac](https://www.youtube.com/watch?v=j7ahltwlFH0)
  - [Serve Llama 3.1 with vLLM](https://www.youtube.com/watch?v=Ju2FrqIrdx0)
  - [Serve any HF model with vLLM](https://www.youtube.com/watch?v=tLEdDMeCe5U)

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

---

## Practical settings for 16 GB

- Prefer 4‑bit QLoRA (NF4, double quant) + LoRA ranks 8–32; lora_alpha 16–64; lora_dropout 0.05 [3‑arXiv](https://arxiv.org/abs/2305.14314), [2‑HF](https://huggingface.co/docs/peft/en/index)  
- Batch: per_device_train_batch_size=1, gradient_accumulation_steps 32–128 to reach effective batch; mix precision bfloat16.  
- Max sequence: start at 512–1024 for training; increase when stable.  
- Use Unsloth when hitting VRAM/time walls; it’s compatible with TRL trainers and significantly improves speed/VRAM on consumer GPUs [4‑Unsloth](https://docs.unsloth.ai/).  
- If you need a GUI: LLaMA‑Factory supports SFT/PPO/DPO/ORPO with QLoRA and a web UI [5‑GitHub](https://github.com/hiyouga/LLaMA-Factory).

---

## Minimal evaluation commands

- LightEval (transformers backend) [6‑HF](https://huggingface.co/docs/lighteval/en/index):
```bash
# bash
pip install lighteval
lighteval accelerate "pretrained=Qwen/Qwen2.5-1.5B-Instruct" "leaderboard|truthfulqa:mc|0|0"
```

- lm‑eval‑harness (Hugging Face backend) [7‑GitHub](https://github.com/EleutherAI/lm-evaluation-harness):
```bash
# bash
pip install lm-eval
lm-eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,trust_remote_code=True \
  --tasks gsm8k,bbh,hellaswag,mmlu \
  --batch_size 1
```

---

## What you’ll know by the end

- How to instruction‑tune small LLMs efficiently with LoRA/QLoRA [3‑arXiv](https://arxiv.org/abs/2305.14314), [2‑HF](https://huggingface.co/docs/peft/en/index)  
- How to align with DPO and KTO, and when each is preferable [13‑arXiv](https://arxiv.org/abs/2305.18290), [14‑arXiv](https://arxiv.org/abs/2402.01306)  
- How to apply GRPO for reasoning, with workable single‑GPU settings (e.g., via Unsloth or TRL) [1‑HF](https://huggingface.co/docs/trl/en/index), [12‑GitHub](https://github.com/unslothai/unsloth/releases)  
- How to evaluate rigorously and report improvements using standard toolchains [6‑HF](https://huggingface.co/docs/lighteval/en/index), [7‑GitHub](https://github.com/EleutherAI/lm-evaluation-harness)

If you want a single “happy path”: start with Qwen2.5‑1.5B‑Instruct → SFT (QLoRA) → DPO → KTO (if you can collect binary labels cheaply) → GRPO on GSM8K for reasoning → optionally step up to 7B/8B with Unsloth → distill back to 1.5–3B.

---

### Smol Course module → roadmap month crosswalk

| Course module | Roadmap month(s) | Notes/Refs |
|---|---|---|
| Instruction Tuning | Months 1–2 (env sanity checks, SFT setup) | 1‑HF, 2‑HF, 3‑arXiv |
| Preference Alignment (DPO/ORPO) | Month 4; optional alt/ablation for Month 5 | 13‑arXiv |
| Parameter‑Efficient FT (LoRA, Prompt‑Tuning) | Months 2 and 9 (scaling, adapter mgmt) | 2‑HF |
| Evaluation (LightEval) | Months 1, 3 and 10 | 6‑HF, 7‑GitHub |
| Synthetic Datasets (Distilabel pipelines) | Months 2 and 7 (bootstrapping instructions/prefs) |  |
| Vision‑Language Models (SmolVLM) | Optional track in Months 8–9 (if you want multi‑modal) |  |
| Inference (TGI) | Month 11 (deploy/serve) | 5‑GitHub |
| Agents (smolagents) | Month 8 (multi‑turn; plan‑step‑answer tasks) |  |

These modules align directly with the month‑by‑month plan above and can be used as lightweight, Colab‑ready companions for each phase.

---

### Stanford CS336 lecture → month mapping (tie‑ins)

The following lecture mapping highlights which CS336 topics best reinforce each month’s work (lecture titles from the Spring 2025 schedule).

| # | Lecture title | Month(s) | Rationale |
|----|---------------|----------|-----------|
| 1 | Overview, tokenization (Percy) | 1 | Kickoff context; verify tokenizer compatibility and chat templates during environment/baseline setup. |
| 2 | PyTorch, resource accounting (Percy) | 1 | CPU‑first debugging; VRAM/time accounting for baseline and reproducibility. |
| 3 | Architectures, hyperparameters (Tatsu) | 2 | Guides SFT hyperparameters (LR, warmup, seq length) and PEFT settings. |
| 4 | Mixture of experts (Tatsu) | 9 | Optional scaling idea when probing capacity under tight VRAM. |
| 5 | GPUs (Tatsu) | 1, 9 | Foundations for single‑GPU constraints; later trade‑offs at 7B/8B. |
| 6 | Kernels, Triton (Tatsu) | 2, 9 | Profiling awareness during SFT; FlashAttention2/SDPA concepts for Month 9 throughput. |
| 7 | Parallelism (Tatsu) | 9 | Mental model for memory/compute trade‑offs; why Unsloth/SDPA help. |
| 8 | Parallelism (Percy) | 9 | Complements L7 for scaling experiments within 16 GB. |
| 9 | Scaling laws (Tatsu) | 3, 9 | Month 3 trend‑tracking; Month 9 capacity exploration across model sizes. |
| 10 | Inference (Percy) | 8, 11 | Month 8 decoding/templates; Month 11 serving (TGI/vLLM). |
| 11 | Scaling laws (Tatsu) | 3, 9 | Deepen evaluation discipline (Month 3) and scaling analysis (Month 9). |
| 12 | Evaluation (Percy) | 3, 10 | Core to eval harness + error taxonomy; seed‑swept ablations in Month 10. |
| 13 | Data (Percy) | 2, 7 | Month 2 SFT data curation; Month 7 RLAIF bootstrapping with quality gates. |
| 14 | Data (Percy) | 2, 7 | Continuation of data pipeline rigor for SFT and synthetic data versioning. |
| 15 | Alignment – SFT/RLHF (Tatsu) | 4, 6 | Month 4 DPO setup (beta/decoding); Month 6 SFT→RL pipeline design. |
| 16 | Alignment – RL (Tatsu) | 6 | GRPO/PPO stability, reward shaping, KL control for reasoning. |
| 17 | Alignment – RL (Percy) | 6 | Complements L16 with additional RL considerations for math/CoT. |
| 18 | Guest Lecture (Junyang Lin) | 9, 10 | Optional enrichment for scaling/evaluation practices. |
| 19 | Guest Lecture (Mike Lewis) | 9, 10 | Optional enrichment across scaling, alignment, and evaluation. |

Tip: If short on time, prioritize L1–L2 (Month 1), L3 (Month 2), L12 (Month 3), L15 (Month 4), and L16–L17 (Month 6). Use L7–L11 when attempting 7B/8B in Month 9. See the latest schedule and materials at https://stanford-cs336.github.io/spring2025/.

---

### References

1. [HF‑TRL](https://huggingface.co/docs/trl/en/index)  
2. [HF‑PEFT](https://huggingface.co/docs/peft/en/index)  
3. [QLoRA paper](https://arxiv.org/abs/2305.14314)  
4. [Unsloth docs](https://docs.unsloth.ai/)  
5. [LLaMA‑Factory GitHub](https://github.com/hiyouga/LLaMA-Factory)  
6. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)  
7. [lm‑evaluation‑harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)  
8. [Qwen2.5 blog and lineup](https://qwenlm.github.io/blog/qwen2.5/)  
9. [Qwen2.5‑7B model card](https://huggingface.co/Qwen/Qwen2.5-7B)  
10. [Phi‑3 Mini 128k Instruct model card](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct)  
11. [Llama 3.1 (8B/70B/405B) overview + fine‑tuning guide](https://huggingface.co/blog/llama31)  
12. [Unsloth releases (GRPO + low VRAM notes)](https://github.com/unslothai/unsloth/releases)  
13. [DPO paper](https://arxiv.org/abs/2305.18290)  
14. [KTO paper](https://arxiv.org/abs/2402.01306)

Sources
- [1-HF] TRL - Transformer Reinforcement Learning - Hugging Face Docs: https://huggingface.co/docs/trl/en/index
- [2-HF] PEFT - Hugging Face Docs: https://huggingface.co/docs/peft/en/index
- [3-arXiv] QLoRA: Efficient Finetuning of Quantized LLMs: https://arxiv.org/abs/2305.14314
- [4-Unsloth] Unsloth Documentation: https://docs.unsloth.ai/
- [5-GitHub] hiyouga/LLaMA-Factory: https://github.com/hiyouga/LLaMA-Factory
- [6-HF] Lighteval - Hugging Face Docs: https://huggingface.co/docs/lighteval/en/index
- [7-GitHub] EleutherAI/lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness
- [8-Qwen] Qwen2.5 announcement: https://qwenlm.github.io/blog/qwen2.5/
- [9-HF] Qwen/Qwen2.5-7B model card: https://huggingface.co/Qwen/Qwen2.5-7B
- [10-HF] microsoft/Phi-3-mini-128k-instruct model card: https://huggingface.co/microsoft/Phi-3-mini-128k-instruct
- [11-HF] Llama 3.1 blog: https://huggingface.co/blog/llama31
- [12-GitHub] Unsloth releases: https://github.com/unslothai/unsloth/releases
- [13-arXiv] Direct Preference Optimization (DPO): https://arxiv.org/abs/2305.18290
- [14-arXiv] KTO: Model Alignment as Prospect Theoretic Optimization: https://arxiv.org/abs/2402.01306


## Flow overview

1. Foundations (Months 1–3)  
   - Month 1 lays the hardware/software ground-truth and captures a frozen **baseline**.  
   - Month 2 introduces the first parameter-efficient training (SFT with QLoRA/LoRA). The only new variable is *instruction data*; everything else (model, evaluation script) stays constant so you can measure deltas.  
   - Month 3 locks in a **reproducible evaluation harness** and an error-analysis regimen. From here on every model variant is judged the same way, giving a yard-stick for the rest of the year.

   ▶ Relationship: You now have (a) a clean environment, (b) a tuned but still supervised model, and (c) an evaluation loop. All later alignment/RL steps plug into this loop.

2. Alignment without RL (Months 4–5)  
   - Month 4 adds **DPO**, a pair-wise preference method that is cheap, stable and GPU-friendly. The *reference model* used in DPO is the Month 2 SFT checkpoint, so the policy only learns *relative* improvements.  
   - Month 5 experiments with **KTO**, which needs only binary good/bad labels. Because it operates on the same SFT data format, you can A/B it against the DPO model with the Month 3 evaluation scripts.

   ▶ Relationship: Both DPO and KTO reuse the SFT weights, datasets and evaluation pipeline you already built, letting you iterate on alignment techniques before touching RL.

3. RL for reasoning (Month 6)  
   - Month 6 moves to **GRPO** (or PPO) to optimise multi-step reasoning rewards. The starting policy is the best DPO/KTO checkpoint; the **ref** model is kept frozen for KL control.  
   - Rewards target GSM8K-style correctness and structured CoT, directly improving the failure modes catalogued in Month 3.

   ▶ Relationship: RL sits on top of the preference-aligned model, uses the evaluation insights to shape its reward, and feeds new error data back into the same harness.

4. Data amplification & curriculum (Months 7–8)  
   - Month 7 introduces **RLAIF**: you bootstrap more preference/binary data with an LLM judge—a necessity revealed by data hunger in Months 4–6.  
   - Month 8 organises all tasks into a **curriculum** and adds multi-turn formats, addressing the longer-context and dialogue weaknesses surfaced by RL training logs.

   ▶ Relationship: The stronger policy from RL becomes the judge for RLAIF, which in turn supplies fresh data for the next DPO/KTO/GRPO cycles; curriculum staging stabilises those cycles.

5. Scaling experiments (Month 9)  
   - You test 7-8 B models with aggressive memory tricks (Unsloth, flash attention) while keeping the exact same training scripts.  
   - Results determine whether to stay large or later distil down.

   ▶ Relationship: Scaling reuses every tool you have (QLoRA, SFT, DPO, RL) but stresses the memory/throughput assumptions established back in Month 1; it is a controlled what-if experiment, not a new methodology.

6. Reliability & safety (Month 10)  
   - Adds broader benchmarks and seed-swept ablations to catch variance.  
   - Introduces safety red-teaming and simple refusal-tuning—guardrails required before serving.

   ▶ Relationship: This is the first holistic audit—made possible only because the evaluation stack (Month 3) can now ingest more tasks and compare many checkpoints.

7. Production-readiness (Month 11)  
   - **Distillation** compresses any large-model wins back into a 1.5–3 B footprint; **quantisation/serving** packages the artefacts for deployment.  
   - All earlier adapters, reward models and evaluation scripts are versioned and shipped.

   ▶ Relationship: Distillation stands on the shoulders of every prior model: teacher = best RL/aligned checkpoint; student inherits its data, rewards and evaluation criteria.

8. Freeze & report (Month 12)  
   - You rerun the full benchmark suite with locked seeds, plot learning curves collected all year, itemise cost/energy, and open-source the adapters + scripts.  
   - The process document itself becomes the template for the next cycle.

   ▶ Relationship: Month 12 is the validation of the scientific method you set up in Months 1–3—prove gains, document limits, and close the loop.

Key take-away chain

Baseline → SFT (general capability) → Preference optimisation (quality/align) → RL (reasoning depth) → AI-generated labels & curriculum (data scale + stability) → Model size exploration (capacity) → Robust eval & safety (trust) → Distillation + packaging (deployability) → Final freeze (reproducibility).