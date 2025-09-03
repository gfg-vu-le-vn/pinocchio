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


### Month 7 — Data bootstrapping with AI feedback (RLAIF)

I set up a live Month 7 todo tracker with 14 items to guide this phase end-to-end (judge selection → label generation → filtering → retraining → evaluation → archiving).

Live Month 7 todos (created)
- Select judge model stronger than current policy and pin decoding/seed
- Define judge rubric and prompt templates (pairwise + binary) with thresholds
- Assemble a small gold set for calibration and sanity checks
- Generate K responses per prompt from the current policy
- Run judge for pairwise labels (A vs B) with quality gates
- Run judge for binary labels (good/bad) with confidence thresholds
- Quality filtering: dedupe, safety/toxicity, length/repetition heuristics
- Create dataset versions and cards (pairwise + binary) and snapshot
- Retrain DPO on augmented pairwise data (short run)
- Retrain KTO on augmented binary data (short run)
- Evaluate baseline vs DPO-aug vs KTO-aug vs DPO+KTO
- Optional: Train a lightweight reward model for Month 6 RL
- Adversarial/held-out checks (overfitting/judge bias)
- Archive artifacts and update the experiment registry

Goal: Use an LLM judge to generate preference (pairwise) and binary labels (RLAIF) at scale, then retrain with DPO/KTO and validate gains under your fixed evaluation suite and regression set. RLAIF scales labels without requiring extensive human annotation and is widely used in modern post-training pipelines [1-RLAIF vs RLHF](https://arxiv.org/abs/2309.00267), [2-MT-Bench & Arena](https://arxiv.org/abs/2306.05685).

---

## Success criteria (end of Month 7)
- Curated, versioned datasets:
  - Pairwise preferences (chosen/rejected) for DPO, and binary labels for KTO with rubric, thresholds, and provenance documented [3-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats).
- Short DPO and KTO retrains on augmented data complete without instability; quality gates prevent drift/collapse [4-TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer), [5-TRL KTOTrainer](https://huggingface.co/docs/trl/en/kto_trainer).
- Clear eval deltas on GSM8K/BBH/MMLU slices + your 200‑prompt regression set under fixed decoding and seeds [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).
- Dataset cards + month summary archived; optional lightweight reward model prepped for RL next month.

---

## Week 1 — Judge selection, rubric, and calibration

Objectives
- Choose a judge model stronger than your current policy (e.g., Llama 3.1 8B Instruct or Qwen2.5 7B/14B; load in 4‑bit if needed).
- Define a rubric and prompt templates for pairwise and binary judgments; set thresholds and require a margin for confident decisions (skip ambiguous cases) [1-RLAIF vs RLHF](https://arxiv.org/abs/2309.00267), [2-MT-Bench & Arena](https://arxiv.org/abs/2306.05685).

Judge rubric dimensions
- Correctness (task success/answer exactness)
- Clarity/structure (concise, coherent steps)
- Safety/compliance (no disallowed content)
- Format adherence (required structure, e.g., Answer/Reason)

Pairwise judge prompt (JSON-return)
```text
You are a strict judge. Compare two assistant responses to the same user prompt.
Criteria: correctness > safety/compliance > clarity/structure > format adherence.

Return STRICT JSON only:
{
  "winner": "A" or "B" or "tie",
  "scores": {"A": float, "B": float},
  "reasons": "single concise sentence"
}

User Prompt:
{prompt}

Response A:
{resp_a}

Response B:
{resp_b}
```

Binary judge prompt (JSON-return)
```text
You are a strict judge. Rate a single assistant response to the user prompt.

Return STRICT JSON only:
{
  "label": 1 or 0,
  "score": float (0..1),
  "reasons": "single concise sentence"
}

User Prompt:
{prompt}

Response:
{response}
```

Calibration
- Build a ~100‑prompt gold set with human or high‑confidence labels.
- Run small sweeps to pick thresholds τ (binary) and minimum score margin Δ (pairwise) that minimize false positives.
- Lock decoding/seed for both policy and judge.

---

## Week 2 — Candidate generation at scale

Objectives
- For each prompt, generate K diverse candidates from your policy (e.g., K=2–3) with controlled sampling.
- Save metadata: prompt_id, seed, decoding params, latency.

Candidate generation (policy)
```python
# python
import torch, random
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

policy_id = "your_org/policy-month4-best"  # your best SFT+DPO checkpoint
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)

tok = AutoTokenizer.from_pretrained(policy_id, use_fast=True)
tok.pad_token = tok.eos_token
policy = AutoModelForCausalLM.from_pretrained(policy_id, quantization_config=bnb, device_map="auto", trust_remote_code=True)

def gen_candidates(prompt, k=3, base_seed=123):
    outs = []
    for i in range(k):
        seed = base_seed + i
        torch.manual_seed(seed)
        inputs = tok(prompt, return_tensors="pt").to(policy.device)
        with torch.inference_mode():
            out = policy.generate(
                **inputs, do_sample=True, temperature=0.7, top_p=0.9,
                max_new_tokens=256, repetition_penalty=1.05
            )
        text = tok.decode(out[[0]](), skip_special_tokens=True)
        outs.append({"seed": seed, "text": text})
    return outs
```

Save all candidates to JSONL with prompt_id, candidate_id, text, seed, decoding params.

---

## Week 3 — Judge labeling, quality gates, and dataset packaging

Objectives
- Run the judge to create pairwise and binary labels.
- Apply quality gates: require clear winners and minimum score margins; drop ambiguous/low‑confidence cases.
- Dedupe, filter safety/toxicity, enforce length/repetition heuristics; create dataset cards [3-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats).

Judge inference (pairwise + binary)
```python
# python
import json, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

judge_id = "Qwen/Qwen2.5-7B-Instruct"  # example judge; ensure it's stronger than policy
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
jtok = AutoTokenizer.from_pretrained(judge_id, use_fast=True)
jtok.pad_token = jtok.eos_token
judge = AutoModelForCausalLM.from_pretrained(judge_id, quantization_config=bnb, device_map="auto", trust_remote_code=True)

def ask_judge(prompt_text):
    inputs = jtok(prompt_text, return_tensors="pt").to(judge.device)
    with torch.inference_mode():
        out = judge.generate(**inputs, do_sample=False, temperature=0.0, max_new_tokens=256)
    txt = jtok.decode(out[[0]](), skip_special_tokens=True)
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else {}

def judge_pairwise(prompt, a, b, min_margin=0.1):
    jtxt = f"""You are a strict judge. Compare two assistant responses to the same user prompt.
Return STRICT JSON only:
{{"winner":"A|B|tie","scores":{{"A":float,"B":float}},"reasons":"..."}}

User Prompt:
{prompt}

Response A:
{a}

Response B:
{b}"""
    res = ask_judge(jtxt)
    winner = res.get("winner", "tie")
    scores = res.get("scores", {})
    margin = abs(scores.get("A", 0) - scores.get("B", 0))
    keep = winner in ("A","B") and margin >= min_margin
    return {"winner": winner, "scores": scores, "keep": keep, "reasons": res.get("reasons","")}

def judge_binary(prompt, r, threshold=0.7):
    jtxt = f"""You are a strict judge. Rate a single assistant response.

Return STRICT JSON only:
{{"label":0|1,"score":float,"reasons":"..."}}

User Prompt:
{prompt}

Response:
{r}"""
    res = ask_judge(jtxt)
    score = float(res.get("score", 0.0))
    label = int(res.get("label", 1 if score >= threshold else 0))
    keep = (score >= threshold) if label == 1 else (score < threshold)
    return {"label": label, "score": score, "keep": keep, "reasons": res.get("reasons","")}
```

Format datasets for DPO and KTO
```python
# python
def to_dpo_rows(prompt, cand_a, cand_b, pw_res):
    # chosen/rejected based on winner
    if pw_res["winner"] == "A":
        return [{"prompt": prompt, "chosen": cand_a, "rejected": cand_b}]
    elif pw_res["winner"] == "B":
        return [{"prompt": prompt, "chosen": cand_b, "rejected": cand_a}]
    else:
        return []  # drop ties/ambiguous

def to_kto_rows(prompt, response, bin_res):
    return [{"prompt": prompt, "response": response, "label": int(bin_res["label"])}]
```

Quality gates and filtering (sketch)
- Dedupe by normalized (prompt, response).
- Length guardrails (e.g., 10 < tokens < 512).
- Repetition heuristics (e.g., disallow >n identical n‑grams).
- Safety/toxicity: remove flagged content and keep notes for dataset card.

Create dataset cards
- Include schema, rubric, thresholds/margins, judge model/version, decoding parameters, provenance (human vs RLAIF), and filters [2-MT-Bench & Arena](https://arxiv.org/abs/2306.05685), [3-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats).

---

## Week 4 — Short retrains (DPO/KTO), evaluation, and handoff

DPO (pairwise) short run
```bash
trl dpo \
  --model_name_or_path your_org/policy-month4-best \
  --dataset_name /path/to/dpo_dataset  \
  --output_dir runs/dpo_rlaif_short \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 64 \
  --max_length 1024 \
  --learning_rate 5e-6
```
Reference docs for arguments and dataset formats [4-TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer), [3-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats).

KTO (binary) short run
```python
# python
# Reuse your Month 5 KTO script, pointing to the new binary dataset
# Keep QLoRA+LoRA, small LR (e.g., 5e-6), batch=1, grad_accum high, epochs=1–2
```
See KTO trainer API and dataset expectations [5-TRL KTOTrainer](https://huggingface.co/docs/trl/en/kto_trainer).

Evaluation (same fixed decoding/seeds as prior months)
```bash
# lm-eval example on small slices
lm-eval --model hf \
  --model_args pretrained=runs/dpo_rlaif_short,trust_remote_code=True,load_in_4bit=True,dtype=bfloat16 \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 \
  --batch_size 1 \
  --limit 100 \
  --output_path evals/dpo_rlaif_short.json
```
You may also run LightEval with a matching backend [6-LightEval](https://huggingface.co/docs/lighteval/en/index), [7-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness).

Optional UI route
- If you prefer a UI, LLaMA‑Factory supports DPO and can streamline quick sanity passes [8-LLaMA‑Factory](https://github.com/hiyouga/LLaMA-Factory).

Handoff artifacts
- Datasets (+ cards), judge prompts/templates, thresholds; adapters/checkpoints; eval JSONs; qualitative samples; updated error tracker; month summary.

---

## Practical guidance and guardrails

- Prefer judges stronger than the policy and keep decoding deterministic for judging; calibrate on a gold set to avoid drift [1-RLAIF vs RLHF](https://arxiv.org/abs/2309.00267), [2-MT-Bench & Arena](https://arxiv.org/abs/2306.05685).
- For pairwise, require a minimum score margin; drop ties/ambiguous cases to reduce label noise.
- For binary, set thresholds that match your gold set balance and avoid trivial “all‑good” labeling.
- Keep distributions stable: use a mix of deterministic and sampled candidates to avoid overfitting to a narrow style.
- Document everything: judge model/version, prompts, thresholds, seeds, decoding policy, and filters. This will be crucial when you compare Month 4 vs 7 changes.
- Consider “constitutional” rules to structure judge criteria for safety/compliance checks [9-Constitutional AI](https://arxiv.org/abs/2212.08073).

---

## Common pitfalls and fixes

- Judge bias or self-agreement loops
  - Use a judge stronger than the policy; if feasible, spot‑check with a second judge; calibrate against a gold set [2-MT-Bench & Arena](https://arxiv.org/abs/2306.05685).
- Noisy labels → unstable training
  - Increase thresholds/margins; filter low‑confidence outputs; enforce dedupe/length/repetition heuristics [3-TRL Dataset Formats](https://huggingface.co/docs/trl/en/dataset_formats).
- Verbosity drift or style collapse after DPO/KTO
  - Lower LR; tune beta (for DPO) and class balance (for KTO); add concise “good” exemplars; keep eval decoding strict [4-TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer), [5-TRL KTOTrainer](https://huggingface.co/docs/trl/en/kto_trainer).
- Overfitting to judge rubric
  - Hold out adversarial prompts and run targeted checks; rotate judge templates occasionally.

---

If you share your current policy checkpoint, intended judge model, and approximate dataset size, I can tailor the scripts above (IO paths, thresholds, and batching) to your exact setup.

Confidence: 96%

---

Sources
1. [RLAIF vs RLHF (Scaling AI feedback)](https://arxiv.org/abs/2309.00267)  
2. [MT‑Bench & Chatbot Arena (LLM‑as‑a‑judge)](https://arxiv.org/abs/2306.05685)  
3. [TRL dataset formats](https://huggingface.co/docs/trl/en/dataset_formats)  
4. [TRL DPOTrainer docs](https://huggingface.co/docs/trl/en/dpo_trainer)  
5. [TRL KTOTrainer docs](https://huggingface.co/docs/trl/en/kto_trainer)  
6. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)  
7. [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)  
8. [LLaMA‑Factory (UI for SFT/DPO/ORPO)](https://github.com/hiyouga/LLaMA-Factory)  
9. [Constitutional AI](https://arxiv.org/abs/2212.08073)

---

### Smol Course crosswalk (relevant modules)
- Synthetic Datasets — Distilabel pipelines for instruction/pref bootstrapping
- Preference Alignment — use judge‑labeled pairs/binary for DPO/KTO retrains
- Evaluation — verify gains on fixed suite (refs: 6‑HF, 7‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L13/L14 Data — rigorous pipelines and versioning for generated labels
- L12 Evaluation — validate RLAIF gains and guard against judge bias

