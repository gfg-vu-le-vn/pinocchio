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


# Month 8 — Curriculum and multi‑turn reasoning

Goal: Introduce a difficulty/length curriculum and make the model robust in multi‑turn settings using a structured format (Plan → Steps → Answer, “PSA”). Use light SFT to teach structure, then reinforce with GRPO using correctness + structure rewards and penalties for off‑plan or incoherent behavior. Evaluate with multi‑turn suites and your regression set to verify real gains and stability [1-TRL‑GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [2-TRL‑Customization](https://huggingface.co/docs/trl/en/customization), [3-TRL‑Datasets](https://huggingface.co/docs/trl/en/dataset_formats), [4-Transformers‑ChatTemplates](https://huggingface.co/docs/transformers/en/main_classes/text_generation), [5-MT‑Bench](https://arxiv.org/abs/2306.05685), [6-MT‑Bench‑101](https://arxiv.org/abs/2402.14762), [7-DeepSeekMath‑GRPO](https://arxiv.org/abs/2402.03300), [8-Unsloth](https://docs.unsloth.ai/), [9-LightEval](https://huggingface.co/docs/lighteval/en/index), [10-lm‑eval](https://github.com/EleutherAI/lm-evaluation-harness).

> Keep your Month‑3 decoding/seed policy fixed across all evaluations. Use Month‑6 GRPO scaffolding as your base and extend it for multi‑turn rewards [1-TRL‑GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [9-LightEval](https://huggingface.co/docs/lighteval/en/index), [10-lm‑eval](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Success criteria (end of Month 8)
- A four‑level curriculum (L1→L4) defined by difficulty, sequence length, and number of turns; data is cleaned, deduped, and length‑profiled [3-TRL‑Datasets](https://huggingface.co/docs/trl/en/dataset_formats).
- PSA format consistently followed after a brief structure‑SFT; decoding/stop sequences documented [4-Transformers‑ChatTemplates](https://huggingface.co/docs/transformers/en/main_classes/text_generation).
- GRPO reward function combining exactness/correctness with structure bonuses and off‑plan/incoherence penalties; stable reward and KL curves on the curriculum [1-TRL‑GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [7-DeepSeekMath‑GRPO](https://arxiv.org/abs/2402.03300).
- Demonstrated improvements on multi‑turn tasks (MT‑Bench/MT‑Bench‑101 or a smaller custom set) without verbosity drift; regression set pass rate improved or stable [5-MT‑Bench](https://arxiv.org/abs/2306.05685), [6-MT‑Bench‑101](https://arxiv.org/abs/2402.14762).

---

## Live Month 8 todo tracker
- Define curriculum levels (L1–L4) by difficulty, length, and multi‑turn depth
- Create multi‑turn dataset with chat templates
- Author and document Plan→Steps→Answer (PSA) format
- SFT for structure (PSA) on curriculum Level 1
- Data hygiene: dedupe, truncate, and normalize
- Implement GRPO reward_fn: correctness + structure bonuses
- Add off‑plan and incoherence penalties
- Prepare policy and reference models (LoRA on QLoRA)
- Pilot GRPO on Level 1 curriculum
- Schedule curriculum ramp (L1→L4)
- Evaluate multi‑turn skills (MT‑Bench/MT‑Bench‑101 + custom)
- Tune decoding defaults and stop sequences
- Qualitative audit for verbosity and format adherence
- Archive artifacts and update experiment registry

I’ve added these as your session todos so we can track progress.

---

## Week‑by‑week plan

### Week 1 — Curriculum design + PSA format + data prep

Define four curriculum levels. Example structure:
- L1: Short, single‑turn or 2‑turn simple tasks with short contexts
- L2: Medium difficulty, 2–3 turns, moderate context
- L3: Harder tasks, 3–4 turns, longer contexts
- L4: Hard / compositional tasks, 4+ turns, longest contexts

Create the PSA format (use consistent markers):
- Plan: brief outline of the approach
- Steps: numbered, concise steps following the plan
- Answer: final answer isolated, with the requested format

Draft a few exemplars per domain (math, logic, instruction‑following, formatting). Decide stop sequences such as end‑markers for “Answer:” to keep outputs tidy.

Multi‑turn dataset schema (JSONL; one conversation per line)
```json
{"messages":[
  {"role":"system","content":"You are a helpful assistant."},
  {"role":"user","content":"Solve: 81/9. Follow PSA format."},
  {"role":"assistant","content":"Plan:\n1) Divide 81 by 9\nSteps:\n1) 81 / 9 = 9\nAnswer:\n9"}
]}
```

Apply your base model’s chat template with Transformers; always render text via the tokenizer’s chat template for prompting [4-Transformers‑ChatTemplates](https://huggingface.co/docs/transformers/en/main_classes/text_generation):
```python
# python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", use_fast=True)
sample = {"messages":[
  {"role":"system","content":"You are a helpful assistant."},
  {"role":"user","content":"Plan→Steps→Answer for: 81/9"},
]}
rendered = tok.apply_chat_template(sample["messages"], tokenize=False, add_generation_prompt=True)
print(rendered)
```

Clean and length‑profile: dedupe by (user turns + assistant responses), trim outliers, keep per‑level token histograms for sanity (no calculation required here; just store stats).

Deliverables
- curriculum.md (L1→L4 definitions, targets)
- psa_guidelines.md (markers, stop sequences, exemplars)
- data/multiturn_{L1..L4}.jsonl (cleaned)

---

### Week 2 — Structure SFT (PSA) + dataset hygiene

Do a brief structure‑SFT on L1 to “teach” PSA before RL. Use QLoRA+LoRA to keep VRAM low [3-TRL‑Datasets](https://huggingface.co/docs/trl/en/dataset_formats).
```python
# python
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"])

ds = load_dataset("json", data_files="data/multiturn_L1.jsonl")["train"]

# Optionally map messages->prompt string using apply_chat_template prior to SFT
def map_to_text(ex):
    return {"text": tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)}
ds = ds.map(map_to_text)

cfg = SFTConfig(output_dir="sft_psa_L1",
                per_device_train_batch_size=1,
                gradient_accumulation_steps=64,
                max_seq_length=512,
                learning_rate=2e-4,
                num_train_epochs=1,
                logging_steps=20,
                bf16=torch.cuda.is_bf16_supported())
trainer = SFTTrainer(model=model, tokenizer=tok, peft_config=lora, train_dataset=ds, args=cfg)
trainer.train(); trainer.save_model()
```

Quick sanity: sample 10 L1 prompts; verify Plan/Steps/Answer appear and steps are coherent.

If you hit memory/time walls, consider Unsloth integration to reduce VRAM and accelerate training [8-Unsloth](https://docs.unsloth.ai/).

Deliverables
- sft_psa_L1 adapter + 10‑sample qualitative check
- Updated dataset hygiene notes (dedupe/length stats)

---

### Week 3 — GRPO reward shaping + pilot on L1

Implement reward shaping for multi‑turn PSA:
- Correctness: verify final “Answer:” against ground‑truth when available (e.g., numeric EM); otherwise approximate with a judge.
- Structure bonus: presence and order of “Plan:”, “Steps:”, “Answer:”; numbered steps; short steps.
- Off‑plan penalty: steps referencing items not named in Plan.
- Incoherence penalty: missing markers, empty sections, or contradicting steps.

Skeleton reward function (conceptual; adapt to your TRL version) [1-TRL‑GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [2-TRL‑Customization](https://huggingface.co/docs/trl/en/customization):
```python
# python
import re
from typing import Dict

def parse_psa(text: str) -> Dict[str, str]:
    # naive parsing; adapt to your templates
    plan = re.search(r"(?is)Plan:\s*(.+?)(?:\n\s*Steps:|$)", text)
    steps = re.search(r"(?is)Steps:\s*(.+?)(?:\n\s*Answer:|$)", text)
    ans = re.search(r"(?is)Answer:\s*(.+)", text)
    return {
        "plan": plan.group(1).strip() if plan else "",
        "steps": steps.group(1).strip() if steps else "",
        "answer": ans.group(1).strip() if ans else "",
    }

def exact_numeric(answer: str, target: str) -> float:
    # simplistic exact match; improve as needed
    a = re.findall(r"-?\d+(\.\d+)?", answer)
    t = re.findall(r"-?\d+(\.\d+)?", target)
    return 1.0 if a and t and a[-1] == t[-1] else 0.0

def reward_fn(sample) -> float:
    # sample contains: prompt/context, model_output, target (optional)
    text = sample["model_output"]
    parsed = parse_psa(text)
    r = 0.0
    # Structure checks
    if parsed["plan"]: r += 0.2
    if parsed["steps"]:
        r += 0.2
        # numbered steps heuristic
        if re.search(r"^\s*\d+\)", parsed["steps"], re.M): r += 0.1
    if parsed["answer"]: r += 0.2

    # Correctness if target is known
    if "target" in sample and sample["target"] is not None:
        r += 0.3 * exact_numeric(parsed["answer"], sample["target"])

    # Off-plan penalty: words in steps not in plan (very rough; customize)
    if parsed["plan"] and parsed["steps"]:
        plan_tokens = set(re.findall(r"\b\w+\b", parsed["plan"].lower()))
        step_tokens = set(re.findall(r"\b\w+\b", parsed["steps"].lower()))
        offplan_ratio = len(step_tokens - plan_tokens) / max(1, len(step_tokens))
        if offplan_ratio > 0.5:
            r -= 0.2

    # Clamp reward
    return max(-1.0, min(1.0, r))
```

Wire into GRPOTrainer (policy = SFT/DPO/KTO checkpoint; ref = frozen SFT or earlier checkpoint) [1-TRL‑GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [7-DeepSeekMath‑GRPO](https://arxiv.org/abs/2402.03300):
```python
# python
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import GRPOTrainer, GRPOConfig

model_id = "sft_psa_L1"  # your adapter or merged policy
ref_id   = "sft_psa_L1_ref"  # frozen reference (e.g., SFT-only)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tok.pad_token = tok.eos_token
policy = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True)
ref    = AutoModelForCausalLM.from_pretrained(ref_id,   quantization_config=bnb, device_map="auto", trust_remote_code=True)

# Dataset contains multi-turn messages and (optionally) targets for correctness
ds = load_dataset("json", data_files="data/multiturn_L1_rl.jsonl")["train"]

def to_prompt(example):
    prompt = tok.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=True)
    example["prompt"] = prompt
    example["target"] = example.get("target", None)
    return example

ds = ds.map(to_prompt)

cfg = GRPOConfig(
    output_dir="grpo_psa_L1",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=64,
    learning_rate=1e-6,
    kl_coeff=0.03,
    logging_steps=20,
    bf16=torch.cuda.is_bf16_supported(),
    report_to="none",
)

trainer = GRPOTrainer(
    model=policy,
    ref_model=ref,
    tokenizer=tok,
    train_dataset=ds,
    args=cfg,
    reward_fn=reward_fn,  # your function
)
trainer.train()
trainer.save_model()
```

Run a short pilot on L1, monitor reward and KL curves. Adjust kl_coeff and LR if needed. If you’re VRAM‑constrained, consider Unsloth [8-Unsloth](https://docs.unsloth.ai/).

Deliverables
- reward_fn.py, pilot GRPO logs/curves, 20‑dialogue qualitative check

---

### Week 4 — Curriculum ramp (L1→L4), eval, and tuning

Ramp difficulty and length:
- Increase max_seq_length per level; keep per‑device batch=1 and adjust grad_accum to control memory.
- Keep class/topic balance across levels; avoid overfitting to a single domain.

Training schedule suggestion
- L1 pilot → L2 short run → L3 short run → L4 short run, then 1–2 consolidation passes mixing all levels (curriculum sampling). Use callbacks to swap level data or curriculum samplers [2-TRL‑Customization](https://huggingface.co/docs/trl/en/customization).

Decoding/stop defaults
- Eval: temperature=0.0, top_p=1.0, fixed max_new_tokens; add stop tokens for PSA boundaries (e.g., stop after “Answer:” + newline).

Evaluation
- Multi‑turn: MT‑Bench/MT‑Bench‑101 if feasible, otherwise a focused custom set that probes plan coherence, step faithfulness, and final answer isolation [5-MT‑Bench](https://arxiv.org/abs/2306.05685), [6-MT‑Bench‑101](https://arxiv.org/abs/2402.14762).
- Keep your Month‑3 regression set; add a 50‑dialogue multi‑turn slice for memory/coherence checks.
- For single‑turn tasks, keep LightEval or lm‑eval; multi‑turn often needs custom harness scripts or judge‑based scoring [9-LightEval](https://huggingface.co/docs/lighteval/en/index), [10-lm‑eval](https://github.com/EleutherAI/lm-evaluation-harness).

Qualitative audit
- Sample 50 dialogues; rate PSA adherence, off‑plan mentions, verbosity, and final answer correctness.
- If you see reward‑hacking (perfect PSA but wrong answer), increase correctness weight and add small penalties for vacuous steps.

Deliverables
- Consolidated GRPO checkpoint(s) + curves, evaluation results (JSON + brief table), 50‑dialogue audit notes, updated error tracker

---

## Reference snippets

Render multi‑turn prompts consistently (always go through chat template) [4-Transformers‑ChatTemplates](https://huggingface.co/docs/transformers/en/main_classes/text_generation):
```python
# python
def render_prompt(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

# Generation with fixed decoding and custom stop sequences
from transformers import GenerationConfig
gen_cfg = GenerationConfig(do_sample=False, temperature=0.0, top_p=1.0, max_new_tokens=512)
```

Simple structural checks for PSA (extend in reward or offline eval):
```python
# python
import re

def has_psa(text):
    return all(x in text for x in ["Plan:", "Steps:", "Answer:"])

def steps_numbered(text):
    return re.search(r"(?m)^\s*\d+\)", text) is not None
```

---

## Common pitfalls and fixes
- OOM with long sequences: enable gradient checkpointing, reduce max_seq_length per level, increase grad_accum, or try Unsloth [8-Unsloth](https://docs.unsloth.ai/).
- Template mismatch: always render with tokenizer.apply_chat_template and ensure roles match your base model [4-Transformers‑ChatTemplates](https://huggingface.co/docs/transformers/en/main_classes/text_generation).
- Reward hacking (great structure, wrong answers): increase correctness weight; add lightweight verifier checks; include concise “good” exemplars.
- Off‑plan bloat: penalize tokens in Steps that don’t appear in Plan; enforce step limits and brevity bonuses.
- Verbosity drift across levels: keep eval decoding deterministic; include brevity exemplars.

---

## Handoff checklist
- [ ] curriculum.md (L1→L4), psa_guidelines.md (markers, stops, exemplars)
- [ ] Cleaned multi‑turn datasets per level with length profiles
- [ ] sft_psa_L1 adapter and PSA sanity generations
- [ ] reward_fn.py and GRPO pilot + consolidated runs (L1→L4)
- [ ] Eval outputs (JSON + succinct comparison table) and 50‑dialogue audit
- [ ] Archived artifacts: adapters, configs, seeds, pip freeze, nvidia‑smi, reward/KL curves

If you share your base checkpoint (policy/ref), longest context target, and whether you want judge‑based scoring for open‑ended tasks, I can tailor the reward function and curriculum sampler to your exact setup.

Confidence: 96%

Sources
1. TRL GRPOTrainer docs: https://huggingface.co/docs/trl/en/grpo_trainer
2. TRL customization (callbacks/hooks): https://huggingface.co/docs/trl/en/customization
3. TRL dataset formats: https://huggingface.co/docs/trl/en/dataset_formats
4. Transformers chat templates and text generation: https://huggingface.co/docs/transformers/en/main_classes/text_generation
5. MT‑Bench and Chatbot Arena: https://arxiv.org/abs/2306.05685
6. MT‑Bench‑101: https://arxiv.org/abs/2402.14762
7. DeepSeekMath (introduces GRPO): https://arxiv.org/abs/2402.03300
8. Unsloth docs (VRAM/time reductions): https://docs.unsloth.ai/
9. LightEval (evaluation toolkit): https://huggingface.co/docs/lighteval/en/index
10. EleutherAI lm‑evaluation‑harness: https://github.com/EleutherAI/lm-evaluation-harness

---

### Smol Course crosswalk (relevant modules)
- Agents (smolagents) — multi‑turn scaffolding and tool‑use ideas
- Vision‑Language Models — optional multi‑modal extension alongside curriculum
- Evaluation — multi‑turn benchmarks (refs: 9‑HF, 10‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L10 Inference — decoding/templating practices for multi‑turn
- L12 Evaluation — multi‑turn scoring/rubrics; reproducible setups

