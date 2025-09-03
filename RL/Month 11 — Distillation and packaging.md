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


# Month 11 — Distillation and packaging

Goal: Distill your best 7B/8B “teacher” checkpoint into a fast 1.5–3B “student,” then package for serving on GPU/CPU/mobile. You will produce SFT-distilled and optionally DPO-distilled students, merge/quantize weights, serve with vLLM/TGI or llama.cpp, and document/ship the release. Primary tooling: TRL for SFT/DPO, PEFT for LoRA/QLoRA adapters, and serving via vLLM/TGI or llama.cpp GGUF [1-TRL](https://huggingface.co/docs/trl/en/index), [2-PEFT](https://huggingface.co/docs/peft/en/index), [3-QLoRA](https://arxiv.org/abs/2305.14314).

## Success criteria (end of Month 11)
- Student model (1.5–3B) distills the teacher: acceptable gap on your core suite with consistent decoding; strong qualitative parity on key tasks. Method: SFT-distill (CE on teacher outputs) and optional DPO-distill (teacher vs student pairs) [1-TRL](https://huggingface.co/docs/trl/en/index).
- Exported artifacts: PEFT adapters and merged HF weights; quantized build(s) for CPU/mobile (GGUF via llama.cpp) and optionally GPU (AWQ/GPTQ) [2-PEFT](https://huggingface.co/docs/peft/en/index), [4-llama.cpp](https://github.com/ggerganov/llama.cpp).
- Serving works in your environment with measured latency/throughput/memory on vLLM/TGI (HF weights) and/or llama.cpp (GGUF) [6-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html), [7-TGI](https://huggingface.co/docs/text-generation-inference/index), [5-llama-cpp-python](https://llama-cpp-python.readthedocs.io/).
- Release documentation: model card, dataset cards, evaluation report, and reproducibility notes.

<details>
<summary>Month 11 TODOs (live)</summary>

- Select teacher and student models
- Define distillation objective and success metrics
- Assemble distillation prompt set
- Generate teacher outputs (+optional rationales)
- Generate student baseline outputs (for DPO pairs)
- Build datasets for SFT and DPO
- Train student via SFT-distill (QLoRA/LoRA)
- Optional: Train student via DPO-distill
- Model selection and eval vs teacher
- Export adapters and merged weights
- Quantize for deployment
- Serve and benchmark
- Documentation and model card
- Release packaging
- Pre-release QA and sign-off

</details>

---

## Week 1 — Plan the distillation and prepare data

Objectives
- Lock teacher (best 7B/8B) and student (1.5–3B).
- Define success metrics: acceptable performance gap vs teacher, serving latency targets, and VRAM limits.
- Prepare the prompt set and generate teacher outputs (optionally with rationales for step-by-step distillation) [11-DistillStep](https://aclanthology.org/2023.findings-acl.507.pdf).

1) Choose teacher and student
- Teacher: your best Month 10 checkpoint (7B/8B).
- Student: 1.5–3B family compatible with your earlier pipeline (e.g., Qwen2.5-1.5B/3B or Phi‑3 Mini).

2) Assemble prompts
- Mix of your domains: math/logic/instructions/multi-turn.
- Size: 50k–200k prompts (respect licenses/provenance).
- Train/val split; reserve ~1–5k prompts for validation.

3) Generate teacher outputs (optionally with rationales)
```python
# python
import json, os, math
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

teacher_id = "/path/to/teacher_7b_or_8b"
ds = load_dataset("json", data_files={"train": "prompts_train.jsonl"})["train"]

tok = AutoTokenizer.from_pretrained(teacher_id, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    teacher_id, device_map="auto", torch_dtype="auto", trust_remote_code=True
)

os.makedirs("distill_data", exist_ok=True)
out_path = "distill_data/teacher_train.jsonl"
with open(out_path, "w") as f:
    for ex in ds:
        prompt = ex["prompt"]
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            do_sample=False, temperature=0.0, top_p=1.0,
            max_new_tokens=512, repetition_penalty=1.1
        )
        completion = tok.decode(out[[0]](), skip_special_tokens=True)
        # If you also want teacher rationales, prompt your teacher for CoT or use a rationale-enabled format.
        rec = {"prompt": prompt, "teacher": completion}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print("Saved:", out_path)
```

Tip
- For rationale distillation, generate chain-of-thought (CoT) and store a separate `teacher_rationale` field; consider a student loss that optionally includes rationale targets where licenses allow [11-DistillStep](https://aclanthology.org/2023.findings-acl.507.pdf).

---

## Week 2 — Train SFT‑distill; optionally add DPO‑distill

Objectives
- Train student via SFT on teacher outputs using LoRA/QLoRA for 16 GB.
- Optionally, run DPO‑distill using pairs: chosen=teacher, rejected=student baseline [1-TRL](https://huggingface.co/docs/trl/en/index).

A) Generate student baseline outputs (for DPO pairs)
```python
# python
import json, os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

student_base = "Qwen/Qwen2.5-1.5B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
tok = AutoTokenizer.from_pretrained(student_base, use_fast=True)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(student_base, quantization_config=bnb, device_map="auto", trust_remote_code=True)

ds = load_dataset("json", data_files={"train": "prompts_train.jsonl"})["train"]
os.makedirs("distill_data", exist_ok=True)
with open("distill_data/student_baseline.jsonl", "w") as f:
    for ex in ds.select(range(20000)):  # subset if needed
        prompt = ex["prompt"]
        out = model.generate(**tok(prompt, return_tensors="pt").to(model.device),
                             do_sample=False, temperature=0.0, top_p=1.0,
                             max_new_tokens=512, repetition_penalty=1.1)
        resp = tok.decode(out[[0]](), skip_special_tokens=True)
        f.write(json.dumps({"prompt": prompt, "student_baseline": resp}, ensure_ascii=False) + "\n")
```

B) Build SFT dataset (teacher-only targets)
```python
# python
import json
from datasets import Dataset

def iter_sft(path):
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            yield {"text": f"User: {rec['prompt']}\nAssistant: {rec['teacher']}"}

sft_train = Dataset.from_generator(iter_sft, gen_kwargs={"path": "distill_data/teacher_train.jsonl"})
sft_train = sft_train.train_test_split(test_size=0.01, seed=123)
sft_train
```

C) Train SFT‑distill with TRL SFTTrainer + PEFT LoRA/QLoRA [1-TRL](https://huggingface.co/docs/trl/en/index), [2-PEFT](https://huggingface.co/docs/peft/en/index), [3-QLoRA](https://arxiv.org/abs/2305.14314)
```python
# python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

student_base = "Qwen/Qwen2.5-1.5B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
tok = AutoTokenizer.from_pretrained(student_base, use_fast=True)
tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    student_base, quantization_config=bnb, device_map="auto", trust_remote_code=True
)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","down_proj","up_proj"]
)

cfg = SFTConfig(
    output_dir="student_sft_distill",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,
    max_seq_length=1024,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=20,
    save_steps=500
)

trainer = SFTTrainer(
    model=model, tokenizer=tok,
    peft_config=lora,
    train_dataset=sft_train["train"],
    eval_dataset=sft_train["test"],
    args=cfg
)
trainer.train()
trainer.save_model()
tok.save_pretrained("student_sft_distill")
```

D) Optional: DPO‑distill (chosen=teacher, rejected=student_baseline) [1-TRL](https://huggingface.co/docs/trl/en/index)
```python
# python
import json
from datasets import Dataset

# Join teacher and student_baseline on prompt into DPO pairs
def iter_pairs(teacher_path, student_path):
    sb = {}
    with open(student_path) as f:
        for line in f:
            r = json.loads(line); sb[r["prompt"]] = r["student_baseline"]
    with open(teacher_path) as f:
        for line in f:
            r = json.loads(line)
            if r["prompt"] in sb:
                yield {"prompt": r["prompt"], "chosen": r["teacher"], "rejected": sb[r["prompt"]]}

dpo_ds = Dataset.from_generator(iter_pairs,
    gen_kwargs={"teacher_path": "distill_data/teacher_train.jsonl", "student_path": "distill_data/student_baseline.jsonl"}
).train_test_split(test_size=0.01, seed=123)

from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# Load SFT-distilled as policy; keep a frozen reference (copy or base)
policy_id = "student_sft_distill"
policy = AutoModelForCausalLM.from_pretrained(policy_id, device_map="auto", torch_dtype="auto")
ref = AutoModelForCausalLM.from_pretrained(policy_id, device_map="auto", torch_dtype="auto")
tok = AutoTokenizer.from_pretrained(policy_id, use_fast=True)

dpo_cfg = DPOConfig(
    output_dir="student_dpo_distill",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,
    max_length=1024,
    learning_rate=5e-6,
    beta=0.1,  # tune
    logging_steps=20
)

trainer = DPOTrainer(
    model=policy, ref_model=ref,
    tokenizer=tok,
    beta=dpo_cfg.beta,
    args=dpo_cfg,
    train_dataset=dpo_ds["train"],
    eval_dataset=dpo_ds["test"]
)
trainer.train()
trainer.save_model()
tok.save_pretrained("student_dpo_distill")
```

Tips
- Start with SFT‑distill first; add DPO‑distill only if you need closer stylistic alignment or preference adherence.
- If you collected rationales, consider a two‑stage approach: rationale SFT (student learns to think), then short student‑style SFT without rationale, or response‑only DPO; see step‑by‑step distillation ideas [11-DistillStep](https://aclanthology.org/2023.findings-acl.507.pdf).

---

## Week 3 — Model selection, export/merge, quantization, serving

Objectives
- Pick best student checkpoint on your suite.
- Export adapters and merged HF weights; quantize GGUF for CPU/mobile and optionally GPU AWQ/GPTQ.
- Bring up serving with vLLM/TGI (HF) and/or llama.cpp (GGUF) [2-PEFT](https://huggingface.co/docs/peft/en/index), [4-llama.cpp](https://github.com/ggerganov/llama.cpp), [6-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html), [7-TGI](https://huggingface.co/docs/text-generation-inference/index), [5-llama-cpp-python](https://llama-cpp-python.readthedocs.io/).

A) Evaluate and choose checkpoint
- Run your standard suite with fixed decoding; compare to teacher; choose by accuracy + stability.

B) Merge LoRA into full HF weights for serving/quantization [2-PEFT](https://huggingface.co/docs/peft/en/index)
```python
# python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

peft_dir = "student_sft_distill"  # or "student_dpo_distill"
tok = AutoTokenizer.from_pretrained(peft_dir, use_fast=True)

peft_model = AutoPeftModelForCausalLM.from_pretrained(peft_dir, device_map="auto", torch_dtype="auto")
merged = peft_model.merge_and_unload()  # merges LoRA into base weights
merged_dir = "student_merged_hf"
merged.save_pretrained(merged_dir)
tok.save_pretrained(merged_dir)
print("Merged HF model at:", merged_dir)
```

C) Quantize to GGUF (CPU/mobile) with llama.cpp [4-llama.cpp](https://github.com/ggerganov/llama.cpp)
```bash
# bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
pip install -r requirements.txt

# Convert HF -> GGUF
python3 convert-hf-to-gguf.py /full/path/to/student_merged_hf --outfile student.gguf

# (Optional) Quantize to smaller variants (requires building binaries first)
# Example (names may vary by platform/build):
# ./llama-quantize student.gguf student.Q5_K_M.gguf Q5_K_M
```

D) Serve GGUF with llama-cpp-python (CPU/GPU) [5-llama-cpp-python](https://llama-cpp-python.readthedocs.io/)
```bash
pip install llama-cpp-python

# Start server; adjust n_gpu_layers for partial offload if you have a GPU build
python -m llama_cpp.server --model /path/to/student.Q5_K_M.gguf --host 0.0.0.0 --port 8000
```

E) Serve HF weights with vLLM (GPU) [6-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)
```bash
pip install vllm
python -m vllm.entrypoints.openai.api_server \
  --model /full/path/to/student_merged_hf \
  --dtype float16 \
  --host 0.0.0.0 --port 8000
```

F) Serve HF weights with TGI (GPU) [7-TGI](https://huggingface.co/docs/text-generation-inference/index)
```bash
# Quick CLI (Docker recommended in prod)
pip install text-generation
text-generation-launcher --model-id /full/path/to/student_merged_hf --port 8080
```

Notes
- vLLM/TGI expect HF format; llama.cpp expects GGUF. Use either/both depending on targets.
- For AWQ/GPTQ quantization (GPU), follow their tool docs and serve with vLLM/TGI; not mandatory this month.

---

## Week 4 — Benchmark, finalize docs, and package release

Objectives
- Measure latency/throughput/memory; finalize evaluation; write model card; package artifacts and tag the release.

A) Quick local latency/throughput probe (HF weights)
```python
# python
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

mdl = "/full/path/to/student_merged_hf"
tok = AutoTokenizer.from_pretrained(mdl, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(mdl, device_map="auto", torch_dtype="auto")

prompt = "Explain the difference between precision and recall in 2–3 sentences."
inp = tok(prompt, return_tensors="pt").to(model.device)

# Warmup
_ = model.generate(**inp, max_new_tokens=32)

N = 10
start = time.time()
tokens = 0
for _ in range(N):
    out = model.generate(**inp, max_new_tokens=128, do_sample=False)
    tokens += 128
elapsed = time.time() - start
print(f"Throughput: {tokens/elapsed:.2f} tokens/s")
```

B) Final evaluation snapshot (same suite as Month 10) [8-LightEval](https://huggingface.co/docs/lighteval/en/index), [9-lm-eval](https://github.com/EleutherAI/lm-evaluation-harness)
```bash
# lm-eval baseline against teacher and student
lm-eval --model hf \
  --model_args pretrained=/full/path/to/student_merged_hf,trust_remote_code=True \
  --tasks gsm8k,bbh,mmlu \
  --device cuda:0 --batch_size 1 --limit 100 \
  --output_path evals/month11_student.json
```

C) Write model card and dataset cards

File: MODEL\_CARD.md
```markdown
# Model Card — <Your Student Model Name>

## Summary
- Distilled from: <Teacher-7B/8B>
- Student size: <1.5–3B>
- Methods: SFT-distill (+ optional DPO-distill)
- Intended use: <domains>; Limitations: <notes>

## Training
- Data: <provenance, license, size>
- Methods: SFT on teacher outputs; optional DPO with teacher vs student pairs
- Hyperparams: LoRA/QLoRA settings, LR, seq length, epochs

## Evaluation
- Benchmarks: <list> with fixed decoding
- Comparison: teacher vs student (gap and qualitative examples)

## Deployment
- Artifacts: PEFT adapters, merged HF, GGUF (quant variants)
- Serving: vLLM/TGI (HF), llama.cpp (GGUF)
- Hardware/latency: <numbers by device>

## Safety and Ethics
- Known risks, refusal policies, mitigations
- License and usage restrictions
```

D) Package and tag
- Push adapters and merged weights to a repo/HF Hub (private or public).
- Upload quantized artifacts (GGUF) with versions and checksums.
- Include evaluation JSON, environment snapshot, and training logs.
- Tag the release and record in your experiment registry.

---

## Methodological background (for reference)
- Knowledge distillation for LLMs: general approaches and design trade‑offs [10-MiniLLM](https://arxiv.org/abs/2306.08543), [12-DistillSurvey](https://arxiv.org/abs/2402.13116).
- Step‑by‑step/rationale distillation to transfer reasoning traces [11-DistillStep](https://aclanthology.org/2023.findings-acl.507.pdf).
- Optional refresh for math domains with high‑quality corpora (pre‑ or post‑distillation) [13-OpenWebMath](https://arxiv.org/abs/2310.06786).

---

## Common pitfalls and quick fixes
- Student underfits teacher outputs
  - Increase data size or epochs; ensure prompts match the model’s chat template; check truncation at 1k–2k tokens [1-TRL](https://huggingface.co/docs/trl/en/index).
- Output style mismatch (too verbose/concise)
  - Add a short DPO‑distill stage on paired data to align style/preferences [1-TRL](https://huggingface.co/docs/trl/en/index).
- Quality drop after quantization
  - Try a different GGUF quant tier (e.g., Q5_K_M vs Q4_K_M); recheck decoding policy; validate with a held‑out set [4-llama.cpp](https://github.com/ggerganov/llama.cpp).
- Serving issues
  - vLLM/TGI require HF weights; llama.cpp requires GGUF. Ensure you’re using the correct format and flags [6-vLLM](https://docs.vllm.ai/en/stable/getting_started/quickstart.html), [7-TGI](https://huggingface.co/docs/text-generation-inference/index), [5-llama-cpp-python](https://llama-cpp-python.readthedocs.io/).

---

## What to hand off by the end of Month 11
- Student model artifacts: PEFT adapters, merged HF weights, and one or more GGUF quantizations.
- Serving configs and scripts for vLLM/TGI and llama.cpp.
- Evaluation report: student vs teacher; qualitative examples; decoding policy.
- Model card and dataset cards; license notes; reproducibility checklist.

If you share your teacher/student choices and serving target (CPU/mobile vs GPU), I can tailor the exact commands and quantization presets for your hardware.

Confidence: 96%

Sources
1. [Hugging Face TRL docs](https://huggingface.co/docs/trl/en/index)
2. [Hugging Face PEFT docs](https://huggingface.co/docs/peft/en/index)
3. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
4. [llama.cpp (GGUF conversion/quantization)](https://github.com/ggerganov/llama.cpp)
5. [llama-cpp-python (server + chat formats)](https://llama-cpp-python.readthedocs.io/)
6. [vLLM quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart.html)
7. [Text Generation Inference (TGI) docs](https://huggingface.co/docs/text-generation-inference/index)
8. [LightEval docs](https://huggingface.co/docs/lighteval/en/index)
9. [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
10. [MiniLLM: Knowledge Distillation of LLMs](https://arxiv.org/abs/2306.08543)
11. [Distilling Step-by-Step](https://aclanthology.org/2023.findings-acl.507.pdf)
12. [A Survey on Knowledge Distillation of LLMs](https://arxiv.org/abs/2402.13116)
13. [OpenWebMath](https://arxiv.org/abs/2310.06786)

---

### Smol Course crosswalk (relevant modules)
- Inference (TGI) — deploy/serve distilled student (refs: 5‑GitHub)
- Parameter‑Efficient FT — LoRA/QLoRA adapters for student
- Evaluation — final student vs teacher comparisons (refs: 8‑HF, 9‑GitHub)

### CS336 tie‑ins (recommended lectures)
- L10 Inference — serving efficiency, decoding controls for deployment

